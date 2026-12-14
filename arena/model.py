"""RWKV-7 (Goose, x070) policy with recurrent state per seat, in plain PyTorch."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

# Screen-space direction, followed by independent A B C X Y Z D W M keys.
DIRECTIONS = (0, 1, 2, 4, 8, 5, 9, 6, 10)
BUTTONS = (16, 32, 64, 128, 256, 512, 2048, 4096, 8192)
ACTION_SIZE = len(DIRECTIONS) + len(BUTTONS)


def key_mask(action):
    return DIRECTIONS[action[0]] | sum(mask * on for mask, on in zip(BUTTONS, action[1:], strict=True))


def action_vector(action):
    return torch.cat((F.one_hot(action[..., 0], len(DIRECTIONS)), action[..., 1:]), -1).float()


def choose(logits, greedy=False):
    direction, buttons = logits.split((len(DIRECTIONS), len(BUTTONS)), -1)
    if greedy:
        return torch.cat((direction.argmax(-1, keepdim=True), (buttons > 0).long()), -1)
    d = torch.multinomial(direction.softmax(-1), 1)
    return torch.cat((d, torch.bernoulli(buttons.sigmoid()).long()), -1)


def statistics(logits, action, reference=None):
    """Joint log probability, entropy and exact KL(policy || reference)."""
    def distributions(x):
        d, b = x.split((len(DIRECTIONS), len(BUTTONS)), -1)
        return torch.cat([d.log_softmax(-1), F.logsigmoid(b), F.logsigmoid(-b)], -1)

    logp = distributions(logits)
    features = torch.cat((action_vector(action), 1 - action[..., 1:]), -1)
    selected = (features * logp).sum(-1)
    probs = logp.exp()
    entropy = -(probs * logp).sum(-1)
    kl = None if reference is None else (probs * (logp - distributions(reference))).sum(-1)
    return selected, entropy, kl


@dataclass(frozen=True)
class Shape:
    width: int = 128
    layers: int = 3
    head: int = 64

    def __post_init__(self):
        if self.layers < 2 or self.head < 2 or self.width < self.head or self.width % self.head:
            raise ValueError("RWKV needs >=2 layers and width divisible by head size")


def scan(state, r, decay, k, v, unit, rate):
    """Vectors [B,T,H,N], state [B,H,N,N] with value rows and key columns."""
    values = []
    for i in range(r.size(1)):
        u = unit[:, i]
        erase = state @ u.unsqueeze(-1)
        state = (state * decay[:, i].unsqueeze(-2)
                 - erase * (u * rate[:, i]).unsqueeze(-2)
                 + v[:, i].unsqueeze(-1) * k[:, i].unsqueeze(-2))
        values.append((state @ r[:, i].unsqueeze(-1)).squeeze(-1))
    return torch.stack(values, 1), state


def shifted(x, last):
    return torch.cat((last[:, None], x[:, :-1]), dim=1) - x


def adapter(width, rank, activation):
    return nn.Sequential(nn.Linear(width, rank, bias=False), activation, nn.Linear(rank, width, bias=False))


class GooseBlock(nn.Module):
    def __init__(self, shape, index):
        super().__init__()
        c, n = shape.width, shape.head
        self.heads = c // n
        depth = 1 - index / shape.layers
        pos = torch.arange(c) / c
        powers = torch.tensor([.2, .9, .7, .7, .9, .2]) * depth
        self.mix = nn.Parameter(1 - pos ** powers[:, None])
        self.channel_mix = nn.Parameter(1 - pos ** (depth ** 4))
        self.pre, self.post = nn.LayerNorm(c), nn.LayerNorm(c)
        self.r, self.k, self.v, self.out = (nn.Linear(c, c, bias=False) for _ in range(4))
        rank = max(16, round(c ** .5 * 2.5))
        self.decay = adapter(c, rank, nn.Tanh())
        self.rate = adapter(c, rank, nn.Identity())
        self.gate = adapter(c, rank * 2, nn.Sigmoid())
        self.w0 = nn.Parameter(-5.5 + 6 * pos ** (1 + index / (shape.layers - 1)))
        self.a0 = nn.Parameter(torch.full((c,), -.19))
        if index:
            self.value_mix = adapter(c, rank, nn.Identity())
            self.v0 = nn.Parameter(torch.full((c,), .73))
        self.key_scale = nn.Parameter(torch.full((c,), .71))
        self.key_rate = nn.Parameter(torch.full((c,), 1.02))
        self.bonus = nn.Parameter(torch.full((self.heads, n), -.04))
        self.norm = nn.GroupNorm(self.heads, c, eps=64e-5)
        self.up = nn.Linear(c, 4 * c, bias=False)
        self.down = nn.Linear(4 * c, c, bias=False)

    def forward(self, x, memory, first):
        batch, length, channels = x.shape
        last_time, state, last_channel = memory
        t = self.pre(x)
        delta = shifted(t, last_time)
        xr, xw, xk, xv, xa, xg = (t + weight * delta for weight in self.mix.unbind())
        r, k, v = self.r(xr), self.k(xk), self.v(xv)
        if first is None:
            first = v
        else:
            v = torch.lerp(v, first, torch.sigmoid(self.v0 + self.value_mix(xv)))
        decay = torch.exp(-torch.exp(-F.softplus(-(self.w0 + self.decay(xw))) - .5))
        rate = torch.sigmoid(self.a0 + self.rate(xa))

        def heads(z):
            return z.reshape(batch, length, self.heads, -1)

        unit = F.normalize(heads(k * self.key_scale), dim=-1)
        k = k * (1 + (rate - 1) * self.key_rate)
        r, k, v = heads(r), heads(k), heads(v)
        y, state = scan(state, r, heads(decay), k, v, unit, heads(rate))
        local = (r * k * self.bonus).sum(-1, keepdim=True) * v
        y = self.norm(y.reshape(-1, channels)).reshape_as(x) + local.reshape_as(x)
        x = x + self.out(y * self.gate(xg))
        z = self.post(x)
        mix = z + shifted(z, last_channel) * self.channel_mix
        x = x + self.down(F.relu(self.up(mix)).square())
        return x, (t[:, -1], state, z[:, -1]), first


class Policy(nn.Module):
    def __init__(self, shape=Shape()):
        super().__init__()
        self.shape = shape
        c = shape.width
        self.vision = nn.Sequential(
            nn.Conv2d(3, 24, 5, 3, 2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 8)), nn.Flatten(), nn.Linear(48 * 32, c), nn.LayerNorm(c))
        self.sound = nn.Sequential(nn.Linear(801, c), nn.SiLU(), nn.Linear(c, c))
        self.register_buffer("window", torch.hann_window(1600))
        # Small learned per-seat logit offsets. They are zero for v1 policies.
        self.register_buffer("prior", torch.zeros(2, ACTION_SIZE))
        self.feedback = nn.Linear(ACTION_SIZE, c)
        self.seat = nn.Embedding(2, c)
        nn.init.normal_(self.seat.weight, std=.2)
        self.input_norm = nn.LayerNorm(c)
        self.blocks = nn.ModuleList(GooseBlock(shape, i) for i in range(shape.layers))
        self.readout = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, ACTION_SIZE))
        nn.init.orthogonal_(self.readout[1].weight, gain=.12)
        with torch.no_grad():
            self.readout[1].bias.zero_()
            self.readout[1].bias[len(DIRECTIONS):].fill_(-2.0)

    def initial(self, batch):
        c, n = self.shape.width, self.shape.head
        zeros = self.window.new_zeros
        return [(zeros(batch, c), zeros(batch, c // n, n, n), zeros(batch, c))
                for _ in self.blocks]

    def forward(self, pixels, pcm, previous, sides, memory=None, *, copies=1, features=False):
        """Only RGB, PCM, previous own buttons and seat are observable."""
        b, t = pixels.shape[:2]
        image = pixels.reshape(b * t, *pixels.shape[2:]).float() / 127.5 - 1
        visual = self.vision(image).view(b, t, -1)
        spectrum = torch.fft.rfft(pcm.float() / 32768 * self.window).abs().log1p()
        # Identical image and audio for both seats, distinct recurrent histories.
        sensory = visual + self.sound(spectrum)
        if copies != 1:
            sensory = sensory.repeat_interleave(copies, 0)
        x = self.input_norm(sensory + self.feedback(action_vector(previous)) + self.seat(sides)[:, None])
        if memory is None:
            memory = self.initial(b * copies)
        updated, first = [], None
        for block, layer in zip(self.blocks, memory, strict=True):
            x, state, first = block(x, layer, first)
            updated.append(state)
        hidden = self.readout[0](x)
        logits = self.readout[1](hidden) + self.prior[sides, None]
        if features:
            return logits, updated, hidden
        return logits, updated
