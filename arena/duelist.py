"""Dantès specialist. The recurrent audiovisual encoder sees every sampled frame."""
from dataclasses import asdict
import hashlib
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import checkpoint
from .model import BUTTONS, DIRECTIONS, Policy, Shape, key_mask

# Absolute key masks. Each pattern is played for eight samples. No facing, hit,
# meter, opponent state or health values are supplied to the action selector.
OPTIONS = (
    (16, 0), (16, 16, 16, 0), (16, 256), (16, 128),
    (16, 512), (16, 32), (16, 8), (16, 4),
    (512, 0), (256, 0), (128, 0), (512, 256),
    (8, 520, 256, 128), (4, 516, 256, 128), (2, 8, 256, 0), (2, 4, 256, 0),
    (16, 512, 16, 256), (2, 256), (520, 264), (516, 260),
    (256, 0, 256, 512, 0, 16, 0, 16), (16, 16, 256, 0),
    (8, 16, 0, 256), (4, 16, 0, 256),
)
PERIOD = 8
FORMAT = "ik-rwkv7-duelist-v1"
DANTES = "chars/ElseK/dantes_eden-mix/dantes_eden-mix.def"


def feedback(mask):
    return [DIRECTIONS.index(mask & 15), *(int(bool(mask & key)) for key in BUTTONS)]


class Specialist(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core.requires_grad_(False).eval()
        self.head = nn.Linear(core.shape.width, len(OPTIONS))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.ready = False
        self.support = None
        self.interval = PERIOD

    def save(self, path, metadata):
        checkpoint.write_atomic(path, dict(format=FORMAT, shape=asdict(self.core.shape),
                                           options=OPTIONS, period=PERIOD, model=self.state_dict(),
                                           support=self.support, interval=self.interval,
                                           metadata=metadata))


def load_policy(path, device):
    torch.set_num_threads(1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] == FORMAT:
        if state["options"] != OPTIONS or state["period"] != PERIOD:
            raise ValueError("the trained command set does not match this version")
        result = Specialist(Policy(Shape(**state["shape"])))
        result.load_state_dict(state["model"], strict=True)
        result.ready = True
        result.support = state.get("support")
        result.interval = state.get("interval", PERIOD)
        if result.interval < PERIOD or result.interval % PERIOD:
            raise ValueError("invalid decision interval")
        if result.support is not None and (not result.support or any(
                not 0 <= i < len(OPTIONS) for i in result.support)):
            raise ValueError("invalid command support")
    elif state["format"] in (checkpoint.LEGACY, checkpoint.FORMAT):
        result = Specialist(checkpoint.restore(state, "cpu"))
    else:
        raise ValueError("unrecognized policy")
    return result.to(device).eval()


def _sample_base(logits, rng):
    direction = torch.multinomial(logits[:9].softmax(0), 1, generator=rng)
    keys = torch.bernoulli(logits[9:].sigmoid(), generator=rng).long()
    return key_mask(torch.cat((direction, keys)).tolist())


def _option(logits, rng, train):
    # Maintain exploration during training. Evaluation uses the learned distribution.
    probs = (logits / (1.0 if train else .65)).softmax(0)
    if train:
        probs = .8 * probs + .2 / len(OPTIONS)
    return int(torch.multinomial(probs, 1, generator=rng).item())


@torch.no_grad()
def run(games, policy, mode, seeds, *, max_steps=None, train=False):
    """Stream seat-specific actions, retaining only small decision traces for fitting."""
    if mode not in ("idle", "base", "model") or (mode == "model" and not (policy.ready or train)):
        raise ValueError("model mode requires trained specialist weights")
    n = len(games)
    if n != len(seeds) or not n:
        raise ValueError("one seed per game")
    device = next(policy.parameters()).device
    interval = policy.interval
    if train and policy.support is not None:
        raise ValueError("fit the unrestricted head before refining its command distribution")
    if any(len(g.match.sides) != 1 for g in games):
        raise ValueError("one model seat per game required")
    seats = [g.match.sides[0] for g in games]
    sides = torch.tensor(seats, device=device)
    previous = torch.zeros(n, 1, 10, dtype=torch.long, device=device)
    memory = None
    rng = [torch.Generator().manual_seed(seed) for seed in seeds]
    selected = [None] * n
    first, results = [None] * n, [None] * n
    trace = [[] for _ in games]
    keys = [[] for _ in games]
    tick = 0
    started = time.monotonic()
    while True:
        active = {}
        for i, game in enumerate(games):
            if results[i] is not None:
                continue
            obs = game.receive()
            if obs.winner is not None:
                if not keys[i]:
                    raise RuntimeError("no playable frames")
                results[i] = dict(winner=obs.winner, frames=obs.frame, decisions=len(keys[i]),
                                  first_rgb=first[i], end=obs.life)
                continue
            if obs.frame != tick * game.match.repeat:
                raise ValueError(f"missed observation in lane {i} at {tick}")
            if max_steps is not None and tick >= max_steps:
                raise TimeoutError(f"decision limit {max_steps} reached, match incomplete")
            active[i] = obs
            if tick == 0:
                first[i] = hashlib.sha256(obs.rgb.tobytes()).hexdigest()
        if not active:
            break
        if mode != "idle":
            sample = next(iter(active.values()))
            images = np.zeros((n, *sample.rgb.shape), np.uint8)
            audio = np.zeros((n, *sample.sound.shape), np.int16)
            for i, obs in active.items():
                images[i], audio[i] = obs.rgb, obs.sound
            image = torch.from_numpy(images).permute(0, 3, 1, 2).to(device)
            image = F.interpolate(image.float(), (90, 160), mode="area").round().byte()
            raw, memory, hidden = policy.core(image[:, None], torch.from_numpy(audio).to(device)[:, None],
                                               previous, sides, memory, features=True)
            if mode == "base":
                raw = raw[:, 0].cpu()
            elif tick % interval == 0:
                logits = policy.head(hidden[:, 0]).cpu()
                if policy.support is not None:
                    logits = logits[:, list(policy.support)]
                if not torch.isfinite(logits).all():
                    raise ValueError("non-finite policy")
                if train:
                    features = hidden[:, 0].cpu()
        sent = [0] * n
        for i, obs in active.items():
            if mode == "idle":
                mask = 0
            elif mode == "base":
                mask = _sample_base(raw[i], rng[i])
            else:
                if tick % interval == 0:
                    opt = _option(logits[i], rng[i], train)
                    if policy.support is not None:
                        opt = policy.support[opt]
                    selected[i] = OPTIONS[opt]
                    if train:
                        trace[i].append((features[i].clone(), opt, obs.life))
                pattern = selected[i]
                mask = pattern[(tick % PERIOD) % len(pattern)] if tick % interval < PERIOD else 0
            keys[i].append(mask)
            sent[i] = mask
            games[i].send(mask if seats[i] == 0 else 0, mask if seats[i] else 0)
        if mode != "idle":
            previous = torch.tensor([feedback(k) for k in sent], device=device)[:, None]
        tick += 1
        if tick % 1000 == 0:
            print(f"{tick} ticks, {len(active)} active, {time.monotonic()-started:.1f}s", flush=True)
    table = np.zeros((n, tick), dtype=np.uint16)
    for i, row in enumerate(keys):
        table[i, :len(row)] = row
    return dict(results=results, keys=table, trace=trace)


def examples(batch, seats):
    """Reward each option from subsequent net damage and terminal outcome."""
    x, actions, gains = [], [], []
    for rows, result, seat in zip(batch["trace"], batch["results"], seats, strict=True):
        if not rows or result["winner"] not in (0, 1, 2):
            raise ValueError("missing outcome")
        w = result["winner"]
        terminal = 0 if not w else (1 if w == seat + 1 else -1)
        after = result["end"]
        credit = 0.
        for state, action, before in reversed(rows):
            dealt = after[seat] - before[seat] - after[1-seat] + before[1-seat]
            credit = 100 * dealt + .72 * credit
            x.append(state)
            actions.append(action)
            gains.append(credit + .08 * terminal)
            after = before
    return torch.stack(x), torch.tensor(actions), torch.tensor(gains)


def fit(policy, optimizer, datasets, epochs=12):
    """Advantage-weighted regression with balanced command sampling."""
    device = next(policy.parameters()).device
    x, actions, reward = [torch.cat(cols).to(device) for cols in zip(*datasets, strict=True)]
    counts = torch.bincount(actions, minlength=len(OPTIONS))
    weight = ((reward - reward.mean()) / .34).clamp(-4, 4).exp() / counts[actions]
    weight /= weight.sum()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = policy.head(x)
        loss = (F.cross_entropy(logits, actions, reduction="none") * weight).sum()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    policy.ready = True
    return dict(examples=len(actions), counts=counts.tolist(), loss=loss.item(),
                mean_return=reward.mean().item(), max_return=reward.max().item())
