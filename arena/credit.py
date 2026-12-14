"""Credit for trajectories with different durations. HP only enters training targets."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Credit:
    method: str = "outcome"
    local_mix: float = .75
    half_life: float = .45
    aux_weight: float = .05
    noise: float = 1.2
    search_lr: float = .65
    replay_games: int = 0

    def __post_init__(self):
        if self.method not in ("outcome", "temporal"):
            raise ValueError("expected outcome or temporal credit")
        if not 0 <= self.local_mix <= 1 or self.half_life <= 0 or self.replay_games < 0:
            raise ValueError("invalid credit window, replay size or mixing weight")
        for value in (self.half_life, self.aux_weight, self.noise, self.search_lr):
            if not math.isfinite(value) or value < 0:
                raise ValueError("credit settings must be finite and nonnegative")


def relative(values, valid, sides, floor):
    """Leave one game out at each time and seat. No peer implies a zero baseline."""
    result = torch.zeros_like(values)
    for seat in (0, 1):
        mask = valid & (sides[:, None] == seat)
        x = values.masked_fill(~mask, 0)
        others = mask.sum(0) - 1
        baseline = (x.sum(0) - x) / others.clamp_min(1)
        centered = (x - baseline).masked_fill(~mask, 0)
        scale = (centered.square().sum() / mask.sum().clamp_min(1)).sqrt()
        result += centered / scale.clamp_min(floor)
    return result


def targets(batch, cfg):
    """Return advantage, [dealt, received] events and label weights in trajectory order."""
    device = batch.sides.device
    copies = batch.actions.size(0) // len(batch.lengths)
    length = batch.lengths.repeat_interleave(copies)
    t = batch.actions.size(1)
    valid = torch.arange(t, device=device)[None] < length[:, None]
    signs = 1 - 2 * batch.sides[:, None]
    # In every row hp[t+1] follows the action sampled at t. Include the terminal packet.
    hp = batch.life.to(device)
    damage = (hp[:, :-1] - hp[:, 1:]).repeat_interleave(copies, 0)
    damage = damage.masked_fill(~valid[..., None], 0)
    net = (damage[..., 1] - damage[..., 0]) * signs
    outcome = net.new_tensor([(0., 1., -1.)[r["winner"]] for r in batch.results])
    terminal = outcome.repeat_interleave(copies)[:, None] * signs
    future = net.flip(1).cumsum(1).flip(1) + terminal
    torch.testing.assert_close(future[:, 0], batch.rewards().flatten(), atol=2e-5, rtol=1e-5)
    long_term = relative(future, valid, batch.sides, .25)

    # Shorter path to a confirmed hit. Run the small backward scan on CPU.
    decay = .5 ** (batch.repeat / (60 * cfg.half_life))
    near = net.cpu().clone()
    for i in range(t - 2, -1, -1):
        near[:, i].add_(near[:, i + 1], alpha=decay)
    immediate = relative(near.to(device), valid, batch.sides, .015)
    advantage = torch.lerp(long_term, immediate, cfg.local_mix)

    # Predict two events independently, since a trade may trigger both.
    events = torch.where((batch.sides == 0)[:, None, None], damage.flip(-1), damage)
    window = max(1, round(60 * .25 / batch.repeat))
    positive = F.max_pool1d(F.pad((events > 0).float().transpose(1, 2), (0, window - 1)),
                            window, stride=1).transpose(1, 2)
    counts = positive.sum((0, 1))
    pos_weight = ((valid.sum() - counts) / counts.clamp_min(1)).clamp(1, 10)
    return advantage, positive, pos_weight


@torch.no_grad()
def adapt_prior(policy, batch, cfg):
    """Gaussian score-function update for the mean of the episode's logit offsets."""
    if batch.noise is None or cfg.search_lr == 0 or cfg.noise == 0:
        return
    values = batch.rewards().flatten()[:, None]
    centered = relative(values, torch.ones_like(values, dtype=torch.bool), batch.sides, .25)
    for seat in (0, 1):
        mask = batch.sides == seat
        if not mask.any():
            continue
        gradient = (batch.noise[mask] * centered[mask]).mean(0) / (cfg.noise ** 2)
        policy.prior[seat].add_(gradient, alpha=cfg.search_lr)
        # Softmax is invariant to a common shift. Keep its numerical origin stable.
        policy.prior[seat, :9].sub_(policy.prior[seat, :9].mean())
