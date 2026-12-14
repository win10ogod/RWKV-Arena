"""Collect a group of complete rounds. Replay with causal, truncated BPTT."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .credit import Credit, adapt_prior, targets
from .model import ACTION_SIZE, choose, key_mask, statistics


def score(start, end, winner):
    if winner not in (0, 1, 2):
        raise ValueError("missing or invalid outcome")
    return (0., 1., -1.)[winner] + (start[1] - end[1]) - (start[0] - end[0])


def advantages(returns):
    """Rows are independent games, columns are seats facing the same task."""
    if len(returns) < 2:
        raise ValueError("group-relative training requires at least two workers")
    return (returns - returns.mean(0)) / returns.std(0, correction=0).clamp_min(1e-6)


@dataclass
class Round:
    frames: torch.Tensor       # [games, time, 3, 90, 160]
    audio: torch.Tensor
    actions: torch.Tensor      # [games * seats, time, 10]
    behavior: torch.Tensor
    lengths: torch.Tensor      # per game
    sides: torch.Tensor        # per seat
    results: list
    life: torch.Tensor
    repeat: int
    noise: torch.Tensor | None = None

    def rewards(self):
        values = torch.tensor([res["score"] for res in self.results], device=self.sides.device)
        return values[:, None] * (1 - 2 * self.sides.reshape(len(values), -1))


@torch.no_grad()
def collect(games, policy, greedy=False, monitor=None, sampler=None, noise=0.):
    device = next(policy.parameters()).device
    count = len(games)
    seats = [g.match.sides for g in games]
    copies = len(seats[0])
    repeat = games[0].match.repeat
    if any(len(s) != copies for s in seats) or any(g.match.repeat != repeat for g in games):
        raise ValueError("inconsistent action batch")
    sides = torch.tensor(seats, device=device).flatten()
    perturbation = torch.randn(len(sides), ACTION_SIZE, device=device) * noise if noise else None
    lives = [[] for _ in games]
    previous = torch.zeros((len(sides), 1, 10), dtype=torch.long, device=device)
    memory = None
    starts, results = [None] * count, [None] * count
    lengths = [0] * count
    pictures, sounds, actions, behavior = [], [], [], []
    while True:
        active = []
        frames, pcm = [], []
        for i, game in enumerate(games):
            if results[i] is not None:
                continue
            obs = game.receive()
            lives[i].append(obs.life)
            if obs.winner is not None:
                if not lengths[i]:
                    raise RuntimeError("no playable observations in round")
                results[i] = dict(winner=obs.winner, start=starts[i], end=obs.life,
                                  frames=obs.frame, decisions=lengths[i], sides=seats[i],
                                  score=score(starts[i], obs.life, obs.winner))
                continue
            if obs.frame != lengths[i] * game.match.repeat:
                raise ValueError(f"unexpected frame {obs.frame} in worker {i}")
            if starts[i] is None:
                starts[i] = obs.life
            lengths[i] += 1
            active.append(i)
            frames.append(obs.rgb)
            pcm.append(obs.sound)
        if not active:
            break

        # The terminal tail of a shorter round is padded, never scored or sent.
        image = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to(device)
        image = F.interpolate(image.float(), (90, 160), mode="area").round().byte()
        audio = torch.from_numpy(np.stack(pcm)).to(device)
        if len(active) != count:
            padded = image.new_zeros((count, *image.shape[1:]))
            padded[active] = image
            image = padded
            padded = audio.new_zeros((count, audio.shape[1]))
            padded[active] = audio
            audio = padded
        logits, memory = policy(image[:, None], audio[:, None], previous, sides, memory, copies=copies)
        logits = logits[:, 0]
        if perturbation is not None:
            logits = logits + perturbation
        sampled = choose(logits, greedy) if sampler is None else sampler(logits)
        keys = sampled.tolist()
        for i in active:
            pair = [0, 0]
            for j, seat in enumerate(seats[i]):
                pair[seat] = key_mask(keys[i * copies + j])
            games[i].send(*pair)
        if monitor:
            monitor.frame(active, frames, pcm, keys, results)
        previous = sampled[:, None]
        pictures.append(image.cpu())
        sounds.append(audio.cpu())
        actions.append(sampled)
        behavior.append(logits)
    hp = torch.zeros(count, len(pictures) + 1, 2)
    for i, row in enumerate(lives):
        hp[i, :len(row)] = torch.tensor(row)
        hp[i, len(row):] = hp[i, len(row) - 1].clone()
    return Round(torch.stack(pictures, 1), torch.stack(sounds, 1), torch.stack(actions, 1),
                 torch.stack(behavior, 1), torch.tensor(lengths, device=device), sides, results, hp, repeat, perturbation)


def objective(logits, behavior, actions, advantage, clip, beta, entropy_weight):
    logp, entropy, kl = statistics(logits, actions, behavior)
    old = statistics(behavior, actions)[0]
    ratio = (logp - old).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    gain = torch.minimum(ratio * advantage, clipped * advantage)
    return -gain + beta * kl - entropy_weight * entropy, kl, entropy


def replay(policy, batch, prev, chunk, replay_games):
    """Unroll complete matches in slices. Only gradient history stops at a chunk boundary."""
    device = batch.sides.device
    n = len(batch.lengths)
    copies = len(batch.sides) // n
    size = replay_games or n
    lengths = batch.lengths.tolist()
    for first in range(0, n, size):
        last = min(first + size, n)
        games = slice(first, last)
        rows = slice(first * copies, last * copies)
        memory = None
        steps = max(lengths[games])
        for start in range(0, steps, chunk):
            ix = slice(start, min(start + chunk, steps))
            frames = batch.frames[games, ix].to(device)
            audio = batch.audio[games, ix].to(device)
            logits, memory, hidden = policy(frames, audio, prev[rows, ix], batch.sides[rows],
                                            memory, copies=copies, features=True)
            memory = [tuple(x.detach() for x in layer) for layer in memory]
            if batch.noise is not None:
                logits = logits + batch.noise[rows, None]
            yield rows, ix, logits, hidden


def update(policy, optimizer, batch, epochs, chunk, clip, beta, entropy_weight,
           cfg=Credit(), auxiliary=None):
    device = batch.sides.device
    seats = len(batch.sides) // len(batch.lengths)
    lengths = batch.lengths.repeat_interleave(seats)
    if cfg.method == "temporal":
        adv, events, pos_weight = targets(batch, cfg)
    else:
        adv = advantages(batch.rewards()).flatten()[:, None].expand(-1, batch.actions.size(1))
    prev = F.pad(batch.actions[:, :-1], (0, 0, 1, 0))
    steps = batch.actions.size(1)
    valid = torch.arange(steps, device=device)[None] < lengths[:, None]
    weights = valid / lengths[:, None] / len(lengths)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    metrics = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(4, device=device)
        for rows, ix, logits, hidden in replay(policy, batch, prev, chunk, cfg.replay_games):
            loss, kl, entropy = objective(logits, batch.behavior[rows, ix], batch.actions[rows, ix],
                                          adv[rows, ix], clip, beta, entropy_weight)
            event_loss = torch.zeros_like(loss)
            if auxiliary is not None:
                event_loss = F.binary_cross_entropy_with_logits(
                    auxiliary(hidden), events[rows, ix], reduction="none",
                    pos_weight=pos_weight).mean(-1)
                loss = loss + cfg.aux_weight * event_loss
            w = weights[rows, ix]
            (loss * w).sum().backward()
            totals += (torch.stack([loss, kl, entropy, event_loss]).detach() * w).sum((1, 2))
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if not totals.isfinite().all():
            raise FloatingPointError("non-finite objective")
        optimizer.step()
        metrics.append(dict(zip(("loss", "kl", "entropy", "event_loss", "grad_norm"),
                                [*totals.tolist(), norm.item()], strict=True)))
    if cfg.method == "temporal":
        adapt_prior(policy, batch, cfg)
        # Include the last optimizer step and the learned prior, on the same histories/noise.
        with torch.no_grad():
            final_kl = weights.new_zeros(())
            for rows, ix, logits, _ in replay(policy, batch, prev, chunk, cfg.replay_games):
                _, _, kl = statistics(logits, batch.actions[rows, ix], batch.behavior[rows, ix])
                final_kl += (kl * weights[rows, ix]).sum()
            if not final_kl.isfinite():
                raise FloatingPointError("non-finite policy after update")
            metrics[-1]["post_kl"] = final_kl.item()
    return metrics
