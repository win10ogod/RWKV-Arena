"""Paired offline evaluation of local policies against an Ikemen CPU."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from statistics import mean

import numpy as np
import torch

from arena import checkpoint
from arena.game import ENGINE, HOME, Game, Match
from arena.learning import collect
from arena.model import BUTTONS, DIRECTIONS


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, nargs="+", required=True, help="baseline first, then candidates")
    p.add_argument("--seeds", type=int, nargs="+", required=True, help="unique evaluation seeds")
    p.add_argument("--seat", type=int, choices=(1, 2), default=1, help="policy seat (the other is CPU)")
    p.add_argument("--game", type=Path, default=HOME.parent)
    p.add_argument("--parallel", "--lanes", type=int, default=4, help="separate single-game processes")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--timeout", type=float, default=120.)
    p.add_argument("--greedy", action="store_true", help="use deterministic actions for all policies")
    p.add_argument("--output", type=Path, required=True, help="new JSON file, never overwritten")
    for key in ("seconds", "level", "width", "repeat", "p1", "p2", "stage"):
        default = getattr(Match(), key)
        p.add_argument("--" + key, type=type(default), default=default)
    args = p.parse_args(argv)
    if args.parallel <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("parallel and timeout must be positive")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 < s < 2147483647 for s in args.seeds):
        p.error("provide distinct integer seeds in 1..2147483646")
    return args


class SeededActions:
    """One independent CPU sampling stream per engine, even for GPU inference."""

    def __init__(self, seeds, greedy=False):
        self.streams = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
        self.greedy = greedy

    def __call__(self, logits):
        scores = logits.detach().cpu()
        if not torch.isfinite(scores).all():
            raise ValueError("non-finite policy output")
        actions = []
        for row, rng in zip(scores, self.streams, strict=True):
            d, b = row.split((len(DIRECTIONS), len(BUTTONS)))
            if self.greedy:
                move, buttons = d.argmax().view(1), b > 0
            else:
                move = torch.multinomial(d.softmax(0), 1, generator=rng)
                buttons = torch.bernoulli(b.sigmoid(), generator=rng)
            actions.append(torch.cat((move, buttons.long())))
        return torch.stack(actions).to(logits.device)


def summary(rows):
    counts = {key: sum(r.get("outcome") == code for r in rows)
              for code, key in zip((0, 1, -1), ("draws", "wins", "losses"))}
    n = len(rows)
    failures = n - sum(counts.values())
    return dict(requested=n, failures=failures, **counts,
                win_rate=counts["wins"] / n,
                match_points=(counts["wins"] + .5 * counts["draws"]) / n,
                mean_hp_delta=None if failures else mean(r["hp_delta"] for r in rows),
                mean_score=None if failures else mean(r["score"] for r in rows))


def paired(baseline, candidate):
    """Candidate minus baseline. Reject incomplete or duplicate pairs."""
    base = {r["seed"]: r for r in baseline}
    trial = {r["seed"]: r for r in candidate}
    if not base or len(base) != len(baseline) or len(trial) != len(candidate) or base.keys() != trial.keys():
        raise ValueError("paired comparisons require identical unique seeds")
    failures = [s for s in base if "outcome" not in base[s] or "outcome" not in trial[s]]
    if failures:
        return dict(requested=len(base), failed_seeds=failures, valid=False)
    # Primary endpoint is a win. Ties and losses both score zero here.
    wins = [int(trial[s]["outcome"] == 1) - int(base[s]["outcome"] == 1) for s in base]
    gained, lost = wins.count(1), wins.count(-1)
    discordant = gained + lost
    tail = sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1))
    p = min(1., (2 * tail) / (1 << discordant))
    return dict(requested=len(base), valid=True, win_rate_delta=mean(wins),
                gained_wins=gained, lost_wins=lost, exact_mcnemar_p=p,
                mean_hp_delta_change=mean(trial[s]["hp_delta"] - base[s]["hp_delta"] for s in base),
                mean_score_change=mean(trial[s]["score"] - base[s]["score"] for s in base),
                initial_view_mismatches=[s for s in base if base[s]["first_rgb"] != trial[s]["first_rgb"]])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def result(batch, i, seed, folder, seat):
    r = batch.results[i]
    n = int(batch.lengths[i].item())
    if r["winner"] not in (0, 1, 2) or n != r["decisions"] or n == 0:
        raise ValueError(f"invalid match result for seed {seed}")
    d1, d2 = (a - b for a, b in zip(r["start"], r["end"], strict=True))
    outcome = 0 if not r["winner"] else (1 if r["winner"] == seat else -1)
    hp_delta = (d2 - d1) if seat == 1 else (d1 - d2)
    # Keep evaluation independent of any training shaping or value predictor.
    row = dict(seed=seed, worker=i, seat=seat, outcome=outcome, winner=r["winner"], start=r["start"], end=r["end"],
               frames=r["frames"], decisions=n, hp_delta=hp_delta, score=outcome + hp_delta,
               first_rgb=sha256(batch.frames[i, 0].numpy().tobytes()).hexdigest())
    trace = folder / f"seed-{seed}.npz"
    np.savez_compressed(trace, actions=batch.actions[i, :n].cpu().numpy(),
                        logits=batch.behavior[i, :n].cpu().numpy())
    row["trace"] = trace.name
    return row


def evaluate(model, match, args, folder):
    """New engine processes per model. Reuse only via full round resets."""
    rows = []
    with ExitStack() as stack:
        games = []
        for start in range(0, len(args.seeds), args.parallel):
            seeds = args.seeds[start:start + args.parallel]
            try:
                if start == 0:
                    for i, seed in enumerate(seeds):
                        games.append(stack.enter_context(Game(args.game, match, seed, True,
                                                              args.timeout, folder / f"worker-{i}.log")))
                else:
                    for game, seed in zip(games, seeds):
                        game.reset(seed)
                batch = collect(games[:len(seeds)], model, sampler=SeededActions(seeds, args.greedy))
                group = [result(batch, i, s, folder, args.seat) for i, s in enumerate(seeds)]
                del batch
            except Exception as exc:
                # A failed synchronized batch cannot be scored as if it had completed.
                rows.extend(dict(seed=s, error=f"{type(exc).__name__}: {exc}") for s in seeds)
                rows.extend(dict(seed=s, error="not run after batch failure")
                            for s in args.seeds[start + len(seeds):])
                break
            rows.extend(group)
            write(folder / "games.json", rows)
            print(f"{folder.name} | {len(rows)}/{len(args.seeds)} | {summary(rows)}", flush=True)
    write(folder / "games.json", rows)
    return rows


def main(argv=None):
    args = arguments(argv)
    args.game = args.game.resolve()
    match = Match(opponent="cpu" if args.seat == 1 else "cpu-p1", **{k: getattr(args, k) for k in
                  ("p1", "p2", "stage", "seconds", "width", "repeat", "level")})
    match.validate(args.game)
    torch.set_num_threads(1)
    device = (("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else args.device)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"choose a new --output file, {output} exists")
    root = output.with_name(output.name + ".files")
    root.mkdir(parents=True)
    files = [ENGINE, HOME / "evaluate.py", *sorted((HOME / "arena").glob("*.py")),
             *(args.game / f for f in ("save/config.json", "external/script/main.lua",
                                        match.p1, match.p2, match.stage))]
    report = dict(created=datetime.now(timezone.utc).isoformat(), match=asdict(match), seat=args.seat,
                  seeds=args.seeds, parallel=args.parallel, device=device, timeout=args.timeout,
                  sampler="greedy" if args.greedy else "cpu-generator-per-seed",
                  platform=platform.platform(), torch=str(torch.__version__),
                  hashes={str(f): digest(f) for f in files}, models=[], paired=[], complete=False)
    write(output, report)
    for i, path in enumerate(args.weights):
        folder = root / f"model-{i}"
        folder.mkdir()
        record = dict(path=str(path.resolve()), folder=folder.name)
        try:
            record["sha256"] = digest(path)
            state = checkpoint.load(path)
            record["iteration"] = state["iteration"]
            model = checkpoint.restore(state, device).eval()
            record["games"] = evaluate(model, match, args, folder)
            del model
        except Exception as exc:
            record["games"] = [dict(seed=s, error=f"{type(exc).__name__}: {exc}") for s in args.seeds]
        record["summary"] = summary(record["games"])
        write(folder / "report.json", record)
        report["models"].append(record)
        if i:
            report["paired"].append(dict(candidate=i, **paired(report["models"][0]["games"], record["games"])))
        write(output, report)
    report["complete"] = all(m["summary"]["failures"] == 0 for m in report["models"])
    write(output, report)
    print(f"Evaluation {output}", report["paired"], flush=True)
    if not report["complete"]:
        raise SystemExit(f"Failed or incomplete games. See {output}")


if __name__ == "__main__":
    main()
