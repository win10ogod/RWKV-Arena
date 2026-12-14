"""Evaluate a Dantes policy against the author's CPU settings with independent engine evidence."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
import json
import math
from pathlib import Path
import platform
import re
import time

import numpy as np
import torch

from arena.audit import DKO, KO, TIME, TIME_DRAW, read_audit
from arena.game import ENGINE, HOME, Game, Match

FIGHTERS = {
    "dantes": "chars/ElseK/dantes_eden-mix/dantes_eden-mix.def",
    "shiki": "chars/ElseE/SU-Shiki 1.1/SU-Shiki 1.1.def",
    "thunder": "chars/人物分类四/Thunder-Akatsuki 1.1/Thunder-Akatsuki 1.1.def",
}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--mode", choices=("model", "idle", "base"), default="model")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--actor-color", type=int, default=12)
    p.add_argument("--enemy", choices=tuple(FIGHTERS), default="dantes")
    p.add_argument("--enemy-color", type=int)
    p.add_argument("--seat", type=int, choices=(1, 2), default=1)
    p.add_argument("--seconds", type=int, default=99)
    p.add_argument("--rounds", type=int, default=2, help="wins needed to take the match")
    p.add_argument("--repeat", type=int, default=6)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--game", type=Path, default=HOME.parent)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--timeout", type=float, default=120, help="maximum wait for one observation")
    p.add_argument("--max-steps", type=int, help="abort a stalled run, never declare a win")
    p.add_argument("--out", type=Path, required=True, help="new directory for logs, keys and report")
    args = p.parse_args(argv)
    if args.enemy_color is None:
        args.enemy_color = 10 if args.enemy == "dantes" else 12
    if args.enemy == "dantes" and args.enemy_color not in (10, 11, 12):
        p.error("enemy Dantes requires color 10, 11 or 12")
    if not all(1 <= color <= 12 for color in (args.actor_color, args.enemy_color)):
        p.error("colors must lie in 1..12")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 < s < 2147483647 for s in args.seeds):
        p.error("give a distinct positive seed below 2147483647 for each lane")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or (args.max_steps is not None and args.max_steps < 1):
        p.error("timeout and max-steps must be positive")
    args.game = args.game.resolve()
    args.weights = args.weights.resolve()
    return args


def matchup(args):
    rival = "nanaya"
    if args.enemy == "dantes":
        rival = "dantes-challenge" if args.enemy_color == 12 else "dantes-top"
    p1, p2 = FIGHTERS["dantes"], FIGHTERS[args.enemy]
    c1, c2 = args.actor_color, args.enemy_color
    if args.seat == 2:
        p1, p2, c1, c2 = p2, p1, c2, c1
    return Match(p1=p1, p2=p2, opponent="cpu" if args.seat == 1 else "cpu-p1", level=8,
                 seconds=args.seconds, rounds=args.rounds, repeat=args.repeat, width=args.width,
                 color1=c1, color2=c2, rival=rival)


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def fingerprints(args, match):
    paths = {match.p1, match.p2, match.stage, "save/config.json", "external/script/main.lua"}
    for fighter in {match.p1, match.p2}:
        definition = args.game / fighter
        active = False
        for raw in definition.read_text(encoding="utf-8-sig").splitlines():
            line = raw.partition(";")[0].strip()
            if line.startswith("["):
                active = line.lower() == "[files]"
            elif active and "=" in line:
                key, ref = (x.strip() for x in line.split("=", 1))
                if ref and key.lower() != "movelist":
                    source = (definition.parent / ref.replace("\\", "/")).resolve()
                    paths.add(source.relative_to(args.game).as_posix())
    return dict(weights=digest(args.weights), engine=digest(ENGINE),
                assets={name: digest(args.game / name) for name in sorted(paths)},
                code={p.name: digest(p) for p in [Path(__file__), *sorted((HOME / "arena").glob("*.py"))]})


def summary(rows, seat):
    wins = sum(r.get("outcome") == 1 for r in rows)
    losses = sum(r.get("outcome") == -1 for r in rows)
    draws = sum(r.get("outcome") == 0 for r in rows)
    rounds = [rr for r in rows if "outcome" in r for rr in r["audit"]["rounds"]]
    return dict(requested=len(rows), failures=len(rows) - wins - losses - draws,
                wins=wins, losses=losses, draws=draws, win_rate=wins / len(rows),
                match_points=(wins + draws * .5) / len(rows), rounds=len(rounds),
                ko_wins=sum(r["finish"] == KO and r["winner"] == seat for r in rounds),
                ko_losses=sum(r["finish"] == KO and r["winner"] != seat for r in rounds),
                time_wins=sum(r["finish"] == TIME and r["winner"] == seat for r in rounds),
                time_losses=sum(r["finish"] == TIME and r["winner"] != seat for r in rounds),
                double_ko=sum(r["finish"] == DKO for r in rounds),
                time_draws=sum(r["finish"] == TIME_DRAW for r in rounds))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False,
                              default=lambda x: x.tolist()), encoding="utf8")
    tmp.replace(path)


def verify(row, audit, keys, args, i):
    n = row["decisions"]
    if (row["winner"] != audit["winner"] or row["frames"] != audit["frames"]
            or audit["lane"] != i or ("seed" in row and row["seed"] != args.seeds[i])):
        raise ValueError("policy and engine evidence disagree")
    if "end" in row and (len(row["end"]) != 2 or not all(
            math.isclose(a, b, rel_tol=0., abs_tol=1.01e-6) for a, b in zip(row["end"], audit["life"]))):
        raise ValueError("terminal HP differs from engine evidence")
    expected = (audit["frames"] + args.repeat - 1) // args.repeat
    if n != expected or not 0 < n <= len(keys) or not re.fullmatch("[0-9a-f]{64}", row["first_rgb"]):
        raise ValueError("invalid decision count, key length or initial RGB digest")
    if np.any((keys[:n] < 0) | (keys[:n] >= 1 << 14)) or (args.mode == "idle" and np.any(keys[:n])):
        raise ValueError("invalid controller inputs")
    winner = audit["winner"]
    return dict(row, lane=i, seed=args.seeds[i], outcome=0 if not winner else (1 if winner == args.seat else -1),
                audit=audit)


def main(argv=None):
    args = arguments(argv)
    match = matchup(args)
    args.out.mkdir(parents=True, exist_ok=False)
    path, log = args.out / "report.json", args.out / "engine.log"
    start = time.monotonic()
    rows = [dict(lane=i, seed=s, error="not completed") for i, s in enumerate(args.seeds)]
    info = dict(created=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                mode=args.mode, seat=args.seat, device=args.device, seeds=args.seeds, match=asdict(match),
                weights=str(args.weights), args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                complete=False, results=rows, summary=summary(rows, args.seat))
    write(path, info)
    try:
        match.validate(args.game)
        info["hashes"] = fingerprints(args, match)
        info.update(torch=str(torch.__version__), numpy=np.__version__)
        duelist = import_module("arena.duelist")
        policy = duelist.load_policy(args.weights, args.device)
        with Game(args.game, match, args.seeds[0], True, args.timeout, log,
                  lanes=len(rows), seeds=args.seeds, audit=True) as game:
            info.update(setup=game.setup, pid=game.proc.pid)
            write(path, info)
            if game.setup["profile"] != match.rival or game.setup["color"] != args.enemy_color:
                raise ValueError("rival setup mismatch")
            print(f"{args.mode} P{args.seat} | {len(rows)} matches | {match.rival} | PID {game.proc.pid}", flush=True)
            batch = duelist.run(game.lanes, policy, args.mode, args.seeds, max_steps=args.max_steps, train=False)
        keys = np.asarray(batch["keys"])
        if keys.ndim != 2 or keys.shape[0] != len(rows) or keys.dtype.kind not in "iu":
            raise ValueError("invalid key matrix")
        np.save(args.out / "keys.npy", keys, allow_pickle=False)
        info["hashes"]["keys"] = digest(args.out / "keys.npy")
        info["hashes"]["audit_log"] = digest(log)
        if len(batch["results"]) != len(rows):
            raise ValueError("incomplete policy results")
        write(args.out / "policy.json", batch["results"])
        audits = read_audit(log, match, len(rows))
        for i, row in enumerate(batch["results"]):
            try:
                rows[i] = verify(row, audits[i], keys[i], args, i)
            except (ValueError, KeyError, TypeError) as exc:
                rows[i]["error"] = str(exc)
        if any("error" in r for r in rows):
            raise ValueError("unverified match results")
        info["complete"] = True
    except (Exception, KeyboardInterrupt) as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        for r in rows:
            if r.get("error") == "not completed":
                r["error"] = info["error"]
        raise
    finally:
        info.update(summary=summary(rows, args.seat), elapsed=time.monotonic() - start)
        write(path, info)
        print(f"{path} | {info['summary']}", flush=True)


if __name__ == "__main__":
    main()
