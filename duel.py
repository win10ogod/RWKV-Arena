"""Play against the Dantès specialist, or watch the author-configured CPU battle."""
import argparse
from datetime import datetime
from pathlib import Path
import time

from arena.audit import read_audit
from arena.duelist import DANTES, load_policy, run
from arena.game import Game, HOME, Match, MatchCancelled


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", type=Path, default=HOME.parent)
    p.add_argument("--weights", type=Path, default=HOME/"runs/duelist/counter.pt")
    p.add_argument("--hidden", action="store_true", help="run an offscreen CPU exhibition")
    p.add_argument("--watch", action="store_true", help="use the author's Dantes CPU in P2")
    p.add_argument("--human", default=DANTES, help="path to your P2 fighter .def")
    p.add_argument("--actor-color", type=int, default=12)
    p.add_argument("--enemy-color", type=int, default=11)
    p.add_argument("--seconds", type=int, default=99)
    p.add_argument("--rounds", type=int, default=2, help="wins required")
    p.add_argument("--seed", type=int)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--device", default="cpu", choices=("cpu","cuda"))
    args = p.parse_args()
    if args.hidden and not args.watch:
        p.error("--hidden requires --watch")
    if args.watch and (args.enemy_color not in (10,11,12) or args.human != DANTES):
        p.error("--watch uses Dantes 10, 11 or 12")
    seed = args.seed if args.seed is not None else 1 + time.time_ns() % 2147483646
    profile = "stock"
    if args.watch:
        profile = "dantes-challenge" if args.enemy_color == 12 else "dantes-top"
    match = Match(p1=DANTES, p2=args.human, color1=args.actor_color, color2=args.enemy_color,
                  seconds=args.seconds, repeat=6, rounds=args.rounds, width=args.width,
                  level=8, opponent="cpu" if args.watch else "human-p2", rival=profile)
    log = HOME / "runs" / f"duel-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
    policy = load_policy(args.weights, args.device)
    print(f"RWKV-7 Dantes | P1 palette {match.color1} | {seed=}", flush=True)
    print("P2 uses author CPU" if args.watch else "You are P2 on the right. Use your usual P1 controls.", flush=True)
    with Game(args.game.resolve(), match, seed, args.hidden, 150, log, audit=True) as game:
        try:
            result = run([game], policy, "model", [seed])
        except MatchCancelled as exc:
            print(f"Match cancelled ({exc}). No result recorded.")
            return
    audit = read_audit(log, match, 1)[0] if args.watch else None
    print("Winner (0 = draw)", result["results"][0]["winner"])
    if audit:
        print("Round scores", audit["wins"], "audit", log)


if __name__ == "__main__":
    main()
