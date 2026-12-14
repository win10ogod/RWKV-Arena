"""Learn a risk-constrained command distribution from a separate first-to-two trial."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from arena.audit import read_audit
from arena.duelist import DANTES, OPTIONS, load_policy
from arena.game import Game, HOME, Match

PROBES = ((16,0), (16,), (16,256), (16,16,16,0), (16,8), (16,32),
          (16,0)*4 + (0,)*56, (16,128))
MATCH = Match(p1=DANTES, p2=DANTES, opponent="cpu", level=8, width=192, rounds=2,
              repeat=6, seconds=6, color1=12, color2=11, rival="dantes-top")


def trial(root, log):
    seeds = list(range(435,435+len(PROBES)))
    if log.exists():
        raise FileExistsError(log)
    with Game(root, MATCH, seeds[0], True, 150, log, len(seeds), seeds=seeds, audit=True) as worker:
        active = set(range(len(seeds)))
        t = 0
        while active:
            for i in sorted(active):
                obs = worker.lanes[i].receive()
                if obs.winner is not None:
                    active.remove(i)
                elif obs.frame != t*MATCH.repeat:
                    raise RuntimeError("out-of-order trial")
            for i in sorted(active):
                worker.send(PROBES[i][t % len(PROBES[i])],0)
            t += 1
            if t>12000:
                raise TimeoutError("trial incomplete")


def constrain(model, rows):
    if len(rows) != len(PROBES) or not model.ready or model.support is not None:
        raise ValueError("requires the first specialist and all diagnostic lanes")
    eligible = []
    margins = []
    for i,(r,pattern) in enumerate(zip(rows, PROBES, strict=True)):
        if r["lane"] != i:
            raise ValueError("misaligned lane")
        # Exclude wins by draw credit, mixed wins/losses and commands not trained in the head.
        if (pattern in OPTIONS and r["winner"] == 1 and len(r["rounds"]) == 2
                and all(x["winner"] == 1 for x in r["rounds"])):
            eligible.append(OPTIONS.index(pattern))
            margins.append(sum(x["life"][0]-x["life"][1] for x in r["rounds"])/2)
    if len(eligible)<2:
        raise ValueError("insufficient verified commands")
    model.support = tuple(eligible)
    model.interval = 48
    with torch.no_grad():
        scores = model.head.bias.new_tensor(margins)
        model.head.bias[eligible] += (scores-scores.mean()) / .08
    return dict(eligible=eligible, margins=margins, interval=model.interval)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", type=Path, default=HOME.parent)
    p.add_argument("--base", type=Path, default=HOME/"runs/duelist/weights.pt")
    p.add_argument("--log", type=Path, help="reuse an audited PROBES trial from this exact match")
    p.add_argument("--out", type=Path, default=HOME/"runs/duelist/counter.pt")
    args=p.parse_args()
    refine(args.game.resolve(), args.base, args.out, args.log)


def refine(root, base, out, existing_log=None):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    log = existing_log or out.with_suffix(".trial.log")
    if not existing_log:
        trial(root,log)
    model=load_policy(base,"cpu")
    audit=read_audit(log,MATCH,len(PROBES))
    stats=constrain(model,audit)
    info=dict(stats=stats, base_sha256=sha256(base.read_bytes()).hexdigest(),
              trial_sha256=sha256(log.read_bytes()).hexdigest(), probes=PROBES, audit=audit)
    model.save(out,info)
    restored=load_policy(out,"cpu")
    assert restored.support==model.support and restored.interval==model.interval
    out.with_suffix(".json").write_text(json.dumps(info, indent=2),encoding="utf8")
    print(out,stats,flush=True)


if __name__=="__main__":
    main()
