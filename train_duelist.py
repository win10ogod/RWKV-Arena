"""Fit an offline command head from complete, automatically scored Dantès games."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from arena import checkpoint
from arena.audit import read_audit
from arena.duelist import DANTES, examples, fit, load_policy, run
from arena.game import Game, Match, HOME, ENGINE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=HOME/"runs/temporal/selected.pt")
    p.add_argument("--refine", action="store_true", help="follow the fit with the original two-win guard trials")
    p.add_argument("--game", type=Path, default=HOME.parent)
    p.add_argument("--out", type=Path, default=HOME/"runs/duelist")
    p.add_argument("--groups", type=int, default=3)
    p.add_argument("--lanes", type=int, default=8)
    p.add_argument("--seed", type=int, default=30001)
    p.add_argument("--seconds", type=int, default=6)
    p.add_argument("--actor-color", type=int, default=12)
    p.add_argument("--enemy-color", choices=(10,11), type=int, default=11)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = p.parse_args()
    if min(args.lanes, args.groups, args.seconds, args.seed) < 1:
        p.error("groups, lanes, seconds and seed must be positive")
    if args.refine and (args.actor_color != 12 or args.enemy_color != 11):
        p.error("the refinement trial uses actor 12 and CPU 11")
    torch.manual_seed(args.seed)
    m = Match(p1=DANTES, p2=DANTES, color1=args.actor_color, color2=args.enemy_color,
              opponent="cpu", rival="dantes-top", level=8, width=192, repeat=6, seconds=args.seconds)
    root = args.game.resolve()
    m.validate(root)
    model = load_policy(args.base,args.device)
    optimizer = torch.optim.AdamW(model.head.parameters(),lr=.004)
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    data = []
    metadata = dict(match=asdict(m), seed=args.seed, groups=args.groups, lanes=args.lanes,
                    base_sha256=sha256(args.base.read_bytes()).hexdigest(),
                    engine_sha256=sha256(ENGINE.read_bytes()).hexdigest(),
                    trainer_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    network_sha256=sha256((HOME/"arena/duelist.py").read_bytes()).hexdigest(),
                    device=args.device, epochs=12, lr=.004)
    (folder/"plan.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
    for step in range(1,args.groups+1):
        first = args.seed + (step-1) * args.lanes
        seeds = list(range(first,first+args.lanes))
        log = folder/f"group-{step}.log"
        with Game(root, m, first, True, 150, log, args.lanes, seeds=seeds, audit=True) as worker:
            print(f"Group {step} | seeds {seeds[0]}..{seeds[-1]} | PID {worker.proc.pid}", flush=True)
            batch = run(worker.lanes, model, "model", seeds, train=True, max_steps=60000)
        np.save(folder/f"group-{step}-keys.npy",batch["keys"],allow_pickle=False)
        audits = read_audit(log, m, args.lanes)
        for result, evidence in zip(batch["results"],audits,strict=True):
            if result["winner"] != evidence["winner"] or result["frames"] != evidence["frames"]:
                raise RuntimeError("inconsistent engine evidence")
        data.append(examples(batch,[0]*len(seeds)))
        state = fit(model,optimizer,data,epochs=metadata["epochs"])
        info = dict(step=step, seeds=seeds, results=batch["results"], audit=audits,
                    setup=worker.setup, stats=state)
        (folder/f"group-{step}.json").write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf8")
        model.save(folder/f"group-{step}.pt",dict(metadata,step=step))
        checkpoint.write_atomic(folder/"optimizer.pt",dict(step=step,optimizer=optimizer.state_dict()))
        print("Results", [r["winner"] for r in batch["results"]], state, flush=True)
    model.save(folder/"weights.pt",dict(metadata,step=step))
    restored = load_policy(folder/"weights.pt","cpu")
    for key,value in restored.state_dict().items():
        torch.testing.assert_close(value,model.state_dict()[key].cpu(),atol=0,rtol=0)
    print("Verified",folder/"weights.pt",flush=True)
    if args.refine:
        from refine_duelist import refine
        refine(root, folder/"weights.pt", folder/"counter.pt")


if __name__ == "__main__":
    main()
