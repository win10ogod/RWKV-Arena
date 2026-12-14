import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from . import checkpoint
from .credit import Credit
from .game import Game, Match, MatchCancelled, ENGINE, HOME
from .learning import collect, update
from .model import Policy, Shape


def options():
    parser = argparse.ArgumentParser(description="Ikemen GO audiovisual RWKV-7")
    sub = parser.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("train")
    play = sub.add_parser("play")
    for p in (train, play):
        p.add_argument("--game", type=Path, default=HOME.parent)
        p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        p.add_argument("--timeout", type=float, default=120, help="seconds to wait per observation")
        p.add_argument("--seed", type=int)
        for name in ("p1", "p2", "stage"):
            p.add_argument("--" + name, help="path to .def relative to game folder")
        p.add_argument("--rival", choices=["stock", "dantes-top", "dantes-challenge", "nanaya"])
        for name in ("repeat", "seconds", "level", "width", "color1", "color2"):
            p.add_argument("--" + name, type=int)
    train.add_argument("--lanes", type=int, help="matches per renderer. Default 1 for up to 5 matches, otherwise ceil(workers/5)")
    train.add_argument("--preview", action="store_true", help="open the live training mosaic")
    train.add_argument("--record", action="store_true", help="save each group as a local MP4")
    train.add_argument("--opponent", choices=["self", "cpu", "cpu-p1", "both"])
    train.add_argument("--method", choices=["outcome", "temporal"])
    train.add_argument("--replay-games", type=int, help="games per replay slice, 0 = full group")
    train.add_argument("--milestones", nargs="+", type=int, default=[])
    for key in ("local-mix", "half-life", "aux-weight", "noise", "search-lr"):
        train.add_argument("--" + key, type=float)
    train.add_argument("--run", type=Path, default=HOME / "runs/default")
    train.add_argument("--resume", action="store_true", help="continue this run with its saved settings")
    train.add_argument("--auto-resume", action="store_true", help="resume only when latest.pt exists")
    train.add_argument("--init", type=Path, help="start a new run from local weights")
    train.add_argument("--updates", type=int, default=100, help="additional groups to train")
    for name in ("workers", "epochs", "chunk", "channels", "layers"):
        train.add_argument("--" + name, type=int)
    for name in ("lr", "clip", "beta", "entropy"):
        train.add_argument("--" + name, type=float)
    play.add_argument("--opponent", choices=["human", "human-p2", "self", "cpu", "cpu-p1"], default="human")
    play.add_argument("--rounds", type=int, help="wins needed to take the match")
    play.add_argument("--weights", type=Path, default=HOME / "runs/default/weights.pt")
    play.add_argument("--greedy", action="store_true")
    play.add_argument("--hidden", action="store_true", help="offscreen self or CPU evaluation")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    return args


def match_settings(args, base):
    return Match(**{k: getattr(args, k) if getattr(args, k, None) is not None else v
                    for k, v in base.items()})


def settings(args, state):
    defaults = dict(workers=4, epochs=2, chunk=32, seed=7, lr=0.0001, clip=.2,
                    beta=.02, entropy=.001, channels=128, layers=3)
    if args.resume:
        if args.init:
            raise ValueError("use either --resume or --init")
        defaults.update(state["config"])
    elif state:
        defaults.update(channels=state["shape"]["width"], layers=state["shape"]["layers"])
    credit_defaults = defaults.pop("credit", asdict(Credit()))
    credit = Credit(**{k: getattr(args, k) if getattr(args, k) is not None else val
                       for k, val in credit_defaults.items()})
    if credit.method == "outcome" and any(getattr(args, k) is not None for k in
                                          ("local_mix", "half_life", "aux_weight", "noise", "search_lr")):
        raise ValueError("these options require --method temporal")
    match = match_settings(args, {**asdict(Match()), **defaults.pop("match", {})})
    cfg = {k: getattr(args, k) if getattr(args, k) is not None else v for k, v in defaults.items()}
    cfg["match"] = asdict(match)
    cfg["credit"] = asdict(credit)
    if match.opponent == "both" and (cfg["workers"] < 4 or credit.method != "temporal"):
        raise ValueError("--opponent both requires --method temporal and >= 4 games")
    if not args.resume and args.chunk is None and cfg["workers"] > 4:
        # Keep a bounded default replay batch for large, newly configured groups.
        cfg["chunk"] = max(2, 128 // cfg["workers"])
    if args.resume and cfg != {"credit": asdict(Credit()), **state["config"],
                               "match": {**asdict(Match()), **state["config"]["match"]}}:
        raise ValueError("resume uses original settings. To change them, use --init with a new --run")
    if args.lanes is None:
        args.lanes = (cfg["workers"] + 4) // 5
    if args.lanes < 1:
        raise ValueError("lanes must be positive")
    if cfg["workers"] < 2 or min(cfg["epochs"], cfg["chunk"], args.updates) < 1:
        raise ValueError("need workers >= 2 and positive updates, epochs, chunk")
    if not (0 < cfg["clip"] < 1 and cfg["lr"] > 0 and min(cfg["beta"], cfg["entropy"]) >= 0):
        raise ValueError("invalid optimizer settings")
    return cfg, match


def seed_at(seed, iteration):
    return 1 + (seed + iteration - 1) % 2147483646


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, obj):
    with path.open("a", encoding="utf8") as f:
        print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=f)


@contextmanager
def exclusive_run(folder):
    """OS releases the lock on crashes, so a stale lock file cannot block resume."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".trainer.lock").open("a+b") as stream:
        try:
            if sys.platform == "win32":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {folder}. Check for another trainer.") from exc
        yield


def train(args, device):
    run = args.run.resolve()
    if args.auto_resume and (run / "latest.pt").exists():
        args.resume = True
    latest = run / "latest.pt"
    if not args.resume and latest.exists():
        raise FileExistsError(f"{latest} exists. Use --resume or a different --run")
    state = checkpoint.load(latest if args.resume else args.init) if args.resume or args.init else None
    cfg, match = settings(args, state)
    match.validate(args.game)
    torch.manual_seed(cfg["seed"])
    shape = Shape(width=cfg["channels"], layers=cfg["layers"])
    model = checkpoint.restore(state, device) if state else Policy(shape).to(device)
    if model.shape != shape:
        raise ValueError("initial weights do not match requested shape")
    credit = Credit(**cfg["credit"])
    auxiliary = None
    params = list(model.parameters())
    if credit.method == "temporal" and credit.aux_weight > 0:
        auxiliary = torch.nn.Linear(shape.width, 2).to(device)
        params.extend(auxiliary.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"])
    step = 0
    if args.resume:
        checkpoint.restart(state, model, optimizer, auxiliary)
        step = state["iteration"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    logs = run / stamp
    logs.mkdir()
    sources = list((HOME / "arena").glob("*.py")) + [ENGINE, args.game / "save/config.json"]
    record(logs / "session.json", dict(config=cfg, start=step, updates=args.updates, argv=sys.argv,
           python=platform.python_version(), platform=platform.platform(), torch=str(torch.__version__),
           device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
           start_from=str(args.init) if args.init else None,
           sha256={p.name: digest(p) for p in sources}))
    if not args.resume:
        checkpoint.save(run, model, optimizer, step, cfg, auxiliary)
    print(f"RWKV-7 {shape} | {sum(p.numel() for p in model.parameters()):,} parameters | "
          f"{cfg['workers']} parallel games | {match.opponent} | step {step} -> {step + args.updates}")
    print(f"Checkpoints in {run}. Loading {match.p1} vs {match.p2} ...", flush=True)
    with ExitStack() as stack:
        monitor = None
        if args.preview or args.record:
            from .monitor import Monitor
            monitor = stack.enter_context(Monitor(cfg["workers"], match, logs, args.preview, args.record))
            monitor.begin(step + 1)
        pool = []
        games = []
        groups = [(match, cfg["workers"])]
        if match.opponent == "both":
            n = cfg["workers"] // 2
            groups = [(replace(match, opponent="cpu"), n),
                      (replace(match, opponent="cpu-p1"), cfg["workers"] - n)]
        for task, count in groups:
            for i in range(0, count, args.lanes):
                log = logs / f"worker-{len(games)}.log"
                worker = stack.enter_context(Game(args.game, task, seed_at(cfg["seed"], step),
                                                  True, args.timeout, log, min(args.lanes, count - i)))
                pool.append(worker)
                games.extend(worker.lanes)
        print(f"Replay chunk {cfg['chunk']} | PIDs and match counts",
              [(g.proc.pid, len(g.lanes)) for g in pool], flush=True)
        record(logs / "workers.json", {g.proc.pid: len(g.lanes) for g in pool})
        for offset in range(args.updates):
            start = time.monotonic()
            seed = seed_at(cfg["seed"], step)
            if offset:
                if monitor:
                    if monitor.closed.is_set():
                        break
                    monitor.begin(step + 1)
                for game in games:
                    game.reset(seed)
            batch = collect(games, model, monitor=monitor,
                            noise=credit.noise if credit.method == "temporal" else 0.)
            if monitor:
                monitor.updating(batch.results)
            metrics = update(model, optimizer, batch, cfg["epochs"], cfg["chunk"],
                             cfg["clip"], cfg["beta"], cfg["entropy"], credit, auxiliary)
            step += 1
            checkpoint.save(run, model, optimizer, step, cfg, auxiliary, step in args.milestones)
            # Keep input/output samples from the most recent group for local diagnostics.
            np.savez(logs / "sample.npz", rgb=batch.frames[:, 0].numpy(),
                     audio=batch.audio.numpy(), actions=batch.actions.cpu().numpy(),
                     logits=batch.behavior.cpu().numpy(), lengths=batch.lengths.cpu().numpy(),
                     hp=batch.life.numpy(), sides=batch.sides.cpu().numpy(),
                     noise=batch.noise.cpu().numpy() if batch.noise is not None else np.empty(0))
            scores = [round(x["score"], 5) for x in batch.results]
            duration = time.monotonic() - start
            record(logs / "metrics.jsonl", dict(step=step, seed=seed, seconds=duration,
                                               games=batch.results, epochs=metrics))
            post = metrics[-1].get("post_kl")
            diagnostic = f"post KL {post:.5f}" if post is not None else f"pre KL {metrics[-1]['kl']:.5f}"
            summary = (f"P1 scores {scores}" if len(scores) <= 8 else
                       f"{len(scores)} games | mean P1 score {np.mean(scores):+.4f}")
            if match.opponent == "both":
                summary = " vs CPU | " + " | ".join(
                    f"P{i+1} mean {values.mean().item():+.4f}" for i, values in enumerate(
                        batch.rewards().flatten().split([n, len(games) - n])))
            print(f"Group {step} | {duration:.1f}s | {summary} | "
                  f"{diagnostic} | grad {metrics[-1]['grad_norm']:.4f} | saved",
                  flush=True)
            if monitor:
                monitor.saved(metrics[-1])
            del batch
    print(f"Saved {run / 'weights.pt'}")


def play(args, device):
    state = checkpoint.load(args.weights)
    model = checkpoint.restore(state, device).eval()
    base = dict({**asdict(Match()), **state["match"]}, width=320 if args.hidden else 1280, seconds=99)
    if args.opponent not in ("cpu", "cpu-p1"):
        base["rival"] = "stock"
    match = match_settings(args, base)
    print(f"Loading {args.weights} (group {state['iteration']}) | {match.opponent}", flush=True)
    if device.type == "cuda" and not args.hidden:
        # Initialize FFT and convolution kernels before opening a live window.
        print("Preparing CUDA for live play ...", flush=True)
        b = len(match.sides)
        with torch.no_grad():
            model(torch.zeros(b, 1, 3, 90, 160, device=device),
                  torch.zeros(b, 1, 1600, device=device),
                  torch.zeros(b, 1, 10, dtype=torch.long, device=device),
                  torch.tensor(match.sides, device=device))
            torch.cuda.synchronize()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    log = HOME / "runs" / f"play-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
    with Game(args.game, match, seed_at(args.seed if args.seed is not None else 7, 0),
              args.hidden, args.timeout, log) as game:
        try:
            batch = collect([game], model, args.greedy)
        except MatchCancelled as exc:
            print(f"Match cancelled ({exc}). No result recorded.")
            return
        print(json.dumps(batch.results[0]))


def main():
    args = options()
    args.game = args.game.resolve()
    torch.set_num_threads(1)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    print("Device", device, torch.cuda.get_device_name() if device.type == "cuda" else "CPU")
    if args.mode == "train":
        with exclusive_run(args.run):
            train(args, device)
    else:
        play(args, device)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. The last complete checkpoint is retained.", file=sys.stderr)
        raise SystemExit(130)
