"""Portable, versioned policy weights and restartable optimizer state."""
from dataclasses import asdict
from pathlib import Path
import os
import shutil
import tempfile

import torch

from .model import Policy, Shape

LEGACY = "ik-rwkv7-av-v1"
FORMAT = "ik-rwkv7-av-v2"


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") not in (LEGACY, FORMAT):
        raise ValueError(f"Incompatible weights in {path}")
    return state


def restore(state, device):
    model = Policy(Shape(**state["shape"]))
    weights = state["policy"]
    if state["format"] == LEGACY:
        weights = dict(weights, prior=torch.zeros_like(model.prior))
    model.load_state_dict(weights, strict=True)
    return model.to(device)


def write_atomic(path, payload):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(folder, model, optimizer, iteration, config, auxiliary=None, milestone=False):
    # Keep a complete restart point even if the next write is interrupted.
    weights = dict(format=FORMAT, shape=asdict(model.shape), policy=model.state_dict(),
                   iteration=iteration, match=config["match"])
    current = folder / "latest.pt"
    state = dict(weights, optimizer=optimizer.state_dict(), config=config,
                 rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(model.window.device) if model.window.is_cuda else None)
    if auxiliary is not None:
        state["auxiliary"] = auxiliary.state_dict()
    if current.exists():
        backup = folder / "previous.tmp"
        shutil.copyfile(current, backup)
        os.replace(backup, folder / "previous.pt")
    write_atomic(current, state)
    write_atomic(folder / "weights.pt", weights)
    if milestone:
        write_atomic(folder / f"group-{iteration:06}.pt", weights)
    if iteration == 0:
        write_atomic(folder / "initial.pt", weights)


def restart(state, model, optimizer, auxiliary=None):
    if auxiliary is not None:
        auxiliary.load_state_dict(state["auxiliary"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if model.window.is_cuda and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], model.window.device)
