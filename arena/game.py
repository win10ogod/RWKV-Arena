"""Ikemen processes with synchronized frame/action exchange and independent matches."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from queue import Empty, Queue
import struct
import subprocess
import tempfile
import threading

import numpy as np

HOME = Path(__file__).resolve().parents[1]
ENGINE = HOME / "bin" / ("ik-arena.exe" if os.name == "nt" else "ik-arena")
HEADER = struct.Struct("<4s7i")
SAMPLES = 1600


@dataclass(frozen=True)
class Match:
    p1: str = "chars/ElseA/Akatsuki/Akatsuki.def"
    p2: str = "chars/ElseA/Chipp/Chipp.def"
    stage: str = "stages/2.5D/TrainingRoom.def"
    seconds: int = 30
    repeat: int = 4
    opponent: str = "self"
    level: int = 4
    width: int = 320
    color1: int = 1
    color2: int = 2
    rival: str = "stock"
    rounds: int = 1

    @property
    def sides(self):
        return {"human": (1,), "human-p2": (0,), "self": (0, 1),
                "cpu": (0,), "cpu-p1": (1,)}[self.opponent]

    def validate(self, root):
        if self.width < 160 or self.width % 16 or min(self.seconds, self.repeat) < 1:
            raise ValueError("width must be a multiple of 16 >= 160, seconds and repeat must be positive")
        if self.rounds < 1 or not all(1 <= v <= 12 for v in (self.color1, self.color2)):
            raise ValueError("required wins >= 1, colors in 1..12")
        if self.rival != "stock" and self.opponent not in ("cpu", "cpu-p1"):
            raise ValueError("special rival configurations require one CPU opponent")
        if self.rival.startswith("dantes-") and self.level != 8:
            raise ValueError("Dantes benchmark requires engine CPU level 8")
        if not 1 <= self.level <= 8:
            raise ValueError("CPU level must be 1..8")
        for name in (self.p1, self.p2, self.stage, "save/config.json", "external/script/main.lua"):
            if name.startswith("-") or not (root / name).is_file():
                raise FileNotFoundError(root / name)


@dataclass
class Observation:
    frame: int
    life: tuple[float, float]
    winner: int | None
    rgb: np.ndarray | None = None
    sound: np.ndarray | None = None


class MatchCancelled(Exception):
    """The player explicitly left the window before the match finished."""


def read_frame(pipe, width, *, allow_quit=False):
    header = pipe.read(HEADER.size)
    if len(header) != HEADER.size:
        raise EOFError("worker closed before sending a complete frame")
    magic, done, n, w, h, hp1, hp2, winner = HEADER.unpack(header)
    if magic == b"IKQ1":
        if not allow_quit or done not in (1, 2) or any((n, w, h, hp1, hp2, winner)):
            raise ValueError("invalid quit packet")
        raise MatchCancelled("Esc" if done == 1 else "window closed")
    if (magic != b"IKA1" or done not in (0, 1) or winner not in (0, 1, 2)
            or (w, h) != (width, width * 9 // 16) or n < 0):
        raise ValueError("invalid worker packet or incompatible engine")
    life = (hp1 / 1e6, hp2 / 1e6)
    if done:
        return Observation(n, life, winner)
    raw = pipe.read(w * h * 4 + SAMPLES * 2)
    if len(raw) != w * h * 4 + SAMPLES * 2:
        raise EOFError("incomplete image or sound")
    rgba = np.frombuffer(raw, np.uint8, count=w * h * 4).reshape(h, w, 4)
    pcm = np.frombuffer(raw, "<i2", offset=w * h * 4)
    return Observation(n, life, None, rgba[::-1, :, :3], pcm)


@dataclass
class Lane:
    worker: "Game"
    index: int

    @property
    def match(self):
        return self.worker.match

    def receive(self):
        return self.worker.receive(self.index)

    def send(self, p1, p2):
        self.worker.send(p1, p2)

    def reset(self, seed):
        self.worker.reset(seed)


class Game:
    def __init__(self, root, match, seed, hidden, timeout, log, lanes=1, *, seeds=None, audit=False):
        if lanes < 1 or (lanes > 1 and not hidden):
            raise ValueError("multiple lanes require hidden mode")
        self.lanes = [Lane(self, i) for i in range(lanes)]
        self.root, self.match, self.timeout = root, match, timeout
        self.log = log
        self.hidden = hidden
        match.validate(root)
        if not ENGINE.exists():
            raise FileNotFoundError(f"{ENGINE} missing. Run python build_engine.py")
        if hidden and match.opponent in ("human", "human-p2"):
            raise ValueError("human matches need a visible window")
        self.private = tempfile.TemporaryDirectory(prefix="ik-arena-")
        folder = Path(self.private.name)
        config = json.loads((root / "save/config.json").read_text(encoding="utf-8-sig"))
        config.update(CommonLua=[], DebugKeys=False, DebugMode=False, AutoGuard=False,
                      VRetrace=0, Framerate=60, GameFramerate=60, Fullscreen=False,
                      System="external/script/main.lua", WindowTitle="RWKV-7 Arena",
                      VolumeMaster=100 if hidden else config.get("VolumeMaster", 100),
                      VolumeSfx=100 if hidden else config.get("VolumeSfx", 100))
        cfg, stats = folder / "config.json", folder / "stats.json"
        cfg.write_text(json.dumps(config, ensure_ascii=False), encoding="utf8")
        stats.write_text("{}", encoding="utf8")
        paths = [match.p1, match.p2]
        self.setup = {}
        if match.rival != "stock":
            from .rivals import prepare_rival
            side = 1 - match.sides[0]
            paths[side], self.setup = prepare_rival(root, folder, paths[side], match.rival,
                                                     (match.color1, match.color2)[side])
        cmd = [str(ENGINE), "-config", str(cfg), "-stats", str(stats), "-windowed",
               "-p1", paths[0], "-p2", paths[1], "-s", match.stage, "-rounds", str(match.rounds),
               "-p1.color", str(match.color1), "-p2.color", str(match.color2), "-time", str(match.seconds),
               "-agents", str(sum(1 << i for i in match.sides)), "-repeat", str(match.repeat),
               "-width", str(match.width), "-height", str(match.width * 9 // 16),
               "-seed", str(seed), "-lanes", str(lanes)]
        if seeds is not None:
            if len(seeds) != lanes or seeds[0] != seed or any(not 0 < s < 2147483647 for s in seeds):
                raise ValueError("one valid seed per lane required, first must match seed")
            cmd += ["-arena-seeds", ",".join(map(str, seeds))]
        if audit or match.rival != "stock":
            cmd += ["-arena-audit"]
        if match.rounds > 1:
            cmd += ["-draws", "1"]
        if match.opponent == "human-p2":
            # Bind the usual first keyboard/controller to the human on the right.
            cmd += ["-p2.input", "1"]
        if match.opponent == "cpu":
            cmd += ["-p2.ai", str(match.level)]
        if match.opponent == "cpu-p1":
            cmd += ["-p1.ai", str(match.level)]
        if hidden:
            cmd += ["-hidden", "-nojoy", "-nomusic"]
        env = dict(os.environ, IK_ARENA="1")
        env.setdefault("LP_NUM_THREADS", "2")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("wb") as err:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=err, cwd=root, env=env)
        self.inbox = [Queue() for _ in range(lanes)]
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            while True:
                i = 0
                if len(self.inbox) > 1:
                    i, = struct.unpack("<I", self.proc.stdout.read(4))
                self.inbox[i].put(read_frame(self.proc.stdout, self.match.width,
                                             allow_quit=not self.hidden))
        except Exception as exc:
            for queue in self.inbox:
                queue.put(exc)

    def receive(self, index=0):
        try:
            packet = self.inbox[index].get(timeout=self.timeout)
        except Empty as exc:
            raise TimeoutError(f"No frame for {self.timeout}s. See {self.log}") from exc
        if isinstance(packet, MatchCancelled):
            try:
                code = self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Worker did not exit after cancellation. See {self.log}") from exc
            if code == 0:
                raise packet
            raise RuntimeError(f"Worker failed during cancellation (exit {code}). See {self.log}") from packet
        if isinstance(packet, Exception):
            code = self.proc.poll()
            if code is None and isinstance(packet, EOFError):
                # Windows can signal pipe EOF just before the exit code is available.
                try:
                    code = self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            detail = "" if code is None else f" (exit {code})"
            raise RuntimeError(f"{packet}{detail}. See {self.log}") from packet
        return packet

    def send(self, p1, p2):
        self.proc.stdin.write(struct.pack("<HH", p1, p2))
        self.proc.stdin.flush()

    def reset(self, seed):
        if self.match.rounds != 1:
            raise ValueError("start a fresh worker for each multi-round match")
        self.proc.stdin.write(struct.pack("<i", seed))
        self.proc.stdin.flush()

    def close(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join()
        self.proc.stdout.close()
        self.private.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
