"""Live, synchronized training mosaic. No desktop capture or microphone input."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1200
BG = "#09101b"
WHITE = "#f3f7fc"
DIM = "#a3b3cb"
MINT = "#4bf0c8"
CORAL = "#ff896e"
YELLOW = "#ffce72"


@lru_cache(None)
def font(size, mono=False):
    if os.name == "nt":
        name = "consolab.ttf" if mono else "msjhbd.ttc"
    else:
        name = "DejaVuSansMono-Bold.ttf" if mono else "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    return ImageFont.truetype(name, size)


class Recorder:
    def __init__(self, path, repeat):
        import av
        self.av = av
        self.path = path
        self.file = av.open(str(path), "w")
        self.video = self.file.add_stream("libx264", rate=Fraction(60, repeat))
        self.video.width, self.video.height = W, H
        self.video.pix_fmt = "yuv420p"
        self.video.options = {"crf": "18", "preset": "veryfast"}
        self.video.thread_count = 4
        self.audio = self.file.add_stream("aac", rate=12000)
        self.audio.layout = "mono"
        self.audio.bit_rate = 48000
        self.n = 0
        self.samples = 200 * repeat

    def write(self, canvas, pcm=None):
        video = self.av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
        video.pts = self.n
        for p in self.video.encode(video):
            self.file.mux(p)
        wave = np.zeros((1, self.samples), np.float32)
        if pcm is not None:
            clip = pcm[-self.samples:]
            wave[0, -len(clip):] = clip / 49152.
        sound = self.av.AudioFrame.from_ndarray(wave, format="fltp", layout="mono")
        sound.sample_rate = 12000
        sound.pts = self.n * self.samples
        sound.time_base = Fraction(1, 12000)
        for p in self.audio.encode(sound):
            self.file.mux(p)
        self.n += 1

    def close(self):
        if self.n:
            for stream in (self.video, self.audio):
                for p in stream.encode():
                    self.file.mux(p)
        self.file.close()
        print(f"Recording {self.path} ({self.n} frames)", flush=True)


class Monitor:
    def __init__(self, count, match, logs, preview, record):
        self.count, self.match, self.logs = count, match, logs
        self.preview, self.record = preview, record
        self.video = None
        self.closed = threading.Event()
        self.done = threading.Event()
        self.queue = Queue(1)
        self.error = None
        self.cols = math.ceil(math.sqrt(count))
        rows = math.ceil(count / self.cols)
        gap = 4 if count > 16 else 12
        w = (W - 48 - (self.cols - 1) * gap) // self.cols
        h = (H - 158 - (rows - 1) * gap) // rows
        self.tw, self.th = min(w, round(h * 16 / 9)), min(h, round(w * 9 / 16))
        if min(self.tw, self.th) < 2:
            raise ValueError("Too many matches for the preview resolution")
        dx, dy = self.tw + gap, self.th + gap
        x0, y0 = (W - dx * self.cols + gap) // 2, (H + 24 - dy * rows + gap) // 2
        self.positions = [(x0 + i % self.cols * dx, y0 + i // self.cols * dy) for i in range(count)]

    def _window(self):
        try:
            import cv2
            title = "RWKV-7 Arena  /  GRPO    [Q: finish this group]"
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 1440, 900)
            while not self.done.is_set():
                try:
                    canvas = self.queue.get(timeout=.01)
                    cv2.imshow(title, cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
                except Empty:
                    pass
                if cv2.waitKey(5) & 255 in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    self.closed.set()
                    break
            cv2.destroyAllWindows()
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        if self.preview:
            self.thread = threading.Thread(target=self._window, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        if self.preview:
            self.thread.join(timeout=3)
        if self.video:
            self.video.close()

    def _show(self, canvas):
        if self.error:
            raise RuntimeError("preview failed") from self.error
        if self.preview and not self.closed.is_set() and self.queue.empty():
            self.queue.put_nowait(canvas)

    def begin(self, group):
        self.group, self.ticks, self.decisions = group, 0, 0
        self.tiles = Image.new("RGB", (W, H), BG)
        self.finished = set()
        self.trace = []
        self.next_frame = 0.
        self.audio_id = 0
        self.buttons = ""
        if self.record:
            self.video = Recorder(self.logs / f"group-{group:06}.mp4", self.match.repeat)
        wait = self.tiles.copy()
        d = ImageDraw.Draw(wait)
        d.text((W//2, H//2-36), f"RWKV-7    /    {self.count} 場並行訓練", font=font(54), fill=WHITE, anchor="mm")
        d.text((W//2, H//2+38), "正在載入遊戲與模型，等待所有場次就緒", font=font(28), fill=MINT, anchor="mm")
        self._show(wait)

    def _draw(self, results, phase, metrics=None):
        canvas = self.tiles.copy()
        d = ImageDraw.Draw(canvas)
        wins = Counter(r["winner"] for r in results if r is not None)
        live = self.count - sum(wins.values())
        for i in range(3):
            x = 29 + i * 12
            d.polygon([(x, 58), (x+9, 58), (x+18, 23), (x+9, 23)], fill=MINT)
        d.text((92, 42), "RWKV-7", font=font(42, True), fill=WHITE, anchor="lm")
        kind = "自我對戰" if self.match.opponent == "self" else "電腦對戰"
        d.text((275, 41), f"{self.count} 場並行{kind}", font=font(33), fill=WHITE, anchor="lm")
        d.text((640, 42), f"GRPO  /  {self.group:03}", font=font(28, True), fill=DIM, anchor="lm")
        for x, label, value, color in [(1010, "進行中", live, WHITE), (1260, "P1 勝", wins[1], MINT),
                                        (1490, "P2 勝", wins[2], CORAL), (1720, "平手", wins[0], YELLOW)]:
            d.text((x, 42), label, font=font(23), fill=DIM, anchor="lm")
            d.text((x+156, 42), str(value), font=font(38, True), fill=color, anchor="rm")
        y = H - 33
        d.ellipse((34,y-7,48,y+7), fill=MINT)
        d.text((66,y), phase, font=font(25), fill=MINT, anchor="lm")
        d.text((323,y), f"決策  {self.decisions:,}", font=font(24), fill=WHITE, anchor="lm")
        if metrics:
            detail = f"KL  {metrics.get('post_kl', metrics['kl']):.5f}      GRAD  {metrics['grad_norm']:.4f}      ENTROPY  {metrics['entropy']:.3f}"
        else:
            detail = self.buttons
        d.text((650,y), detail, font=font(23,True), fill=DIM, anchor="lm")
        d.text((W-32,y), f"{self.ticks*self.match.repeat/60:06.2f} s    /    {60/self.match.repeat:g} Hz",
               font=font(24,True), fill=WHITE, anchor="rm")
        return canvas

    def _finish_tiles(self, results):
        d = ImageDraw.Draw(self.tiles)
        for i, result in enumerate(results):
            if result is None or i in self.finished:
                continue
            self.finished.add(i)
            x, y = self.positions[i]
            winner = result["winner"]
            color = (YELLOW, MINT, CORAL)[winner]
            w, h = self.tw, self.th
            d.rectangle((x, y, x+w-1, y+h-1), outline=color, width=3)
            label = ("DRAW", "P1 WIN", "P2 WIN")[winner]
            cx, cy = x+w//2, y+h//2
            size = max(9, min(40, h//6))
            d.rounded_rectangle((cx-2.4*size, cy-size, cx+2.4*size, cy+size), radius=5, fill=BG)
            d.text((cx,cy), label, font=font(size,True), anchor="mm", fill=color)

    def frame(self, active, frames, pcm, keys, results):
        d = ImageDraw.Draw(self.tiles)
        for i, rgb in zip(active, frames, strict=True):
            x,y = self.positions[i]
            tile = Image.fromarray(np.ascontiguousarray(rgb))
            if tile.size != (self.tw, self.th):
                tile = tile.resize((self.tw, self.th), Image.Resampling.BILINEAR)
            self.tiles.paste(tile, (x,y))
            size = max(8, min(22, self.tw//14))
            cx, cy = x+self.tw//2, y+self.th-size
            d.rectangle((cx-size-3, cy-size*.65, cx+size+3, cy+size*.65), fill=BG)
            d.text((cx,cy), f"{i+1:02}", font=font(size,True), anchor="mm", fill=WHITE)
        self._finish_tiles(results)
        active_seats = self.match.sides if self.match.opponent != "both" else (int(active[0] >= self.count // 2),)
        seats = len(active_seats)
        self.decisions += len(active) * seats
        self.audio_id = active[0]

        def controls(action):
            direction = ("-", "U", "D", "L", "R", "UL", "UR", "DL", "DR")[action[0]]
            return direction + " " + "".join(k if pressed else "." for k, pressed in zip("ABCXYZDWM", action[1:]))

        start = self.audio_id * seats
        self.buttons = f"#{self.audio_id+1:02}    " + "     ".join(
            f"P{side+1}  {controls(keys[start+j])}" for j,side in enumerate(active_seats))
        self.ticks += 1
        canvas = self._draw(results, "收集對戰經驗")
        if self.ticks == 1 or self.ticks % 15 == 0:
            unique = len({hashlib.blake2s(f.tobytes(), digest_size=12).digest() for f in frames})
            self.trace.append(dict(tick=self.ticks, active=len(active), unique_images=unique))
            if self.ticks == 1 or self.ticks % 75 == 0:
                print(f"Group {self.group} | tick {self.ticks} | {len(active)} live | "
                      f"{unique} distinct views | {self.decisions} actions", flush=True)
        if self.preview and not self.closed.is_set():
            time.sleep(max(0, self.next_frame - time.monotonic()))
            self.next_frame = time.monotonic() + self.match.repeat/60
        self._show(canvas)
        if self.video:
            self.video.write(canvas, pcm[0])

    def updating(self, results):
        self._finish_tiles(results)
        self.results = results
        canvas = self._draw(results, "更新模型權重")
        self._show(canvas)
        if self.video:
            for _ in range(max(1, round(60/self.match.repeat))):
                self.video.write(canvas)

    def saved(self, metrics):
        canvas = self._draw(self.results, "權重已儲存", metrics)
        self._show(canvas)
        info = dict(group=self.group, count=self.count, ticks=self.ticks,
                    decisions=self.decisions, samples=self.trace)
        (self.logs / f"group-{self.group:06}.json").write_text(json.dumps(info), encoding="utf8")
        if self.video:
            for _ in range(max(1, round(120/self.match.repeat))):
                self.video.write(canvas)
            self.video.close()
            self.video = None
        if self.preview and not self.closed.is_set():
            self.closed.wait(2)
