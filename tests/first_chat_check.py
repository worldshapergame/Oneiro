"""GPU check: a chat change must not freeze the dream afterwards.

Starts DreamEngine like the app does (cached start picture, default quant), walks, asks for a
new place ("greek temple"), walks, asks for an edit, walks. After each change it reports the
longest gap between dream steps and the time between "picture painted" and "dream continues".
Before the fix the first change froze the world ~36 s: the dream's graphs recompiled because the
picture model changed a process-wide torch setting. Fails on a step gap over 200 ms.

    TORCH_LOGS=recompiles .venv/Scripts/python tests/first_chat_check.py
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # gemlite_config.json is read from the working directory
os.environ.setdefault("USE_HUB_KERNELS", "0")  # as __main__ does: no kernel downloads at run time

from oneiro.config import Settings  # noqa: E402
from oneiro.controls import VK_D, VK_W, Snapshot  # noqa: E402
from oneiro.dream import STARTS, DreamEngine  # noqa: E402
from oneiro.presenter import Presenter  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
records: list[tuple[float, int, str]] = []


class Keep(logging.Handler):
    def emit(self, rec):
        records.append((time.perf_counter(), rec.levelno, rec.getMessage()))


logging.getLogger("oneiro").addHandler(Keep())


class Script:
    """Walk forward, strafe now and then, look around slowly."""
    flying = False

    def __init__(self):
        self.t0 = time.perf_counter()

    def snapshot(self):
        t = time.perf_counter() - self.t0
        b = {VK_W} | ({VK_D} if int(t) % 5 == 4 else set())
        return Snapshot(buttons=b, mouse=(6.0 if int(t) % 3 == 0 else 0.0, 0.0), scroll=0, flying=False)


starts = sorted(STARTS.glob("start-*.png"))
s = Settings(seed_image=str(starts[0]) if starts else None)
p = Presenter()
d = DreamEngine(s, Script(), p)
d.out_size = (360, 640)
d.out_format = "RGBA"
running = True


def display():  # the dream waits for the display, so something must show the frames
    while running:
        p.pick(time.perf_counter())
        time.sleep(1 / 60)


threading.Thread(target=display, daemon=True).start()
t0 = time.perf_counter()
d.start()
while not d.ready and not d.error:
    time.sleep(0.2)
assert not d.error, d.error
print(f"ready after {time.perf_counter() - t0:.0f}s", flush=True)


def watch(seconds: float, label: str) -> float:
    """Longest gap between dream steps over the next `seconds`."""
    end = time.perf_counter() + seconds
    n, last, worst, steps0 = d.steps, time.perf_counter(), 0.0, d.steps
    while time.perf_counter() < end:
        assert not d.error, d.error
        if d.steps != n:
            now = time.perf_counter()
            worst = max(worst, now - last)
            n, last = d.steps, now
        time.sleep(0.001)
    worst = max(worst, time.perf_counter() - last)
    print(f"{label}: {d.steps - steps0} steps in {seconds:.0f}s, longest gap {worst * 1000:.0f} ms, "
          f"gen {d.gen_ms:.1f} ms", flush=True)
    return worst


def change(text: str, kind: str) -> float:
    t = time.perf_counter()
    d.request("imagine", text, kind)
    while True:
        assert not d.error, d.error
        if not d.notices.empty():
            msg = d.notices.get()
            print("  notice:", msg, flush=True)
            if msg.startswith(("Changed", "Arrived", "Couldn't imagine", "imagine failed")):
                break
        time.sleep(0.01)
    done = time.perf_counter()
    painted = [r for r in records if r[0] >= t and (" in " in r[2]) and r[2].startswith(("world", "edit"))]
    post = done - painted[-1][0] if painted else float("nan")
    print(f"{kind} '{text}': {done - t:.1f}s in all, {post:.2f}s from painted to continuing", flush=True)
    return post


worst = {"before": watch(10, "walk")}
post = {"world": change("greek temple", "world")}
worst["after world"] = watch(10, "after world")
post["edit"] = change("make it night with glowing lanterns", "edit")
worst["after edit"] = watch(10, "after edit")
running = False

warns = [m for _, lvl, m in records if lvl >= logging.WARNING]
print("warnings:", *warns, sep="\n  ") if warns else print("warnings: none")
print(f"peak VRAM {d.vram_gb:.2f} GB, display drops {p.dropped}")
bad = {k: v for k, v in worst.items() if v > 0.2}
slow = {k: v for k, v in post.items() if v > 1.0}
assert not bad, f"dream froze after a change: {bad}"
assert not slow, f"slow hand-over from picture to dream: {slow}"
print("FIRST CHAT OK")
