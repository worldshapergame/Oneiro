"""GPU check of the dream thread without a window: python tests/dream_check.py [--model 360p] [--paint]

Starts DreamEngine with a scripted controller, walks, saves a place, keeps
walking, returns to the place, undoes, and (with --paint) asks for a chat edit.
Prints step timing and checks every command answered.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oneiro.config import Settings  # noqa: E402
from oneiro.controls import VK_W, Snapshot  # noqa: E402
from oneiro.dream import DreamEngine  # noqa: E402
from oneiro.presenter import Presenter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="360p")
ap.add_argument("--quant", default="intw8a8", help="intw8a8 (default) or none for bf16")
ap.add_argument("--seed", default=None)
ap.add_argument("--paint", action="store_true", help="also test a chat edit (loads FLUX.2 klein)")
a = ap.parse_args()


class Script:
    flying = False

    def __init__(self):
        self.t0 = time.perf_counter()

    def snapshot(self):
        walk = int(time.perf_counter() - self.t0) % 4 < 3
        return Snapshot(buttons={VK_W} if walk else set(), mouse=(0.0 if walk else 10.0, 0.0), scroll=0, flying=False)


s = Settings(model=a.model, quant=None if a.quant == "none" else a.quant, seed_image=a.seed, start_world=None if not a.paint else Settings().start_world)
p = Presenter()
d = DreamEngine(s, Script(), p)
d.out_size = (540, 960)
d.out_format = "RGBA"


def display():  # the dream waits while frames pile up, so something must show them
    while True:
        p.pick(time.perf_counter())
        time.sleep(1 / 60)


threading.Thread(target=display, daemon=True).start()
t0 = time.perf_counter()
d.start()
while not d.ready and not d.error:
    time.sleep(0.5)
assert not d.error, d.error
print(f"ready after {time.perf_counter() - t0:.0f}s")


def run_for(sec, label):
    n0 = d.steps
    time.sleep(sec)
    print(f"{label}: {d.steps - n0} steps in {sec}s, gen {d.gen_ms:.1f} ms/step = {4000 / d.gen_ms:.0f} fps")


def notice(timeout=600):
    t = time.perf_counter()
    while time.perf_counter() - t < timeout:
        if not d.notices.empty():
            return d.notices.get()
        assert not d.error, d.error
        time.sleep(0.05)
    raise TimeoutError("no answer from dream thread")


run_for(5, "walk")
d.request("save", "check-place")
print("save ->", notice())
run_for(3, "walk on")
d.request("load", "check-place")
print("load ->", notice())
run_for(3, "after load")
d.request("undo")
print("undo ->", notice())
run_for(2, "after undo")
if a.paint:
    d.request("imagine", "make it night with glowing lanterns", "edit")
    msg = notice()
    while not msg.startswith(("Changed", "imagine failed")):
        print("  ...", msg)
        msg = notice()
    print("edit ->", msg)
    run_for(3, "after edit")
print(f"display drops {p.dropped}, peak VRAM {d.vram_gb:.2f} GB")
print("DREAM OK")
