"""Real-window check: the UI's vsync wait must not starve the dream thread.

Opens a small window for ~6 s (needs a real display, not SDL's dummy driver). A worker
thread counts loop turns while the main thread presents with vsync: first with pygame's
Renderer.present(), then with Oneiro's gil_free_present(). With the second, the worker
should keep most of the speed it has while the main thread sleeps.

    .venv/Scripts/python tests/gil_check.py
"""
from __future__ import annotations

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame  # noqa: E402
from pygame._sdl2.video import Renderer  # noqa: E402

from oneiro.app import gil_free_present  # noqa: E402


def worker_rate(seconds: float, main_body) -> tuple[float, float]:
    """(worker turns per second, main-loop frames per second) while main_body() loops."""
    done = threading.Event()
    count = [0]

    def work() -> None:
        n = 0
        while not done.is_set():
            n += 1
        count[0] = n

    t = threading.Thread(target=work)
    t0 = time.perf_counter()
    t.start()
    frames = 0
    while time.perf_counter() - t0 < seconds:
        main_body()
        frames += 1
    done.set()
    t.join()
    dt = time.perf_counter() - t0
    return count[0] / dt, frames / dt


pygame.init()
win = pygame.Window("Oneiro GIL check", size=(320, 180))
ren = Renderer(win, vsync=True)
present, how = gil_free_present(win, ren)
assert how == "ctypes", f"GIL-free present unavailable: {how}"


def frame(p):
    def body() -> None:
        pygame.event.pump()
        ren.draw_color = (20, 20, 40, 255)
        ren.clear()
        p()
    return body


base, _ = worker_rate(1.5, lambda: time.sleep(0.01))
old, old_fps = worker_rate(2.0, frame(ren.present))
new, new_fps = worker_rate(2.0, frame(present))
pygame.quit()

print(f"worker speed while UI sleeps:         {base / 1e6:6.2f} M turns/s")
print(f"worker speed, pygame present (vsync): {old / 1e6:6.2f} M turns/s = {old / base:4.0%}  (UI {old_fps:.0f} fps)")
print(f"worker speed, ctypes present (vsync): {new / 1e6:6.2f} M turns/s = {new / base:4.0%}  (UI {new_fps:.0f} fps)")
assert new > 0.5 * base, "dream thread still starved by the UI"
assert new_fps > 30, "vsync present too slow"
print("GIL CHECK OK")
