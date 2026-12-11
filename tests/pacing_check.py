"""Frame pacing check, no GPU or window.

A simulated dream (46 ms per 4-frame step, waits while more than AHEAD frames are queued,
one 150 ms hitch) feeds the real Presenter; a simulated 60 Hz display picks from it.
After the hitch the screen must be back at 60 new frames per second, one per refresh.
It also runs the old way (pace taken from the time between pushes) to show the bug:
once the dream waits for the display, that pace only measures itself, and every hitch
lowers it for good (the app went 48 -> 46 -> 43 fps with a dream able to make 87).
"""
from __future__ import annotations

import random
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneiro import presenter as P  # noqa: E402

clock = [0.0]
P.time = types.SimpleNamespace(perf_counter=lambda: clock[0])


def simulate(use_busy: bool, gen=0.046, hitch_at=5.0, hitch=0.150, seconds=20.0, seed=1):
    rng = random.Random(seed)
    pr = P.Presenter()
    next_vsync, finish, step_time, hitched = 0.0, None, gen, False
    shown = []  # (refresh time, presenter version after the pick)
    t, dt = 0.0, 0.0005
    while t < seconds:
        clock[0] = t
        if finish is None and pr.queued() <= P.AHEAD:  # the dream's backpressure
            step_time = hitch if (not hitched and t >= hitch_at) else gen
            hitched = hitched or t >= hitch_at
            finish = t + step_time
        if finish is not None and t >= finish:
            pr.push([object()] * 4, busy=step_time if use_busy else None)
            finish = None
        if t >= next_vsync:
            now = t + rng.uniform(0, 0.0008)  # the UI reads the clock a little after the refresh
            clock[0] = now
            pr.pick(now)
            shown.append((t, pr.version))
            next_vsync += 1 / 60
        t += dt
    return shown


def rate(shown, a, b):
    vs = [v for t, v in shown if a <= t < b]
    return (vs[-1] - vs[0]) / (b - a)


def holds(shown, a, b):
    """refreshes in [a, b) that showed no new frame"""
    vs = [v for t, v in shown if a <= t < b]
    return sum(1 for v0, v1 in zip(vs, vs[1:]) if v1 == v0)


for name, busy in (("old, pace from push intervals", False), ("new, pace from work time", True)):
    s = simulate(busy)
    print(f"{name}: {rate(s, 1, 5):.1f} fps before the hitch, {rate(s, 10, 20):.1f} after, "
          f"{holds(s, 10, 20)} refreshes without a new frame after")

s = simulate(True)
assert rate(s, 10, 20) > 59.5, rate(s, 10, 20)
assert holds(s, 10, 20) <= 2, holds(s, 10, 20)
# a dream slower than the screen is shown at its own pace (world runs slow, but no stalls)
s = simulate(True, gen=0.080, hitch=0.080)
r = rate(s, 10, 20)
assert 49 < r < 50.5, r
print(f"80 ms dream: {r:.1f} fps shown")
print("PACING OK")
