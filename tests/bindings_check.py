"""CPU check of key bindings (controls.py with rules.py): python tests/bindings_check.py

Taps and holds of one key doing different things, a hold-only rule still letting a tap through,
double taps, let-go rules, chords, the wheel, mouse buttons, flight toggles, and how long the
player has rested (the painter waits for that). Times are given, so nothing sleeps.
"""
import os
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pygame  # noqa: E402

pygame.init()

from oneiro.config import Settings  # noqa: E402
from oneiro.controls import (PULSE_STEPS, VK_CTRL, VK_E, VK_LMB, VK_RMB, VK_SHIFT, VK_SPACE,  # noqa: E402
                             VK_W, Controls)
from oneiro.rules import Rule, parse  # noqa: E402

K = pygame
VK_P, VK_Q = 0x50, 0x51
c = Controls(Settings())
c.enabled = True
fired: list = []
c.on_rule = lambda r, on: fired.append((r.text, on))


def rules(*lines: str) -> None:
    rs = [parse(x) for x in lines]
    assert all(isinstance(r, Rule) for r in rs), rs
    c.set_rules(rs)
    c.release_all()
    fired.clear()


def buttons() -> set:
    return c.snapshot().buttons


t = 100.0
# no rule: a key is its trained button while held; crouch/sprint go by meaning (Shift -> Ctrl, Ctrl -> Shift)
rules()
c.key_down(K.K_e, t)
c.key_down(K.K_LSHIFT, t)
c.key_down(K.K_LCTRL, t)
assert buttons() == {VK_E, VK_CTRL, VK_SHIFT}, buttons()
for k in (K.K_e, K.K_LSHIFT, K.K_LCTRL):
    c.key_up(k, t + 0.1)
assert buttons() == set()
print("plain keys OK")

# a one-off press rule replaces the key's meaning; a button rule presses for as long as it is held
rules("E spawns a green orb", "Q shoots")
c.key_down(K.K_e, t)
assert fired == [("E spawns a green orb", True)] and VK_E not in buttons(), (fired, buttons())
c.key_up(K.K_e, t + 0.05)
c.key_down(K.K_q, t)
assert buttons() == {VK_LMB}, buttons()
assert buttons() == {VK_LMB}, "still held: still firing"
c.key_up(K.K_q, t + 2)
assert buttons() == set(), buttons()
print("press rules OK")

# a tap and a hold of one key differ
rules("E spawns a green orb", "while I hold E I fly")
c.key_down(K.K_e, t)
c.tick(t + 0.1)
assert fired == [] and not c.flying, "not decided before hold_seconds"
c.key_up(K.K_e, t + 0.15)
assert fired == [("E spawns a green orb", True)] and not c.flying, fired
fired.clear()
c.key_down(K.K_e, t + 1)
c.tick(t + 1.3)
assert c.flying and fired == [("while I hold E I fly", True)], fired
c.key_up(K.K_e, t + 2)
assert not c.flying
# a long hold no frame saw (the UI thread stalled) is still a hold, not a tap
rules("E spawns a green orb", "hold E to spawn a tree")
c.key_down(K.K_e, t)
c.key_up(K.K_e, t + 0.6)
assert fired == [("hold E to spawn a tree", True)], fired
print("tap vs hold OK")

# a key with only a hold rule: a quick tap still reaches the dream, as a short pulse
rules("while I hold P I fly")
c.key_down(K.K_p, t)
assert VK_P not in buttons(), "undecided: nothing yet"
c.key_up(K.K_p, t + 0.1)
seen = [VK_P in buttons() for _ in range(PULSE_STEPS + 1)]
assert seen == [True] * PULSE_STEPS + [False], seen
print("hold-only tap pulse OK")

# double taps: W still walks, a quick second press adds sprint; space twice flips flight and still jumps
rules("double tap W to sprint", "when I press space twice I fly", "press E twice to open the inventory")
c.key_down(K.K_w, t)
assert buttons() == {VK_W}
c.key_up(K.K_w, t + 0.05)
c.key_down(K.K_w, t + 0.2)
assert buttons() == {VK_W, VK_SHIFT}, buttons()
c.key_up(K.K_w, t + 0.5)
c.key_down(K.K_w, t + 0.6)  # a third press starts a new pair
assert buttons() == {VK_W}, buttons()
c.key_up(K.K_w, t + 0.65)
c.key_down(K.K_SPACE, t)
c.key_up(K.K_SPACE, t + 0.05)
c.key_down(K.K_SPACE, t + 0.15)
assert c.flying and VK_SPACE in buttons() and fired == [("when I press space twice I fly", True)], fired
c.key_up(K.K_SPACE, t + 0.2)
c.key_down(K.K_SPACE, t + 1)
c.key_up(K.K_SPACE, t + 1.05)
c.key_down(K.K_SPACE, t + 1.1)
assert not c.flying, "a second double tap lands"
c.key_up(K.K_SPACE, t + 1.15)
fired.clear()
c.key_down(K.K_e, t + 2)
c.key_up(K.K_e, t + 2.05)
c.key_down(K.K_e, t + 2.2)
assert fired == [("press E twice to open the inventory", True)] and VK_E not in buttons(), (fired, buttons())
c.key_up(K.K_e, t + 2.25)
c.key_down(K.K_e, t + 2.3)  # too slow after a pair: just E
assert len(fired) == 1, fired
c.key_up(K.K_e, t + 2.35)
print("double taps OK")

# let go: the key works as usual while held, its rule comes on release
rules("when I let go of Q it explodes")
c.key_down(K.K_q, t)
assert buttons() == {VK_Q} and fired == []
c.key_up(K.K_q, t + 0.5)
assert fired == [("when I let go of Q it explodes", True)], fired
print("release OK")

# toggles: a press flips flight on, the next off
rules("P toggles flying")
for want in (True, False):
    c.key_down(K.K_p, t)
    c.key_up(K.K_p, t + 0.05)
    assert c.flying == want, (want, c.flying)
print("toggle OK")

# chords are keys of their own; without a chord rule, Ctrl+E is E
rules("ctrl+E takes me to Paris")
c.key_down(K.K_e, t, K.KMOD_LCTRL)
assert fired == [("ctrl+E takes me to Paris", True)], fired
c.key_up(K.K_e, t + 0.05)
c.key_down(K.K_e, t)
assert buttons() == {VK_E} and len(fired) == 1, "plain E is not the chord"
c.key_up(K.K_e, t + 0.05)
rules("E spawns a green orb")
c.key_down(K.K_e, t, K.KMOD_LCTRL)
assert fired == [("E spawns a green orb", True)], fired
c.key_up(K.K_e, t + 0.05)
assert c.ruled(K.K_e) and not c.ruled(K.K_r)
print("chords OK")

# the wheel: each notch is a tap; a direction without a rule scrolls as before
rules("scroll up selects the next slot")
c.wheel(1)
c.wheel(1)
assert fired == [("scroll up selects the next slot", True)] * 2, fired
c.wheel(-1)
assert c.snapshot().scroll == -1
# mouse buttons: a rule replaces the click; without one, right click aims
rules("right click spawns a wooden crate")
c.mouse_button(3, True, t)
assert fired == [("right click spawns a wooden crate", True)] and VK_RMB not in buttons(), (fired, buttons())
c.mouse_button(3, False, t + 0.05)
rules()
c.mouse_button(3, True, t)
assert buttons() == {VK_RMB}
c.mouse_button(3, False, t + 0.05)
print("wheel and mouse OK")

# rest: zero while anything is held, else seconds since the last input
rules()
import time  # noqa: E402

now = time.perf_counter()
c.key_down(K.K_k, now)
assert c.idle_seconds(now + 5) == 0.0, "a held key is not rest"
c.key_up(K.K_k, now)
assert abs(c.idle_seconds(now + 2) - 2) < 1e-6, c.idle_seconds(now + 2)
c.mouse_motion((3, 0))
assert c.idle_seconds() < 0.5, "the mouse moved"
c.enabled = False  # chat open or mouse free: keys don't count
c.key_down(K.K_w)
assert buttons() == set() and fired == []
print("BINDINGS OK")
