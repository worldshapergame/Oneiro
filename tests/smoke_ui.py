"""Headless UI smoke test: python tests/smoke_ui.py

Runs the real App for ~2.5 s with SDL's dummy video driver and a fake dream
that pushes noise frames, posting chat/key/mouse events on the way. Catches
API mistakes in drawing, pacing and input paths without touching the GPU.
"""
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from oneiro import app as app_mod  # noqa: E402
from oneiro.config import Settings  # noqa: E402
from oneiro.route import route  # noqa: E402


class FakeDream(threading.Thread):
    def __init__(self, settings, controls, presenter):
        super().__init__(daemon=True)
        self.controls, self.presenter = controls, presenter
        self.status, self.ready, self.error, self.busy, self.paused = "Loading...", False, None, None, False
        self.gen_ms, self.notices, self.out_size, self.out_format = 0.0, queue.Queue(), (540, 960), "RGB"
        self.imagining, self.settings_changed = None, False
        self.requests = []
        self.epoch, self.ui_commands = 0, queue.Queue()  # /reset raises epoch; painter-read commands

    def request(self, cmd, *args):
        self.requests.append((cmd, args))
        if cmd == "imagine":
            self.busy = "Reshaping the dream..."
            self.busy_until = time.perf_counter() + 0.2

    def imagine_pending(self):
        return False

    def run(self):
        time.sleep(0.3)
        self.ready = True
        rng = np.random.default_rng(0)
        while True:
            h, w = self.out_size
            snap = self.controls.snapshot()
            self.snap = snap
            self.presenter.push([rng.integers(0, 255, (h, w, 4), dtype=np.uint8) for _ in range(4)])
            self.gen_ms = 66.0
            if self.busy and time.perf_counter() > getattr(self, "busy_until", 0):
                self.busy = None
            time.sleep(0.066)


app_mod.DreamEngine = FakeDream
app_mod.save_settings = lambda s: None  # never write the player's oneiro.json from a test
tmp = Path(tempfile.mkdtemp(prefix="oneiro-smoke-"))
app_mod.REFS = tmp / "refs"  # dropped pictures are copied here, not into work/refs
from PIL import Image  # noqa: E402
Image.new("RGBA", (300, 200), (200, 30, 30, 128)).save(tmp / "red cut-out.png")
(tmp / "notes.txt").write_text("not a picture")
checks = {}
s = Settings(fullscreen=False)
s.persist = [{"text": "realistic", "meaning": "photo-real", "scope": "world"},
             {"text": "make my crosshair a heart", "meaning": None, "scope": "player"}]
a = app_mod.App(s)


def script():
    time.sleep(0.6)
    post = pygame.event.post
    post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(10, 10)))  # capture
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w, mod=0, unicode="w", scancode=0))
    post(pygame.event.Event(pygame.MOUSEMOTION, rel=(5, -2), pos=(0, 0), buttons=(0, 0, 0)))
    # 3 rules (T, the second chat key, may be taken); Enter opens chat: refused
    for line in ("E spawns a green orb", "while I hold P I fly", "T spawns a tree", "Enter spawns a tree"):
        post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r", scancode=0))
        post(pygame.event.Event(pygame.TEXTINPUT, text=line))
        post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r", scancode=0))
    time.sleep(0.3)
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e, mod=0, unicode="e", scancode=0))  # rule: spawn
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p, mod=0, unicode="p", scancode=0))  # rule: hold = fly
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_k, mod=0, unicode="k", scancode=0))  # no rule: passes
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w, mod=0, unicode="w", scancode=0))  # chat released W
    time.sleep(0.4)
    checks["flying"] = a.controls.flying
    checks["buttons"] = sorted(a.dream.snap.buttons)
    checks["rules"] = [r.describe() for r in a.rules]
    post(pygame.event.Event(pygame.KEYUP, key=pygame.K_p, mod=0, unicode="p", scancode=0))
    post(pygame.event.Event(pygame.KEYUP, key=pygame.K_e, mod=0, unicode="e", scancode=0))
    post(pygame.event.Event(pygame.KEYUP, key=pygame.K_k, mod=0, unicode="k", scancode=0))
    time.sleep(0.4)
    post(pygame.event.Event(pygame.KEYUP, key=pygame.K_w, mod=0, unicode="w", scancode=0))
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r", scancode=0))  # open chat
    post(pygame.event.Event(pygame.TEXTINPUT, text="make it night"))
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r", scancode=0))  # submit
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F1, mod=0, unicode="", scancode=0))
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r", scancode=0))
    post(pygame.event.Event(pygame.TEXTINPUT, text="/save castle"))
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r", scancode=0))
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r", scancode=0))
    post(pygame.event.Event(pygame.TEXTINPUT, text="take me to a desert city"))
    post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r", scancode=0))
    time.sleep(0.2)
    enter = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r", scancode=0)
    for line in ("make a world from this", "put this in front of me", "use this exact picture as my world",
                 "G places this", None):  # a dropped picture opens chat; the line decides what it is for
        post(pygame.event.Event(pygame.DROPFILE, file=str(tmp / "red cut-out.png")))
        time.sleep(0.15)
        checks.setdefault("chat_opened", []).append(a.chat_open)
        if line is None:  # Backspace on an empty line drops the picture; the next line is ordinary
            post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE, mod=0, unicode="", scancode=0))
            line = "make it rain"
        post(pygame.event.Event(pygame.TEXTINPUT, text=line))
        post(enter)
        time.sleep(0.15)
    post(pygame.event.Event(pygame.DROPFILE, file=str(tmp / "notes.txt")))
    time.sleep(1.0)
    # commands in plain words; a key back to its usual meaning; a command the painter's model read
    for line in ("E means interact again", "restart this world", "unbind T", "what are my lasting instructions"):
        post(enter)
        post(pygame.event.Event(pygame.TEXTINPUT, text=line))
        post(enter)
    a.dream.ui_commands.put(("undo", "go back one change please"))
    time.sleep(0.4)
    checks["rules_before_reset"] = list(a.rules)
    post(enter)
    post(pygame.event.Event(pygame.TEXTINPUT, text="/reset"))
    post(enter)
    time.sleep(0.4)
    post(pygame.event.Event(pygame.QUIT))


threading.Thread(target=script, daemon=True).start()
t0 = time.perf_counter()
a.run()
d = a.dream
print("ran %.1fs, frames shown %d, shown_fps %.1f" % (time.perf_counter() - t0, a.presenter.version, a.shown_fps))
print("requests:", d.requests)
print("flying:", a.controls.flying, "last snap buttons:", sorted(d.snap.buttons), "mouse:", d.snap.mouse)
asked = [(c, a[:2]) for c, a in d.requests if c == "imagine"]
assert ("imagine", ("make it night", "auto")) in asked, d.requests
assert ("imagine", ("take me to a desert city", "auto")) in asked, d.requests
assert ("save", ("castle",)) in d.requests, d.requests
for text, want in [("switzerland", "world"), ("tokyo at night", "world"), ("snowy pine forest", "world"),
                   ("night", "edit"), ("make it night", "edit"), ("a red door ahead", "edit"),
                   ("more trees", "edit"), ("take me to a desert city", "world"), ("green blob", "edit"),
                   ("a street in paris", "world"), ("dragon", "edit"), ("new york at dusk", "world"),
                   ("a medieval castle on a cliff", "world"), ("make the sky look like mars", "edit")]:
    assert route(text) == want, (text, route(text), want)
assert a.present_via == "ctypes", a.present_via
print("checks:", checks)
assert checks["flying"], "holding P with 'while I hold P I fly' should fly"
assert 0x57 in checks["buttons"] and 0x4B in checks["buttons"], "W and K must reach the dream"
assert 0x45 not in checks["buttons"] and 0x50 not in checks["buttons"], "ruled keys E/P must not reach the dream"
assert checks["rules"] == ["E: spawn a green orb where you look", "hold P: fly", "T: spawn a tree where you look"], \
    checks["rules"]
said = [t for _, t, _ in a.log_lines]
assert any("T no longer opens chat" in t for t in said), said
assert any("opens chat in Oneiro" in t for t in said), "Enter is the chat key: refused"
spawn = [r for r in d.requests if r[0] == "imagine" and "green orb" in r[1][0]]
assert spawn and spawn[0][1][1:3] == ("edit", "look"), d.requests
assert not any(r[0] == "imagine" and "tree" in r[1][0] for r in d.requests), "T was never pressed"
a.controls.enabled = True
a.controls.release_all()
a.controls.mouse_button(1, True)
a.controls.mouse_button(6, True)
for k in (pygame.K_F5, pygame.K_KP5, pygame.K_TAB, pygame.K_LEFTBRACKET, pygame.K_9):
    a.controls.key_down(k)
got = a.controls.snapshot().buttons
assert got == {0x01, 0x05, 0x74, 0x65, 0x09, 0xDB, 0x39}, sorted(got)
a.controls.release_all()
assert a.presenter.version > 10, "frames should be shown"

# dropped pictures: copied to REFS, the chat line decides edit / world / exact / key rule
assert checks["chat_opened"] == [True] * 5, checks["chat_opened"]
pics = {r[1][0]: r[1][1:] for r in d.requests if r[0] == "imagine" and len(r[1]) > 3}
refs = sorted(app_mod.REFS.glob("*.jpg"))
assert len(refs) == 1 and refs[0].name.startswith("red-cut-out-"), refs
ref = str(refs[0])
assert pics["make a world from this"] == ("world", "view", ref), pics
assert pics["put this in front of me"] == ("edit", "view", ref), pics
assert pics["use this exact picture as my world"] == ("seed", "view", ref), pics
assert pics["make it rain"] == ("auto", "view", None), pics
before = checks["rules_before_reset"]
g = [r for r in before if r.image]
assert len(g) == 1 and g[0].image == ref and g[0].action == "spawn", [r.to_dict() for r in before]
# "E means interact again" and "unbind T" gave E and T back; P and G keep their rules
assert sorted(r.key for r in before) == ["g", "p"], [r.describe() for r in before]
assert ("reset", ()) in d.requests, "restart this world: back to its start"
assert ("undo", ()) in d.requests, "a command read by the painter's model runs"
assert any("[you, every world]" in t for t in said) and any("[this world]" in t for t in said), said[-12:]
# /reset: everything - rules, lasting instructions, pending pictures (epoch) - but not saved places
assert ("reset_all", ()) in d.requests and a.rules == [] and s.persist == [] and d.epoch == 1, \
    (a.rules, s.persist, d.epoch)
assert a.attached is None, a.attached
assert any("Can't use notes.txt" in t for _, t, _ in a.log_lines), a.log_lines[-5:]
shutil.rmtree(tmp, ignore_errors=True)

# colour order: a red frame in the dream's output format must show red
red = np.zeros((540, 960, 4), np.uint8)
red[..., 0] = 255
red[..., 3] = 255
assert a.dream.out_format == "RGBA", a.dream.out_format
a.presenter.show_now(red)
a.ren.clear()
a.draw_frame(a.presenter.pick(time.perf_counter()), 960, 540)
a.ren.present()
px = a.ren.to_surface().get_at((100, 100))
assert px.r > 200 and px.b < 50, f"colour order wrong: {px}"
print("SMOKE OK")
