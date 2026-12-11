"""CPU check of the painter's logic: python tests/imagine_cpu_check.py

No GPU and no models: klein is replaced by a fake. Checks the "what I'm looking at" mask
(localize), still-view detection, standing-instruction prompts, dropped-picture sizing, and the
painter's job flow (apply hand-over, failures, a restyle giving way to the player's change).
"""
import contextlib
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from oneiro import imagine as im  # noqa: E402
from oneiro.config import Settings  # noqa: E402

rng = np.random.default_rng(3)
H, W = 360, 640
ref = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)

# ---- localize: only the patch at the crosshair changes ---------------------------------------
pic = np.clip(ref.astype(np.int16) + rng.integers(-3, 4, ref.shape), 0, 255).astype(np.uint8)  # klein's re-draw noise
pic[150:210, 290:350] = [255, 40, 0]                                                          # the change, at the center
pic[10:60, 10:80] = [0, 255, 0]                                                               # a stray change far away
out = im.localize(ref, pic)
assert (out[180, 320] == [255, 40, 0]).all(), out[180, 320]
assert (out[30, 40] == ref[30, 40]).all(), "a change far from the crosshair must not come through"
assert (out[300:, :] == ref[300:, :]).all(), "the rest of the view must stay exactly as it was"
# the whole view changed (e.g. 'make everything fire'): only the middle comes through
whole = 255 - ref
out = im.localize(ref, whole)
assert (out[180, 320] == whole[180, 320]).all()
assert (out[5, 5] == ref[5, 5]).all() and (out[355, 635] == ref[355, 635]).all()
# nothing changed: the view stays
assert (im.localize(ref, ref) == ref).all()
# off-center change only: a small disk at the crosshair, the far change stays out
only_far = ref.copy()
only_far[10:60, 10:80] = 0
assert (im.localize(ref, only_far)[30, 40] == ref[30, 40]).all()
print("localize OK")

# ---- thumbnails: same view vs a moved view ------------------------------------------------------
tiny = rng.integers(0, 255, (18, 32, 3), dtype=np.uint8)  # a view with big shapes, like a real one
smooth = np.asarray(Image.fromarray(tiny).resize((W, H), Image.Resampling.BICUBIC))
assert im.view_change(im.thumb(smooth), im.thumb(smooth)) == 0
moved = np.roll(smooth, 120, axis=1)
assert im.view_change(im.thumb(smooth), im.thumb(moved)) > im.STILL_DIFF, im.view_change(im.thumb(smooth), im.thumb(moved))
assert im.view_change(None, im.thumb(smooth)) > 1e6
print("thumb OK")

# ---- prompts ----------------------------------------------------------------------------------
st = im.standing_text([{"text": "realistic", "meaning": "photoreal textures, natural light"}, "no people."])
assert st == ("Standing instructions for the whole world, always followed: realistic (photoreal textures, "
              "natural light); no people."), st
assert im.standing_text([]) == "" and im.standing_text([{"text": " ", "meaning": None}]) == ""
e = im.edit_prompt("make it night", st)
assert e.startswith("make it night.") and "except that the whole picture follows" in e and e.endswith("no people."), e
assert im.edit_prompt("make it night").endswith("Keep everything else unchanged."), im.edit_prompt("make it night")
assert "this" in im.edit_prompt("turn this into gold") and "center of the image" in im.edit_prompt("turn this into gold")
w = im.world_prompt("take me to a desert city", st)
assert w.startswith("First-person view at eye level, standing inside a video game world: a desert city.") and st in w, w
assert "image 2" in im.picture_edit_prompt("put this on the table") and "image 1" in im.picture_world_prompt("")
assert st in im.restyle_prompt(st)
assert im.paint_size(360) == (368, 640) and im.paint_size(360, "large") == (576, 1024) and im.paint_size(720) == (720, 1280)
print("prompts OK")

# ---- dropped pictures are bounded --------------------------------------------------------------
big = Image.fromarray(rng.integers(0, 255, (3000, 4000, 3), dtype=np.uint8))
r = im.reference(big, 368 * 640)
assert r.size[0] * r.size[1] <= 368 * 640 and r.size[0] % 16 == 0 and r.size[1] % 16 == 0, r.size
assert abs(r.size[0] / r.size[1] - 4 / 3) < 0.05, r.size
small = Image.fromarray(rng.integers(0, 255, (100, 200, 3), dtype=np.uint8))
assert im.reference(small, 368 * 640).size == (192, 96), im.reference(small, 368 * 640).size
print("reference OK")


# ---- the painter's job flow with a fake klein ---------------------------------------------------
class FakeDream:
    H, W = H, W
    ready, paused = True, False

    def __init__(self):
        self.views = (ref, 0, 0)
        self.requests, self.notes = [], []
        self.imagining, self.settings_changed = None, False
        self.pending = False
        self.epoch, self.ui_commands = 0, queue.Queue()

    def request(self, cmd, *args):
        self.requests.append((cmd, args))
        if cmd == "apply_picture":
            args[-1].set()

    def notice(self, text):
        self.notes.append(text)

    def imagine_pending(self):
        return self.pending

    def klein_guard(self):
        return contextlib.nullcontext()


d = FakeDream()
s = Settings()
painter = im.Imaginer(s)
painter.pipe = object()  # "loaded"
painted = []


def fake_paint(dream, text, kind, ref=None, picture=None, **kw):
    painted.append((text, kind, None if ref is None else ref.shape, picture))
    if text == "boom":
        raise RuntimeError("klein fell over")
    out = ref.copy() if ref is not None else np.zeros((368, 640, 3), np.uint8)
    out[150:210, 290:350] = [255, 40, 0]
    if kind == "restyle":
        painter._cancel = True  # the player asked for something meanwhile
    return Image.fromarray(out)


painter.paint = fake_paint
job = im.Job("a red box", "edit", "look")
painter._do(d, job)
cmd, args = d.requests[-1]
assert cmd == "apply_picture" and args[0] is job and args[1].shape == (H, W, 3), (cmd, args[:1])
assert (args[1][300:, :] == ref[300:, :]).all(), "a 'look' edit keeps the rest of the view exactly"
assert job.world == 0 and job.pictures == 0 and d.imagining is None
painter._do(d, im.Job("boom", "edit"))
assert d.requests[-1][0] == "imagine_failed" and "klein fell over" in d.requests[-1][1][1], d.requests[-1]
n = len(d.requests)
painter._do(d, im.Job("restyle", "restyle", user=False))
assert len(d.requests) == n, "a restyle the player interrupted must not be put in"
painter._do(d, im.Job("a castle", "world", picture="x.png"))
assert painted[-1] == ("a castle", "world", None, "x.png"), painted[-1]
print("painter flow OK")

# ---- restyles wait for a still view and for their interval ----------------------------------------
s.persist = [{"text": "realistic", "meaning": ""}]
s.restyle_every_s = 0.2
painter._restyle_t = 0.0
d.views = (smooth, 0, 0)
assert painter._restyle_job(d) is None, "first look: no earlier view to compare"
time.sleep(0.05)
j = painter._restyle_job(d)
assert j is not None and j.kind == "restyle" and not j.user, j
assert painter._restyle_job(d) is None, "not again before the interval"
painter._restyled = im.thumb(smooth)
time.sleep(0.25)
assert painter._restyle_job(d) is None and painter._restyle_job(d) is None, "this view was restyled already"
d.views = (moved, 0, 0)
assert painter._restyle_job(d) is None, "the view is moving"
time.sleep(0.05)
assert painter._restyle_job(d) is not None, "held still on a new view: restyle"
d.pending = True
painter._restyle_t = 0.0
assert painter._restyle_job(d) is None, "the player's change goes first"
print("restyle timing OK")

# ---- submit: the player's change cancels a running restyle ----------------------------------------
painter._job = im.Job("restyle", "restyle", user=False)
painter._cancel = False
painter.submit(im.Job("make it night", "edit"))
assert painter._cancel and painter.jobs.qsize() == 1
assert isinstance(threading.Event(), type(threading.Event()))
painter._job, painter._cancel = None, False
while not painter.jobs.empty():
    painter.jobs.get_nowait()
print("submit OK")

# ---- /reset drops what was asked before it -------------------------------------------------------
d.pending = False
d.epoch = 1
n_paint = len(painted)
old = im.Job("make it night", "edit")  # epoch 0: asked before the reset
painter._do(d, old)
assert len(painted) == n_paint and d.requests[-1] == ("imagine_dropped", (old,)), d.requests[-1]
d.epoch = 0
print("reset drop OK")

# ---- chat lines the language model sorts (faked: its answers are given) ----------------------------
answers = {"make my crosshair a heart": ("mine", None), "realistic": ("always", None),
           "stop the realism": ("stop", 2), "undo my last change pls": ("game", None),
           "take me to rome": ("world", None), "a greek temple": ("edit", None),
           "everything is candy": ("always", None), "my hands glow": ("mine", None)}
painter.decide = lambda text, persist, words=None: answers[text]
painter._game_command = lambda text: "undo"
s.persist = []
j = im.Job("make my crosshair a heart", "auto")
painter._do(d, j)
assert s.persist == [{"text": "make my crosshair a heart", "meaning": None, "scope": "player"}], s.persist
assert j.kind == "edit" and j.persist_before == [] and d.settings_changed and "every world" in d.notes[-1], d.notes
painter._do(d, im.Job("realistic", "auto"))
assert s.persist[-1]["scope"] == "world" and "this world" in d.notes[-1], (s.persist, d.notes[-1])
assert [p["text"] for p in im.carried(s.persist)] == ["make my crosshair a heart"], "only the player's own comes along"
painter._do(d, im.Job("stop the realism", "auto"))
assert [p["text"] for p in s.persist] == ["make my crosshair a heart"] and "No longer: realistic" in d.notes[-1]
j = im.Job("undo my last change pls", "auto")
painter._do(d, j)
assert d.ui_commands.get_nowait() == ("undo", "undo my last change pls"), "a command in words goes to the app"
assert d.requests[-1] == ("imagine_dropped", (j,)), d.requests[-1]
painter._do(d, im.Job("take me to rome", "auto"))
assert painted[-1][:2] == ("take me to rome", "world"), painted[-1]
# /persist: a look or rule lasts; a thing is placed once (lasting, it flashed into every repaint)
painter._do(d, im.Job("a greek temple", "persist"))
assert all(p["text"] != "a greek temple" for p in s.persist) and "placed once" in d.notes[-1], d.notes[-1]
assert painted[-1][:2] == ("a greek temple", "edit"), painted[-1]
painter._do(d, im.Job("everything is candy", "persist"))
assert s.persist[-1] == {"text": "everything is candy", "meaning": None, "scope": "world"}, s.persist
painter._do(d, im.Job("Everything is candy", "persist"))
assert "Already lasting" in d.notes[-1], d.notes[-1]
print("sorting OK")

# ---- old lasting instructions are settled once: the player's, this world's, or a thing -------------
s.persist = [{"text": "a greek temple", "meaning": "white marble columns"}, "my hands glow",
             {"text": "realistic", "meaning": "", "scope": "world"}]
assert painter._settle(d) and [im.persist_text(p) for p in s.persist] == ["my hands glow", "realistic"], s.persist
assert "no longer repainted" in d.notes[-1], d.notes[-1]
assert painter._settle(d) and s.persist[0] == {"text": "my hands glow", "meaning": None, "scope": "player"}
assert not painter._settle(d), "all settled"
painter.interpret = lambda text: "a soft blue glow around both hands"
assert painter._interpret_new(d) and s.persist[0]["meaning"] == "a soft blue glow around both hands"
assert not painter._interpret_new(d), "'' means tried already"
for item, want in [({"text": "make my crosshair a heart"}, "player"), ({"text": "my world is candy"}, "world"),
                   ("I hold a sword", "player"), ({"text": "realistic"}, "world"),
                   ({"text": "make my crosshair a heart", "scope": "world"}, "world")]:
    assert im.scope_of(item) == want, (item, im.scope_of(item), want)
print("settle OK")

# ---- idle work waits for the player to rest ---------------------------------------------------------
class Rest:
    def __init__(self, t):
        self.t = t

    def idle_seconds(self, now=None):
        return self.t


s.persist.append({"text": "no people", "meaning": None, "scope": "world"})
painter.interpret = lambda text: "empty streets"
d.controls = Rest(0.2)
assert painter._idle(d) is None and s.persist[-1]["meaning"] is None, "the player is moving: wait"
d.controls = Rest(5.0)
assert painter._idle(d) is None and s.persist[-1]["meaning"] == "empty streets", "resting: spell it out"
print("idle OK")

# ---- the one-word answers must start with different tokens (else _pick refuses) ------------------
if (im.BASE / "tokenizer").exists():
    import torch
    from transformers import AutoTokenizer

    class Pipe:
        tokenizer = AutoTokenizer.from_pretrained(str(im.BASE / "tokenizer"))

    p2 = im.Imaginer(s)
    p2.pipe = Pipe()
    for words in (["edit", "world", "always", "mine", "game", "stop"], [w for w, _, _ in im.GAME_COMMANDS],
                  [str(i) for i in range(1, 10)]):
        p2._pick(torch.zeros(len(Pipe.tokenizer)), words)
    print("answer words OK")
else:
    print("answer words: no tokenizer on disk, skipped")
print("IMAGINE CPU OK")
