"""CPU check of the dream thread's bookkeeping, with a fake engine and no GPU: python tests/dream_cpu_check.py

Lasting instructions per world (a new place keeps only the player's own; /undo brings the old world's
back; a saved place keeps its own and gets them back on /go), /reset of everything, requests dropped
by their epoch, the fade from the old view into a new picture, and held() parking the dream.
"""
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the GPU: the player may be playing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from oneiro import dream as dm  # noqa: E402
from oneiro.config import Settings  # noqa: E402
from oneiro.imagine import Job  # noqa: E402


class FakeEngine:
    class vae:  # noqa: N801 - mirrors eng.vae.reset()
        @staticmethod
        def reset():
            pass

    def __init__(self):
        self.state = {"kv": torch.zeros(3)}
        self.appended = 0

    def reset(self):
        pass

    def append_frame(self, frames):
        self.appended += 1

    def get_state(self):
        return {"kv": self.state["kv"].clone()}

    def load_state(self, st):
        self.state = st


class Presenter:
    version = 0
    shown = None

    def show_now(self, frame):
        self.shown = frame


class CpuTorch:
    """torch, with the two CUDA calls the dream thread makes turned into CPU no-ops."""

    def __getattr__(self, name):
        return getattr(torch, name)

    class cuda:  # noqa: N801
        @staticmethod
        def current_stream():
            return type("S", (), {"synchronize": lambda self: None})()

        @staticmethod
        def mem_get_info():
            return 8 * 2**30, 16 * 2**30


tmp = Path(tempfile.mkdtemp(prefix="oneiro-dream-"))
dm.ANCHORS = tmp / "anchors"  # never write the player's saved places
s = Settings()
d = dm.DreamEngine(s, controls=None, presenter=Presenter())
d._torch, d._F, d.eng = CpuTorch(), torch.nn.functional, FakeEngine()
d.H, d.W = 36, 64
d.out_size = (36, 64)
d._load_seed = lambda src: torch.full((4, d.H, d.W, 3), 7, dtype=torch.uint8)
d.last_frames = torch.zeros((4, d.H, d.W, 3), dtype=torch.uint8)


def notes() -> list[str]:
    out = []
    while not d.notices.empty():
        out.append(d.notices.get_nowait())
    return out


HEART = {"text": "make my crosshair a heart", "meaning": None, "scope": "player"}
REAL = {"text": "realistic", "meaning": "", "scope": "world"}
pic = np.zeros((d.H, d.W, 3), np.uint8)

# ---- a new place keeps only the player's own lasting instructions; /undo brings the rest back ------
s.persist = [dict(REAL), dict(HEART)]
job = Job("take me to rome", "world")
job.world, job.pictures = d.world_version, d.picture_version
d._imagine_sent = 1
d._cmd_apply_picture(job, pic, 1.0)
said = notes()
assert s.persist == [HEART], s.persist
assert any("Stays with the old world: realistic" in n and "Came along: make my crosshair a heart" in n for n in said), said
assert d.settings_changed and d._imagine_done == 1 and d._fade is not None, "faded in, counted as done"
d.settings_changed = False
d._cmd_undo()
assert s.persist == [REAL, HEART] and d.settings_changed and "Undone." in notes(), s.persist
# an edit (not a new place) keeps everything
d._fade = None
s.persist = [dict(REAL), dict(HEART)]
job = Job("make it night", "edit")
job.world, job.pictures = d.world_version, d.picture_version
d._cmd_apply_picture(job, pic, 1.0)
assert s.persist == [REAL, HEART], s.persist
print("lasting per world OK")

# ---- a saved place keeps its own; /go brings them back beside the player's own ---------------------
d.last_frames, d._seed = None, None  # no frames to store: the CPU stand-in has nothing to show
s.persist = [dict(REAL), dict(HEART)]
d._cmd_save("Villa")
assert (dm.ANCHORS / "villa.360p.pt").exists()
s.persist = [dict(HEART), {"text": "always night", "meaning": None, "scope": "world"}]  # elsewhere now
d._cmd_load("villa")
assert [p["text"] for p in s.persist] == ["make my crosshair a heart", "realistic"], s.persist
assert "Returned to 'villa'." in notes()
print("saved places OK")

# ---- requests from before a /reset are dropped ------------------------------------------------------
d.epoch, d._imagine_sent, d._imagine_done = 2, 2, 0
d._cmd_imagine("make it night", "edit", "view", None, 1)
assert d._imagine_done == 1 and d.imaginer is None, "dropped before reaching the painter"
old = Job("make it rain", "edit")
old.epoch = 1
done = threading.Event()
d._cmd_apply_picture(old, pic, 1.0, done)
assert d._imagine_done == 2 and done.is_set() and not d.imagine_pending(), "a stale picture is not put in"
print("epoch OK")

# ---- /reset: the launch's first place, nothing to undo, no fade, the painter told to stop -----------
cancelled = []
d.imaginer = type("I", (), {"cancel": lambda self: cancelled.append(1)})()
d._launch_seed = torch.full((4, d.H, d.W, 3), 9, dtype=torch.uint8)
d._start_seed = lambda paint=True: None
d._undo, d._fade = ("state", None, []), ("old", 0.0, 1.0)
v = d.world_version
d._cmd_reset_all()
assert d._undo is None and d._fade is None and d._seed is d._launch_seed and cancelled == [1]
assert d.world_version == v + 1 and d.presenter.shown is not None
d.imaginer = None
print("reset all OK")

# ---- the fade: from the old view to the new frames over fade seconds -------------------------------
d.last_frames = torch.zeros((4, d.H, d.W, 3), dtype=torch.uint8)
assert d._start_fade(0.2)
new = torch.full((4, d.H, d.W, 3), 200, dtype=torch.uint8)
first = d._faded(new)
assert first.dtype == torch.uint8 and first[0].float().mean() < 20 and first[3].float().mean() > first[0].float().mean()
time.sleep(0.25)
last = d._faded(new)
assert (last == new).all() and d._fade is None, "the fade ends on the dream's own frames"
assert not d._start_fade(0.0), "no fade asked"
print("fade OK")


# ---- held(): another thread parks the dream between steps ------------------------------------------
class Loop(dm.DreamEngine):
    """The parking part of DreamEngine._loop, around a fake step."""

    def run(self):
        self.n = 0
        while not getattr(self, "stop", False):
            if self._hold:
                self._parked.set()
                time.sleep(0.005)
                continue
            self.n += 1
            time.sleep(0.002)


lp = Loop(s, controls=None, presenter=Presenter())
lp.start()
time.sleep(0.05)
with lp.held("loading something"):
    assert lp.busy == "loading something" and lp._parked.is_set()
    n0 = lp.n
    time.sleep(0.05)
    assert lp.n == n0, "no step while held"
time.sleep(0.05)
assert lp.n > n0 and lp.busy is None, "steps again after"
lp.stop = True
print("held OK")

shutil.rmtree(tmp, ignore_errors=True)
print("DREAM CPU OK")
