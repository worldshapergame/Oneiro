"""GPU check of the imagination model alone: python tests/imagine_check.py

Loads FLUX.2 klein the way Oneiro does, paints a new place, edits it, and
prints load/paint/edit seconds and VRAM. Pictures land in work/dreams/.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from oneiro.config import Settings  # noqa: E402
from oneiro.imagine import Imaginer  # noqa: E402


class FakeDream:
    H, W = 360, 640
    last_frames = None

    def notice(self, text):
        print("notice:", text)


d = FakeDream()
im = Imaginer(Settings())
assert im.available(), "klein files missing"
t = time.perf_counter()
img = im.paint(d, "take me to a lighthouse on a stormy cliff at dusk", "world")
print(f"load+paint {time.perf_counter() - t:.1f}s (paint {im.last_seconds:.1f}s), "
      f"VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
img2 = im.paint(d, "a quiet harbor town at noon", "world")
print(f"second paint {im.last_seconds:.1f}s")
import numpy as np  # noqa: E402
d.last_frames = torch.from_numpy(np.asarray(img2.resize((640, 360)))).cuda()[None]
im.paint(d, "make it night with lanterns glowing", "edit")
print(f"edit {im.last_seconds:.1f}s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
print("IMAGINE OK")
