"""CPU check: torch_settings_kept puts back process-wide torch settings that foreign code
(the picture model) changed, and says which. A changed one makes the dream recompile."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneiro.dream import _torch_settings, torch_settings_kept  # noqa: E402

torch.set_float32_matmul_precision("medium")  # what world_engine sets at import
before = {}
for name, get, _ in _torch_settings(torch):
    before[name] = get()
print("guarded:", before)

seen = []
handler = logging.Handler()
handler.emit = lambda rec: seen.append(rec.getMessage())
logging.getLogger("oneiro.dream").addHandler(handler)

with torch_settings_kept(torch, "test"):
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")

after = {name: get() for name, get, _ in _torch_settings(torch)}
assert after == before, (before, after)
assert len(seen) == 3, seen
for m in seen:
    print(" ", m)

seen.clear()
with torch_settings_kept(torch, "test"):
    pass
assert not seen, seen
print("GUARD OK")
