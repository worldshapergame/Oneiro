"""Which GPU kernels does a dream step run, and are they tensor-core kernels?

python tests/tensorcore_check.py [--model 360p] [--quant intw8a8]

Profiles 5 generation steps and groups kernel time by what the kernel names say.
Tensor-core families: cuBLAS nvjet/xmma/tensorop GEMMs, CUTLASS, Triton matmul
templates (tl.dot), gemlite int8 GEMMs, flex-attention, cuDNN implicit-GEMM convs.
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402
from world_engine import CtrlInput, WorldEngine  # noqa: E402

from oneiro.config import MODEL_TIERS, MODELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="360p")
ap.add_argument("--quant", default=None)
a = ap.parse_args()

GROUPS = [
    ("tensor core: cuBLAS GEMM", r"nvjet|xmma|tensorop|s16816|hmma|imma|wgmma|sm\d+_.*gemm|cublas.*gemm"),
    ("tensor core: CUTLASS / scaled_mm", r"cutlass|scaled_mm|fp8|f8f6f4"),
    ("tensor core: Triton matmul (tl.dot)", r"triton_tem|gemlite|_mm_|matmul|gemm"),
    ("tensor core: attention", r"flex_attention|flash|fmha|attention"),
    ("tensor core: cuDNN conv", r"implicit|conv|fprop|cudnn"),
    ("CUDA cores: elementwise / norms / copies", r"."),
]

eng = WorldEngine(str(MODELS / MODEL_TIERS[a.model]), quant=a.quant, device="cuda")
eng.reset()
for _ in range(3):
    eng.gen_frame(ctrl=CtrlInput())
torch.cuda.synchronize()

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(5):
        eng.gen_frame(ctrl=CtrlInput(button={87}))
    torch.cuda.synchronize()

kern = [(e.key, e.device_time_total) for e in prof.key_averages() if e.device_time_total > 0]
total = sum(t for _, t in kern)
by_group, examples = defaultdict(float), defaultdict(list)
for name, t in kern:
    for g, pat in GROUPS:
        if re.search(pat, name, re.I):
            by_group[g] += t
            examples[g].append((t, name))
            break
print(f"{torch.cuda.get_device_name()}  model={a.model} quant={a.quant}  GPU kernel time {total / 5 / 1000:.1f} ms/step")
for g, _ in GROUPS:
    if by_group[g]:
        print(f"{100 * by_group[g] / total:5.1f}%  {g}")
        for t, n in sorted(examples[g], reverse=True)[:3]:
            print(f"         {100 * t / total:5.1f}%  {n[:110]}")
