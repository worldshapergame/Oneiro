"""Headless dream benchmark: python -m oneiro.bench --model 360p [--quant intw8a8] [--seed PICTURE]

Walks forward, turns, walks again; prints ms per 4-frame step and saves a
contact sheet of what the model dreamed to work/bench/.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np

from .config import MODEL_TIERS, MODELS, NATIVE_SIZE, WORK


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="360p", choices=sorted(MODEL_TIERS))
    ap.add_argument("--quant", default="none", choices=["none", "intw8a8", "fp8w8a8"])
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seed", help="picture to start from (default: empty context)")
    a = ap.parse_args()

    import torch
    from PIL import Image
    from world_engine import CtrlInput, WorldEngine

    from .dream import fit_16x9

    quant = None if a.quant == "none" else a.quant
    H, W = NATIVE_SIZE[a.model]
    t0 = time.perf_counter()
    eng = WorldEngine(str(MODELS / MODEL_TIERS[a.model]), quant=quant, device="cuda")
    t_load = time.perf_counter() - t0
    eng.reset()
    if a.seed:
        arr = np.asarray(fit_16x9(Image.open(a.seed), H, W), dtype=np.uint8)
        eng.append_frame(torch.from_numpy(arr).cuda().unsqueeze(0).expand(4, -1, -1, -1).contiguous())
    t1 = time.perf_counter()
    for _ in range(3):
        eng.gen_frame(ctrl=CtrlInput())
    torch.cuda.synchronize()
    t_warm = time.perf_counter() - t1

    times, sheet = [], []
    for i in range(a.steps):
        phase = (i // 30) % 4  # walk, turn right, walk, look around
        buttons = {87} if phase in (0, 2) else set()
        mouse = (12.0, 0.0) if phase == 1 else ((-6.0, 2.0) if phase == 3 else (0.0, 0.0))
        t = time.perf_counter()
        f = eng.gen_frame(ctrl=CtrlInput(button=buttons, mouse=mouse))
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        if i % 15 == 14:
            sheet.append(f[-1].cpu().numpy())

    ms = np.array(times[5:]) * 1000
    med = float(np.median(ms))
    res = {
        "when": datetime.now().isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(),
        "model": a.model, "quant": a.quant, "seed": bool(a.seed),
        "load_s": round(t_load, 1), "warmup_s": round(t_warm, 1),
        "ms_per_step_median": round(med, 2), "ms_p90": round(float(np.percentile(ms, 90)), 2),
        "fps": round(4000 / med, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    out = WORK / "bench"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bench.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(res) + "\n")
    cols = 4
    rows = (len(sheet) + cols - 1) // cols
    canvas = np.zeros((rows * H, cols * W, 3), np.uint8)
    for k, fr in enumerate(sheet):
        r, c = divmod(k, cols)
        canvas[r * H:(r + 1) * H, c * W:(c + 1) * W] = fr
    name = f"{a.model}-{a.quant}-{'seed' if a.seed else 'noseed'}.jpg"
    Image.fromarray(canvas).save(out / name, quality=90)
    print(json.dumps(res))
    print("sheet:", out / name)


if __name__ == "__main__":
    main()
