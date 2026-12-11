"""fp4 vs int8 vs bf16 on Waypoint-1.5's own weights and layer shapes, without FlashInfer.

world_engine's `nvfp4` needs FlashInfer, which has no Windows build. Two fp4 routes need
nothing new:
  fp4-gemlite  gemlite A4W4_NVFP_dynamic (Triton tl.dot_scaled), the library Oneiro's int8 uses
  fp4-torch    torch._scaled_mm with NVFP4 operands (cuBLASLt); activations quantized by torch
               ops that torch.compile fuses
Every layer type is timed inside a CUDA graph over many distinct real weight matrices (so the
32 MB L2 cache can't hold them), then summed with the layer counts of one 4-frame step:
24 blocks x 5 passes (4 denoising steps + 1 pass that stores the clean frame).

    .venv/Scripts/python tests/fp4_check.py [--tokens 128 512]
Writes a line per run to work/bench/fp4_check.jsonl. Needs the GPU to itself (~5 GB VRAM).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # gemlite_config.json (int8 autotune from the benches) lives here
WEIGHTS = ROOT / "models" / "Waypoint-1.5-1B-360P" / "model.safetensors"

# (in, out, weight-name suffixes, layers per pass on all tokens, layers per pass on 1 row)
# Counted from the checkpoint: q/out_proj in 24 blocks, fc1_x/fc2 of ctrl_mlpfusion in 8;
# the 6 cond_proj per block and fc1_c act on one conditioning row.
LAYER_TYPES = [
    (2048, 2048, ("q_proj.weight", "out_proj.weight", "cond_proj.0.weight"), 64, 152),
    (2048, 1024, ("k_proj.weight", "v_proj.weight"), 48, 0),
    (2048, 8192, ("dit_mlp.fc1.weight",), 24, 0),
    (8192, 2048, ("dit_mlp.fc2.weight",), 24, 2),
]
PASSES = 5

# ---- NVFP4 through torch._scaled_mm ---------------------------------------------------------
F4_MAX, F8_MAX = 6.0, 448.0
EDGES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # midpoints of e2m1 magnitudes 0 .5 1 1.5 2 3 4 6
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def nvfp4_quantize(x2d: torch.Tensor, global_scale):
    """(R, K) -> (codes packed 2 per byte as uint8 (R, K/2), block scales e4m3 (R, K/16)).
    x ~= e2m1(code) * block_scale * global_scale; one scale per 16 values along K."""
    R, K = x2d.shape
    xb = x2d.float().view(R, K // 16, 16)
    bs = (xb.abs().amax(-1, keepdim=True) / (F4_MAX * global_scale)).clamp(max=F8_MAX)
    bs = bs.to(torch.float8_e4m3fn)
    d = bs.float() * global_scale
    q = xb / torch.where(d > 0, d, torch.ones_like(d))
    a = q.abs()
    mag = (a > EDGES[0]).to(torch.uint8)
    for e in EDGES[1:]:
        mag = mag + (a > e).to(torch.uint8)
    code = (mag | ((q < 0).to(torch.uint8) << 3)).view(R, K)
    return code[:, 0::2] | (code[:, 1::2] << 4), bs.view(R, K // 16)


def swizzle_scales(bs: torch.Tensor) -> torch.Tensor:
    """(R, K/16) e4m3 -> cuBLAS block-scaling layout (128x4 tiles), flat."""
    R, C = bs.shape
    Rp, Cp = -(-R // 128) * 128, -(-C // 4) * 4
    u = bs.view(torch.uint8)
    if (Rp, Cp) != (R, C):
        u = F.pad(u, (0, Cp - C, 0, Rp - R))
    u = u.view(Rp // 128, 128, Cp // 4, 4).permute(0, 2, 1, 3).reshape(-1, 4, 32, 4).transpose(1, 2)
    return u.reshape(-1).view(torch.float8_e4m3fn)


def nvfp4_dequantize(packed: torch.Tensor, bs: torch.Tensor, global_scale) -> torch.Tensor:
    R = packed.shape[0]
    codes = torch.stack([packed & 15, packed >> 4], -1).view(R, -1).long()
    v = E2M1.to(packed.device)[codes]
    return (v.view(R, -1, 16) * bs.float().unsqueeze(-1) * global_scale).view(R, -1)


@torch.compile(dynamic=False)
def _quant_act(x2d: torch.Tensor):
    q, s = nvfp4_quantize(x2d, 1.0)  # activations: block scales alone carry the range
    return q, swizzle_scales(s)


class TorchNVFP4Linear(nn.Module):
    def __init__(self, w: torch.Tensor):
        super().__init__()
        self.out_features = w.shape[0]
        self.w_global = (w.float().abs().amax() / (F8_MAX * F4_MAX)).clamp_min(1e-12)
        q, s = nvfp4_quantize(w, self.w_global)
        self.w_packed, self.w_bs = q, s  # kept for the dequantized reference
        self.w_t = q.view(torch.float4_e2m1fn_x2).t()  # (K/2, N), column-major
        self.w_s = swizzle_scales(s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        q, s = _quant_act(x2)
        y = torch._scaled_mm(q.view(torch.float4_e2m1fn_x2), self.w_t, s, self.w_s, out_dtype=torch.bfloat16)
        return (y * self.w_global).reshape(*x.shape[:-1], self.out_features)


# ---- harness --------------------------------------------------------------------------------
def load_weights(suffixes, k_in, n_out, limit=48):
    from safetensors import safe_open
    out = []
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        for name in f.keys():
            if name.startswith("transformer.blocks.") and name.endswith(suffixes):
                t = f.get_tensor(name)
                if tuple(t.shape) == (n_out, k_in):
                    out.append(t.to("cuda", torch.bfloat16))
                if len(out) >= limit:
                    break
    return out


def as_linear(w: torch.Tensor) -> nn.Linear:
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.copy_(w)
    return lin


def make(method: str, w: torch.Tensor):
    if method == "bf16":
        return as_linear(w)
    if method == "int8":
        from gemlite.helper import A8W8_INT8_dynamic
        return A8W8_INT8_dynamic(device="cuda", dtype=torch.bfloat16).from_linear(as_linear(w))
    if method == "fp4-gemlite":
        from gemlite.helper import A4W4_NVFP_dynamic
        return A4W4_NVFP_dynamic(device="cuda", dtype=torch.bfloat16).from_linear(as_linear(w))
    if method == "fp4-torch":
        return TorchNVFP4Linear(w)
    raise ValueError(method)


def time_layers(layers, x, reps=15):
    """Median microseconds per layer call; all layers replayed in one CUDA graph."""
    with torch.no_grad():
        for _ in range(2):
            for lay in layers:
                lay(x)
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for lay in layers:
                lay(x)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for lay in layers:
                lay(x)
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / len(layers))
    return statistics.median(ts)


def activations(m: int, k: int, gen) -> torch.Tensor:
    x = torch.randn(m, k, device="cuda", generator=gen)
    hot = torch.randperm(k, device="cuda", generator=gen)[: max(1, k // 100)]
    x[:, hot] *= 20.0  # transformer activations have a few loud channels
    return x.to(torch.bfloat16)


def rel_err(y: torch.Tensor, ref: torch.Tensor) -> float:
    return ((y.float() - ref).norm() / ref.norm()).item()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[128, 512], help="128 = 360p, 512 = 720p")
    p.add_argument("--methods", nargs="+", default=["bf16", "int8", "fp4-gemlite", "fp4-torch"])
    a = p.parse_args()
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())

    import gemlite
    if Path("gemlite_config.json").exists():
        gemlite.load_config("gemlite_config.json")
    gemlite.set_autotune("default")

    gen = torch.Generator("cuda").manual_seed(0)
    ms = sorted({1, *a.tokens})
    us = {m: {n: {} for n in ms} for m in a.methods}   # method -> M -> (k, n) -> microseconds
    err = {m: {} for m in a.methods}
    broken = {}
    for k_in, n_out, suffixes, _, _ in LAYER_TYPES:
        ws = load_weights(suffixes, k_in, n_out)
        print(f"\n{k_in}->{n_out}: {len(ws)} real weight matrices")
        x_err = activations(128, k_in, gen)
        ref = x_err.float() @ ws[0].float().t()
        for method in a.methods:
            if method in broken:
                continue
            t0 = time.perf_counter()
            try:
                layers = [make(method, w) for w in ws]
                with torch.no_grad():
                    err[method][f"{k_in}->{n_out}"] = rel_err(layers[0](x_err), ref)
                    if method == "fp4-torch":  # the cuBLAS product must match its own dequantized operands
                        lay = layers[0]
                        xq, xs = nvfp4_quantize(x_err, 1.0)
                        exact = nvfp4_dequantize(xq, xs, 1.0) @ nvfp4_dequantize(lay.w_packed, lay.w_bs, lay.w_global).t()
                        e = rel_err(lay(x_err), exact)
                        assert e < 0.02, f"fp4-torch GEMM disagrees with its own operands: {e:.3f}"
                for m in ms:
                    us[method][m][(k_in, n_out)] = time_layers(layers, activations(m, k_in, gen))
            except Exception as e:  # noqa: BLE001 - report and keep testing the other routes
                broken[method] = f"{type(e).__name__}: {str(e)[:300]}"
                print(f"  {method:12s} FAILED {broken[method]}")
                continue
            finally:
                layers = None
                torch.cuda.empty_cache()
            row = "  ".join(f"M={m}: {us[method][m][(k_in, n_out)]:7.1f} us" for m in ms)
            print(f"  {method:12s} err {err[method][f'{k_in}->{n_out}']:.4f}  {row}  ({time.perf_counter() - t0:.0f}s)")
        del ws
        torch.cuda.empty_cache()

    print("\nmatrix-multiply time per 4-frame step (24 blocks x 5 passes):")
    result = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpu": torch.cuda.get_device_name(),
              "torch": torch.__version__, "broken": broken, "err": err, "step_ms": {}}
    for tokens in a.tokens:
        for method in a.methods:
            if method in broken:
                continue
            tot = sum(us[method][tokens][(k, n)] * on_tokens + us[method][1][(k, n)] * on_cond
                      for k, n, _, on_tokens, on_cond in LAYER_TYPES) * PASSES / 1000
            result["step_ms"].setdefault(str(tokens), {})[method] = round(tot, 2)
            print(f"  {tokens:4d} tokens  {method:12s} {tot:7.2f} ms")
    for method, why in broken.items():
        print(f"  {method}: not usable here - {why}")
    out = ROOT / "work" / "bench" / "fp4_check.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
