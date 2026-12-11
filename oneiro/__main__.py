"""python -m oneiro [--model 360p|720p] [--quant intw8a8|fp8w8a8] [--windowed] [--seed PICTURE]"""
from __future__ import annotations

import argparse
import logging
import os
import sys

# transformers otherwise downloads and runs RMSNorm kernels from the Hugging Face hub when the
# text encoder first runs: a network call and remote code at play time, for no visible gain.
os.environ.setdefault("USE_HUB_KERNELS", "0")

from .config import WORK, load_settings  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(prog="oneiro", description="Oneiro - walk inside a dream")
    p.add_argument("--model", choices=["360p", "720p"])
    p.add_argument("--quant", choices=["none", "intw8a8", "fp8w8a8"])
    p.add_argument("--windowed", action="store_true")
    p.add_argument("--seed", help="start the world from this picture")
    p.add_argument("--autopilot", type=float, default=0.0, metavar="SECONDS",
                   help="self-test: scripted walk + chat changes, screenshots to work/shots, then quit")
    a = p.parse_args()

    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(WORK / "logs" / "oneiro.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    s = load_settings()
    if a.model:
        s.model = a.model
    if a.quant:
        s.quant = None if a.quant == "none" else a.quant
    if a.windowed:
        s.fullscreen = False
    if a.seed:
        s.seed_image = a.seed

    from .app import App
    App(s, autopilot=a.autopilot).run()


if __name__ == "__main__":
    main()
