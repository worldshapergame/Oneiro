"""Download the dream model weights into models/ (python -m oneiro.fetch [360p 720p])."""
from __future__ import annotations

import sys

from .config import MODEL_TIERS, MODELS


def main() -> None:
    from huggingface_hub import hf_hub_download

    tiers = sys.argv[1:] or list(MODEL_TIERS)
    for tier in tiers:
        repo = MODEL_TIERS[tier]
        dest = MODELS / repo
        for name in ("config.yaml", "model.safetensors"):
            if (dest / name).exists():
                continue
            print(f"downloading Overworld/{repo}/{name} ...", flush=True)
            hf_hub_download(f"Overworld/{repo}", name, local_dir=dest)
    print("models ready:", ", ".join(tiers))


if __name__ == "__main__":
    main()
