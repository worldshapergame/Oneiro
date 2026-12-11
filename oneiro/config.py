"""Oneiro settings.

Defaults live here; `oneiro.json` in the project root overrides any of them.
The file is written with the defaults on first run so every knob is visible.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
MODELS = ROOT / "models"
SETTINGS_FILE = ROOT / "oneiro.json"

# Dream model tiers -> local folder under models/ (config.yaml + model.safetensors)
MODEL_TIERS = {
    "360p": "Waypoint-1.5-1B-360P",
    "720p": "Waypoint-1.5-1B",
}
NATIVE_SIZE = {"360p": (360, 640), "720p": (720, 1280)}  # (H, W) the model reads and writes

# What the player presses (pygame key names). The model always receives the
# canonical buttons it was trained on; see controls.py for the translation.
DEFAULT_KEYS = {
    "forward": "w",
    "back": "s",
    "left": "a",
    "right": "d",
    "jump": "space",        # jump; rises while flying
    "crouch": "left shift",  # crouch; sinks while flying
    "sprint": "left ctrl",
    "interact": "e",         # open doors, pick up, use
    "chat": "return",
    "chat_alt": "t",
}


@dataclass
class Settings:
    model: str = "360p"               # "360p" | "720p"
    quant: str | None = "intw8a8"     # None | "intw8a8" | "fp8w8a8"
    fullscreen: bool = True           # borderless, desktop size
    window: list[int] = field(default_factory=lambda: [960, 540])
    mouse_sensitivity: float = 1.8    # raw mouse counts x this = model look input
    sharpen: float = 0.35             # post-upscale sharpening, 0 = off
    max_buffered_frames: int = 8      # display jitter buffer; lower = less latency
    show_hud: bool = True
    mouse_buttons: bool = True        # mouse clicks reach the dream (left = fire: it draws a gun)
    seed_image: str | None = None     # start from this picture; else a random one from seeds/
    start_world: str | None = (       # with no picture: paint this place first (None = dream from nothing)
        "a quiet mountain village at golden hour, cobblestone street, wooden houses with open doors")
    keys: dict = field(default_factory=lambda: dict(DEFAULT_KEYS))
    rules: list = field(default_factory=list)  # key rules typed in chat (rules.py), e.g. "E spawns a green orb"
    hold_seconds: float = 0.25        # a key held longer is a hold (its hold rule); let go sooner, a tap
    double_seconds: float = 0.3       # a second press within this is a double tap
    # chat changes (imagine.py): klein paints on its own thread while the world keeps moving
    imagine_size: str = "dream"       # "dream" = the dream's own size (fast) | "large" = 1024x576 (sharper, slower)
    imagine_steps: int = 4            # klein steps per picture (it is distilled for 4)
    imagine_text_tokens: int = 512    # prompt length klein reads (it was trained with 512)
    imagine_preload: bool = True      # load klein in the background at start when the card has room
    inject_frames: int = 4            # an edit enters the dream's memory as this many frames; 0 = restart instead
    dream_stream_priority: bool = True  # the dream's GPU work goes first while klein paints
    fade_s: float = 0.35              # a picture put into the dream blends in over this long instead of popping in
    # standing instructions: /persist realistic -> every picture follows them, the view is repainted now and then.
    # scope "player" (crosshair, body, what they hold) comes along to new worlds; "world" stays with its world
    persist: list = field(default_factory=list)  # [{"text": "realistic", "meaning": "...", "scope": "world"}]
    restyle_every_s: float = 20.0     # repaint the view to follow them at most this often; 0 = new pictures only
    restyle_idle_s: float = 1.5       # ...and only once the player has rested this long (no key held, mouse still)
    restyle_fade_s: float = 1.2       # a repaint blends in slowly: it should hardly be noticed
    persist_frames: int = 2           # frames a restyle puts into the dream's memory (gentler than an edit)
    persist_interpret: bool = True    # klein's text model spells out vague instructions ("make everything cool")

    @property
    def native_size(self) -> tuple[int, int]:
        return NATIVE_SIZE[self.model]

    @property
    def model_dir(self) -> Path:
        return MODELS / MODEL_TIERS[self.model]


def load_settings() -> Settings:
    s = Settings()
    if SETTINGS_FILE.exists():
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        names = {f.name for f in fields(Settings)}
        for k, v in data.items():
            if k == "keys" and isinstance(v, dict):
                s.keys.update(v)
            elif k in names:
                setattr(s, k, v)
    else:
        save_settings(s)
    if s.model not in MODEL_TIERS:
        raise SystemExit(f"oneiro.json: model must be one of {sorted(MODEL_TIERS)}, got {s.model!r}")
    return s


def save_settings(s: Settings) -> None:
    SETTINGS_FILE.write_text(json.dumps(asdict(s), indent=2) + "\n", encoding="utf-8")
