"""Imagination: chat text -> a picture the dream continues from.

The dream model (Waypoint-1.5) takes no text; it continues whatever it sees. So a chat request
becomes a picture: FLUX.2 [klein] 4B either edits the current view ("make it night", "put a red
door ahead") or paints a brand-new place ("take me to a desert city"). A picture the player dropped
on the window rides along as a second reference ("put this in front of me", "a world from this").

klein runs on its own thread ("painter") and CUDA stream while the dream keeps moving. The dream's
stream has the higher priority (dream.py), so the world stays smooth and klein gets the rest of
the card. A finished picture goes back to the dream thread (`DreamEngine._cmd_apply_picture`):
edits blend into the dream's memory without a restart, new places restart it.

Standing instructions (`/persist realistic`) go into every picture klein makes, and while there
are any, the painter repaints the view now and then (only while the player rests) so the dream keeps
following them. Each belongs to the player ("make my crosshair a heart": it comes along to every new
world) or to the world it was said in ("realistic", "always night": it stays there). A thing ("a greek
temple") is never lasting: painted into every repaint, it flashed into every view. It is placed once.

Same model files as Overworld's Biome client: Q8 GGUF transformer (~4.3 GB) + 4-bit text
encoder (~2.6 GB), 4 steps.
"""
from __future__ import annotations

import contextlib
import logging
import queue
import random
import re
import sys
import threading
import time
import traceback
from collections import OrderedDict, deque
from datetime import datetime

import numpy as np

from .config import MODELS, WORK

log = logging.getLogger("oneiro.imagine")

BASE = MODELS / "FLUX.2-klein-4B"
GGUF = MODELS / "FLUX.2-klein-4B-GGUF" / "flux-2-klein-4b-Q8_0.gguf"
TE_4BIT = MODELS / "FLUX.2-klein-4B-te-nf4"   # made on first load; loads ~3x faster afterwards
DREAMS = WORK / "dreams"                       # every picture a chat request produced
STEPS = 4
PRELOAD_FREE_GB = 6.5   # klein holds ~5.5 GB: preload only when the card has that plus room to paint
EMBED_CACHE = 12        # prompt encodings kept on the GPU (~8 MB each at 512 tokens)
KEEP_PICTURES = 200     # newest chat pictures kept in work/dreams (start pictures are never pruned)
STILL_DIFF = 8.0        # mean change of an 18x32 thumbnail (0..255) under which two views are "the same"

_DEICTIC = re.compile(r"\b(this|that|these|those|it|here|there|in front of me|ahead)\b", re.I)

# klein's text encoder (Qwen3-4B) reads each chat line and picks one of these words (one forward
# pass, ~0.2 s, no generation): the player never needs a command for a lasting instruction
SORT_SYSTEM = "You sort chat lines from a player inside a first-person dream world. Reply with one word."
SORT_USER = """Lasting instructions now:
{listing}

Words:
edit = change what is in view now, once: "make it night", "add a red door", "a greek temple", "turn this into gold", \
"more trees".
world = go to another place, world or game: "take me to Paris", "underwater", "a desert city", "doom 2016", \
"inside a volcano".
always = from now on, for good, in this world: how the whole world looks or works ("realistic", "make everything \
cool", "no people", "everything is candy", "always night").
mine = from now on, for good, about the player themself, kept in every world: their crosshair, HUD, screen, hands, \
arms, body, player model, what they hold or wear ("make my crosshair a heart", "my hands are on fire", "I hold a \
sword", "I'm a robot").
stop = end one of the lasting instructions listed above ("stop the realism", "remove my crosshair", "put the sword \
away").
game = a request to the game program itself, not to the world: save or load a place, undo, reset, pause, help, \
screenshot, HUD, fullscreen, mouse sensitivity, key bindings, quit.

Line: "{line}"
Word:"""
WHICH_USER = """Lasting instructions:
{listing}

The line "{line}" ends one of them. Reply with its number."""
# a line sorted as 'game': which of Oneiro's commands (app.App.command names), by the same one-word pick.
# The answer words must start with different tokens ('screenshot' and 'sensitivity' both begin with 's').
GAME_COMMANDS = [("undo", "undo", "undo the last change"), ("reset", "reset", "reset everything to the very start"),
                 ("restart", "restart", "go back to the start of this world"),
                 ("save", "save", "save this place under a name"), ("load", "load", "go back to a saved place"),
                 ("places", "places", "list the saved places"), ("rules", "rules", "list the key bindings"),
                 ("unbind", "unbind", "give a key its usual meaning back, remove key bindings"),
                 ("pause", "pause", "pause or resume the game"), ("help", "help", "show help and controls"),
                 ("snapshot", "screenshot", "take a screenshot"), ("hud", "hud", "hide or show the HUD"),
                 ("fullscreen", "fullscreen", "fullscreen or windowed"),
                 ("mouse", "sens", "mouse sensitivity, faster or slower"), ("quit", "quit", "quit the game"),
                 ("lasting", "persist", "list the lasting instructions")]
GAME_USER = """The player typed: "{line}"
It is one of these game commands:
{listing}
Reply with the command's name."""


def persist_text(p) -> str:
    return (p.get("text", "") if isinstance(p, dict) else str(p)).strip()


def scope_of(p) -> str:
    """'player': the player's own (crosshair, body, what they hold) - it comes along to every new world.
    'world': it stays with the world it was said in. Undecided ones (said before Oneiro asked) go by
    word rules until the painter's language model settles them."""
    s = p.get("scope") if isinstance(p, dict) else None
    if s in ("player", "world"):
        return s
    from .route import player_bound
    return "player" if player_bound(persist_text(p)) else "world"


def carried(persist) -> list:
    """The lasting instructions that come along to a new world."""
    return [p for p in persist or () if scope_of(p) == "player"]


# ---- prompts ---------------------------------------------------------------------------------
def standing_text(persist) -> str:
    """Settings.persist -> one sentence for klein. Items are {"text", "meaning"} dicts or strings."""
    items = []
    for p in persist or ():
        text, meaning = (p.get("text", ""), p.get("meaning")) if isinstance(p, dict) else (str(p), None)
        text = text.strip().rstrip(".")
        if text:
            items.append(f"{text} ({meaning.strip().rstrip('.')})" if meaning else text)
    return ("Standing instructions for the whole world, always followed: " + "; ".join(items) + ".") if items else ""


def _keep_rest(standing: str, what: str = "everything else") -> str:
    return (f"Keep {what} unchanged" +
            (", except that the whole picture follows the standing instructions. " + standing if standing else "."))


def edit_prompt(text: str, standing: str = "") -> str:
    p = text.strip().rstrip(".")
    if _DEICTIC.search(p):
        p += ". 'This', 'that' and 'it' mean what is at the center of the image, where the player is looking"
    return (f"{p}. This is a first-person view inside a video game world. "
            "Apply the change naturally, matching the scene's lighting and perspective. " + _keep_rest(standing))


def picture_edit_prompt(text: str, standing: str = "") -> str:
    """Edit with the player's dropped picture as image 2."""
    p = text.strip().rstrip(".") or "Put this where I'm looking"
    return (f"{p}. Image 1 is the player's first-person view inside a video game world. Image 2 is a picture the "
            "player gave as reference: 'this', 'that' and 'it' mean what image 2 shows. Change image 1: put what "
            "image 2 shows where the player is looking, at the center, unless the player says where, at a natural "
            "size, matching image 1's lighting and perspective. " + _keep_rest(standing, "everything else in image 1"))


def world_prompt(text: str, standing: str = "") -> str:
    p = re.sub(r"^(take me to|go to|teleport( me)? to|travel to|transport me to|bring me to|put me in|"
               r"i want to be (in|at|on)|let'?s go to|new world:?|dream (of|about)|a new world:?)\s*", "", text.strip(),
               flags=re.I).rstrip(".")
    s = (f"First-person view at eye level, standing inside a video game world: {p}. "
         "Wide field of view, rich detailed environment, coherent perspective, natural light, "
         "explorable space ahead, no text, no HUD, no people looking at the camera.")
    return s + (" " + standing if standing else "")


def picture_world_prompt(text: str, standing: str = "") -> str:
    """A new place made from the player's dropped picture (image 1)."""
    p = text.strip().rstrip(".")
    s = ("First-person view at eye level, standing inside the place shown in image 1, as a video game world"
         + (f" (the player said: {p})" if p else "") + ". Keep its look, objects, colors and mood. Wide field "
         "of view, coherent perspective, explorable space ahead, no text, no HUD.")
    return s + (" " + standing if standing else "")


def restyle_prompt(standing: str) -> str:
    return (f"Make the whole picture follow these instructions. {standing} Keep the same place, layout, objects, "
            "camera position and perspective. This is a first-person view inside a video game world.")


def paint_size(dream_h: int, which: str = "dream") -> tuple[int, int]:
    """(h, w) klein paints at. 'dream' = the dream's own size (fast; 368 = 360 rounded up to klein's
    multiple of 16), 'large' = 1024x576 for the 360p dream (sharper, ~2.5x slower)."""
    if dream_h > 360:
        return 720, 1280
    return (576, 1024) if which == "large" else (368, 640)


# ---- pictures as arrays (CPU only, checked by tests/imagine_cpu_check.py) -----------------------
def native(img, h: int, w: int) -> np.ndarray:
    """klein's picture -> HxWx3 uint8 at the dream's size. A plain resize, not a crop: the reference
    view was stretched the same way, so the two stay pixel-aligned."""
    from PIL import Image
    return np.asarray(img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)


def reference(src, area: int):
    """A dropped picture (path or PIL) -> RGB PIL of at most `area` pixels: klein reads every
    reference picture at its own size, and a 12-megapixel photo would cost as much as 13 paints."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(src) if not isinstance(src, Image.Image) else src).convert("RGB")
    w, h = img.size
    k = min(1.0, (area / max(w * h, 1)) ** 0.5)
    w, h = max(16, int(w * k) // 16 * 16), max(16, int(h * k) // 16 * 16)
    return img.resize((w, h), Image.Resampling.LANCZOS) if (w, h) != img.size else img


def thumb(frame) -> np.ndarray | None:
    """HxWx3 frame -> 18x32 grey thumbnail (block means) to tell whether the view changed."""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    by, bx = h // 18, w // 32
    return frame[:18 * by, :32 * bx].reshape(18, by, 32, bx, -1).mean(axis=(1, 3, 4))


def view_change(a, b) -> float:
    return float(np.abs(a - b).mean()) if a is not None and b is not None else 1e9


def localize(ref: np.ndarray, pic: np.ndarray, grid=(45, 80), max_share=0.45) -> np.ndarray:
    """Keep klein's change only on what the crosshair points at; the rest of the view stays exactly
    as it was. ref and pic are HxWx3 uint8 of the same size. Changed cells are the ones well above
    the picture-wide change (klein redraws everything a little); the change is the connected patch of
    them at, or nearest to, the center. A patch covering most of the view is cut to a disk around
    the center: 'what I'm looking at' is never the whole view."""
    from PIL import Image
    H, W = ref.shape[:2]
    gh, gw = grid
    ch, cw = H // gh, W // gw
    a = ref[:gh * ch, :gw * cw].astype(np.int16)
    b = pic[:gh * ch, :gw * cw].astype(np.int16)
    d = np.abs(a - b).max(axis=2).reshape(gh, ch, gw, cw).mean(axis=(1, 3))
    base = float(np.median(d))
    spread = float(np.median(np.abs(d - base))) + 1.0
    hot = d > max(base + 4.0 * spread, base + 10.0)
    cy, cx = gh // 2, gw // 2
    yy, xx = np.mgrid[0:gh, 0:gw]
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    region = np.zeros_like(hot)
    ys, xs = np.nonzero(hot & (dist2 <= (gw * 0.25) ** 2))
    if len(ys):
        i = int(np.argmin(dist2[ys, xs]))
        region = _flood(hot, int(ys[i]), int(xs[i]))
    if not region.any():                       # nothing changed near the crosshair: a small disk there
        region = dist2 <= (gw * 0.12) ** 2
    elif region.mean() > max_share:           # the whole view changed: keep the middle of it
        region &= dist2 <= (gw * 0.3) ** 2
    region = _dilate(region, 2)
    m = Image.fromarray((region * 255).astype(np.uint8)).resize((gw * 4, gh * 4), Image.Resampling.BILINEAR)
    m = np.asarray(m.resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)[..., None] / 255.0
    out = ref.astype(np.float32) * (1.0 - m) + pic.astype(np.float32) * m
    return out.round().astype(np.uint8)


def _flood(hot: np.ndarray, y: int, x: int) -> np.ndarray:
    seen = np.zeros_like(hot)
    seen[y, x] = True
    todo = deque([(y, x)])
    gh, gw = hot.shape
    while todo:
        y, x = todo.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < gh and 0 <= nx < gw and hot[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                todo.append((ny, nx))
    return seen


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    p = np.pad(m, r)
    out = np.zeros_like(m)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
    return out


# ---- model code ---------------------------------------------------------------------------------
def preimport() -> None:
    """Import klein's classes without loading weights (~2 s). transformers and diffusers register
    ~107 output types with torch's pytree registry on import; done before the dream compiles, the
    registry no longer changes under it (see dream.PytreeFreeze)."""
    import importlib
    import json
    index = BASE / "model_index.json"
    if not index.exists():
        return
    t0 = time.perf_counter()
    try:
        wanted = [("diffusers", n) for n in ("Flux2KleinPipeline", "Flux2Transformer2DModel",
                                             "GGUFQuantizationConfig")]
        wanted += [("transformers", n) for n in ("AutoModelForCausalLM", "BitsAndBytesConfig")]
        wanted += [tuple(spec) for spec in json.loads(index.read_text(encoding="utf-8")).values()
                   if isinstance(spec, list) and len(spec) == 2 and spec[0] in ("diffusers", "transformers")]
        for lib, name in wanted:  # attribute access runs the lazy module imports
            getattr(importlib.import_module(lib), name)
    except Exception:  # noqa: BLE001 - klein then loads (and registers) later; PytreeFreeze copes
        log.warning("could not import the picture model's code ahead", exc_info=True)
        return
    log.info("picture model code imported in %.1fs", time.perf_counter() - t0)


@contextlib.contextmanager
def share_gil():
    """While klein's Python runs beside the dream, hand the GIL over every 1 ms instead of 5: the
    dream thread and the display wait for it between their GPU calls."""
    old = sys.getswitchinterval()
    sys.setswitchinterval(min(old, 0.001))
    try:
        yield
    finally:
        sys.setswitchinterval(old)


class Job:
    """One picture to make. kind: 'edit' (the current view), 'world' (a new place), 'restyle' (the
    current view, made to follow the standing instructions) or 'auto' (a chat line: the language
    model decides, and keeps or ends lasting instructions on the way). user: the player asked for
    it (counted in DreamEngine.imagine_pending, told in chat, undoable). picture: path of a picture
    the player dropped in as reference."""

    def __init__(self, text: str, kind: str, target: str = "view", user: bool = True, picture: str | None = None):
        self.text, self.kind, self.target, self.user, self.picture = text, kind, target, user, picture
        self.asked = time.perf_counter()
        self.epoch = 0             # DreamEngine.epoch when asked: a /reset since drops the job
        self.persist_before = None  # the lasting instructions before this line changed them (for /undo)
        self.world = self.pictures = -1   # the dream's versions when the painter took the view
        self.ref_thumb = None

    def __repr__(self) -> str:
        extra = (" look" if self.target == "look" else "") + (" +picture" if self.picture else "")
        return f"Job({self.kind} {self.text!r}{extra})"


class Imaginer:
    def __init__(self, settings):
        self.s = settings
        self.pipe = None
        self.last_seconds = 0.0
        self.jobs: queue.Queue = queue.Queue()
        self.thread: threading.Thread | None = None
        self._embeds: OrderedDict = OrderedDict()
        self._job: Job | None = None
        self._cancel = False
        self._restyle_t = 0.0
        self._restyled = None          # thumbnail of the view last restyled
        self._still = (None, 0.0)      # (thumbnail, time) of the previous idle look at the view
        self._saved = 0

    def available(self) -> bool:
        return GGUF.exists() and (BASE / "text_encoder").exists()

    # ---- loading --------------------------------------------------------------------------------
    def _load(self, dream, quiet: bool = False) -> None:
        """Load klein. The dream waits between steps meanwhile (DreamEngine.held): the loaders switch
        torch's process-wide default dtype to bf16 for seconds, and a dream step during that recompiled
        every graph - then torch's compiler put bf16 back after the load had restored float32, and the
        world ran at 8 fps for minutes."""
        held = getattr(dream, "held", None)
        with (held("Waking the picture model...") if held else contextlib.nullcontext()):
            with dream.klein_guard():
                self._load_now(dream, quiet)

    def _load_now(self, dream, quiet: bool) -> None:
        import torch
        from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, GGUFQuantizationConfig
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        t0 = time.perf_counter()
        if not quiet:
            dream.notice("Waking the imagination model (first time takes a minute or two)...")
        transformer = Flux2Transformer2DModel.from_single_file(
            str(GGUF), config=str(BASE), subfolder="transformer",
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16)
        if (TE_4BIT / "config.json").exists():
            text_encoder = AutoModelForCausalLM.from_pretrained(TE_4BIT, torch_dtype=torch.bfloat16, device_map="cuda")
        else:
            text_encoder = AutoModelForCausalLM.from_pretrained(
                BASE, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="cuda",
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16))
            try:
                text_encoder.save_pretrained(TE_4BIT)
            except Exception:  # noqa: BLE001 - the cache is only a speed-up
                log.warning("could not save 4-bit text encoder", exc_info=True)
        pipe = Flux2KleinPipeline.from_pretrained(str(BASE), transformer=transformer, text_encoder=text_encoder,
                                                  torch_dtype=torch.bfloat16)
        pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        log.info("imagination loaded in %.1fs%s, VRAM now %.2f GB", time.perf_counter() - t0,
                 " in the background" if quiet else "", torch.cuda.memory_allocated() / 2**30)

    def _preload(self, dream) -> None:
        import torch
        if self.pipe is not None or not getattr(self.s, "imagine_preload", True):
            return
        free = torch.cuda.mem_get_info()[0] / 2**30
        if free < PRELOAD_FREE_GB:
            log.info("picture model not preloaded: %.1f GB VRAM free, wants %.1f; the first change loads it",
                     free, PRELOAD_FREE_GB)
            return
        try:
            with share_gil(), dream.klein_guard():
                self._load(dream, quiet=True)
        except Exception:  # noqa: BLE001 - the first change tries again
            log.error("background load of the picture model failed\n%s", traceback.format_exc())
            self.pipe = None
            torch.cuda.empty_cache()

    # ---- painting -------------------------------------------------------------------------------
    def _tokens(self) -> int:
        return int(getattr(self.s, "imagine_text_tokens", 512) or 512)

    def _encode(self, prompt: str):
        """Prompt -> klein's text encoding, cached: rules and restyles repeat the same prompts."""
        import torch
        key = (prompt, self._tokens())
        hit = self._embeds.get(key)
        if hit is not None:
            self._embeds.move_to_end(key)
            return hit
        with torch.no_grad():
            embeds, _ = self.pipe.encode_prompt(prompt=prompt, device="cuda", max_sequence_length=self._tokens())
        self._embeds[key] = embeds
        while len(self._embeds) > EMBED_CACHE:
            self._embeds.popitem(last=False)
        return embeds

    def _step_end(self, pipe, i, t, kwargs):
        if self._cancel:
            pipe._interrupt = True  # diffusers skips the remaining steps
        return kwargs

    def paint(self, dream, text: str, kind: str, ref=None, size=None, standing: str | None = None,
              picture=None):
        """Make the picture for a request: 'edit' or 'restyle' the view `ref` (HxWx3 uint8; default
        the dream's last frame), or a new 'world'. `picture` (path or PIL): the player's dropped
        reference. Returns a PIL image at the paint size."""
        import torch
        from PIL import Image

        if self.pipe is None:
            self._load(dream)
        gh, gw = size or paint_size(dream.H, getattr(self.s, "imagine_size", "dream"))
        if standing is None:  # a new world: only the player's own lasting instructions come along
            persist = getattr(self.s, "persist", None)
            standing = standing_text(carried(persist) if kind == "world" else persist)
        if kind != "world" and ref is None and getattr(dream, "last_frames", None) is not None:
            ref = dream.last_frames[-1].cpu().numpy()
        if kind != "world" and ref is None:
            kind = "world"  # nothing seen yet: a place is all there is to paint
        refs = [reference(picture, gh * gw)] if picture is not None else []
        if kind == "restyle":
            prompt = restyle_prompt(standing or "Keep it as it is.")
        elif kind == "edit":
            prompt = (picture_edit_prompt if refs else edit_prompt)(text, standing)
        else:
            prompt = (picture_world_prompt if refs else world_prompt)(text, standing)
        if kind != "world":
            refs.insert(0, Image.fromarray(np.ascontiguousarray(ref[..., :3])).resize((gw, gh),
                                                                                     Image.Resampling.BICUBIC))
        steps = max(1, int(getattr(self.s, "imagine_steps", STEPS) or STEPS))
        gen = torch.Generator("cuda").manual_seed(random.randrange(2**31))
        t0 = time.perf_counter()
        kw = dict(prompt_embeds=self._encode(prompt), height=gh, width=gw, num_inference_steps=steps,
                  generator=gen, max_sequence_length=self._tokens(), callback_on_step_end=self._step_end)
        if refs:
            kw["image"] = refs if len(refs) > 1 else refs[0]
        img = self.pipe(**kw).images[0]
        self.last_seconds = time.perf_counter() - t0
        log.info("%s in %.1fs (%dx%d, %d steps, %d reference pictures): %s", kind, self.last_seconds, gw, gh,
                 steps, len(refs), prompt)
        if kind != "restyle":
            self._keep(img, kind, text)
        return img

    def _keep(self, img, kind: str, text: str) -> None:
        """Save the picture in work/dreams; only the newest KEEP_PICTURES chat pictures stay."""
        DREAMS.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "dream"
        img.save(DREAMS / f"{datetime.now():%Y%m%d-%H%M%S}-{kind}-{slug}.jpg", quality=92)
        self._saved += 1
        if self._saved % 20 == 0:
            old = sorted(p for p in DREAMS.glob("2*.jpg") if re.match(r"\d{8}-\d{6}-(edit|world)-", p.name))
            for p in old[:-KEEP_PICTURES]:
                p.unlink(missing_ok=True)

    # ---- the painter thread ---------------------------------------------------------------------
    def start(self, dream) -> None:
        if self.thread is None:
            self.thread = threading.Thread(target=self._work, args=(dream,), daemon=True, name="painter")
            self.thread.start()

    def alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def submit(self, job: Job) -> None:
        if job.user and self._job is not None and not self._job.user:
            self._cancel = True  # a restyle in progress gives way to the player's change
        self.jobs.put(job)

    def cancel(self) -> None:
        """/reset: stop the picture being made (queued ones are dropped by their epoch)."""
        if self._job is not None:
            self._cancel = True

    def _work(self, dream) -> None:
        import torch
        try:
            stream = torch.cuda.Stream()  # default priority: below the dream's stream
            with torch.cuda.stream(stream):
                self._preload(dream)
                while True:
                    try:
                        job = self.jobs.get(timeout=0.25)
                    except queue.Empty:
                        job = self._idle(dream)
                        if job is None:
                            continue
                    self._do(dream, job)
        except Exception:  # noqa: BLE001 - imagine requests then stop finishing; the reason is here
            log.error("painter thread stopped\n%s", traceback.format_exc())

    def _idle(self, dream) -> Job | None:
        """Between the player's requests, and only while they rest (each costs the dream frames): settle
        old lasting instructions, spell out a new one, or repaint the view to follow them."""
        if self.pipe is None or not dream.ready or dream.paused or dream.imagine_pending():
            return None
        controls = getattr(dream, "controls", None)
        rest = float(getattr(self.s, "restyle_idle_s", 1.5) or 0)
        if controls is not None and hasattr(controls, "idle_seconds") and controls.idle_seconds() < rest:
            return None
        with share_gil(), dream.klein_guard():
            if self._settle(dream) or self._interpret_new(dream):
                return None
        return self._restyle_job(dream)

    def _restyle_job(self, dream) -> Job | None:
        """While standing instructions exist, repaint the view at most every restyle_every_s seconds
        (counted from the last picture of any kind), once the player holds the view still (a picture of
        where they looked seconds ago would yank a moving camera back)."""
        every = float(getattr(self.s, "restyle_every_s", 0) or 0)
        if not getattr(self.s, "persist", None) or every <= 0 or self.pipe is None:
            return None
        if not dream.ready or dream.paused or dream.imagine_pending():
            return None
        now = time.perf_counter()
        view = dream.views[0] if dream.views else None
        th = thumb(view)
        prev, t_prev = self._still
        self._still = (th, now)
        if now - self._restyle_t < every or now - t_prev > 1.0 or view_change(th, prev) > STILL_DIFF:
            return None
        if view_change(th, self._restyled) < STILL_DIFF / 2:
            return None  # this view was restyled already and still is
        self._restyle_t = now
        job = Job("restyle", "restyle", user=False)
        job.epoch = getattr(dream, "epoch", 0)
        return job

    def _drop(self, dream, job: Job) -> None:
        """A job that ends without a picture: the player's requests are counted as done."""
        if job.user:
            dream.request("imagine_dropped", job)

    def _do(self, dream, job: Job) -> None:
        import torch
        self._job, self._cancel = job, False
        if job.epoch != getattr(dream, "epoch", 0):  # asked before a /reset
            self._job = None
            self._drop(dream, job)
            return
        if job.user:
            dream.imagining = job.text + ("" if self.pipe is not None else " (waking the picture model)")
        try:
            with share_gil(), dream.klein_guard():
                if self.pipe is None:
                    self._load(dream)
                if job.kind == "auto":
                    job.kind = self._sort(dream, job)
                elif job.kind == "persist":
                    job.kind = self._persist(dream, job)
                if job.kind == "game":  # one of Oneiro's own commands, in words the word rules missed
                    dream.ui_commands.put((self._game_command(job.text), job.text))
                    self._drop(dream, job)
                    return
                if job.epoch != getattr(dream, "epoch", 0):
                    self._drop(dream, job)
                    return
                ref = None
                view, job.world, job.pictures = dream.views if dream.views else (None, -1, -1)
                if job.kind in ("edit", "restyle"):
                    if view is None:
                        raise RuntimeError("nothing on screen to change yet")
                    ref = view
                    job.ref_thumb = thumb(view)
                img = self.paint(dream, job.text, job.kind, ref=ref, picture=job.picture)
            if self._cancel:
                log.info("%r dropped: %s", job, "a /reset" if job.epoch != getattr(dream, "epoch", 0)
                         else "the player asked for a change")
                self._drop(dream, job)
                return
            pic = native(img, dream.H, dream.W)
            if job.target == "look" and ref is not None:
                pic = localize(ref, pic)
            if job.kind == "restyle":
                self._restyled = thumb(pic)
            done = threading.Event()
            dream.request("apply_picture", job, pic, self.last_seconds, done)
            done.wait(5.0)  # the next job must start from the view with this picture in it
            if job.user:
                self._restyle_t = time.perf_counter()  # no repaint right after the player's own change
        except Exception as e:  # noqa: BLE001 - reported in chat, the painter carries on
            log.error("%r failed\n%s", job, traceback.format_exc())
            oom = isinstance(e, torch.cuda.OutOfMemoryError)
            if oom:
                torch.cuda.empty_cache()
            if job.user:
                dream.request("imagine_failed", job, "not enough video memory" if oom else f"{type(e).__name__}: {e}")
        finally:
            self._job = None
            if job.user:
                dream.imagining = None

    # ---- reading chat lines ---------------------------------------------------------------------
    def _next_word_logits(self, user: str, system: str = SORT_SYSTEM):
        import torch
        tok, lm = self.pipe.tokenizer, self.pipe.text_encoder
        chat = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(chat, return_tensors="pt").to(lm.device)
        with torch.no_grad():
            return lm(**ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    def _pick(self, logits, words: list[str]) -> str:
        import torch
        firsts = [self.pipe.tokenizer.encode(w, add_special_tokens=False)[0] for w in words]
        if len(set(firsts)) != len(firsts):
            raise RuntimeError(f"answers share a first token: {words}")
        return words[int(torch.argmax(logits[firsts]))]

    def decide(self, text: str, persist, words: list[str] | None = None) -> tuple[str, int | None]:
        """Chat line -> ('edit' | 'world' | 'always' | 'mine' | 'game' | 'stop', number of the lasting
        instruction a 'stop' ends). The language model scores the answer words after one read of the
        line. `words`: only these answers."""
        listing = "\n".join(f"{i}. {persist_text(p)}" for i, p in enumerate(persist, 1)) or "(none)"
        words = words or (["edit", "world", "always", "mine", "game"] + (["stop"] if persist else []))
        word = self._pick(self._next_word_logits(SORT_USER.format(listing=listing, line=text)), words)
        if word != "stop":
            return word, None
        nums = [str(i) for i in range(1, min(len(persist), 9) + 1)]
        return word, int(self._pick(self._next_word_logits(WHICH_USER.format(listing=listing, line=text)), nums))

    def _game_command(self, text: str) -> str:
        """A line sorted as 'game' -> the name of the command it asks for (app.App.command)."""
        listing = "\n".join(f"{w} = {what}" for w, _, what in GAME_COMMANDS)
        try:
            word = self._pick(self._next_word_logits(GAME_USER.format(line=text, listing=listing)),
                              [w for w, _, _ in GAME_COMMANDS])
        except Exception:  # noqa: BLE001
            log.warning("could not read the command in %r", text, exc_info=True)
            return "help"
        log.info("chat %r read as the command %s", text, word)
        return {w: cmd for w, cmd, _ in GAME_COMMANDS}[word]

    def _add_lasting(self, dream, job: Job, persist: list, word: str) -> None:
        scope = "player" if word == "mine" else "world"
        job.persist_before = list(persist)
        self.s.persist = persist + [{"text": job.text, "meaning": None, "scope": scope}]
        dream.settings_changed = True
        where = "in every world" if scope == "player" else "in this world"
        dream.notice(f"From now on, {where}: {job.text}   ('stop ...' ends it)")

    def _sort(self, dream, job: Job) -> str:
        """An 'auto' chat line -> 'edit', 'world' or 'game'. A lasting instruction is kept (and shown in
        this view as an edit); 'stop …' ends one (and the view loses it as an edit)."""
        from .route import lasting, player_bound, route, stopping
        persist = list(getattr(self.s, "persist", None) or [])
        try:
            word, idx = self.decide(job.text, persist)
        except Exception:  # noqa: BLE001 - word rules are the fallback
            log.warning("the language model could not sort %r; word rules decide", job.text, exc_info=True)
            idx = stopping(job.text, persist)
            word = "stop" if idx else (("mine" if player_bound(job.text) else "always") if lasting(job.text)
                                       else route(job.text))
        log.info("chat %r sorted as %s%s", job.text, word, f" #{idx}" if idx else "")
        if job.epoch != getattr(dream, "epoch", 0):
            return "edit"  # a /reset came meanwhile: _do drops the job
        if word in ("always", "mine"):
            self._add_lasting(dream, job, persist, word)
            return "edit"
        if word == "stop" and idx and 1 <= idx <= len(persist):
            job.persist_before = list(persist)
            gone = persist.pop(idx - 1)
            self.s.persist = persist
            dream.settings_changed = True
            dream.notice(f"No longer: {persist_text(gone)}")
            return "edit"
        return word if word in ("world", "game") else "edit"

    def _persist(self, dream, job: Job) -> str:
        """/persist X: a lasting look or rule is kept (this world's, or the player's own in every world);
        a thing ("greek temple") is placed once instead."""
        from .route import player_bound
        persist = list(getattr(self.s, "persist", None) or [])
        if any(persist_text(p).lower() == job.text.strip().lower() for p in persist):
            dream.notice(f"Already lasting: {job.text}")
            return "edit"
        try:
            word, _ = self.decide(job.text, persist, ["always", "mine", "edit"])
        except Exception:  # noqa: BLE001
            log.warning("the language model could not read /persist %r", job.text, exc_info=True)
            word = "mine" if player_bound(job.text) else "always"
        log.info("/persist %r read as %s", job.text, word)
        if job.epoch != getattr(dream, "epoch", 0):
            return "edit"
        if word == "edit":
            dream.notice(f"'{job.text}' is a thing, not a lasting look: placed once. Kept lasting, it was painted "
                         "into every view. World memory (next) will keep things where you put them.")
            return "edit"
        self._add_lasting(dream, job, persist, word)
        return "edit"

    # ---- standing instructions --------------------------------------------------------------------
    def _settle(self, dream) -> bool:
        """Lasting instructions from before Oneiro asked: decide once whether each is the player's own
        (every world), this world's, or a thing. A thing ("greek temple") stops being lasting: painted
        into every repaint, it flashed into the player's view wherever they looked. True if it worked."""
        from .route import player_bound
        persist = list(getattr(self.s, "persist", None) or [])
        todo = [i for i, p in enumerate(persist) if not (isinstance(p, dict) and p.get("scope") in ("player", "world"))]
        if not todo:
            return False
        i = todo[0]
        p = persist[i] if isinstance(persist[i], dict) else {"text": str(persist[i]), "meaning": None}
        text = persist_text(p)
        try:
            word, _ = self.decide(text, [x for j, x in enumerate(persist) if j != i], ["always", "mine", "edit"])
        except Exception:  # noqa: BLE001
            word = "mine" if player_bound(text) else "always"
        log.info("lasting %r settled as %s", text, word)
        if word == "edit" and text:
            del persist[i]
            dream.notice(f"'{text}' is a thing, not a lasting look: it is no longer repainted into every view (that "
                         "made it flash in). World memory (next) will keep things where you put them.")
        else:
            p["scope"] = "player" if word == "mine" else "world"
            persist[i] = p
        self.s.persist = persist
        dream.settings_changed = True
        return True

    def _interpret_new(self, dream) -> bool:
        """Give one new standing instruction its concrete look (kept in oneiro.json). True if it did."""
        if not getattr(self.s, "persist_interpret", True):
            return False
        for p in list(getattr(self.s, "persist", None) or ()):
            if isinstance(p, dict) and p.get("text") and p.get("meaning") is None:
                m = self.interpret(p["text"])
                p["meaning"] = m or ""  # "" = tried: never asked again
                dream.settings_changed = True
                if m:
                    dream.notice(f"Always '{p['text']}' - taken as: {m}")
                return True
        return False

    def interpret(self, text: str) -> str | None:
        """What a standing instruction looks like, in concrete visual words, from klein's own text
        encoder (Qwen3-4B) used as a small language model. Greedy decoding: the same words give the
        same meaning every time, so the world keeps one look. None if it can't."""
        import torch
        if self.pipe is None:
            return None
        tok, lm = self.pipe.tokenizer, self.pipe.text_encoder
        messages = [{"role": "system", "content": "You turn a player's lasting instruction for a first-person "
                     "dream world into what it concretely looks like, for an image editor."},
                    {"role": "user", "content": f"Instruction: \"{text}\"\nReply with one line of at most 20 "
                     "words saying exactly what must always be visible: for a look, its materials, colors, lighting "
                     "and style; for something on the player's screen or body, its shape, color and place. "
                     "No preamble."}]
        try:
            chat = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok(chat, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = lm.generate(**ids, max_new_tokens=32, do_sample=False)  # ~20 words; each token costs frames
            reply = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        except Exception:  # noqa: BLE001 - the player's own words still work
            log.warning("could not interpret %r", text, exc_info=True)
            return None
        line = next((x for x in reply.splitlines() if x.strip()), "").strip().strip("\"'").rstrip(".")
        line = re.sub(r"^(look|meaning|answer|visual look)\s*:\s*", "", line, flags=re.I)
        return line[:160] or None
