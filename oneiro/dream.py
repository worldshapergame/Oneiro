"""The dream thread: owns the world model and nothing else touches the GPU graphs.

world_engine compiles CUDA graphs that are bound to the thread that built them,
so every engine call (generate, reset, inject a picture, save/load a place)
runs here, between generation steps, fed through a command queue.

The dream works on its own CUDA stream at high priority. The picture model (imagine.py) paints on
its own thread and a normal-priority stream at the same time, and hands finished pictures back
through the queue (`_cmd_apply_picture`): the world never waits for a picture. It does wait while
klein *loads* (`held`): klein's loaders switch torch's process-wide default dtype, and compiled
graphs guard on it.
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import logging
import queue
import random
import re
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from .config import ROOT, WORK
from .presenter import AHEAD

log = logging.getLogger("oneiro.dream")

SEEDS = ROOT / "seeds"
ANCHORS = WORK / "anchors"
STARTS = WORK / "dreams"  # start_world paintings, reused on later launches
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def fit_16x9(img, h: int, w: int):
    """PIL image -> center-cropped 16:9 RGB at (w, h)."""
    from PIL import Image
    img = img.convert("RGB")
    iw, ih = img.size
    if iw * 9 > ih * 16:          # too wide: crop sides
        cw = ih * 16 // 9
        img = img.crop(((iw - cw) // 2, 0, (iw - cw) // 2 + cw, ih))
    elif iw * 9 < ih * 16:        # too tall: crop top/bottom
        ch = iw * 9 // 16
        img = img.crop((0, (ih - ch) // 2, iw, (ih - ch) // 2 + ch))
    return img.resize((w, h), Image.Resampling.LANCZOS)


def _torch_settings(torch):
    """Process-wide torch settings that compiled graphs are guarded on: if one changes, the
    dream's next steps recompile (the world froze ~36 s after the first chat change)."""
    m, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    return [
        ("default dtype", torch.get_default_dtype, torch.set_default_dtype),
        ("threads", torch.get_num_threads, torch.set_num_threads),
        ("fp32 matmul precision", torch.get_float32_matmul_precision, torch.set_float32_matmul_precision),
        ("deterministic algorithms", torch.are_deterministic_algorithms_enabled,
         torch.use_deterministic_algorithms),
        ("fp16 reduced-precision reduction", lambda: m.allow_fp16_reduced_precision_reduction,
         lambda v: setattr(m, "allow_fp16_reduced_precision_reduction", v)),
        ("bf16 reduced-precision reduction", lambda: m.allow_bf16_reduced_precision_reduction,
         lambda v: setattr(m, "allow_bf16_reduced_precision_reduction", v)),
        ("cudnn tf32", lambda: cudnn.allow_tf32, lambda v: setattr(cudnn, "allow_tf32", v)),
    ]


@contextlib.contextmanager
def torch_settings_kept(torch, who: str = "the picture model"):
    """Run foreign torch code and put back any process-wide setting it changed."""
    before = {}
    for name, get, _ in _torch_settings(torch):
        try:
            before[name] = get()
        except Exception:  # noqa: BLE001 - a setting torch won't report is one we can't guard
            pass
    try:
        yield
    finally:
        for name, get, put in _torch_settings(torch):
            if name not in before:
                continue
            try:
                now = get()
                if now != before[name]:
                    put(before[name])
                    log.warning("%s changed torch %s (%s -> %s): put back, else the dream recompiles",
                                who, name, before[name], now)
            except Exception:  # noqa: BLE001
                log.warning("could not check torch %s after %s", name, who, exc_info=True)


def _log_recompiles(torch) -> None:
    """Send torch's recompile reasons to oneiro.log: a recompile freezes the world for seconds, and
    the line names the guard that failed. Left alone when TORCH_LOGS is set (tests choose their own)."""
    import os
    if os.environ.get("TORCH_LOGS"):
        return
    try:
        torch._logging.set_logs(recompiles=True)
    except Exception:  # noqa: BLE001 - diagnostics only
        log.warning("could not turn on torch recompile logging", exc_info=True)
        return
    files = [h for h in logging.getLogger().handlers if isinstance(h, logging.FileHandler)]
    for name in ("torch", "torch._dynamo"):  # torch's loggers don't pass records up to ours
        lg = logging.getLogger(name)
        for h in files:
            if h not in lg.handlers:
                lg.addHandler(h)


class PytreeFreeze:
    """Once the dream has compiled, other libraries may no longer add types to torch's pytree registry.

    The dream's compiled graphs guard on torch.utils._pytree.SUPPORTED_NODES (its length, and the
    dict's version). Libraries register their output types there when imported: klein's
    transformers + diffusers add ~107. A registry that changed after compiling recompiles every
    dream graph: the world froze >10 s at the first chat change. `imagine.preimport` imports klein's
    classes before the dream compiles; this catches anything later. The registration only serves
    torch.export / FSDP-style flattening: eager models run the same without it. torch's own types
    still register (its compiler may need them). tests/graph_keeper_check.py shows both cases."""

    def __init__(self):
        import torch.utils._pytree as pt
        self._pt = pt
        self._orig = pt._private_register_pytree_node
        self.skipped: list[str] = []
        pt._private_register_pytree_node = self._register

    def _register(self, cls, *args, **kwargs):
        if (getattr(cls, "__module__", "") or "").split(".")[0] == "torch":
            return self._orig(cls, *args, **kwargs)
        name = f"{getattr(cls, '__module__', '?')}.{getattr(cls, '__qualname__', cls)}"
        self.skipped.append(name)
        if len(self.skipped) <= 3:
            log.warning("%s registered itself as a pytree type after the dream compiled: skipped, "
                        "else every dream graph recompiles", name)
        return None

    def undo(self) -> None:
        self._pt._private_register_pytree_node = self._orig


class DreamEngine(threading.Thread):
    def __init__(self, settings, controls, presenter):
        super().__init__(daemon=True, name="dream")
        self.s = settings
        self.controls = controls
        self.presenter = presenter
        self._cmds: queue.Queue = queue.Queue()
        # read by the UI thread
        self.status = "Waking up..."
        self.ready = False
        self.error: str | None = None
        self.gen_ms = 0.0
        self.steps = 0
        self.vram_gb = 0.0
        self.paused = False
        self.busy: str | None = None  # set while the world is held (nothing holds it now; kept for the UI)
        self.imagining: str | None = None  # what the painter is making for the player (HUD)
        self.settings_changed = False  # the painter changed settings: the app saves oneiro.json (sole writer)
        self.notices: queue.Queue = queue.Queue()  # one-line messages for the chat log
        self.ui_commands: queue.Queue = queue.Queue()  # (command, chat line) the painter's language model read
        self.epoch = 0  # +1 at /reset (UI thread): pictures asked for before it are dropped
        # written by the UI thread
        self.out_size = tuple(reversed(settings.window))  # (h, w) the display wants
        self.out_format = "RGB"
        # engine-thread state
        self._seed = None        # torch uint8 [4,H,W,3] on cuda, current world's first picture
        self._undo = None        # (engine state on CPU, display frame)
        self.imaginer = None     # imagine.Imaginer: klein and the painter thread
        self._imagine_sent = 0
        self._imagine_done = 0
        # read by the painter thread: (newest frame HxWx3 uint8 at the dream's size, world version,
        # picture version), replaced whole so it is always consistent
        self.views = None
        self._hold: str | None = None      # another thread needs the dream parked between steps (held())
        self._parked = threading.Event()   # set while the dream is parked for it
        self._fade = None                  # (frame shown before a new picture, start time, seconds)
        self._launch_seed = None           # the first place of this launch (/reset returns to it)
        self._dtype0 = None                # torch's default dtype the graphs were compiled with
        self.world_version = 0     # +1 whenever the dream restarts (new place, reset, undo, /go)
        self.picture_version = 0   # +1 for every picture put into the dream (edits, restyles too)

    # ---- UI-thread API -------------------------------------------------------------
    def request(self, cmd: str, *args) -> None:
        if cmd == "imagine":
            self._imagine_sent += 1  # UI thread only; _imagine_done is written by the dream thread only
            text, kind, *rest = args
            args = (text, kind, rest[0] if rest else "view", rest[1] if len(rest) > 1 else None, self.epoch)
        self._cmds.put((cmd, args))

    @contextlib.contextmanager
    def held(self, why: str):
        """Park the dream between steps while another thread runs `why`. Loading klein switches torch's
        process-wide default dtype to bf16 for seconds: a dream step meanwhile recompiled every graph
        (seconds each), and torch's compiler, which puts back the dtype it started with, left bf16 in
        place after the load had restored float32 - so the graphs recompiled again (8 fps for minutes)."""
        if threading.current_thread() is self or not self.is_alive():
            yield  # on the dream thread itself nothing steps meanwhile
            return
        self._parked.clear()
        self._hold = why
        self.busy = why
        try:
            if not self._parked.wait(timeout=10.0):
                log.warning("the dream did not park for %r within 10 s", why)
            yield
        finally:
            self._hold = None
            self.busy = None

    def imagine_pending(self) -> bool:
        return self._imagine_sent > self._imagine_done

    def notice(self, text: str) -> None:
        log.info(text)
        self.notices.put(text)

    # ---- thread body ---------------------------------------------------------------
    def run(self) -> None:
        try:
            self._run()
        except Exception as e:  # noqa: BLE001 - shown in the UI, full trace in the log
            self.error = f"{type(e).__name__}: {e}"
            self.status = "The dream collapsed: " + self.error
            log.error("dream thread crashed\n%s", traceback.format_exc())

    def _run(self) -> None:
        t0 = time.perf_counter()
        self.status = "Loading PyTorch..."
        import torch
        import torch.nn.functional as F
        from world_engine import CtrlInput, WorldEngine
        self._torch, self._F, self._Ctrl = torch, F, CtrlInput
        # Everything the dream does runs on its own high-priority stream (set before the model loads, so
        # all its memory belongs to that stream). klein paints beside it on a normal one: the GPU runs
        # the dream's work first and the world stays smooth while a picture is made.
        if getattr(self.s, "dream_stream_priority", True):
            torch.cuda.set_stream(torch.cuda.Stream(priority=-1))
        _log_recompiles(torch)
        # klein's libraries add ~107 pytree types on import, and a registry that changes after the
        # dream compiled recompiles all its graphs (froze the world at the first chat change):
        # import them before compiling, and skip later ones (PytreeFreeze, after the warmup)
        from .imagine import preimport
        preimport()

        self.status = f"Loading dream model ({self.s.model})..."
        if not (self.s.model_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"missing {self.s.model_dir / 'model.safetensors'} - run setup.cmd")
        self.eng = WorldEngine(str(self.s.model_dir), quant=self.s.quant, device="cuda")
        self.H, self.W = self.s.native_size
        log.info("model loaded in %.1fs (quant=%s)", time.perf_counter() - t0, self.s.quant)

        # compile first, on a grey stand-in picture (same calls as a real start), so the start
        # painting below can keep klein loaded without both peaks meeting
        self.status = "Compiling dream kernels (first run takes several minutes)..."
        t1 = time.perf_counter()
        self.eng.reset()
        self.eng.append_frame(torch.full((4, self.H, self.W, 3), 128, dtype=torch.uint8, device="cuda"))
        for _ in range(3):
            self.eng.gen_frame(ctrl=CtrlInput())
        # 1, 2, 3 held keys: the held-key list's length is a shape; lengths 0 and 1 compile on their
        # own, then it turns dynamic. Done here, the first key presses don't hitch (~250 ms each).
        for keys in ({0x57}, {0x57, 0x44}, {0x57, 0x44, 0x20}):
            self.eng.gen_frame(ctrl=CtrlInput(button=set(keys)))
        torch.cuda.synchronize()
        self._pytree_freeze = PytreeFreeze()
        self._dtype0 = torch.get_default_dtype()
        log.info("warmup %.1fs", time.perf_counter() - t1)
        self._seed = self._launch_seed = self._start_seed()
        self._reset_world(show=True)
        self._preload_painter()
        self.status = "Dreaming"
        self.ready = True
        self._painter()  # starts the painter thread
        self._loop()

    def _preload_painter(self) -> None:
        """Load klein now, before the world moves, if the card has room (see held())."""
        from .imagine import Imaginer
        if self.imaginer is None:
            self.imaginer = Imaginer(self.s)
        if self.imaginer.available() and self.imaginer.pipe is None and getattr(self.s, "imagine_preload", True):
            self.status = "Waking the picture model..."
            self.imaginer._preload(self)

    def _loop(self) -> None:
        torch, Ctrl = self._torch, self._Ctrl
        stat_t, stat_n, stat_paused, stat_v = time.perf_counter(), 0, 0.0, self.presenter.version
        while True:
            if self._hold:
                self._parked.set()
                time.sleep(0.005)
                continue
            if torch.get_default_dtype() != self._dtype0:
                self._dtype_back()
            self._drain_commands()
            if self.paused:
                t = time.perf_counter()
                time.sleep(0.02)
                stat_paused += time.perf_counter() - t
                continue
            # generate just ahead of the display: every frame is shown and world time = real time
            # (running free made 83 fps for a 60 Hz screen and dropped the rest)
            if self.presenter.queued() > AHEAD:
                time.sleep(0.002)
                continue
            snap = self.controls.snapshot()
            t = time.perf_counter()
            frames = self.eng.gen_frame(ctrl=Ctrl(button=snap.buttons, mouse=snap.mouse, scroll_wheel=snap.scroll))
            self.last_frames = frames
            out = self._post(self._faded(frames) if self._fade is not None else frames).cpu().numpy()
            self.views = (frames[-1].cpu().numpy(), self.world_version, self.picture_version)
            dt = time.perf_counter() - t
            # EMA of the step time; the first step seeds it (starting from 0 read far too fast)
            self.gen_ms = dt * 1000 if self.steps == 0 else self.gen_ms + 0.1 * (dt * 1000 - self.gen_ms)
            self.presenter.push(list(out), busy=dt)  # the pace follows work time, not our waits
            self.steps += 1
            stat_n += 1
            if t - stat_t > 10:
                self.vram_gb = torch.cuda.max_memory_allocated() / 2**30
                span = t - stat_t
                active = max(span - stat_paused, 1e-3)
                log.info("gen step %.1f ms (%.0f fps possible); made %.0f fps, shown %.0f fps over %.0fs, "
                         "paused %.0fs; display drops %d, peak VRAM %.2f GB", self.gen_ms,
                         4000 / max(self.gen_ms, 1e-3), 4 * stat_n / active,
                         (self.presenter.version - stat_v) / active, span, stat_paused,
                         self.presenter.dropped, self.vram_gb)
                stat_t, stat_n, stat_paused, stat_v = t, 0, 0.0, self.presenter.version

    # ---- helpers -------------------------------------------------------------------
    def _dtype_back(self) -> None:
        """Something outside the dream left torch's default dtype changed: put it back before a step, else
        every graph recompiles (seconds per step)."""
        torch = self._torch
        names = sorted(t.name for t in threading.enumerate())
        log.warning("torch default dtype was %s at a dream step (threads: %s): set back to %s, else the dream "
                    "recompiles", torch.get_default_dtype(), ", ".join(names), self._dtype0)
        torch.set_default_dtype(self._dtype0)

    def _start_fade(self, seconds: float) -> bool:
        """The next frames blend from what is on screen now into the dream's new ones, over `seconds`
        (a picture put into the dream no longer pops in). False: nothing on screen yet to fade from."""
        last = getattr(self, "last_frames", None)
        if seconds <= 0 or last is None:
            return False
        self._fade = (last[-1].float(), time.perf_counter(), float(seconds))
        return True

    def _faded(self, frames):
        torch = self._torch
        old, t0, dur = self._fade
        n = frames.shape[0]
        t = time.perf_counter() - t0
        a = torch.tensor([min(1.0, (t + i / 60.0) / dur) for i in range(n)], device=frames.device).view(n, 1, 1, 1)
        if t + (n - 1) / 60.0 >= dur:
            self._fade = None
        return (old * (1 - a) + frames.float() * a).round_().to(torch.uint8)

    def _post(self, frames):
        """[4,H,W,3] uint8 cuda -> display size and channel order, still on the GPU."""
        torch, F = self._torch, self._F
        oh, ow = self.out_size
        x = frames.permute(0, 3, 1, 2).float().div_(255)
        if (oh, ow) != tuple(x.shape[-2:]):
            x = F.interpolate(x, size=(oh, ow), mode="bicubic", align_corners=False)
            if self.s.sharpen > 0:
                blur = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
                x = x + self.s.sharpen * (x - blur)
        x = x.clamp_(0, 1).mul_(255).round_().to(torch.uint8)
        if self.out_format == "BGRA":
            x = torch.cat([x[:, [2, 1, 0]], torch.full_like(x[:, :1], 255)], dim=1)
        elif self.out_format == "RGBA":
            x = torch.cat([x, torch.full_like(x[:, :1], 255)], dim=1)
        return x.permute(0, 2, 3, 1).contiguous()

    def _pick_seed_path(self) -> str | None:
        if self.s.seed_image:
            return self.s.seed_image
        pics = sorted(p for p in SEEDS.glob("*") if p.suffix.lower() in IMAGE_EXTS) if SEEDS.exists() else []
        return str(random.choice(pics)) if pics else None

    def _start_seed(self, paint: bool = True):
        """First world's picture: settings.seed_image, a picture in seeds/, or start_world painted
        by klein once and kept in work/dreams/start-*.png. None = the dream starts from nothing (or,
        with paint=False, no painting is cached for it)."""
        path = self._pick_seed_path()
        if path:
            log.info("seed: %s", path)
            return self._load_seed(path)
        text = (self.s.start_world or "").strip()
        if not text:
            return None
        from .imagine import Imaginer, paint_size, standing_text
        standing = standing_text(getattr(self.s, "persist", None))  # /persist changes the start picture too
        tag = f"-{hashlib.sha1(standing.encode('utf-8')).hexdigest()[:8]}" if standing else ""
        cached = STARTS / f"start-{re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')[:60]}{tag}.png"
        if cached.exists():
            log.info("seed: %s (painted on an earlier launch)", cached)
            return self._load_seed(cached)
        if not paint:
            return None
        im = Imaginer(self.s)
        if not im.available():
            log.warning("no seed picture and no imagination model: the dream starts from nothing")
            return None
        self.status = "Painting the first place (first launch also loads the picture model: a few minutes)..."
        try:
            with self.klein_guard():
                img = im.paint(self, text, "world", size=paint_size(self.H, "large"), standing=standing)
            log.info("start world painted in %.1fs: %s", im.last_seconds, text)
        except Exception:  # noqa: BLE001 - a launch must not die on the picture model
            log.error("start world painting failed\n%s", traceback.format_exc())
            self.notice("Couldn't paint the first place, so the dream starts from its own imagination.")
            img = None
        finally:
            # klein holds ~5.5 GB. Keep it for chat when the card has room (both fit on 16 GB with
            # int8); else free it and let the first chat reload it (~1 min).
            free_gb = self._torch.cuda.mem_get_info()[0] / 2**30
            if img is not None and free_gb > 3.0:
                self.imaginer = im
                log.info("imagination model stays loaded (%.1f GB VRAM free)", free_gb)
            else:
                del im
                gc.collect()
                self._torch.cuda.empty_cache()
        if img is None:
            return None
        STARTS.mkdir(parents=True, exist_ok=True)
        img.save(cached)
        return self._load_seed(img)

    def klein_guard(self):
        return torch_settings_kept(self._torch)

    def _load_seed(self, src):
        """Path, PIL image or HxWx3 uint8 array -> torch uint8 [4,H,W,3] cuda (the picture held for 4 frames)."""
        from PIL import Image
        if isinstance(src, np.ndarray) and src.shape[:2] == (self.H, self.W):
            arr = np.ascontiguousarray(src[..., :3], dtype=np.uint8)
        else:
            img = Image.fromarray(src) if isinstance(src, np.ndarray) else (
                Image.open(src) if isinstance(src, (str, Path)) else src)
            arr = np.asarray(fit_16x9(img, self.H, self.W), dtype=np.uint8)
        t = self._torch.from_numpy(arr).cuda()
        return t.unsqueeze(0).expand(4, -1, -1, -1).contiguous()

    def _show(self, frame) -> None:
        """Put one dream-size frame ([H,W,3] uint8 cuda) on screen now; the painter's view follows."""
        self.presenter.show_now(self._post(frame[None]).cpu().numpy()[0])
        self.views = (frame.cpu().numpy(), self.world_version, self.picture_version)

    def _reset_world(self, show: bool) -> None:
        self.eng.reset()
        if self._seed is not None:
            self.eng.append_frame(self._seed)
            if show:
                self._show(self._seed[-1])
        elif show:
            self.presenter.show_now(None)
            self.views = None

    def _save_undo(self, persist=None) -> None:
        """Keep one undo copy: the dream's memory, the frame on screen, and the lasting instructions
        (`persist`: as they were before the change being undone, when it changed them)."""
        self._undo = None  # its pinned buffers go back first: one copy held, not two
        st = self.eng.get_state()
        # non_blocking: the copy to (pinned) RAM is queued on the dream's stream instead of waited for
        # here (a full copy of the cache was a visible hitch); /undo syncs before reading it
        self._undo = (_to_device(st, "cpu", non_blocking=True), getattr(self, "last_frames", None),
                      list(persist if persist is not None else (getattr(self.s, "persist", None) or [])))

    def _drain_commands(self) -> None:
        while True:
            try:
                cmd, args = self._cmds.get_nowait()
            except queue.Empty:
                return
            try:
                getattr(self, "_cmd_" + cmd)(*args)
            except Exception as e:  # noqa: BLE001 - a bad command must not end the dream
                log.error("command %s failed\n%s", cmd, traceback.format_exc())
                self.notice(f"{cmd} failed: {e}")

    # ---- commands (run on this thread) --------------------------------------------------
    def _new_world(self) -> None:
        self.world_version += 1
        self.picture_version += 1

    def _cmd_reset(self) -> None:
        self._save_undo()
        self._new_world()
        self._reset_world(show=True)
        self.notice("Back to the start of this world.")

    def _cmd_reset_all(self) -> None:
        """/reset: back to how this launch began - its first place, no undo, no picture being made (the
        app already ended the lasting instructions and key rules and raised the epoch)."""
        if self.imaginer is not None:
            self.imaginer.cancel()
        self._undo = None
        self._fade = None
        seed = self._start_seed(paint=False)  # with nothing lasting the start picture may differ
        self._seed = seed if seed is not None else self._launch_seed
        self._new_world()
        self._reset_world(show=True)

    def set_seed_picture(self, src, new_place: bool = True, persist_before=None, fade: float = 0.0) -> None:
        """Restart the dream from a picture (path, PIL image or array); /undo returns to before. A new
        place leaves the old world's lasting instructions behind (the player's own come along)."""
        seed = self._load_seed(src)  # first: a picture that fails to load must not cost the undo copy
        self._save_undo(persist_before)
        faded = self._start_fade(fade)
        self._seed = seed
        self._new_world()
        if faded:
            self.eng.reset()
            self.eng.append_frame(seed)
            self.views = (seed[-1].cpu().numpy(), self.world_version, self.picture_version)
        else:
            self._reset_world(show=True)
        if new_place:
            self._leave_world()

    def _leave_world(self) -> None:
        from .imagine import carried, persist_text
        items = list(getattr(self.s, "persist", None) or [])
        keep = carried(items)
        if len(keep) == len(items):
            return
        gone = [persist_text(p) for p in items if not any(p is q for q in keep)]
        self.s.persist = keep
        self.settings_changed = True
        self.notice("Stays with the old world: " + "; ".join(gone) +
                    (". Came along: " + "; ".join(persist_text(p) for p in keep) if keep else "") + ".")

    def _cmd_seed(self, src) -> None:
        if isinstance(src, (str, Path)) and not Path(src).is_file():
            self.notice(f"No picture at '{src}'. Drop a picture on the window, or /seed C:\\full\\path\\to\\picture.png")
            return
        self.set_seed_picture(src)
        self.notice(f"New world from {Path(src).name}." if isinstance(src, (str, Path)) else "New world.")

    def soft_inject(self, src, count: int, undo: bool = True, persist_before=None, fade: float = 0.0) -> None:
        """Put a picture into the dream's memory without a restart: the dream continues from it and
        still remembers what came before (a restart forgets everything behind the player). With `fade`
        the view blends into it instead of jumping."""
        seed = self._load_seed(src)
        if undo:
            self._save_undo(persist_before)
        faded = self._start_fade(fade)
        for _ in range(max(1, count)):
            self.eng.append_frame(seed)
        self.picture_version += 1
        if faded:
            self.views = (seed[-1].cpu().numpy(), self.world_version, self.picture_version)
        else:
            self._show(seed[-1])

    def _cmd_inject(self, img, count: int = 8) -> None:
        self.soft_inject(img, count)

    def _cmd_undo(self) -> None:
        if self._undo is None:
            self.notice("Nothing to undo.")
            return
        st, frames, persist = self._undo
        self._undo = None
        if persist != list(getattr(self.s, "persist", None) or []):
            self.s.persist = persist
            self.settings_changed = True
        self._torch.cuda.current_stream().synchronize()  # the copy to RAM was queued, not waited for
        self.eng.load_state(st)
        self.eng.vae.reset()
        self._new_world()
        if frames is not None:
            self._show(frames[-1])
        self.notice("Undone.")

    def _cmd_save(self, name: str) -> None:
        ANCHORS.mkdir(parents=True, exist_ok=True)
        st = _to_device(self.eng.get_state(), "cpu")
        frame = self.last_frames[-1].cpu() if getattr(self, "last_frames", None) is not None else None
        path = ANCHORS / f"{_slug(name)}.{self.s.model}.pt"
        from .imagine import scope_of
        here = [p for p in (getattr(self.s, "persist", None) or []) if scope_of(p) == "world"]
        self._torch.save({"state": st, "frame": frame, "seed": self._seed[0].cpu() if self._seed is not None else None,
                          "persist": here}, path)
        self.notice(f"Remembered this place as '{name}'" + (" with what lasts here." if here else "."))

    def _cmd_load(self, name: str) -> None:
        path = ANCHORS / f"{_slug(name)}.{self.s.model}.pt"
        if not path.exists():
            known = ", ".join(sorted(p.name.split(".")[0] for p in ANCHORS.glob(f"*.{self.s.model}.pt"))) or "none yet"
            self.notice(f"No place called '{name}'. Known: {known}")
            return
        self._save_undo()
        data = self._torch.load(path, weights_only=False)
        self.eng.load_state(data["state"])
        self.eng.vae.reset()
        self._new_world()
        if data.get("seed") is not None:
            self._seed = data["seed"].cuda().unsqueeze(0).expand(4, -1, -1, -1).contiguous()
        if data.get("frame") is not None:
            self._show(data["frame"].cuda())
        if "persist" in data:  # the place's own lasting instructions come back; the player's own stay
            from .imagine import carried
            self.s.persist = carried(getattr(self.s, "persist", None)) + list(data["persist"] or [])
            self.settings_changed = True
        self.notice(f"Returned to '{name}'.")

    def _cmd_pause(self, on: bool) -> None:
        self.paused = on

    # ---- pictures: the painter thread (imagine.py) makes them, this thread puts them in ----------
    def _painter(self):
        """The Imaginer with its painter thread running, or None (told in chat)."""
        from .imagine import Imaginer
        if self.imaginer is None:
            self.imaginer = Imaginer(self.s)
        if not self.imaginer.available():
            self.notice("Imagination model missing - run setup.cmd (FLUX.2-klein download).")
            return None
        if not self.imaginer.alive():
            if self.imaginer.thread is not None:
                self.notice("The imagination stopped working (details in work/logs/oneiro.log). Restart Oneiro.")
                return None
            self.imaginer.start(self)
        return self.imaginer

    def _cmd_imagine(self, text: str, kind: str, target: str = "view", picture: str | None = None,
                     epoch: int | None = None) -> None:
        """Hand a change to the painter; the world keeps moving while it paints. kind 'seed' = the
        player's dropped picture exactly as it is, as the new place (no painting)."""
        if epoch is not None and epoch != self.epoch:  # asked before a /reset
            self._imagine_done += 1
            return
        if kind == "seed":
            try:
                self.set_seed_picture(picture)
                self.notice(f"Arrived in your picture ({Path(picture).name}).")
            finally:
                self._imagine_done += 1
            return
        if not text.strip() and picture is None and kind != "restyle":
            self.notice("Tell me what to change, e.g. 'make it night' or 'take me to a frozen harbor'.")
            self._imagine_done += 1
            return
        im = self._painter()
        if im is None:
            self._imagine_done += 1
            return
        from .imagine import Job
        job = Job(text, kind, target, picture=picture)
        job.epoch = self.epoch
        im.submit(job)

    def _cmd_imagine_dropped(self, job) -> None:
        """A request that ended without a picture (a /reset, a command read in words, a cancel)."""
        if job.user:
            self._imagine_done += 1

    def _cmd_apply_picture(self, job, pic, seconds: float, done=None) -> None:
        """A finished picture: a new place restarts the dream, edits and restyles blend in."""
        try:
            if getattr(job, "epoch", self.epoch) != self.epoch:
                return  # asked before a /reset
            if job.kind != "world" and job.world != self.world_version:
                if job.user:
                    self.notice("The dream moved to another place while that was imagined - ask again.")
                return
            if not job.user:  # a restyle: only onto the view it was made from
                from .imagine import STILL_DIFF, thumb, view_change
                if job.pictures != self.picture_version:
                    return  # the player's own change came first
                if view_change(job.ref_thumb, thumb(self.views[0] if self.views else None)) > 1.5 * STILL_DIFF:
                    log.info("restyle dropped: the view moved while it was painted")
                    return
            t = time.perf_counter()
            frames = int(getattr(self.s, "inject_frames", 4) if job.user else getattr(self.s, "persist_frames", 2))
            fade = float(getattr(self.s, "fade_s", 0.35) if job.user else getattr(self.s, "restyle_fade_s", 1.2))
            before = getattr(job, "persist_before", None)
            if job.kind == "world" or frames <= 0:
                self.set_seed_picture(pic, new_place=job.kind == "world", persist_before=before, fade=fade)
            else:
                self.soft_inject(pic, frames, undo=job.user, persist_before=before, fade=fade)
            waited = time.perf_counter() - job.asked
            log.info("%r put in the dream in %.0f ms (painted in %.1fs, asked %.1fs ago)", job,
                     (time.perf_counter() - t) * 1000, seconds, waited)
            if job.user:
                verb = {"edit": "Changed", "world": "Arrived", "restyle": "Restyled"}.get(job.kind, "Done")
                self.notice(f"{verb} in {waited:.1f}s.")
        finally:
            if job.user:
                self._imagine_done += 1
            if done is not None:
                done.set()

    def _cmd_imagine_failed(self, job, message: str) -> None:
        try:
            self.notice(f"Couldn't imagine that: {message}")
        finally:
            if job.user:
                self._imagine_done += 1


def _slug(name: str) -> str:
    s = "".join(c if c.isalnum() or c in "-_" else "-" for c in name.strip().lower())
    return s.strip("-") or "place"


def _to_device(obj, device, non_blocking: bool = False):
    import torch
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: _to_device(v, device, non_blocking) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device, non_blocking) for v in obj)
    return obj
