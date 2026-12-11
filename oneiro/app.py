"""Oneiro window: first-person input, paced display, HUD and the dream chat."""
from __future__ import annotations

import hashlib
import io
import logging
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame
from pygame._sdl2.video import Renderer, Texture

from .config import WORK, save_settings
from .controls import Controls
from .dream import ANCHORS, DreamEngine
from .imagine import persist_text, scope_of
from . import rules as rulebook
from .presenter import Presenter
from .route import command_in_words, picture_route
from .rules import key_label

log = logging.getLogger("oneiro.app")

HELP = [
    "WASD move · mouse look · Space jump · Shift crouch · Ctrl sprint · E interact · click fire",
    "Every key reaches the dream. Teach any key in chat: 'E spawns a green orb', 'hold E to fly',",
    "   'double-tap Q to make it night', 'ctrl+E takes me to Paris', 'scroll up makes it day', 'T does nothing'.",
    "   'E back to normal' or 'E means interact again' ends a key's rule; 'reset my controls' ends them all.",
    "Enter chat · Esc release mouse · F1 help · F2 screenshot · F3 HUD · F11 fullscreen",
    "Chat anything: a change ('make it night'), a place ('take me to a desert city'), something lasting",
    "   ('realistic', 'make my crosshair a heart') or an end to one ('stop the realism'). 'undo that' works too.",
    "   Lasting things about you (crosshair, body) come along to new places; the rest stays with its world.",
    "Drop a picture on the window, then say what it is for: 'put this in front of me', 'make a world from this',",
    "   'use this exact picture as my world', or teach a key: 'E places this'. Backspace on an empty line drops it.",
    "Commands work in words too: 'take a screenshot', 'save this place as home', 'take me home', 'reset everything'.",
    "/reset everything · /restart this world · /undo · /save NAME · /go NAME · /places · /rules · /persist · /quit",
]

WHITE, DIM, GOLD, RED = (235, 235, 240), (160, 160, 175), (255, 214, 120), (255, 120, 110)
REFS = WORK / "refs"  # dropped pictures, copied (capped at 1024 px) so the original can move or vanish


def ref_copy(src, folder: Path | None = None, cap: int = 1024, thumb_h: int = 72):
    """A dropped file -> (its copy in `folder` as JPEG, a thumbnail Surface). Raises if not a picture."""
    from PIL import Image, ImageOps
    data = Path(src).read_bytes()
    img = Image.open(io.BytesIO(data))
    img.load()
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")  # a cut-out object: on white, the way product shots come
        img = Image.new("RGB", rgba.size, (255, 255, 255))
        img.paste(rgba, mask=rgba.getchannel("A"))
    else:
        img = img.convert("RGB")
    img.thumbnail((cap, cap), Image.LANCZOS)
    stem = re.sub(r"[^a-z0-9]+", "-", Path(src).stem.lower()).strip("-")[:40] or "picture"
    folder = folder or REFS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}-{hashlib.sha1(data).hexdigest()[:8]}.jpg"
    if not path.exists():
        img.save(path, quality=92)
    t = img.copy()
    t.thumbnail((thumb_h * 3, thumb_h), Image.LANCZOS)
    return path, pygame.image.frombytes(t.tobytes(), t.size, "RGB")


class TextCache:
    def __init__(self, ren: Renderer, font: pygame.font.Font):
        self.ren, self.font, self._cache = ren, font, {}

    def get(self, text: str, color=WHITE) -> Texture:
        key = (text, color)
        tex = self._cache.get(key)
        if tex is None:
            if len(self._cache) > 256:
                self._cache.clear()
            tex = Texture.from_surface(self.ren, self.font.render(text, True, color))
            self._cache[key] = tex
        return tex

    def draw(self, text: str, x: int, y: int, color=WHITE) -> int:
        tex = self.get(text, color)
        tex.draw(dstrect=(x, y, tex.width, tex.height))
        return tex.width


class Autopilot:
    """Scripted player for self-tests: walks, turns, asks the chat for changes, takes screenshots."""

    SCRIPT = [(10.0, "make it night with glowing lanterns"), (24.0, "take me to a snowy pine forest at dawn")]

    def __init__(self, app, seconds: float):
        self.app, self.seconds = app, seconds
        self.t0: float | None = None
        self.said: set[int] = set()
        self.shots = 0
        self.busy_time = 0.0
        self._last = None

    def tick(self, now: float) -> None:
        a, c = self.app, self.app.controls
        if not a.dream.ready:
            return
        if self.t0 is None:
            self.t0 = now
            c.enabled = True
        if a.dream.busy:  # the world is held while a picture is made: stop the clock
            self.busy_time += now - (self._last or now)
            self._last = now
            return
        self._last = now
        t = now - self.t0 - self.busy_time
        walking = (t % 6.0) < 4.0
        c.enabled = True
        c.hold("forward", walking)
        if not walking:
            c.mouse_motion((6, 0))  # turn right while standing
        for i, (at, line) in enumerate(self.SCRIPT):
            if t >= at and i not in self.said:
                self.said.add(i)
                a.submit(line)
        if t >= 2.0 * (self.shots + 1):
            self.shots += 1
            a.screenshot(f"auto-{self.shots:02d}")
        if t >= self.seconds:
            a.running = False


def gil_free_present(win: pygame.Window, ren: Renderer):
    """Return (present, how).

    pygame's Renderer.present() keeps Python's GIL while SDL waits for vsync, i.e. for most
    of every frame, so the dream thread hardly runs: `import torch` took minutes behind the
    "Loading PyTorch" screen and the dream rate collapses. A ctypes call releases the GIL for
    its duration, so call SDL_RenderPresent on the same renderer directly.
    """
    try:
        import ctypes
        import os

        sdl = ctypes.CDLL(os.path.join(os.path.dirname(pygame.__file__), "SDL2.dll"))
        sdl.SDL_GetWindowFromID.restype = ctypes.c_void_p
        sdl.SDL_GetWindowFromID.argtypes = [ctypes.c_uint32]
        sdl.SDL_GetRenderer.restype = ctypes.c_void_p
        sdl.SDL_GetRenderer.argtypes = [ctypes.c_void_p]
        sdl.SDL_RenderPresent.restype = None
        sdl.SDL_RenderPresent.argtypes = [ctypes.c_void_p]
        handle = sdl.SDL_GetRenderer(sdl.SDL_GetWindowFromID(win.id))
    except (OSError, AttributeError):
        handle = None
    if not handle:  # another SDL copy or platform: keep pygame's call
        return ren.present, "pygame"
    fn = sdl.SDL_RenderPresent
    return (lambda: fn(handle)), "ctypes"


class App:
    def __init__(self, settings, autopilot: float = 0.0):
        self.s = settings
        pygame.init()
        pygame.key.stop_text_input()
        self.win = pygame.Window("Oneiro", size=tuple(settings.window), resizable=True)
        self.ren = Renderer(self.win, vsync=True)
        self.present, self.present_via = gil_free_present(self.win, self.ren)
        self.ren.draw_blend_mode = 1  # SDL_BLENDMODE_BLEND
        if settings.fullscreen:
            self.win.set_fullscreen(True)  # desktop fullscreen (borderless)
        self.font = pygame.font.SysFont("segoeui", 17)
        self.small = pygame.font.SysFont("segoeui", 14)
        self.text = TextCache(self.ren, self.font)
        self.stext = TextCache(self.ren, self.small)

        self.controls = Controls(settings)
        self.rules = rulebook.load(settings.rules)
        self.controls.set_rules(self.rules)
        self.controls.on_rule = self._on_rule
        self._told_fly = False
        self._told_items = False
        self.presenter = Presenter(settings.max_buffered_frames)
        self.dream = DreamEngine(settings, self.controls, self.presenter)
        self.dream.out_format = "RGBA"  # frombuffer(..., "RGBA") -> streaming texture; checked by readback
        self.dream.out_size = self._size()[::-1]

        self.captured = False
        self.chat_open = False
        self.chat_text = ""
        self.log_lines: list[tuple[float, str, tuple]] = []
        self.show_help = False
        self.attached: str | None = None  # a dropped picture waiting for the line that says what it is for
        self.attached_tex: Texture | None = None
        self.tex: Texture | None = None
        self.tex_version = -1
        self.cur_frame = None
        self.ui_fps = 0.0
        self.shown_fps = 0.0
        self.running = True
        self.autopilot = Autopilot(self, autopilot) if autopilot > 0 else None

    # ---- helpers -----------------------------------------------------------------------
    def _size(self) -> tuple[int, int]:
        return tuple(self.win.size)

    def say(self, text: str, color=WHITE) -> None:
        self.log_lines.append((time.perf_counter(), text, color))
        self.log_lines = self.log_lines[-40:]

    def capture(self, on: bool) -> None:
        self.captured = on
        self.controls.enabled = on and not self.chat_open
        self.win.grab_mouse = on
        pygame.mouse.set_visible(not on)
        try:
            pygame.mouse.set_relative_mode(on)
        except (AttributeError, pygame.error):
            pass
        if not on:
            self.controls.release_all()

    def open_chat(self) -> None:
        self.chat_open = True
        self.chat_text = ""
        self.controls.enabled = False
        self.controls.release_all()
        pygame.key.start_text_input()

    def close_chat(self) -> None:
        self.chat_open = False
        pygame.key.stop_text_input()
        self.controls.enabled = self.captured

    # ---- chat → dream ------------------------------------------------------------------
    def submit(self, line: str) -> None:
        t = line.strip()
        if not t:
            return
        self.say("> " + t, GOLD)
        if t.startswith("/"):
            cmd, _, arg = t[1:].partition(" ")
            if not self.command(cmd.lower(), arg.strip()):
                self.say(f"Unknown command /{cmd} - try /help, or just say it in words", RED)
            return
        said = command_in_words(t, self._places())  # "take a screenshot", "unbind E", "save this place as home"
        if said:
            self.command(*said)
            return
        r = rulebook.parse(t, reserved=self._reserved_keys())
        if isinstance(r, rulebook.RuleProblem):
            self.say(r.message, RED)
        elif isinstance(r, rulebook.Rule):
            if self.attached and r.action in ("edit", "spawn", "world"):
                r.image = self.take_picture()  # "E places this": the key paints with the dropped picture
                if r.action == "edit" and picture_route(t) != "edit":  # "R takes me there"
                    r.action = "world"
            self.add_rule(r)
        elif self.attached:  # what the player says decides what the dropped picture is for
            kind, pic = picture_route(t), self.take_picture()
            self.imagine(t, kind, "view", pic)
        else:
            # the painter's language model sorts it: an edit, a new place, something lasting, the end of
            # something lasting, or one of these commands in words the word rules missed
            self.imagine(t, "auto")

    def command(self, cmd: str, arg: str = "") -> bool:
        """Oneiro's own commands: typed as /cmd, said in words (route.command_in_words), or read by the
        painter's language model (command_loose). False: there is no such command."""
        low = arg.strip().lower()
        if cmd in ("help", "?"):
            for h in HELP:
                self.say(h, DIM)
        elif cmd == "reset":
            if low in ("world", "place", "this world", "this place"):
                self.dream.request("reset")
            else:
                self.reset_all()
        elif cmd in ("restart", "start"):
            self.dream.request("reset")
        elif cmd == "undo":
            self.dream.request("undo")
        elif cmd in ("save", "remember", "mark"):
            self.dream.request("save", arg or datetime.now().strftime("place-%H%M%S"))
        elif cmd in ("go", "load", "return"):
            self.dream.request("load", arg) if arg else self.say("Usage: /go NAME", DIM)
        elif cmd == "places":
            self.say("Places: " + (", ".join(self._places()) or "none yet - say 'save this place as home'"), DIM)
        elif cmd == "seed":
            src = arg.strip('"') or self.take_picture()
            self.dream.request("seed", src) if src else self.say("Usage: /seed PATH, or drop a picture", DIM)
        elif cmd in ("world", "new", "dream"):
            self.imagine(arg, "world", picture=self.take_picture())
        elif cmd == "edit":
            self.imagine(arg, "edit", picture=self.take_picture())
        elif cmd in ("persist", "always", "lasting"):
            self.persist(arg)
        elif cmd in ("unpersist", "unlast"):
            self.unpersist(arg)
        elif cmd == "pause":
            on = {"on": True, "off": False}.get(low, not self.dream.paused)
            self.dream.request("pause", on)
            self.say("Paused. Say 'resume' to go on." if on else "Dreaming again.", DIM)
        elif cmd == "fly":
            self.say("Teach a key to fly, e.g. 'while I hold P I fly'. Flight arrives with world memory.", DIM)
        elif cmd in ("rules", "keys", "bindings"):
            for line in self.rule_lines():
                self.say(line, DIM)
        elif cmd in ("unbind", "unrule", "forget-key"):
            self.unbind(arg)
        elif cmd in ("sens", "sensitivity"):
            self.set_sensitivity(low)
        elif cmd in ("screenshot", "shot"):
            self.screenshot()
        elif cmd == "hud":
            self.s.show_hud = {"on": True, "off": False}.get(low, not self.s.show_hud)
        elif cmd == "fullscreen":
            self.set_fullscreen({"on": True, "off": False}.get(low, not self.s.fullscreen))
        elif cmd == "windowed":
            self.set_fullscreen(False)
        elif cmd in ("quit", "exit"):
            self.running = False
        else:
            return False
        return True

    def command_loose(self, cmd: str, line: str) -> None:
        """A chat line the painter's language model read as one of Oneiro's commands (wordings the
        word rules miss): find its argument in the words, then run it."""
        low = line.lower()
        off = bool(re.search(r"\b(off|hide|resume|unpause|continue|windowed|exit|leave|stop|disable|no)\b", low))
        arg = ""
        if cmd == "unbind":
            if re.search(r"\b(all|every|everything|controls)\b", low):
                arg = "all"
            else:
                ruled = {r.key for r in self.rules}
                found = [k for k in rulebook.keys_in(line) if k in ruled]
                if not found:
                    self.say("Which key? Say e.g. 'unbind E' or 'E back to normal'.", DIM)
                    return
                arg = found[0]
        elif cmd == "save":
            m = re.search(r"\b(?:as|called|named)\s+([\w' -]{1,40})$", line.strip().rstrip(".!?"), re.I)
            arg = m.group(1).strip() if m else ""
        elif cmd == "load":
            here = re.sub(r"[^a-z0-9_-]+", "-", low)
            names = [n for n in self._places() if n in here]
            if not names:
                self.say("Which place? " + (", ".join(self._places()) or "None saved yet."), DIM)
                return
            arg = max(names, key=len)
        elif cmd == "sens":
            m = re.search(r"\d+(?:\.\d+)?", low)
            arg = m.group(0) if m else ("down" if re.search(r"\b(slow|less|lower|down|decrease|reduce)", low) else "up")
        elif cmd in ("pause", "hud", "fullscreen"):
            arg = {"pause": "off" if off else "on", "hud": "off" if off else "on",
                   "fullscreen": "off" if off else "on"}[cmd]
        self.command(cmd, arg)

    def set_sensitivity(self, arg: str) -> None:
        k = self.s.mouse_sensitivity
        try:
            k = k * 1.25 if arg == "up" else k / 1.25 if arg == "down" else float(arg)
        except ValueError:
            self.say(f"Mouse sensitivity is {k:g}. Say e.g. 'sensitivity 2' or 'make the mouse faster'.", DIM)
            return
        self.s.mouse_sensitivity = round(max(0.05, min(k, 50.0)), 3)
        save_settings(self.s)
        self.say(f"Mouse sensitivity {self.s.mouse_sensitivity:g}", DIM)

    def set_fullscreen(self, on: bool) -> None:
        self.s.fullscreen = on
        self.win.set_fullscreen(True) if on else self.win.set_windowed()
        self.dream.out_size = self._size()[::-1]

    def reset_all(self) -> None:
        """/reset: as a first launch starts - the first place, nothing lasting, no key rules, no dropped
        picture, nothing being imagined, nothing to undo. Saved places and settings (mouse, screen) stay."""
        n_p, n_r = len(self.s.persist or []), len(self.rules)
        self.dream.epoch += 1  # pictures asked for before this are dropped, wherever they are
        self.s.persist = []
        self.rules = []
        self._save_rules()
        self.take_picture()
        self.controls.release_all()
        self.show_help = False
        self.dream.request("reset_all")
        self.say(f"Reset everything: back to the first place; {n_p} lasting instruction(s) and {n_r} key rule(s) "
                 "gone.", GOLD)
        self.say("Saved places stay (/places). 'restart' goes back to the start of this world only.", DIM)

    # ---- dropped pictures ------------------------------------------------------------------------
    def attach_picture(self, src: str) -> None:
        try:
            path, thumb = ref_copy(src)
        except Exception as e:  # not a picture, unreadable, a folder
            log.info("drop %s: %r", src, e)
            self.say(f"Can't use {Path(src).name} as a picture.", RED)
            return
        self.attached = str(path)
        self.attached_tex = Texture.from_surface(self.ren, thumb)
        self.say(f"Picture attached: {Path(src).name}. Say what it is for: 'put this in front of me',", GOLD)
        self.say("   'make a world from this', 'use this exact picture as my world', or 'E places this'.", GOLD)
        try:
            self.win.focus()  # dropped from Explorer: take the keyboard so the player can just type
        except (AttributeError, pygame.error):
            pass
        if self.dream.ready and not self.chat_open:
            self.open_chat()

    def take_picture(self) -> str | None:
        pic, self.attached, self.attached_tex = self.attached, None, None
        return pic

    def _places(self) -> list[str]:
        return sorted({p.name.split(".")[0] for p in ANCHORS.glob(f"*.{self.s.model}.pt")}) if ANCHORS.exists() else []

    # ---- lasting instructions ("realistic", "make my crosshair a heart") ---------------------------
    def persist_lines(self) -> list[str]:
        items = list(self.s.persist or [])
        if not items:
            return ["Nothing lasting yet. Say e.g. 'realistic' or 'make my crosshair a heart' and it stays."]

        def label(p):
            m = (p.get("meaning") or "") if isinstance(p, dict) else ""
            m = m if len(m) <= 70 else m[:69].rstrip() + "…"
            decided = isinstance(p, dict) and p.get("scope") in ("player", "world")
            where = ({"player": " [you, every world]", "world": " [this world]"}[scope_of(p)] if decided else "")
            return (f"{persist_text(p)} ({m})" if m else persist_text(p)) + where
        every = float(self.s.restyle_every_s or 0)
        how = (f"The view is repainted to follow them at most every {every:g}s, while you stand still."
               if every > 0 else "New pictures follow them (no repainting: '/persist every 20' turns it on).")
        return (["Always: " + "  ·  ".join(f"{i}. {label(p)}" for i, p in enumerate(items, 1)), how,
                 "/unpersist N ends one · /persist off ends all · /persist N everywhere | here · or say 'stop ...'"])

    def persist(self, arg: str) -> None:
        a, low = arg.strip(), arg.strip().lower()
        m = re.fullmatch(r"(\d+)\s+(everywhere|every world|all worlds|always|here|this world|only here)", low)
        if not a:
            for line in self.persist_lines():
                self.say(line, DIM)
        elif low in ("off", "clear", "none", "stop", "nothing", "all off"):
            n = len(self.s.persist or [])
            self.s.persist = []
            save_settings(self.s)
            self.say(f"Ended {n} lasting instruction(s).", DIM)
        elif re.fullmatch(r"every\s+\d+(\.\d+)?\s*s?", low):
            self.s.restyle_every_s = float(re.findall(r"\d+(?:\.\d+)?", low)[0])
            save_settings(self.s)
            self.say(f"Repainting at most every {self.s.restyle_every_s:g}s while you stand still (0 = never).", DIM)
        elif low in ("now", "again", "apply"):
            self.imagine("restyle", "restyle")
        elif m:
            items = list(self.s.persist or [])
            i = int(m.group(1))
            if not 1 <= i <= len(items):
                self.say("Which one? " + self.persist_lines()[0], DIM)
                return
            p = items[i - 1] if isinstance(items[i - 1], dict) else {"text": str(items[i - 1]), "meaning": None}
            p["scope"] = "world" if m.group(2) in ("here", "this world", "only here") else "player"
            items[i - 1] = p
            self.s.persist = items
            save_settings(self.s)
            self.say(f"'{persist_text(p)}' " + ("comes along to every world." if p["scope"] == "player"
                                                else "stays with this world."), DIM)
        else:
            # the painter's language model decides: a lasting look or rule (this world's, or the player's own
            # in every world), or a thing - placed once, since a lasting thing is painted into every view
            self.imagine(a, "persist")

    def unpersist(self, arg: str) -> None:
        items = list(self.s.persist or [])
        a = arg.strip().lower()
        if a in ("all", "*", "everything"):
            return self.persist("off")
        keep = [p for i, p in enumerate(items, 1) if not (a == str(i) or (a and a in persist_text(p).lower()))]
        if len(keep) == len(items):
            self.say("Which one? " + (self.persist_lines()[0] if items else "There are none."), DIM)
            return
        self.s.persist = keep
        save_settings(self.s)
        self.say(f"Ended {len(items) - len(keep)} lasting instruction(s).", DIM)

    def imagine(self, text: str, kind: str, target: str = "view", picture: str | None = None) -> None:
        if self.dream.imagine_pending():
            self.say("Queued: it comes after the change being imagined.", DIM)
        self.dream.request("imagine", text, kind, target, picture)

    # ---- key rules ------------------------------------------------------------------------
    def _reserved_keys(self) -> dict[str, str]:
        return {self.s.keys.get("chat", "return"): "opens chat"}

    def rule_lines(self) -> list[str]:
        if not self.rules:
            return ["No key rules yet. Type one, e.g. 'E spawns a green orb' or 'while I hold P I fly'."]
        return ["Key rules: " + "  ·  ".join(r.describe() for r in self.rules),
                "'E back to normal' or /unbind E ends one; 'reset my controls' ends all."]

    def _save_rules(self) -> None:
        self.s.rules = [r.to_dict() for r in self.rules]
        self.controls.set_rules(self.rules)
        save_settings(self.s)

    def _usual(self, key: str) -> set[str]:
        """What a key does without rules, written as rule buttons: 'e' -> {'interact', 'key:e'}."""
        out = {f"key:{key}"} | {a for a, name in self.s.keys.items() if name == key}
        return out | {"mouse left": {"fire"}, "mouse right": {"aim"}}.get(key, set())

    def add_rule(self, r) -> None:
        label = key_label(r.key)
        if r.action == "keys" and r.when in ("press", "hold", "toggle") and \
                {b.strip() for b in r.arg.split(",")} <= self._usual(r.key):  # "E means interact again"
            if any(x.key == r.key for x in self.rules):
                self.unbind(r.key)
            else:
                self.say(f"{label} already does that.", DIM)
            return
        self.rules = [x for x in self.rules if not (x.key == r.key and x.slot == r.slot)] + [r]
        self._save_rules()
        self.say("New rule - " + r.describe(), GOLD)
        meaning = {v: a for a, v in self.s.keys.items() if a not in ("chat", "chat_alt")}.get(r.key)
        if r.slot == "press" and meaning:
            self.say(f"{label} no longer means {meaning}. Say '{label} back to normal' to undo.", DIM)
        if r.key == self.s.keys.get("chat_alt", "t"):
            self.say(f"{label} no longer opens chat; Enter still does.", DIM)
        elif r.key in rulebook.SOFT_RESERVED:
            self.say(f"While you play, {label} does this rule; it {rulebook.SOFT_RESERVED[r.key]} when the mouse "
                     "is free.", DIM)
        if r.slot == "hold" and not any(x.key == r.key and x.slot == "press" for x in self.rules):
            self.say(f"A quick tap of {label} still does its usual thing; hold it for the rule.", DIM)
        if r.action == "fly":
            self.say("Flight arrives with world memory (being built); the rule is kept until then.", DIM)
        if r.action == "ui" and r.arg in rulebook.INVENTORY_UI:
            self.say("The inventory and hotbar arrive in a later update; the rule is kept until then.", DIM)

    def unbind(self, arg: str) -> None:
        a = arg.strip().lower()
        if a in ("all", "everything", "*"):
            n = len(self.rules)
            self.rules = []
            self._save_rules()
            self.say(f"Removed {n} key rule(s): every key does its usual thing.", DIM)
            return
        m = re.fullmatch(r"(?:(hold(?:ing)?|double[ -]?tap(?:ping)?|release|let go of|tap(?:ping)?|press(?:ing)?)\s+)?"
                         r"(.+)", a)
        how = (m.group(1) or "").replace("-", " ")
        slot = ("hold" if how.startswith("hold") else "double" if how.startswith("double") else
                "release" if how in ("release", "let go of") else "press" if how else None)
        key = rulebook.canon_key(m.group(2)) or (rulebook.canon_key(a) if how else None)
        if key and how and rulebook.canon_key(a) == key:
            slot = None  # the whole thing was a key's name
        if not key:
            self.say("Usage: /unbind KEY  (e.g. /unbind E, /unbind hold E, /unbind right click, /unbind all)", DIM)
            return
        left = [x for x in self.rules if not (x.key == key and (slot is None or x.slot == slot))]
        if len(left) == len(self.rules):
            self.say(f"{key_label(key)} has no {slot + ' ' if slot else ''}rule: it does its usual thing.", DIM)
            return
        self.rules = left
        self._save_rules()
        if any(x.key == key for x in left):
            self.say(f"Removed the {slot} rule of {key_label(key)}; its other rules stay.", DIM)
        else:
            self.say(f"{key_label(key)} is back to normal.", DIM)

    def _on_rule(self, r, on: bool) -> None:
        """A rule's moment came (UI thread): one-shot rules (pictures, Oneiro's own actions, chat lines),
        and flight going on or off."""
        if r.action == "fly":
            if on and not self._told_fly:
                self._told_fly = True
                self.say("Flight arrives with world memory (being built).", DIM)
            return
        if r.action == "none":
            return
        if r.action == "ui":
            self.ui_action(r.arg)
            return
        if r.action == "chat":
            self.submit(r.arg)
            return
        if r.action == "world" and not r.image:  # "H takes me home": a saved place is loaded, not painted
            place = re.sub(r"[^a-z0-9_-]+", "-", re.sub(r"^(the|my) ", "", r.arg.strip().lower())).strip("-")
            if place in self._places():
                self.dream.request("load", place)
                return
        if self.dream.busy or self.dream.imagine_pending():
            self.say("Still imagining the last change...", DIM)
            return
        text, kind = rulebook.prompt_for(r)
        self.say(f"{key_label(r.key)}: " + (f"spawn {r.arg}" if r.action == "spawn" else r.arg), GOLD)
        self.dream.request("imagine", text, kind, r.target, getattr(r, "image", "") or None)

    def ui_action(self, name: str) -> None:
        """Oneiro's own actions a key rule can do (rules.UI_LABEL)."""
        if name == "chat":
            if self.dream.ready:
                self.open_chat()
        elif name == "help":
            self.show_help = not self.show_help
        elif name == "screenshot":
            self.screenshot()
        elif name == "hud":
            self.s.show_hud = not self.s.show_hud
        elif name == "fullscreen":
            self.set_fullscreen(not self.s.fullscreen)
        elif name == "pause":
            self.command("pause")
        elif name == "mouse":
            self.capture(False)
        elif name in rulebook.INVENTORY_UI or name.startswith("slot "):
            if not self._told_items:
                self._told_items = True
                self.say("The inventory and hotbar arrive in a later update.", DIM)

    # ---- events --------------------------------------------------------------------------
    def handle(self, ev, now: float) -> None:
        if ev.type == pygame.QUIT:
            self.running = False
        elif ev.type == pygame.WINDOWFOCUSLOST and not self.autopilot:
            self.capture(False)
            self.dream.request("pause", True)  # don't hog the GPU while alt-tabbed
        elif ev.type == pygame.WINDOWFOCUSGAINED and not self.autopilot:
            self.dream.request("pause", False)
        elif ev.type == pygame.WINDOWRESIZED or ev.type == pygame.WINDOWSIZECHANGED:
            self.dream.out_size = self._size()[::-1]
        elif ev.type == pygame.DROPFILE:
            self.attach_picture(ev.file)
        elif ev.type == pygame.TEXTINPUT and self.chat_open:
            self.chat_text += ev.text
        elif ev.type == pygame.KEYDOWN:
            self.key_down(ev, now)
        elif ev.type == pygame.KEYUP:
            self.controls.key_up(ev.key, now)
        elif ev.type == pygame.MOUSEMOTION:
            if self.captured:
                self.controls.mouse_motion(ev.rel)
        elif ev.type == pygame.MOUSEBUTTONDOWN:
            if not self.captured and not self.chat_open and self.dream.ready:
                self.capture(True)
            else:
                self.controls.mouse_button(ev.button, True, now, pygame.key.get_mods())
        elif ev.type == pygame.MOUSEBUTTONUP:
            self.controls.mouse_button(ev.button, False, now)
        elif ev.type == pygame.MOUSEWHEEL:
            self.controls.wheel(ev.y, pygame.key.get_mods())

    def key_down(self, ev, now: float) -> None:
        k = ev.key
        if self.chat_open:
            if k in (pygame.K_RETURN, pygame.K_KP_ENTER):
                line = self.chat_text
                self.close_chat()
                self.submit(line)
            elif k == pygame.K_ESCAPE:
                self.close_chat()
            elif k == pygame.K_BACKSPACE:
                if not self.chat_text and self.attached:
                    self.take_picture()
                    self.say("Picture removed.", DIM)
                self.chat_text = self.chat_text[:-1]
            elif k == pygame.K_v and ev.mod & pygame.KMOD_CTRL:
                try:
                    self.chat_text += pygame.scrap.get_text() or ""
                except (AttributeError, pygame.error):
                    pass
            return
        if k == pygame.K_ESCAPE:
            if self.show_help:
                self.show_help = False
            else:
                self.capture(False)
            return
        if k in (self.controls.bind["chat"], pygame.K_KP_ENTER, pygame.K_SLASH):
            self._chat_key(k)
        elif self.controls.enabled and self.controls.ruled(k, ev.mod):
            self.controls.key_down(k, now, ev.mod)  # a key rule owns it, even F1-F11 or T
        elif k == pygame.K_F1:
            self.show_help = not self.show_help
        elif k == pygame.K_F2:
            self.screenshot()
        elif k == pygame.K_F3:
            self.s.show_hud = not self.s.show_hud
        elif k == pygame.K_F11:
            self.set_fullscreen(not self.s.fullscreen)
        elif k == self.controls.bind["chat_alt"]:
            self._chat_key(k)
        else:
            self.controls.key_down(k, now, ev.mod)

    def _chat_key(self, k: int) -> None:
        if self.dream.ready:
            self.open_chat()
            if k == pygame.K_SLASH:
                self.chat_text = "/"

    def screenshot(self, name: str | None = None) -> None:
        if self.cur_frame is None:
            return
        from PIL import Image
        shots = WORK / "shots"
        shots.mkdir(parents=True, exist_ok=True)
        path = shots / ((name or datetime.now().strftime("oneiro-%Y%m%d-%H%M%S")) + ".png")
        Image.fromarray(np.ascontiguousarray(self.cur_frame[..., :3])).save(path)
        self.say(f"Saved {path.name}", DIM)

    # ---- drawing ---------------------------------------------------------------------------
    def draw_frame(self, frame, W: int, H: int) -> None:
        if frame is None:
            return
        h, w = frame.shape[:2]
        if self.presenter.version != self.tex_version or self.tex is None:
            if self.tex is None or (self.tex.width, self.tex.height) != (w, h):
                self.tex = Texture(self.ren, (w, h), streaming=True)
            surf = pygame.image.frombuffer(frame, (w, h), "RGBA")
            self.tex.update(surf)
            self.tex_version = self.presenter.version
        self.tex.draw(dstrect=(0, 0, W, H))

    def panel(self, x, y, w, h, alpha=150) -> None:
        self.ren.draw_color = (8, 8, 14, alpha)
        self.ren.fill_rect((x, y, w, h))

    def draw_ui(self, W: int, H: int, now: float) -> None:
        d = self.dream
        if not d.ready:
            self.ren.draw_color = (6, 6, 12, 255)
            self.ren.fill_rect((0, 0, W, H))
            dots = "." * (1 + int(now * 2) % 3)
            self.text.draw("O N E I R O", W // 2 - 60, H // 2 - 50, GOLD)
            msg = d.status if d.error else d.status.rstrip(".") + dots
            tex = self.text.get(msg, RED if d.error else DIM)
            tex.draw(dstrect=(W // 2 - tex.width // 2, H // 2, tex.width, tex.height))
            if d.error:
                self.stext.draw("Details in work/logs/oneiro.log", W // 2 - 110, H // 2 + 30, DIM)
        # no crosshair of our own: the player asked for none unless the dream draws one ("make my
        # crosshair a heart" becomes a lasting instruction, imagine.py)
        if d.busy:
            pulse = 150 + int(60 * abs((now * 1.5) % 2 - 1))
            tex = self.text.get(d.busy, GOLD)
            self.panel(W // 2 - tex.width // 2 - 16, H // 2 - 60, tex.width + 32, 40, pulse)
            tex.draw(dstrect=(W // 2 - tex.width // 2, H // 2 - 52, tex.width, tex.height))
        if d.ready and d.imagine_pending():  # the painter works while the world keeps moving
            what = getattr(d, "imagining", None) or "waking the picture model"
            what = what if len(what) <= 48 else what[:47].rstrip() + "…"
            tex = self.stext.get(f"Imagining: {what}" + "." * (1 + int(now * 2) % 3), GOLD)
            self.panel(W // 2 - tex.width // 2 - 10, 10, tex.width + 20, 24, 120)
            tex.draw(dstrect=(W // 2 - tex.width // 2, 13, tex.width, tex.height))
        if self.s.show_hud and d.ready:
            dream_fps = 4000 / d.gen_ms if d.gen_ms > 0 else 0
            mode = "FLY" if self.controls.flying else "walk"
            hud = f"{self.shown_fps:3.0f} fps · dream {dream_fps:3.0f}/s · {self.s.model} · {mode}"
            if d.paused:
                hud += " · paused"
            w = self.stext.get(hud, DIM).width
            self.panel(8, 8, w + 12, 24, 110)
            self.stext.draw(hud, 14, 11, DIM)
        if not self.captured and d.ready and not self.chat_open:
            msg = "Click to enter the dream  ·  F1 help"
            tex = self.text.get(msg, WHITE)
            self.panel(W // 2 - tex.width // 2 - 12, H - 120, tex.width + 24, 34, 140)
            tex.draw(dstrect=(W // 2 - tex.width // 2, H - 114, tex.width, tex.height))
        # chat log: newest at the bottom, fades after 10 s unless chat is open
        lines = [(t, s, c) for t, s, c in self.log_lines[-8:] if self.chat_open or now - t < 10]
        y = H - 60 - 24 * len(lines)
        for _, s, c in lines:
            w = self.text.get(s, c).width
            self.panel(14, y - 2, w + 16, 24, 120)
            self.text.draw(s, 22, y, c)
            y += 24
        if self.attached_tex is not None:  # the dropped picture waits beside the chat line
            tw, th = self.attached_tex.width, self.attached_tex.height
            x, y = W - 22 - tw, H - 64 - th
            self.panel(x - 6, y - 24, tw + 12, th + 30, 170)
            self.stext.draw("attached", x, y - 21, GOLD)
            self.attached_tex.draw(dstrect=(x, y, tw, th))
        if self.chat_open:
            caret = "|" if int(now * 2) % 2 == 0 else " "
            line = "> " + self.chat_text + caret
            self.panel(14, H - 50, W - 28, 32, 190)
            self.text.draw(line, 22, H - 46, WHITE)
        if self.show_help:
            lines = HELP + [""] + self.rule_lines()[:1] + self.persist_lines()[:1]
            self.panel(W // 2 - 380, 60, 760, 30 + 26 * len(lines), 200)
            for i, h in enumerate(lines):
                if h:
                    gold = h.startswith(("Key rules", "No key", "Always:", "Nothing lasting"))
                    self.stext.draw(h, W // 2 - 365, 76 + 26 * i, GOLD if gold else WHITE)

    # ---- main loop -------------------------------------------------------------------------
    def run(self) -> None:
        log.info("present via %s", self.present_via)
        self.dream.start()
        self.say("Oneiro is waking up. F1 for controls.", DIM)
        clock = pygame.time.Clock()
        fps_t, fps_v = time.perf_counter(), 0
        while self.running:
            now = time.perf_counter()
            if now - fps_t >= 0.5:  # new pictures actually shown per second
                v = self.presenter.version
                self.shown_fps = (v - fps_v) / (now - fps_t)
                fps_t, fps_v = now, v
            for ev in pygame.event.get():
                self.handle(ev, now)
            self.controls.tick(now)  # a key held past hold_seconds turns its hold rule on
            if self.autopilot:
                self.autopilot.tick(now)
            while not self.dream.notices.empty():
                self.say(self.dream.notices.get_nowait(), WHITE)
            while not self.dream.ui_commands.empty():  # chat lines the painter's language model read as commands
                self.command_loose(*self.dream.ui_commands.get_nowait())
            if getattr(self.dream, "settings_changed", False):  # e.g. the painter spelled out a /persist
                self.dream.settings_changed = False
                save_settings(self.s)
            W, H = self._size()
            self.ren.draw_color = (0, 0, 0, 255)
            self.ren.clear()
            frame = self.presenter.pick(now)
            if frame is not None:
                self.cur_frame = frame
            self.draw_frame(self.cur_frame, W, H)
            self.draw_ui(W, H, now)
            self.present()  # releases the GIL during the vsync wait (see gil_free_present)
            clock.tick(240)
            self.ui_fps += 0.05 * (clock.get_fps() - self.ui_fps)
        log.info("bye")
