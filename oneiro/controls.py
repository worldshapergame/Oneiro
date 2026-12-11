"""Player input -> the button codes the dream model was trained on.

Waypoint learned from recorded gameplay where buttons are Windows virtual-key codes (W=0x57,
Space=0x20, Shift=0x10, Ctrl=0x11, mouse 0x01/0x02/0x04/0x05/0x06) and the mouse is raw movement
summed over one generation step. Every key reaches the dream. The player's bound actions are
translated *by meaning*: whatever key is bound to "crouch", the model sees the crouch button of its
training data (Ctrl), and "sprint" becomes Shift. Every other key goes as its own key code.

Key rules typed in chat (rules.py) give a key a meaning per way of pressing it: "press" (a tap; it
replaces the key's usual meaning), "hold" (held longer than HOLD_S), "double" (a second press within
DOUBLE_S), "toggle" (press on, press off) and "release" (let go). A key with a hold rule waits HOLD_S
before deciding: let go sooner and it was a tap (its press rule, or its usual meaning sent as a short
pulse the dream still sees). Chords are keys of their own ("ctrl+e"); without a chord rule, Ctrl+E
uses E's rules. The wheel's two directions are keys too ("wheel up"), one tap per notch.

The main (UI) thread feeds events in and calls tick() every frame (holds turn on there); rule
moments go to the app's `on_rule` callback on the UI thread. The dream thread calls snapshot() once
per generated 4-frame step.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import pygame

log = logging.getLogger("oneiro.controls")

VK_W, VK_A, VK_S, VK_D, VK_E, VK_R = 0x57, 0x41, 0x53, 0x44, 0x45, 0x52
VK_SPACE, VK_SHIFT, VK_CTRL, VK_TAB = 0x20, 0x10, 0x11, 0x09
VK_LMB, VK_RMB, VK_MMB, VK_X1, VK_X2 = 0x01, 0x02, 0x04, 0x05, 0x06


def _build_vk() -> dict[int, int]:
    """pygame key code -> Windows virtual-key code, for every key a keyboard has."""
    K = pygame
    vk: dict[int, int] = {}
    for i in range(26):
        vk[K.K_a + i] = 0x41 + i
    for i in range(10):
        vk[K.K_0 + i] = 0x30 + i
        kp = getattr(K, f"K_KP_{i}", None) or getattr(K, f"K_KP{i}", None)
        if kp is not None:
            vk[kp] = 0x60 + i
    for i in range(1, 16):
        vk[getattr(K, f"K_F{i}")] = 0x6F + i  # F1 = 0x70
    named = {
        "K_SPACE": 0x20, "K_TAB": 0x09, "K_BACKSPACE": 0x08, "K_RETURN": 0x0D, "K_ESCAPE": 0x1B,
        "K_CAPSLOCK": 0x14, "K_LSHIFT": 0x10, "K_RSHIFT": 0x10, "K_LCTRL": 0x11, "K_RCTRL": 0x11,
        "K_LALT": 0x12, "K_RALT": 0x12, "K_PAUSE": 0x13, "K_PAGEUP": 0x21, "K_PAGEDOWN": 0x22,
        "K_END": 0x23, "K_HOME": 0x24, "K_LEFT": 0x25, "K_UP": 0x26, "K_RIGHT": 0x27, "K_DOWN": 0x28,
        "K_INSERT": 0x2D, "K_DELETE": 0x2E, "K_KP_MULTIPLY": 0x6A, "K_KP_PLUS": 0x6B,
        "K_KP_MINUS": 0x6D, "K_KP_PERIOD": 0x6E, "K_KP_DIVIDE": 0x6F, "K_KP_ENTER": 0x0D,
        "K_NUMLOCK": 0x90, "K_NUMLOCKCLEAR": 0x90, "K_SCROLLLOCK": 0x91, "K_SCROLLOCK": 0x91,
        "K_MENU": 0x5D, "K_SEMICOLON": 0xBA, "K_EQUALS": 0xBB, "K_COMMA": 0xBC, "K_MINUS": 0xBD,
        "K_PERIOD": 0xBE, "K_SLASH": 0xBF, "K_BACKQUOTE": 0xC0, "K_LEFTBRACKET": 0xDB,
        "K_BACKSLASH": 0xDC, "K_RIGHTBRACKET": 0xDD, "K_QUOTE": 0xDE,
    }
    for name, code in named.items():
        k = getattr(K, name, None)
        if k is not None:
            vk[k] = code
    return vk


VK = _build_vk()
# pygame mouse button -> VK. Buttons 4/5 are the wheel (it comes as MOUSEWHEEL); 6/7 are the side buttons.
MOUSE_VK = {1: VK_LMB, 2: VK_MMB, 3: VK_RMB, 6: VK_X1, 7: VK_X2}
MOUSE_BUTTON = {"mouse left": 1, "mouse middle": 2, "mouse right": 3, "mouse 4": 6, "mouse 5": 7}
# dream buttons a rule can press, by meaning (the buttons of the model's training data)
BUTTON_VK = {"fire": VK_LMB, "aim": VK_RMB, "jump": VK_SPACE, "crouch": VK_CTRL, "sprint": VK_SHIFT,
             "interact": VK_E, "reload": VK_R, "forward": VK_W, "back": VK_S, "left": VK_A, "right": VK_D}


def key_vk(name: str) -> int | None:
    """Canonical key name (rules.py) -> the VK code the dream knows."""
    if name in MOUSE_BUTTON:
        return MOUSE_VK[MOUSE_BUTTON[name]]
    try:
        return VK.get(pygame.key.key_code(name))
    except (ValueError, pygame.error):
        return None


HOLD_S, DOUBLE_S = 0.25, 0.3  # held longer = a hold; a second press sooner = a double tap
PULSE_STEPS = 2               # a tap the dream must see lasts this many generation steps (~130 ms)
ONE_SHOT = {"edit", "spawn", "world", "ui", "chat", "none"}  # happen once; "keys" and "fly" last
SLOT = {"press": "press", "toggle": "press", "hold": "hold", "double": "double", "release": "release"}
_MODS = (("ctrl", pygame.KMOD_CTRL), ("shift", pygame.KMOD_SHIFT), ("alt", pygame.KMOD_ALT))
_MOD_KEYS = {pygame.K_LCTRL, pygame.K_RCTRL, pygame.K_LSHIFT, pygame.K_RSHIFT, pygame.K_LALT, pygame.K_RALT}


def chord(mods: int) -> str:
    """pygame modifier flags -> 'ctrl', 'ctrl+shift', '' (the order rules.canon_key writes)."""
    return "+".join(name for name, flag in _MODS if mods & flag)


def trigger_of(key: str) -> tuple[str, str, int] | None:
    """Canonical rule key ('e', 'ctrl+e', 'mouse left', 'wheel up') -> (chord, kind, code):
    kind 'k' = keyboard (pygame key code), 'm' = mouse button, 'w' = wheel (+1 up, -1 down)."""
    mods, base = "", key
    if "+" in key.rstrip("+"):
        mods, _, base = key.rpartition("+")
    if base in MOUSE_BUTTON:
        return mods, "m", MOUSE_BUTTON[base]
    if base in ("wheel up", "wheel down"):
        return mods, "w", 1 if base == "wheel up" else -1
    try:
        return mods, "k", pygame.key.key_code(base)
    except (ValueError, pygame.error):
        return None


@dataclass
class Snapshot:
    buttons: set[int]
    mouse: tuple[float, float]
    scroll: int
    flying: bool


class _Press:
    """One physical press of a key or mouse button, from down to up.
    state: 'default' (the key's usual meaning reaches the dream), 'rule' (its press rule is on),
    'pending' (it has a hold rule: tap or hold is not decided yet), 'hold' (its hold rule is on),
    'none' (the press belonged to a double-tap rule)."""
    __slots__ = ("rules", "t0", "state", "default", "extra")

    def __init__(self, rules: dict, t0: float, default: frozenset):
        self.rules, self.t0, self.default = rules, t0, default
        self.state = "default"
        self.extra = None  # a double-tap "keys" rule pressed on top while this press lasts


class Controls:
    def __init__(self, settings):
        self.s = settings
        self._lock = threading.Lock()
        self._presses: dict[tuple, _Press] = {}   # ("k", pygame key) / ("m", mouse button) -> press
        self._dx = 0.0
        self._dy = 0.0
        self._scroll = 0
        self._fly_toggle = False
        self._toggled: dict[str, object] = {}     # rule key -> its "keys" toggle rule, while on
        self._pulse: dict[int, int] = {}           # VK -> generation steps left (taps the dream must see)
        self._last_down: dict[tuple, float] = {}   # trigger -> time of its last press (double taps)
        self._last_input = time.perf_counter()     # the player's last press, let-go, mouse move or scroll
        self._rules: dict[tuple, dict] = {}        # (chord, kind, code) -> {slot: Rule}
        self.on_rule = None   # app callback(rule, on) on the UI thread: one-shot rules, flight
        self.enabled = False  # True only while the mouse is captured and chat is closed
        self.hold_s = float(getattr(settings, "hold_seconds", HOLD_S) or HOLD_S)
        self.double_s = float(getattr(settings, "double_seconds", DOUBLE_S) or DOUBLE_S)
        self.bind = {action: pygame.key.key_code(name) for action, name in settings.keys.items()}
        self._meaning = {self.bind[a]: vk for a, vk in (
            ("forward", VK_W), ("back", VK_S), ("left", VK_A), ("right", VK_D), ("interact", VK_E),
            ("jump", VK_SPACE), ("crouch", VK_CTRL), ("sprint", VK_SHIFT))}

    # ---- rules -----------------------------------------------------------------------
    def set_rules(self, rules) -> None:
        table: dict = {}
        for r in rules:
            t = trigger_of(r.key)
            if t is None:
                log.warning("rule for unknown key %r ignored", r.key)
                continue
            table.setdefault(t, {})[SLOT.get(r.when, "press")] = r
        with self._lock:
            self._rules = table
            self._toggled = {}
            if not any(r.action == "fly" for r in rules):
                self._fly_toggle = False

    def _rules_for(self, mods: int, kind: str, code: int) -> tuple[tuple, dict]:
        c = "" if (kind == "k" and code in _MOD_KEYS) else chord(mods)
        if c and (c, kind, code) in self._rules:
            return (c, kind, code), self._rules[(c, kind, code)]
        return ("", kind, code), self._rules.get(("", kind, code), {})

    def ruled(self, key: int, mods: int = 0) -> bool:
        """Does a rule own this keyboard key? (Then it wins over F1-F11 and the second chat key.)"""
        return bool(self._rules_for(mods, "k", key)[1])

    def _rule_buttons(self, rule) -> set[int]:
        out = set()
        for b in rule.arg.split(","):
            b = b.strip()
            vk = key_vk(b[4:]) if b.startswith("key:") else BUTTON_VK.get(b)
            if vk is not None:
                out.add(vk)
        return out

    def _default_vks(self, kind: str, code: int) -> frozenset:
        if kind == "k":
            vk = self._meaning.get(code, VK.get(code))
            return frozenset() if vk is None else frozenset({vk})
        if kind == "m" and getattr(self.s, "mouse_buttons", True):
            return frozenset({MOUSE_VK[code]})  # left click = fire: the dream draws a gun
        return frozenset()

    @staticmethod
    def _active(p: _Press):
        """The lasting rule a press keeps on (keys / fly), if any."""
        r = p.rules.get("press") if p.state == "rule" else p.rules.get("hold") if p.state == "hold" else None
        return r if r is not None and r.action in ("keys", "fly") and r.when != "toggle" else None

    # rule moments; called under the lock, app callbacks collected in `calls` and made after it
    def _flip_fly(self, rule, calls: list) -> None:
        self._fly_toggle = not self._fly_toggle
        calls.append((rule, self._fly_toggle))

    def _pulse_buttons(self, vks) -> None:
        for vk in vks:
            self._pulse[vk] = max(self._pulse.get(vk, 0), PULSE_STEPS)

    def _moment(self, rule, calls: list, tapped: bool = False) -> None:
        """A rule's moment came: a press (or, for a key that also has a hold rule, the let-go of a
        tap), a double tap, a let-go, a wheel notch."""
        if rule.action == "fly":
            if rule.when == "hold":
                calls.append((rule, True))
            else:
                self._flip_fly(rule, calls)
        elif rule.action == "keys":
            if rule.when == "toggle":
                if self._toggled.pop(rule.key, None) is None:
                    self._toggled[rule.key] = rule
            elif tapped:
                self._pulse_buttons(self._rule_buttons(rule))
            # else: pressed for as long as the key is held (snapshot)
        else:
            calls.append((rule, True))

    def _tell(self, calls: list) -> None:
        for rule, on in calls:
            if self.on_rule is not None:
                self.on_rule(rule, on)

    @property
    def flying(self) -> bool:
        with self._lock:
            return self._fly_toggle or any((self._active(p) is not None and self._active(p).action == "fly")
                                           for p in self._presses.values())

    # ---- fed by the UI thread -------------------------------------------------
    def _down(self, pid: tuple, kind: str, code: int, now: float | None, mods: int) -> None:
        if not self.enabled:
            return
        now = time.perf_counter() if now is None else now
        calls: list = []
        with self._lock:
            if pid in self._presses:
                return  # key repeat
            self._last_input = now
            trig, rules = self._rules_for(mods, kind, code)
            p = _Press(rules, now, self._default_vks(kind, code))
            self._presses[pid] = p
            dbl = rules.get("double")
            last = self._last_down.get(trig, -1e9)
            self._last_down[trig] = now
            if dbl is not None and now - last <= self.double_s:
                self._last_down[trig] = -1e9  # a third press starts a new pair
                if dbl.action == "keys":
                    p.extra = dbl             # "double-tap W to sprint": W still walks, plus sprint
                elif dbl.action == "fly":
                    self._flip_fly(dbl, calls)  # Space still jumps (and, with flight, will rise)
                else:
                    calls.append((dbl, True))
                    p.state = "none"          # the second tap was the rule's, not the key's
            if p.state != "none":
                press, hold = rules.get("press"), rules.get("hold")
                if hold is not None:
                    p.state = "pending"       # tap or hold? key_up or tick() decides
                elif press is not None:
                    p.state = "rule"
                    self._moment(press, calls)
        self._tell(calls)

    def _up(self, pid: tuple, now: float | None = None) -> None:
        now = time.perf_counter() if now is None else now
        calls: list = []
        with self._lock:
            p = self._presses.pop(pid, None)
            if p is None:
                return
            self._last_input = now
            if p.state == "pending":
                hold = p.rules.get("hold")
                if hold is not None and now - p.t0 >= self.hold_s:
                    # held long enough, but no tick() saw it (the UI thread stalled): still a hold
                    if hold.action in ONE_SHOT:
                        calls.append((hold, True))
                else:  # let go before HOLD_S: it was a tap
                    press = p.rules.get("press")
                    if press is None:
                        self._pulse_buttons(p.default)  # the key's usual meaning, as a short pulse
                    else:
                        self._moment(press, calls, tapped=True)
            rel = p.rules.get("release")
            if rel is not None and p.state != "none":
                self._moment(rel, calls, tapped=True)
        self._tell(calls)

    def tick(self, now: float | None = None) -> None:
        """Every UI frame: a key held past HOLD_S turns its hold rule on."""
        now = time.perf_counter() if now is None else now
        calls: list = []
        with self._lock:
            for p in self._presses.values():
                if p.state == "pending" and now - p.t0 >= self.hold_s:
                    p.state = "hold"
                    hold = p.rules["hold"]
                    if hold.action in ONE_SHOT or hold.action == "fly":
                        calls.append((hold, True))
        self._tell(calls)

    def key_down(self, key: int, now: float | None = None, mods: int = 0) -> None:
        self._down(("k", key), "k", key, now, mods)

    def key_up(self, key: int, now: float | None = None) -> None:
        self._up(("k", key), now)

    def mouse_motion(self, rel) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._dx += rel[0]
            self._dy += rel[1]
            if rel[0] or rel[1]:
                self._last_input = time.perf_counter()

    def mouse_button(self, button: int, pressed: bool, now: float | None = None, mods: int = 0) -> None:
        if button not in MOUSE_VK:
            return  # 4/5 are the wheel, which arrives as MOUSEWHEEL
        if pressed:
            self._down(("m", button), "m", button, now, mods)
        else:
            self._up(("m", button), now)

    def wheel(self, y: int, mods: int = 0) -> None:
        if not self.enabled or not y:
            return
        calls: list = []
        with self._lock:
            self._last_input = time.perf_counter()
            _, rules = self._rules_for(mods, "w", 1 if y > 0 else -1)
            rule = rules.get("press")
            if rule is None:
                self._scroll += y
            else:
                self._moment(rule, calls, tapped=True)  # one notch, one moment
        self._tell(calls)

    def idle_seconds(self, now: float | None = None) -> float:
        """How long the player has rested: seconds since the last press, let-go, mouse move or scroll;
        0 while a key or button is held. The painter waits for rest before work that costs frames."""
        now = time.perf_counter() if now is None else now
        with self._lock:
            return 0.0 if self._presses else max(0.0, now - self._last_input)

    def hold(self, action: str, on: bool) -> None:
        """Press or release a bound action directly (autopilot, tests)."""
        key = self.bind[action]
        with self._lock:
            if on:
                self._presses[("k", key)] = _Press({}, time.perf_counter(), self._default_vks("k", key))
            else:
                self._presses.pop(("k", key), None)

    def release_all(self) -> None:
        with self._lock:
            self._presses.clear()
            self._toggled.clear()
            self._pulse.clear()
            self._dx = self._dy = 0.0
            self._scroll = 0

    # ---- taken by the dream thread ---------------------------------------------
    def snapshot(self) -> Snapshot:
        b: set[int] = set()
        with self._lock:
            flying = self._fly_toggle
            for p in self._presses.values():
                if p.state == "default":
                    b |= p.default
                else:
                    r = self._active(p)
                    if r is not None and r.action == "keys":
                        b |= self._rule_buttons(r)
                    elif r is not None:
                        flying = True
                if p.extra is not None:
                    b |= self._rule_buttons(p.extra)
            for r in self._toggled.values():
                b |= self._rule_buttons(r)
            for vk in list(self._pulse):
                b.add(vk)
                self._pulse[vk] -= 1
                if self._pulse[vk] <= 0:
                    del self._pulse[vk]
            dx, dy, sc = self._dx, self._dy, self._scroll
            self._dx = self._dy = 0.0
            self._scroll = 0
        k = self.s.mouse_sensitivity
        scroll = (sc > 0) - (sc < 0)
        return Snapshot(buttons=b, mouse=(float(round(dx * k)), float(round(dy * k))), scroll=scroll, flying=flying)
