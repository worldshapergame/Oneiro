"""Key rules typed in chat.

    "E spawns a green orb"                    -> press E: a green orb appears where you look
    "E turns what I'm looking at into fire"   -> press E: the thing under the crosshair becomes fire
    "while I hold P I can fly"                -> hold P: fly
    "Q shoots" / "hold C to crouch"           -> Q / C press the dream's own buttons (fire, crouch)
    "R takes me to Paris"                     -> press R: a new place
    "hold E to fly" / "tap E to spawn a tree" -> a tap and a hold of one key can differ
    "double-tap space to fly"                 -> two presses within controls.DOUBLE_S
    "when I let go of E it explodes"          -> on release
    "ctrl+E takes me to Paris"                -> chords are keys of their own
    "scroll up selects the next slot"         -> the wheel's directions are keys
    "K takes a screenshot", "Tab opens the inventory", "U runs /undo", "J types 'make it night'",
    "Space does nothing"                      -> Oneiro's own actions, any chat line, or nothing

parse(text) returns a Rule, a RuleProblem (it is a rule, but can't be used as typed) or None
(not a rule: the line is an ordinary change). A rule replaces the key's usual meaning; keys without
a rule go to the dream as the Windows key codes it was trained on.

Keys are stored by canonical name: pygame's key names ("e", "space", "left shift", "f5", "[5]" for
numpad 5), "mouse left|right|middle|4|5", "wheel up|down", and chords "ctrl+shift+e" (ctrl, shift, alt
in that order).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields

# ---- keys ---------------------------------------------------------------------------------------

# (pattern, canonical name); first full match wins, so longer phrases come first
_KEY_WORDS: list[tuple[str, str]] = [
    (r"(?:mouse )?(?:scroll ?wheel|wheel|scroll)(?:ing)? ?up", "wheel up"),
    (r"(?:mouse )?(?:scroll ?wheel|wheel|scroll)(?:ing)? ?down", "wheel down"),
    (r"left[ -]?(?:mouse[ -]?)?(?:click|button)|left mouse|mouse ?(?:button ?)?1|lmb|m1", "mouse left"),
    (r"right[ -]?(?:mouse[ -]?)?(?:click|button)|right mouse|mouse ?(?:button ?)?2|rmb|m2", "mouse right"),
    (r"middle[ -]?(?:mouse[ -]?)?(?:click|button)|middle mouse|(?:mouse ?)?(?:wheel|scroll)[ -]?(?:click|button)"
     r"|mouse ?(?:button ?)?3|mmb|m3", "mouse middle"),
    (r"mouse ?(?:button ?)?4|x1|m4|(?:mouse )?back (?:side )?button|(?:mouse )?side button", "mouse 4"),
    (r"mouse ?(?:button ?)?5|x2|m5|(?:mouse )?forward (?:side )?button", "mouse 5"),
    (r"(?:mouse )?click|mouse ?button|mouse", "mouse left"),
    (r"space ?bar|space", "space"),
    (r"left shift|lshift", "left shift"), (r"right shift|rshift", "right shift"), (r"shift", "left shift"),
    (r"left (?:ctrl|control)|lctrl", "left ctrl"), (r"right (?:ctrl|control)|rctrl", "right ctrl"),
    (r"ctrl|control", "left ctrl"),
    (r"left alt|lalt", "left alt"), (r"right alt|ralt|alt ?gr", "right alt"), (r"alt", "left alt"),
    (r"tab", "tab"), (r"caps ?lock", "caps lock"), (r"back ?space", "backspace"),
    (r"delete|del", "delete"), (r"insert|ins", "insert"), (r"home", "home"), (r"end", "end"),
    (r"page ?up|pg ?up", "page up"), (r"page ?down|pg ?down|pg ?dn", "page down"),
    (r"(?:up arrow|arrow up|up)", "up"), (r"(?:down arrow|arrow down|down)", "down"),
    (r"(?:left arrow|arrow left|left)", "left"), (r"(?:right arrow|arrow right|right)", "right"),
    (r"escape|esc", "escape"), (r"numpad enter|keypad enter", "enter"), (r"enter|return", "return"),
    (r"comma", ","), (r"period|full stop|dot", "."), (r"semicolon", ";"), (r"apostrophe|quote", "'"),
    (r"minus|dash|hyphen", "-"), (r"equals|plus", "="), (r"left bracket|bracket", "["), (r"right bracket", "]"),
    (r"backslash", "\\"), (r"back ?tick|backquote|tilde|grave", "`"), (r"slash", "/"),
]
_KEY_ALT = "|".join(p for p, _ in _KEY_WORDS)
_FKEY = r"f(?:1[0-5]|[1-9])"
_NUMPAD = r"(?:numpad|num pad|keypad|num) ?[0-9]"
_MOD_RE = r"(?:ctrl|control|shift|alt)"
# a key as written in a sentence; single letters/digits may be quoted: 'E', "e", `e`; chords: ctrl+e
KEY_RE = rf"(?:(?:{_MOD_RE}\s*[+-]\s*)*(?:{_NUMPAD}|{_FKEY}|{_KEY_ALT}|[a-z0-9]))"
_Q = r"""['"`‘’“”]?"""


def canon_key(s: str) -> str | None:
    """'Left Click' -> 'mouse left', 'E' -> 'e', 'numpad 5' -> '[5]'. None if not a key."""
    s = re.sub(r"\s+", " ", s.strip().strip("'\"`‘’“”").lower())
    s = re.sub(r"^(?:the )?(?:key |button )?", "", s)
    s = re.sub(r" (?:key|button)$", "", s) if not re.fullmatch(r".*(?:mouse|side|back|forward) button", s) else s
    if s in _MOUSE_NAMES or s in ("wheel up", "wheel down"):
        return s
    m = re.fullmatch(rf"((?:{_MOD_RE}\s*[+-]\s*)+)(.+)", s)
    if m:  # a chord: 'Ctrl + E' -> 'ctrl+e'
        base = canon_key(m.group(2))
        if base is None or "+" in base.rstrip("+"):
            return None
        mods = {"ctrl" if x in ("ctrl", "control") else x for x in re.findall(_MOD_RE, m.group(1))}
        return "+".join([x for x in ("ctrl", "shift", "alt") if x in mods] + [base])
    if re.fullmatch(_NUMPAD, s):
        return f"[{s[-1]}]"
    if re.fullmatch(_FKEY, s):
        return s
    for pat, name in _KEY_WORDS:
        if re.fullmatch(pat, s):
            return name
    if re.fullmatch(r"[a-z0-9]", s):
        return s
    return None


_MOUSE_NAMES = {"mouse left": "Left click", "mouse right": "Right click", "mouse middle": "Middle click",
                "mouse 4": "Mouse 4", "mouse 5": "Mouse 5"}


def key_label(key: str) -> str:
    """Canonical name -> how the HUD writes it: 'E', 'Space', 'Left click', 'Numpad 5', 'Ctrl+E'."""
    if "+" in key.rstrip("+"):
        mods, _, base = key.rpartition("+")
        return "+".join(m.title() for m in mods.split("+")) + "+" + key_label(base)
    if key in ("wheel up", "wheel down"):
        return "Scroll " + key[6:]
    if key in _MOUSE_NAMES:
        return _MOUSE_NAMES[key]
    if re.fullmatch(r"\[[0-9]\]", key):
        return f"Numpad {key[1]}"
    if len(key) == 1 or re.fullmatch(_FKEY, key):
        return key.upper()
    return key.title().replace("Ctrl", "Ctrl")


def keys_in(text: str) -> list[str]:
    """Every key a sentence names, canonical, in order ('can you free up E and Q' -> ['e', 'q', ...]).
    Loose: common words that are key names ('up', 'end') count too; callers keep the keys they expect."""
    out: list[str] = []
    for m in re.finditer(rf"(?<![\w+]){_Q}({KEY_RE}){_Q}(?![\w+])", text.lower()):
        k = canon_key(m.group(1))
        if k and k not in out:
            out.append(k)
    return out


# keys Oneiro itself needs (canonical name -> what it does): never a rule's
RESERVED = {"escape": "frees the mouse", "return": "opens chat", "enter": "opens chat", "/": "types a command"}
# Oneiro's own keys a rule may take over (the app tells the player what the key stops doing)
SOFT_RESERVED = {"f1": "shows help", "f2": "takes screenshots", "f3": "hides the HUD", "f11": "switches fullscreen"}


# ---- rules --------------------------------------------------------------------------------------

@dataclass
class Rule:
    key: str             # canonical key name (see module doc)
    when: str            # "press" (a tap) | "hold" (held past controls.HOLD_S) | "double" (double tap)
    #                      | "toggle" (press on, press off) | "release" (let go)
    action: str          # "edit" | "spawn" | "world" (pictures) | "keys" (dream buttons) | "fly"
    #                      | "ui" (Oneiro's own: chat, help, screenshot, inventory...) | "chat" (a line, as if
    #                      typed) | "none" (the key does nothing)
    arg: str = ""        # edit/spawn/world: what to paint; keys: comma list of dream buttons (BUTTONS);
    #                      ui: UI_LABEL name; chat: the line
    target: str = "view"  # "look": the thing under the crosshair; "view": the whole view
    text: str = ""       # what the player typed
    image: str = ""      # a dropped picture the key paints with ("E places this"), work/refs/...

    @property
    def slot(self) -> str:
        """One key holds one rule per slot, side by side: a tap and a hold of E can differ."""
        return "press" if self.when == "toggle" else self.when

    def describe(self) -> str:
        k = key_label(self.key)
        how = {"hold": "hold ", "double": "double-tap ", "release": "let go of "}.get(self.when, "")
        if self.action == "fly":
            return f"hold {k}: fly" if self.when == "hold" else f"{how}{k}: fly on/off"
        if self.action == "keys":
            what = ", ".join(BUTTON_LABEL.get(b, key_label(b[4:]) if b.startswith("key:") else b)
                             for b in self.arg.split(","))
            return f"{how or ('toggle ' if self.when == 'toggle' else '')}{k}: {what}"
        if self.action == "ui":
            return f"{how}{k}: {ui_label(self.arg)}"
        if self.action == "chat":
            return f"{how}{k}: " + (f"runs {self.arg}" if self.arg.startswith("/") else f"says '{self.arg}'")
        if self.action == "none":
            return f"{how}{k}: nothing"
        pic = " (your picture)" if self.image else ""
        if self.action == "spawn":
            return f"{how}{k}: spawn {self.arg}{pic} where you look"
        if self.action == "world":
            return f"{how}{k}: take me into your picture" if self.image else f"{how}{k}: take me to {self.arg}"
        return f"{how}{k}: {self.arg}{pic}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Rule | None":
        names = {f.name for f in fields(cls)}
        try:
            r = cls(**{k: v for k, v in d.items() if k in names})
        except TypeError:
            return None
        return r if canon_key(r.key) == r.key or r.key in _MOUSE_NAMES or r.key.startswith("[") else None


@dataclass
class RuleProblem:
    message: str


# dream buttons a rule can press, by meaning (controls.py turns them into the trained key codes)
BUTTONS = ("fire", "aim", "jump", "crouch", "sprint", "interact", "reload", "forward", "back", "left", "right")
BUTTON_LABEL = {"fire": "fire (left click)", "aim": "aim (right click)", "jump": "jump", "crouch": "crouch",
                "sprint": "sprint", "interact": "interact", "reload": "reload", "forward": "walk forward",
                "back": "walk back", "left": "step left", "right": "step right"}

_I = r"(?:i|you|we|the player|u)"
_HOLD = r"(?:hold(?:ing)?(?: down)?|keep(?: holding)?(?: down)?|am holding|'m holding|m holding|press and hold|hold and keep)"
_PRESS = r"(?:press(?:es)?|hit|tap|click|push|use|smash|type|pressed)"
_K = rf"(?:the )?(?:key |button )?{_Q}(?P<key>{KEY_RE}){_Q}(?: key| button)?"
_THEN = r"[,:;]?\s*(?:then\s+|,\s*)?"
_DOUBLE = r"(?:double[ -]?(?:tap|click|press|hit)(?:s|ped|ping|ed|ing)?)"
_TWICE = r"(?:twice|two times|2 times|double)"
_PRESSING = r"(?:press(?:es|ing|ed)?|hit(?:s|ting)?|tap(?:s|ping|ped)?|click(?:s|ing|ed)?|push(?:es|ing|ed)?)"
_RELEASE = r"(?:release|let go of|lift (?:my finger )?off|stop holding|stop pressing)"
_FOR_A_BIT = r"(?:\s+for (?:a |one |half a |a few )?(?:second|moment|while|bit|sec)s?)?"
_WHEN = r"(?:when(?:ever)?|if|each time|every time|once|as soon as|after)"
_TO = r"(?:(?:to|and|for|so)\s+)?"

# (regex, when); tried in order, first match wins
_FORMS: list[tuple[str, str]] = [
    # double taps first: the press forms would read "press E twice" as a press
    (rf"^(?:{_WHEN} {_I} )?{_DOUBLE} {_K}{_THEN}{_TO}(?P<rest>.+)$", "double"),
    (rf"^(?:{_WHEN} {_I} )?{_PRESSING} {_K} {_TWICE}{_THEN}{_TO}(?P<rest>.+)$", "double"),
    (rf"^(?P<rest>.+?),?\s+(?:{_WHEN} {_I} |by ){_DOUBLE} {_K}$", "double"),
    (rf"^(?P<rest>.+?),?\s+(?:{_WHEN} {_I} |by ){_PRESSING} {_K} {_TWICE}$", "double"),
    # let go
    (rf"^{_WHEN} {_I} {_RELEASE} {_K}{_THEN}(?P<rest>.+)$", "release"),
    (rf"^(?:releasing|letting go of) {_K}{_THEN}(?P<rest>.+)$", "release"),
    (rf"^(?P<rest>.+?),?\s+{_WHEN} {_I} {_RELEASE} {_K}$", "release"),
    # holds
    (rf"^long[ -]?press(?:es|ing)? {_K}{_FOR_A_BIT}{_THEN}{_TO}(?P<rest>.+)$", "hold"),
    (rf"^(?:while|when(?:ever)?|as long as|if) {_I} {_HOLD} {_K}{_FOR_A_BIT}{_THEN}(?P<rest>.+)$", "hold"),
    (rf"^(?:holding|keeping)(?: down)? {_K}{_FOR_A_BIT}{_THEN}(?P<rest>.+)$", "hold"),
    (rf"^(?:press and )?hold(?: down)? {_K}{_FOR_A_BIT}\s+(?:to|and|for|so)\s+(?P<rest>.+)$", "hold"),
    (rf"^(?P<rest>.+?),?\s+(?:while|when(?:ever)?|as long as|if) {_I} {_HOLD} {_K}$", "hold"),
    (rf"^(?P<rest>.+?),?\s+by holding(?: down)? {_K}$", "hold"),
    (rf"^(?:when(?:ever)?|if|each time|every time|once|after|as soon as) {_I} {_PRESS} {_K}{_THEN}(?P<rest>.+)$",
     "press"),
    (rf"^(?:when(?:ever)?|if|each time|every time|once|as soon as) {_I} (?P<key>(?:left|right|middle)[ -]?click)s?"
     rf"{_THEN}(?P<rest>.+)$", "press"),
    (rf"^(?:pressing|hitting|tapping|clicking|pushing) {_K}{_THEN}(?P<rest>.+)$", "press"),
    (rf"^(?:press|hit|tap|click|push|use) {_K}\s+(?:to|and|for|so)\s+(?P<rest>.+)$", "press"),
    (rf"^(?P<rest>.+?),?\s+(?:when(?:ever)?|if|each time|every time|once) {_I} {_PRESS} {_K}$", "press"),
    (rf"^(?P<rest>.+?),?\s+by (?:pressing|hitting|tapping|clicking) {_K}$", "press"),
    (rf"^(?:bind|map|set|assign|put)\s+{_K}\s+(?:to|as|for|so (?:it|that it))\s+(?P<rest>.+)$", "press"),
    (rf"^(?:bind|map|assign|put)\s+(?P<rest>.+?)\s+(?:to|on)\s+{_K}$", "press"),
    (rf"^(?:make|let|have)\s+{_K}\s+(?P<rest>.+)$", "press"),
    (rf"^{_K}\s*(?:[:=]|->|→)\s*(?P<rest>.+)$", "press"),
]

_VERBS = ("spawn summon create add place put drop throw launch cast conjure shoot fire change turn transform "
          "convert set light burn freeze explode destroy remove delete erase open close bring take teleport send "
          "toggle let give grow paint color colour fill clear reset start stop switch trigger zoom aim reload jump "
          "crouch sprint run fly float hover enable activate call shrink enlarge flood melt break build raise lower "
          "move rotate flip spin swap replace cover wrap make do is act work mean become duplicate clone copy "
          "generate produce attack go travel warp transport hurl fling blast spray rain walk step strafe interact "
          "duck sneak pick restart undo save pause quit select choose equip unequip use hide show type say write "
          "execute free unlock holster draw scroll snap").split()
_VERB_RE = r"(?:" + "|".join(sorted(_VERBS, key=len, reverse=True)) + r")(?:s|es|ies)?"
_FORMS.append((rf"^{_K}\s+(?:now\s+|will\s+|should\s+|always\s+|also\s+|can\s+)?(?P<rest>{_VERB_RE}\b.*)$", "press"))
_MAKE_FORM, _BARE_FORM = _FORMS[-3][0], _FORMS[-1][0]  # "make E shoot", "E shoots": the key is only a word


def _third(v: str) -> str:
    if v.endswith("y") and v[-2:-1] not in "aeiou":
        return v[:-1] + "ies"
    return v + ("es" if v.endswith(("s", "sh", "ch", "x", "z", "o")) else "s")


# "a" and "i" are keys and words: "make a red door", "a fire in the fireplace", "I can fly". In the two forms
# where only the word order says "key", they count as keys only when written like one: "A spawns a tree",
# "make A shoot", "'a' jumps", "the A key ..."
_WORD_KEYS = {"a", "i"}
_THIRD_RE = r"(?:is|does|has|" + "|".join(sorted({_third(v) for v in _VERBS}, key=len, reverse=True)) + r")\b"


def _written_as_key(t: str, m, pat: str) -> bool:
    k0, k1 = m.span("key")
    if (k0 and t[k0 - 1] in "'\"`‘’“”") or re.match(r"\s*(?:key|button)\b", t[k1:], re.I) \
            or re.search(r"\b(?:key|button)\s*$", t[:k0], re.I):
        return True
    if pat == _BARE_FORM:  # "A spawns a tree", not "I spawn a tree" / "I can fly" / "A fire in the fireplace"
        return re.match(_THIRD_RE, t[m.start("rest"):].lower()) is not None and \
            not re.search(r"\b(?:will|should|can)\b", t[k1:m.start("rest")].lower())
    return t[k0:k1].isupper() and re.match(rf"{_VERB_RE}\b", t[m.start("rest"):].lower()) is not None

_FLY_WORD = r"(?:fly|flying|flight|levitat\w*|float(?:ing)?|hover(?:ing)?|soar(?:ing)?|go up|rise|ascend)"
_FLY = [
    rf"^(?:i|you|we)?\s*(?:can |could |will |'ll |get to |start to |start |begin to |am able to |be able to )?{_FLY_WORD}\b",
    rf"^(?:lets?|makes?|allows?|enables?|helps?) (?:me|you|us|the player) (?:to )?{_FLY_WORD}\b",
    r"^(?:toggles?|enables?|activates?|turns? on|starts?|switch(?:es)?(?: on| to)?)\s+(?:the\s+)?"
    r"(?:fly(?:ing)?|flight|levitation|hover(?:ing)?)(?:\s+mode)?\b",
    r"^(?:fly(?:ing)?|flight|levitation)(?: mode)?$",
]
_TOGGLE = r"\b(?:toggles?|on and off|on/off|switch(?:es)? (?:on|off)|start(?:s)? and stop(?:s)?)\b"

_LOOK = (r"(?:what|whatever|the thing|the object|everything|anything|whoever|who)\s+(?:i'?m|i am|im|you'?re|you are|i)\s+"
         r"(?:looking at|look at|aiming at|aim at|pointing at|point at|facing|see|staring at)"
         r"|the (?:thing|object|stuff) (?:in front of me|ahead of me|ahead)"
         r"|where (?:i'?m|i am|im|i) (?:looking|aiming|pointing|look|aim|point)")
_DEICTIC = r"\b(?:this|that|it|these|those|there|here)\b"

_SPAWN_ALWAYS = r"(?:spawn|summon|create|place|put|drop|conjure|generate|produce|duplicate|clone|throw|hurl|fling|launch|cast)"
_SPAWN_IF_NEW = r"(?:add|make|bring|call|shoot|fire|blast|spray|rain)"
_NEW_THING = r"(?:a|an|one|some|two|three|four|five|six|seven|eight|nine|ten|\d+|another|more|lots of|many|several|a few)\b"


def _base(word: str) -> str:
    """'turns' -> 'turn', 'flies' -> 'fly', 'switches' -> 'switch' when the base is a known verb."""
    w = word.lower()
    for cand in ((w[:-3] + "y") if w.endswith("ies") else None, w[:-2] if w.endswith("es") else None,
                 w[:-1] if w.endswith("s") else None):
        if cand and cand in _VERBS:
            return cand
    return w


def _imperative(rest: str) -> str:
    """'turns the sky red' -> 'turn the sky red' (keeps the player's own words otherwise)."""
    head, _, tail = rest.partition(" ")
    base = _base(head)
    if base != head.lower() and base in _VERBS:
        return (base + " " + tail).strip()
    return rest


def _clean(rest: str) -> str:
    rest = rest.strip().rstrip(".!?;,").strip()
    rest = re.sub(r"^(?:twice|two times|again|once|double)\b[,]?\s*", "", rest, flags=re.I)
    rest = re.sub(r"^(?:then|it will|it should|will|should|also|now|always|it'?ll|that)\s+", "", rest, flags=re.I)
    return rest.strip()


def _strip_place(thing: str) -> str:
    return re.sub(r"\s+(?:in front of me|in front of you|ahead|there|here|right there|where i'?m looking|"
                  r"where i look|at the crosshair|where i aim|where i'?m aiming|on the crosshair|appear|appears)$",
                  "", thing.strip(), flags=re.I).strip()


def _buttons(rest: str) -> str | None:
    """Rest of a rule that presses the dream's own buttons -> comma list, else None."""
    r = re.sub(r"\s+(?:again|like before|as before|as usual|normally|back|once more|like (?:it )?used to|"
               r"as (?:it )?used to|like normal|as normal|like it did)$", "", rest.lower().strip())
    m = re.fullmatch(rf"(?:is|acts? (?:as|like)|works? (?:as|like)|does the same as|same as|becomes|=|means)\s+"
                     rf"(?:the )?(?:a )?{_Q}(?P<k>{KEY_RE}){_Q}(?: key| button)?", r)
    if m:
        k = canon_key(m.group("k"))
        return f"key:{k}" if k else None
    m = re.fullmatch(rf"(?:is|acts? (?:as|like)|works? (?:as|like)|becomes|=|means|is for|does)\s+(?:the )?(?:an? )?"
                     rf"(?P<b>{'|'.join(BUTTONS)})(?: button| key| again)?", r)
    if m:
        return m.group("b")
    words = {
        "fire": r"shoot(?:s|ing)?|fire(?:s)?|attack(?:s)?|use(?:s)? (?:my |the )?(?:gun|weapon)|pull(?:s)? the trigger",
        "aim": r"aim(?:s|ing)?(?: down (?:the )?sights?)?|zoom(?:s)?(?: in)?|scope(?:s)?(?: in)?",
        "jump": r"jump(?:s)?",
        "crouch": r"crouch(?:es)?|duck(?:s)?|sneak(?:s)?",
        "sprint": r"sprint(?:s)?|run(?:s)?(?: fast)?",
        "interact": r"interact(?:s)?|open(?:s)?(?: doors?| the door)?|use(?:s)? things|pick(?:s)? (?:things )?up",
        "reload": r"reload(?:s)?",
        "forward": r"(?:walk|move|go)(?:s|es)? forward",
        "back": r"(?:walk|move|go)(?:s|es)? back(?:ward)?s?",
        "left": r"(?:walk|move|go|step|strafe)(?:s|es)? left",
        "right": r"(?:walk|move|go|step|strafe)(?:s|es)? right",
    }
    r = re.sub(r"^(?:makes? me|lets? me|i can|i|you can|you)\s+", "", r)
    for name, pat in words.items():
        if re.fullmatch(rf"(?:{pat})(?: (?:the )?(?:gun|weapon|it))?", r):
            return name
    return None


def _classify(rest: str, when: str) -> tuple[str, str, str, str] | RuleProblem:
    """-> (when, action, arg, target)"""
    low = rest.lower()
    once = "press" if when == "toggle" else when  # a one-off action has nothing to switch off
    chat = _chat_line(rest)
    if chat:
        return once, "chat", chat, "view"
    for pat in _FLY:
        if re.search(pat, low):
            if when == "press":
                when = "toggle"
            return when, "fly", "", "view"
    if re.search(_TOGGLE, low) and re.search(_FLY_WORD, low):
        return (when if when in ("double", "release") else "toggle"), "fly", "", "view"
    ui = _ui_action(low)
    if ui:
        return once, "ui", ui, "view"
    if re.fullmatch(_NOTHING, low.strip().rstrip(".!")):
        return once, "none", "", "view"
    b = _buttons(rest)
    if b:
        return when, "keys", b, "view"
    m = re.match(r"(?:takes?|teleports?|sends?|brings?|transports?|warps?|moves?)\s+(?:me|us|you)\s+(?:to|into|in)\s+"
                 r"(?P<p>.+)$|(?:go(?:es)?|travels?|teleports?|warps?)\s+(?:to|into)\s+(?P<q>.+)$", low)
    if m:
        place = rest[m.start("p" if m.group("p") else "q"):]
        return once, "world", place.strip(), "view"
    m = re.match(rf"(?:{_SPAWN_ALWAYS})(?:s|es)?\s+(?P<t>.+)$", low) or \
        re.match(rf"(?:{_SPAWN_IF_NEW})(?:s|es)?\s+(?P<t>{_NEW_THING}.+)$", low)
    if m:
        thing = _strip_place(rest[m.start("t"):])
        return once, "spawn", thing, "look"
    m = re.match(rf"(?P<t>{_NEW_THING}.+?)\s+(?:appears?|spawns?|shows? up|pops? up|materiali[sz]es?|comes? out)"
                 rf"(?:\s+.*)?$", low)
    if m:
        return once, "spawn", _strip_place(rest[: m.end("t")]), "look"
    if re.search(_LOOK, low):
        arg = re.sub(_LOOK, "the thing in the center of the view", _imperative(rest), flags=re.I)
        return once, "edit", arg, "look"
    target = "look" if re.search(_DEICTIC, low) else "view"
    return once, "edit", _imperative(rest), target


def parse(text: str, reserved: dict[str, str] | None = None) -> Rule | RuleProblem | None:
    """A typed line -> Rule, RuleProblem, or None when the line is not a key rule."""
    t = re.sub(r"\s+", " ", text.strip())
    low = t.lower()
    if not t or low.startswith("/"):
        return None
    m = re.fullmatch(rf"(?:(?:when(?:ever)?|if) {_I} )?(?:{_PRESS}|{_HOLD}) {_K}", low)
    if m and canon_key(m.group("key")) and canon_key(m.group("key")) not in {**RESERVED, **(reserved or {})}:
        k = key_label(canon_key(m.group("key")))
        return RuleProblem(f"What should {k} do? For example: '{k} spawns a green orb' or 'while I hold {k} I fly'.")
    for pat, when in _FORMS:
        m = re.match(pat, low)
        if not m:
            continue
        key = canon_key(m.group("key"))
        if key is None:
            continue
        if key in _WORD_KEYS and pat in (_MAKE_FORM, _BARE_FORM) and not _written_as_key(t, m, pat):
            continue
        taken = {**RESERVED, **(reserved or {})}
        if key in taken:
            return RuleProblem(f"{key_label(key)} {taken[key]} in Oneiro. Pick another key.")
        rest = _clean(t[m.start("rest"):m.end("rest")])
        if not rest:
            return RuleProblem(f"What should {key_label(key)} do? For example: "
                               f"'{key_label(key)} spawns a green orb'.")
        got = _classify(rest, when)
        if isinstance(got, RuleProblem):
            return got
        when2, action, arg, target = got
        return Rule(key=key, when=when2, action=action, arg=arg, target=target, text=t)
    return None


def prompt_for(rule: Rule) -> tuple[str, str]:
    """Rule -> (text for the picture model, 'edit' or 'world')."""
    if rule.action == "world":
        return rule.arg, "world"
    if rule.action == "spawn":
        return (f"add {rule.arg} in the center of the view, right where the player is looking, at a natural size "
                f"and distance for the scene"), "edit"
    return rule.arg, "edit"


def load(items) -> list[Rule]:
    """Saved rules. One typed in words is read again, so it follows what the parser knows now (an
    older Oneiro kept 'Q shoots' as a hold and 'press space twice' as a toggle)."""
    out = []
    for d in items or []:
        r = Rule.from_dict(d) if isinstance(d, dict) else None
        if r is None:
            continue
        if r.text and not r.image:
            again = parse(r.text)
            if isinstance(again, Rule) and again.key == r.key:
                r = again
        out.append(r)
    return out


# ---- Oneiro's own actions and chat lines a key can do ------------------------------------------------
UI_LABEL = {"chat": "open chat", "help": "help", "screenshot": "screenshot", "hud": "show/hide the HUD",
            "fullscreen": "fullscreen on/off", "pause": "pause", "mouse": "free the mouse",
            "inventory": "inventory", "equip": "equip / put away", "use": "use the held item",
            "drop": "drop the held item", "slot next": "next hotbar slot", "slot prev": "previous hotbar slot"}
INVENTORY_UI = {"inventory", "equip", "use", "drop", "slot next", "slot prev"} | {f"slot {i}" for i in range(1, 10)}


def ui_label(arg: str) -> str:
    return f"hotbar slot {arg[5:]}" if re.fullmatch(r"slot [1-9]", arg) else UI_LABEL.get(arg, arg)


_UI: list[tuple[str, str]] = [
    ("slot", r"(?:(?:selects?|picks?|chooses?|goes? to|switch(?:es)? to|equips?) )?(?:the )?(?:hotbar )?"
             r"slot (?P<n>[1-9])"),
    ("slot next", r"(?:(?:selects?|goes? to|switch(?:es)? to) )?(?:the )?next (?:hotbar )?(?:slot|item)|"
                  r"scrolls? (?:the )?hotbar (?:right|forward|down)"),
    ("slot prev", r"(?:(?:selects?|goes? to|switch(?:es)? to) )?(?:the )?(?:previous|last) (?:hotbar )?(?:slot|item)|"
                  r"scrolls? (?:the )?hotbar (?:left|back|up)"),
    ("inventory", r"(?:(?:opens?|shows?|toggles?|closes?) )?(?:my |the )?inventory"),
    ("equip", r"(?:equips?|unequips?|takes? out|puts? away|holsters?|draws?) (?:my |the )?(?:selected |held |hotbar )?"
              r"(?:item|weapon|thing)s?|equips?|unequips?"),
    ("use", r"uses? (?:my |the )?(?:held |selected |hotbar )?item"),
    ("drop", r"(?:drops?|throws? away) (?:my |the )?(?:held |selected |hotbar )?item"),
    ("chat", r"(?:opens? )?(?:the )?chat"),
    ("help", r"(?:(?:opens?|shows?|toggles?) )?(?:the )?help(?: screen)?"),
    ("screenshot", r"(?:(?:takes?|saves?|snaps?|makes?) )?(?:a )?(?:screenshot|screen ?shot)s?"),
    ("hud", r"(?:(?:hides?|shows?|toggles?) )?(?:the )?hud"),
    ("fullscreen", r"(?:(?:goes?|switch(?:es)?|toggles?|makes? it) )?(?:to )?full ?screen"),
    ("pause", r"pauses?(?: (?:the )?(?:game|dream|world))?|(?:opens? )?(?:the )?pause menu"),
    ("mouse", r"(?:frees?|releases?|unlocks?|lets? go of) the (?:mouse|cursor)"),
]


def _ui_action(low: str) -> str | None:
    low = low.strip().rstrip(".!")
    for name, pat in _UI:
        m = re.fullmatch(pat, low)
        if m:
            return f"slot {m.group('n')}" if name == "slot" else name
    return None


_NOTHING = (r"(?:does|do) nothing|nothing|(?:is |gets? )?(?:disabled|off|unbound|ignored|dead)|stops? working|"
            r"(?:is )?(?:a )?dead key|has no (?:use|function|effect)")


def _chat_line(rest: str) -> str | None:
    """A key that sends a line as if typed: '/undo', "types 'make it night'", 'runs /save base'."""
    r = rest.strip().rstrip(".!")
    if r.startswith("/"):
        return r
    m = re.fullmatch(r"(?:runs?|types?|does|executes?|sends?|calls?|says?|writes?|enters?|uses?)\s+"
                     r"(?:the )?(?:command\s+)?(?P<l>/\S.*)", r, re.I)
    if m:
        return m.group("l").strip()
    m = re.fullmatch(r"(?:types?|says?|sends?|writes?|enters?|asks? for|asks?)\s+(?:in (?:the )?chat\s+)?"
                     r"[\"'“‘](?P<l>.+?)[\"'”’]", r, re.I)
    if m:
        return m.group("l").strip()
    m = re.fullmatch(r"(?:types?|says?|writes?)\s+(?:in (?:the )?chat\s+)?(?P<l>.+)", r, re.I)
    if m:
        return m.group("l").strip()
    if re.fullmatch(r"undo(?:es)?(?: (?:it|that|the last (?:change|thing)|my last change))?", r, re.I):
        return "/undo"
    if re.fullmatch(r"(?:starts? over|resets?(?: everything| it all| all| the game)?|starts? a new game)", r, re.I):
        return "/reset"
    if re.fullmatch(r"(?:restarts?(?: (?:the|this) (?:world|place))?|resets? (?:the|this) (?:world|place)|"
                    r"goes? back to the start)", r, re.I):
        return "/restart"
    if re.fullmatch(r"(?:quits?|exits?)(?: the game)?", r, re.I):
        return "/quit"
    m = re.fullmatch(r"(?:saves?|remembers?|bookmarks?) (?:this place|this spot|here|where i am)"
                     r"(?: as (?P<n>[\w' -]{1,40}))?", r, re.I)
    if m:
        return "/save" + (" " + m.group("n").strip() if m.group("n") else "")
    return None
