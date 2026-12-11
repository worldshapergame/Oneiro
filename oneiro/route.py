"""Chat line -> 'world' (paint a new place) or 'edit' (change the current view), by word rules.

klein's own language model sorts chat lines first (imagine.Imaginer.decide: edit, world, a lasting
instruction, or stopping one); these word rules are its fallback and handle the plain commands
("undo that", "save this place as home") and lines sent with a dropped picture.

Edit is the default: a wrong edit keeps you where you are, a wrong 'world' throws you
somewhere else. A line goes somewhere new only when it says so ("take me to ...") or names
a place: a country, city or region ("switzerland", "tokyo at night") or a kind of place
("snowy pine forest", "a desert city"). Edit verbs and pointing words ("make", "add",
"this", "ahead") always mean an edit. A smarter router (a small vision-language model
that sees the view) can replace this later.
"""
from __future__ import annotations

import re

NEW_WORLD = re.compile(
    r"^(take me to|go to|teleport( me)? to|travel to|transport me to|bring me to|put me in|"
    r"i want to be (in|at|on)|let'?s go to|new world|dream (of|about)|a new world)\b", re.I)

EDIT_WORDS = re.compile(
    r"\b(make|add|remove|delete|erase|put|place|change|turn|replace|paint|give|open|close|move|"
    r"it|this|that|these|those|here|there|ahead|behind|more|less|bigger|smaller)\b", re.I)

# a whole line of these is a new look for the same place: "night", "foggy dawn"
LOOK_WORDS = {"night", "day", "daytime", "sunset", "sunrise", "dawn", "dusk", "noon", "midnight", "rain",
              "rainy", "snow", "snowy", "fog", "foggy", "mist", "misty", "storm", "stormy", "winter",
              "summer", "autumn", "fall", "spring", "a", "an", "the", "at", "in", "and"}

PLACE_KINDS = set("""
city cities town village hamlet metropolis downtown suburb suburbs countryside farm farmland ranch
forest forests woods woodland jungle rainforest desert dunes oasis beach coast shore seaside island islands
ocean sea lake river valley canyon gorge mountain mountains alps peak peaks summit glacier tundra arctic
volcano cave caves cavern swamp marsh bayou meadow meadows prairie savanna savannah steppe plains hills
harbor harbour port docks pier lighthouse castle palace temple cathedral monastery ruins pyramid pyramids
fortress citadel kingdom realm space moon planet spaceship starship underwater reef seabed
park garden gardens mall airport station subway metro library museum factory warehouse mansion cabin
cottage chalet village's bazaar market marketplace highway motorway colosseum
""".split())

PLACE_NAMES = set("""
afghanistan albania algeria andorra angola argentina armenia australia austria azerbaijan bahamas bahrain
bangladesh barbados belarus belgium belize benin bhutan bolivia bosnia botswana brazil brunei bulgaria
burkina burundi cambodia cameroon canada chad chile china colombia comoros congo croatia cuba cyprus
czechia denmark djibouti dominica ecuador egypt eritrea estonia eswatini ethiopia fiji finland france
gabon gambia georgia germany ghana greece grenada guatemala guinea guyana haiti honduras hungary iceland
india indonesia iran iraq ireland israel italy jamaica japan jordan kazakhstan kenya kiribati kosovo kuwait
kyrgyzstan laos latvia lebanon lesotho liberia libya liechtenstein lithuania luxembourg madagascar malawi
malaysia maldives mali malta mauritania mauritius mexico micronesia moldova monaco mongolia montenegro
morocco mozambique myanmar namibia nauru nepal netherlands holland nicaragua niger nigeria norway oman
pakistan palau panama paraguay peru philippines poland portugal qatar romania russia rwanda samoa
senegal serbia seychelles singapore slovakia slovenia somalia spain sudan suriname sweden switzerland
syria taiwan tajikistan tanzania thailand togo tonga tunisia turkey turkmenistan tuvalu uganda ukraine
uruguay uzbekistan vanuatu venezuela vietnam yemen zambia zimbabwe
england scotland wales britain europe asia africa america antarctica oceania arabia scandinavia siberia
patagonia sahara amazon himalaya himalayas tibet tuscany provence bavaria normandy alaska hawaii
california texas florida nevada arizona montana colorado yosemite yellowstone kyoto tokyo osaka seoul
beijing shanghai hongkong bangkok mumbai delhi dubai istanbul cairo marrakech jerusalem moscow
paris london rome venice florence milan naples berlin munich vienna prague budapest amsterdam
brussels zurich geneva lisbon madrid barcelona seville athens santorini dublin edinburgh oslo stockholm
copenhagen helsinki reykjavik warsaw krakow chicago boston seattle miami vegas manhattan brooklyn
hollywood toronto vancouver montreal havana lima cusco machu sydney melbourne auckland singapore
bali phuket hanoi saigon manila jakarta shenzhen taipei petra atlantis narnia mordor
""".split())

PLACE_PHRASES = re.compile(
    r"\b(new york|hong kong|los angeles|san francisco|rio de janeiro|buenos aires|new zealand|"
    r"south africa|north pole|south pole|united states|united kingdom|great wall|grand canyon|"
    r"las vegas|new orleans|mexico city|cape town|the moon|outer space|middle earth|"
    r"south korea|north korea|costa rica|puerto rico|sri lanka|saudi arabia)\b", re.I)


def route(text: str) -> str:
    if NEW_WORLD.match(text):
        return "world"
    words = re.findall(r"[a-z']+", text.lower())
    if not words or EDIT_WORDS.search(text) or all(w in LOOK_WORDS for w in words):
        return "edit"
    if PLACE_PHRASES.search(text) or any(w in PLACE_NAMES or w in PLACE_KINDS for w in words):
        return "world"
    return "edit"


# ---- lasting instructions (fallback for when the language model can't sort a line) -------------
LASTING = re.compile(
    r"^\s*(from now on|always|for the rest of|forever|permanently|keep (everything|the world|it all)|"
    r"everything (is|should be|must be|has to be)|the (whole )?world (is|should be)|no more\b)"
    r"|\bmy (crosshair|reticle|hud|hands?|arms?|body|legs|feet|gloves?|sleeves?|weapon|gun)\b"
    r"|\bi('m| am) (holding|wearing|carrying)\b|\bmake me (hold|wear|carry)\b", re.I)
STOPPING = re.compile(r"^\s*(stop|no more|no longer|remove|get rid of|take away|drop|forget|undo|end|"
                      r"put (it|that|the \w+) away)\b", re.I)
_SMALL = {"a", "an", "the", "my", "me", "i", "is", "it", "of", "to", "and", "make", "everything", "always",
          "from", "now", "on", "more", "no", "be", "all", "into", "in", "with", "stop", "remove"}


def lasting(text: str) -> bool:
    return bool(LASTING.search(text))


def stopping(text: str, persist) -> int | None:
    """'stop the realism' -> 1-based number of the standing instruction it ends, or None."""
    if not STOPPING.search(text):
        return None
    words = {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower())} - _SMALL
    best, score = None, 0
    for i, p in enumerate(persist or (), 1):
        t = p.get("text", "") if isinstance(p, dict) else str(p)
        mine = {w.rstrip("s") for w in re.findall(r"[a-z]+", t.lower())} - _SMALL
        n = sum(1 for w in words if any(w[:5] == m[:5] for m in mine))
        if n > score:
            best, score = i, n
    return best


# ---- plain commands said in words -----------------------------------------------------------------
# Every slash command can be said in plain words ("take a screenshot", "unbind E", "E back to normal").
# (pattern, command, argument): the argument is a literal, or "<name>" for a named group of the pattern.
_POLITE = r"(?:(?:please|pls|ok|okay|hey|now|can you|could you|would you|will you|i want to|i'd like to|let me|let's)\s+)*"
_TAIL = r"(?:\s+(?:please|pls|now|for me|thanks|thank you))*"
_LASTING_WORDS = r"(?:lasting|persistent|persisted|persist|permanent|standing|always)"
_CMD_FORMS: list[tuple[str, str, str]] = [
    (r"undo|undo (?:that|it|this|the last(?: change| thing)?|my last change)|take (?:that|it) back|"
     r"revert(?: that| it)?", "undo", ""),
    (r"reset|reset (?:everything|it all|all|the game|the whole game|all of it)|start (?:over|again|from scratch|fresh)|"
     r"restart everything|new game|start a new game|clear everything|wipe everything", "reset", ""),
    (r"restart|restart (?:this|the) (?:world|place|level)|(?:go )?back to the start(?: of (?:this|the) (?:world|place))?|"
     r"start this (?:world|place) (?:again|over)|reset (?:this|the) (?:world|place)", "restart", ""),
    (r"(?:what|which) places (?:have i|did i|do i have) (?:saved|save|remembered|remember)|"
     r"(?:list|show)(?: me)?(?: all)?(?: of)?(?: my| the)?(?: saved)? places|my(?: saved)? places|saved places|"
     r"where can i go back to", "places", ""),
    (r"(?:list|show)(?: me)?(?: all)?(?: of)?(?: my| the)?(?: key)? (?:rules|bindings|binds|keybinds|keybindings)|"
     r"(?:what are|what're)(?: my| the)?(?: key)? (?:rules|bindings|binds|keybinds|keybindings)|"
     r"what does each key do|my (?:key ?)?(?:rules|bindings|binds|keybinds)", "rules", ""),
    (r"(?:unbind|remove|clear|reset|delete|forget|drop)(?: all| every| all of)?(?: my| the)?(?: key)? "
     r"(?:rules|bindings|binds|keybinds|keybindings|keys)|(?:reset|restore) (?:my |the |all )?(?:controls|keys)"
     r"(?: to (?:normal|default|how they were))?|default (?:controls|keys)|unbind (?:all|everything)(?: keys)?|"
     r"(?:all )?keys back to normal", "unbind", "all"),
    (r"pause|pause (?:the )?(?:game|dream|world)", "pause", "on"),
    (r"unpause|resume|unpause (?:the )?(?:game|dream|world)|resume (?:the )?(?:game|dream|world)", "pause", "off"),
    (r"help|help me|i need help|what can i do|what can i say|how do i play|how does this work|"
     r"show (?:me )?(?:the )?(?:help|controls|keys)|controls|commands|what are the commands", "help", ""),
    (r"(?:take|make|save|grab) (?:a |me a )?(?:screenshot|screen shot|screen capture|screengrab)|"
     r"screenshot(?: this| that| it)?|capture (?:the )?screen", "screenshot", ""),
    (r"(?:hide|turn off|disable|remove|close) (?:the )?(?:hud|overlay|stats|fps counter)|(?:hud|overlay) off|no hud",
     "hud", "off"),
    (r"(?:show|turn on|enable|bring back|open) (?:the )?(?:hud|overlay|stats|fps counter)|(?:hud|overlay) on",
     "hud", "on"),
    (r"toggle (?:the )?(?:hud|overlay)", "hud", ""),
    (r"(?:go |make it |switch to |set |turn on )?full ?screen(?: mode)?(?: on)?", "fullscreen", "on"),
    (r"(?:go |make it |switch to |set )?windowed(?: mode)?|(?:exit|leave|quit|turn off) full ?screen|full ?screen off",
     "fullscreen", "off"),
    (r"toggle full ?screen", "fullscreen", ""),
    (r"(?:set |change |put )?(?:the |my )?(?:mouse )?(?:sensitivity|sens)(?: to| =| at| is)? (?P<n>\d+(?:\.\d+)?)",
     "sens", "<n>"),
    (r"(?:make )?(?:the |my )?mouse (?:faster|quicker|more sensitive)|(?:more|higher|increase|raise|up)(?: the| my)? "
     r"(?:mouse )?(?:sensitivity|sens)", "sens", "up"),
    (r"(?:make )?(?:the |my )?mouse (?:slower|less sensitive)|(?:less|lower|decrease|reduce|down)(?: the| my)? "
     r"(?:mouse )?(?:sensitivity|sens)", "sens", "down"),
    (r"quit|exit|(?:quit|exit|close) (?:the game|oneiro|the app)|i'?m done playing", "quit", ""),
    (rf"(?:what(?: is|'s| are)|show(?: me)?|list)(?: all)?(?: of)?(?: my| the)? {_LASTING_WORDS}"
     rf"(?: instructions| things| looks| rules)?|what (?:lasts|is lasting|stays)", "persist", ""),
    (rf"(?:stop|end|clear|remove|forget|drop|cancel)(?: all| every)?(?: of)?(?: my| the)? {_LASTING_WORDS}"
     rf"(?: instructions| things| looks| rules)|(?:unpersist|stop persisting) (?:all|everything)|nothing lasting",
     "persist", "off"),
    (r"(?:restyle|repaint|refresh)(?: the (?:view|look|world))?(?: every| each) (?P<n>\d+(?:\.\d+)?)"
     r" ?(?:s|sec|secs|seconds)?", "persist", "every <n>"),
    (r"(?:stop|no more|never) (?:restyling|repainting)|(?:restyle|repaint)(?:ing)? (?:off|never)", "persist", "every 0"),
    (rf"(?:restyle|repaint|refresh)(?: the)?(?: (?:view|look|world))?|apply (?:the )?{_LASTING_WORDS} "
     rf"(?:instructions|looks|things)", "persist", "now"),
    (r"(?:persist|make (?:this |it )?persist|keep forever|keep for good)[: ]+(?P<x>.+)", "persist", "<x>"),
    (r"(?:unpersist|stop persisting)[: ]+(?P<x>.+)", "unpersist", "<x>"),
    (r"(?:save|remember|mark|bookmark) (?:this place|this spot|where i am|this|here)", "save", ""),
    (r"(?:save|remember|mark|bookmark) (?:this place|this spot|where i am|this|here)(?: (?:as|called|named))? "
     r"(?P<x>[\w' -]{1,40})", "save", "<x>"),
    (r"how (?:do|can) i fly|can i fly|let me fly|i want to fly|fly|flight", "fly", ""),
]
# "unbind E", "E back to normal", "reset the E key", "give me E back": the key gets its usual meaning
_UNBIND_FORMS = [
    r"(?:unbind|unmap|unassign|free(?: up)?|clear|reset|unset)(?: the| my)? (?P<k>.+?)(?: key| button)?"
    r"(?: rules?| bindings?| binds?)?(?: back to normal)?",
    r"(?:remove|delete|forget|drop|cancel|undo)(?: the| my)? (?:rules?|bindings?|binds?) (?:for|on|of) (?:the )?"
    r"(?P<k>.+?)(?: key| button)?",
    r"(?:remove|delete|forget|drop|cancel)(?: the| my)? (?P<k>.+?)(?: key| button)? (?:rules?|bindings?|binds?)",
    r"(?:make|set|put|turn|change) (?:the )?(?P<k>.+?)(?: key| button)? (?:back )?(?:to )?(?:normal|default|"
    r"its default|how it was|as it was|what it was|like before)(?: again)?",
    r"(?:the )?(?P<k>.+?)(?: key| button)? (?:is |goes |should go |should be |can go )?(?:back to normal|"
    r"back to (?:its )?default|normal again|default again|back to how it was|like before|as it was|back)",
    r"(?:give me|bring back|restore)(?: the| my)? (?P<k>.+?)(?: key| button)?(?: back)?",
    r"(?:the )?(?P<k>.+?)(?: key| button)? (?:does|should do) (?:what it (?:did|does|used to do|normally does)|"
    r"its (?:usual|normal|old|default) (?:thing|job))(?: before| again)?",
]


def _said_key(original: str, k: str) -> str | None:
    """A key named in a sentence; 'a' and 'i' count only written as keys ('A', "'a'")."""
    from .rules import canon_key
    key = canon_key(k)
    if key in ("a", "i") and not re.search(rf"(?:\b{key.upper()}\b|['\"`]{key}['\"`])", original):
        return None
    return key


def command_in_words(text: str, places=()) -> tuple[str, str] | None:
    """A chat line that is one of Oneiro's own commands -> (command, argument), the names the slash
    commands use: 'undo that' -> ('undo', ''), 'save this place as home' -> ('save', 'home'), 'take
    me back to home' -> ('load', 'home') when 'home' is a saved place (else it is a new place to
    paint), 'unbind E' / 'E back to normal' -> ('unbind', 'e'), 'take a screenshot' ->
    ('screenshot', ''). None: not a command."""
    t = re.sub(r"\s+", " ", text.strip()).rstrip(".!?").strip()
    low = re.sub(rf"^{_POLITE}", "", t.lower())
    low = re.sub(rf"{_TAIL}$", "", low).strip()
    if not low or low.startswith("/"):
        return None
    for pat, cmd, arg in _CMD_FORMS:
        m = re.fullmatch(pat, low)
        if m:
            for g, v in m.groupdict().items():
                arg = arg.replace(f"<{g}>", (v or "").strip())
            return cmd, arg
    for pat in _UNBIND_FORMS:
        m = re.fullmatch(pat, low)
        if m:
            key = _said_key(t, m.group("k"))
            if key:
                return "unbind", key
    m = _GO.match(low)
    if m:
        name = re.sub(r"[^a-z0-9_-]+", "-", re.sub(r"^(the|my) ", "", m.group("name").strip().lower())).strip("-")
        if name and name in {str(p).lower() for p in places}:
            return "load", name
    return None


_GO = re.compile(r"^\s*(take me back to|go back to|return to|back to|go to|take me to|take me|teleport( me)? to|"
                 r"load|open|go)\s+(the place |my place |the save |my save )?(?P<name>[\w' -]{1,40}?)\s*[.!]*\s*$",
                 re.I)


# ---- lasting instructions that belong to the player, not to a world ------------------------------
PLAYER_BOUND = re.compile(
    r"\b(my|me|i|i'm|i am|myself|player|crosshair|reticle|hud|screen|hands?|arms?|body|legs|feet|gloves?|"
    r"sleeves?|character|avatar|player ?model|skin|outfit|costume|vision|eyes)\b", re.I)
_WORLD_WORDS = re.compile(r"\b(everything|the world|world|worlds|everyone|everybody|people|sky|weather|buildings?|"
                          r"trees?|ground|streets?|city|town)\b", re.I)


def player_bound(text: str) -> bool:
    """Fallback for when the language model can't say: does a lasting instruction belong to the player
    (crosshair, body, what they hold: it comes along to every new world) or to this world?"""
    return bool(PLAYER_BOUND.search(text)) and not _WORLD_WORDS.search(text)


# ---- a line sent with a dropped picture ----------------------------------------------------------
_PIC_WORLD = re.compile(
    r"\b(new world|a world|whole world|world (from|out of|based on|like)|(make|turn) (it|this|that)( picture| image| photo)? "
    r"into (a|the|my) (new )?(world|place)|(make|use) (it|this|that) (as )?(the|my|a) (new )?(world|place|start)|"
    r"(take|bring|put|send) me (there|here|in|into|inside|to (it|this|that))|go (there|here|in|into|inside)|teleport|"
    r"enter (it|this|that|the (picture|image|photo))|be (there|in it|inside)|i want to be|walk (in|into|inside|around)|"
    r"explore (it|this|that)|this place|that place|as (the|my|a) (new )?(world|place|start))\b", re.I)
_PIC_EXACT = re.compile(r"\b(exactly|as it is|as is|as-is|unchanged|untouched|without changing|this exact|the exact|"
                        r"just (the|this) (picture|image|photo))\b", re.I)


def picture_route(text: str) -> str:
    """Chat line sent with a dropped picture -> 'edit' (use it in this view: "put this in front of
    me", "make the walls look like this"), 'world' (a new place made from it: "make a world from
    this", "take me there") or 'seed' (the picture itself, unchanged, as the new place)."""
    if _PIC_WORLD.search(text):
        return "seed" if _PIC_EXACT.search(text) else "world"
    return "edit"
