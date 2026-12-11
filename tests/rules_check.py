"""CPU check: typed key rules parse to the right Rule (or are left alone as ordinary changes).

    .venv/Scripts/python tests/rules_check.py      -> prints RULES OK
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oneiro.rules import Rule, RuleProblem, canon_key, key_label, keys_in, load, parse, prompt_for  # noqa: E402

# text -> (key, when, action, arg contains, target)   arg check is a lowercase substring ('' = skip)
CASES = [
    # the player's own examples
    ("E spawns a green orb", ("e", "press", "spawn", "a green orb", "look")),
    ("E turns what im looking at into fire", ("e", "press", "edit", "into fire", "look")),
    ("While i hold p i can fly", ("p", "hold", "fly", "", "view")),
    # more ways to say the same things
    ("when I press E, spawn a green orb", ("e", "press", "spawn", "a green orb", "look")),
    ("pressing E spawns a green orb in front of me", ("e", "press", "spawn", "a green orb", "look")),
    ("press E to spawn a green orb", ("e", "press", "spawn", "a green orb", "look")),
    ("spawn a green orb when I press E", ("e", "press", "spawn", "a green orb", "look")),
    ("make E spawn a green orb", ("e", "press", "spawn", "a green orb", "look")),
    ("E: spawn a green orb", ("e", "press", "spawn", "a green orb", "look")),
    ("bind E to spawning a green orb", None),  # 'spawning' is a gerund: edit is acceptable
    ("hold P to fly", ("p", "hold", "fly", "", "view")),
    ("holding p lets me fly", ("p", "hold", "fly", "", "view")),
    ("when I hold down the P key I float", ("p", "hold", "fly", "", "view")),
    ("I can fly while I hold P", ("p", "hold", "fly", "", "view")),
    ("P toggles flying", ("p", "toggle", "fly", "", "view")),
    ("press F to start flying", ("f", "toggle", "fly", "", "view")),
    ("when i press F i fly", ("f", "toggle", "fly", "", "view")),
    # a key that presses the dream's own buttons does so for as long as it is held (a press rule)
    ("Q shoots", ("q", "press", "keys", "fire", "view")),
    ("when I press Q I shoot", ("q", "press", "keys", "fire", "view")),
    ("hold C to crouch", ("c", "hold", "keys", "crouch", "view")),
    ("F is right click", ("f", "press", "keys", "key:mouse right", "view")),
    ("G acts as space", ("g", "press", "keys", "key:space", "view")),
    ("R takes me to Paris", ("r", "press", "world", "paris", "view")),
    ("pressing 1 takes me to a snowy mountain village", ("1", "press", "world", "snowy mountain village", "view")),
    ("E turns this into gold", ("e", "press", "edit", "turn this into gold", "look")),
    ("when I press X everything turns to ice", ("x", "press", "edit", "everything turns to ice", "view")),
    ("V makes it night", ("v", "press", "edit", "make it night", "look")),
    ("B makes the sky purple", ("b", "press", "edit", "make the sky purple", "view")),
    ("right click spawns a wooden crate", ("mouse right", "press", "spawn", "a wooden crate", "look")),
    ("when I left click a fireball appears", ("mouse left", "press", "spawn", "a fireball", "look")),
    ("mouse 4 summons a dragon", ("mouse 4", "press", "spawn", "a dragon", "look")),
    ("pressing numpad 5 adds a tree", ("[5]", "press", "spawn", "a tree", "look")),
    ("F5 makes it rain", ("f5", "press", "edit", "make it rain", "look")),
    ("when I press space twice I fly", ("space", "double", "fly", "", "view")),
    ("the 'K' key opens the door", ("k", "press", "keys", "interact", "view")),
    ("Shift makes me sprint", ("left shift", "press", "keys", "sprint", "view")),
    ("when I press E it explodes", ("e", "press", "edit", "explodes", "look")),
    ("E sets what I'm aiming at on fire", ("e", "press", "edit", "on fire", "look")),
    ("F1 spawns a tree", ("f1", "press", "spawn", "a tree", "look")),  # the app says F1 stops showing help
    # a key back to its usual meaning (the app turns these into an unbind)
    ("E means interact again", ("e", "press", "keys", "interact", "view")),
    ("E is interact", ("e", "press", "keys", "interact", "view")),
    ("space is jump again", ("space", "press", "keys", "jump", "view")),
    # ways of pressing: double tap, let go, hold for a one-off, chords, the wheel
    ("double tap W to sprint", ("w", "double", "keys", "sprint", "view")),
    ("double-tap space to fly", ("space", "double", "fly", "", "view")),
    ("press E twice to open the inventory", ("e", "double", "ui", "inventory", "view")),
    ("spawn a tree when I double tap G", ("g", "double", "spawn", "a tree", "look")),
    ("when I let go of Q it explodes", ("q", "release", "edit", "explodes", "look")),
    ("hold E to spawn a tree", ("e", "hold", "spawn", "a tree", "look")),
    ("ctrl+E takes me to Paris", ("ctrl+e", "press", "world", "paris", "view")),
    ("scroll up selects the next slot", ("wheel up", "press", "ui", "slot next", "view")),
    ("1 selects slot 1", ("1", "press", "ui", "slot 1", "view")),
    # Oneiro's own actions, chat lines, nothing
    ("K takes a screenshot", ("k", "press", "ui", "screenshot", "view")),
    ("Tab opens the inventory", ("tab", "press", "ui", "inventory", "view")),
    ("U runs /undo", ("u", "press", "chat", "/undo", "view")),
    ("J types 'make it night'", ("j", "press", "chat", "make it night", "view")),
    ("Space does nothing", ("space", "press", "none", "", "view")),
    ("R restarts the world", ("r", "press", "chat", "/restart", "view")),
    ("K resets everything", ("k", "press", "chat", "/reset", "view")),
    ("Q quits the game", ("q", "press", "chat", "/quit", "view")),
]

PROBLEMS = [
    "T spawns a tree",                 # reserved here as a chat key
    "when I press escape I fly",
    "when I press E",                  # no action
]

NOT_RULES = [
    "make the sky purple",
    "a red door ahead",
    "take me to paris",
    "switzerland",
    "spawn a dragon",
    "turn the lights off",
    "add a big tree on the left",
    "make it night with glowing lanterns",
    "a castle in the distance",
    "put a sword in my hand",
    "the end of the world",
    "space station",
    "I want to fly",
    "make a red door ahead",           # 'a' is a word here, not the A key
    "make a world from this",
    "a fire in the fireplace",
    "a spawn point here",
    "I can fly",
    "I spawn a tree",
    "Make a castle",
    "i turn into a dragon",
]


def main() -> None:
    bad = []
    for text, want in CASES:
        r = parse(text)
        if want is None:
            continue
        if not isinstance(r, Rule):
            bad.append(f"{text!r}: got {r!r}")
            continue
        key, when, action, arg, target = want
        got = (r.key, r.when, r.action, r.target)
        if got != (key, when, action, target) or (arg and arg not in r.arg.lower()):
            bad.append(f"{text!r}: got {got} arg={r.arg!r}, want {(key, when, action, target)} arg~{arg!r}")
    for text in PROBLEMS:
        r = parse(text, reserved={"t": "opens chat"})
        if not isinstance(r, RuleProblem):
            bad.append(f"{text!r}: want a RuleProblem, got {r!r}")
    for text in NOT_RULES:
        r = parse(text, reserved={"t": "opens chat"})
        if r is not None:
            bad.append(f"{text!r}: not a rule, got {r!r}")
    # keys and labels
    for s, k in [("Left Click", "mouse left"), ("E", "e"), ("numpad 5", "[5]"), ("the space bar", "space"),
                 ("Shift", "left shift"), ("ctrl", "left ctrl"), ("F12", "f12"), ("'q'", "q"), ("mouse 5", "mouse 5"),
                 ("up arrow", "up"), ("tree", None)]:
        if canon_key(s) != k:
            bad.append(f"canon_key({s!r}) = {canon_key(s)!r}, want {k!r}")
    for k, lab in [("e", "E"), ("mouse left", "Left click"), ("[5]", "Numpad 5"), ("left shift", "Left Shift"),
                   ("f5", "F5")]:
        if key_label(k) != lab:
            bad.append(f"key_label({k!r}) = {key_label(k)!r}, want {lab!r}")
    # keys named in a sentence (unbinding in words)
    for s, want in [("give me E and Q back", ["e", "q"]), ("unbind ctrl+E", ["ctrl+e"]),
                    ("reset the F5 key", ["f5"]), ("free up right click", ["mouse right"])]:
        got = [k for k in keys_in(s) if k in want]
        if got != want:
            bad.append(f"keys_in({s!r}) = {keys_in(s)!r}, want {want!r} in it")
    # rules saved by an older Oneiro are read again from their words
    old = load([{"key": "q", "when": "hold", "action": "keys", "arg": "fire", "target": "view", "text": "Q shoots"},
                {"key": "space", "when": "toggle", "action": "fly", "arg": "", "target": "view",
                 "text": "when I press space twice I fly"}])
    if [(r.key, r.when) for r in old] != [("q", "press"), ("space", "double")]:
        bad.append(f"load() of old rules: {old!r}")
    r = parse("E spawns a green orb")
    text, kind = prompt_for(r)
    assert kind == "edit" and "green orb" in text and "center" in text, text
    assert Rule.from_dict(r.to_dict()) == r
    for text, _ in CASES[:3]:
        print(f"{text!r:45} -> {parse(text).describe()}")
    if bad:
        print("\n".join(bad))
        raise SystemExit(f"{len(bad)} rule case(s) wrong")
    print(f"{len(CASES)} rules, {len(PROBLEMS)} problems, {len(NOT_RULES)} ordinary lines: RULES OK")


if __name__ == "__main__":
    main()
