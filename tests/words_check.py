"""CPU check: Oneiro's commands said in plain words (route.command_in_words), and which lasting
instructions belong to the player (route.player_bound). python tests/words_check.py -> WORDS OK
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oneiro.route import command_in_words, player_bound  # noqa: E402

PLACES = ["home", "castle"]
COMMANDS = [
    ("undo", ("undo", "")), ("undo that", ("undo", "")), ("please undo the last change", ("undo", "")),
    ("reset", ("reset", "")), ("reset everything", ("reset", "")), ("start over", ("reset", "")),
    ("restart this world", ("restart", "")), ("go back to the start", ("restart", "")),
    ("what places have i saved", ("places", "")), ("show my key bindings", ("rules", "")),
    ("reset my controls", ("unbind", "all")), ("unbind all keys", ("unbind", "all")),
    ("pause the game", ("pause", "on")), ("resume", ("pause", "off")), ("help", ("help", "")),
    ("can you take a screenshot please", ("screenshot", "")), ("hide the hud", ("hud", "off")),
    ("go fullscreen", ("fullscreen", "on")), ("windowed mode", ("fullscreen", "off")),
    ("set sensitivity to 2.5", ("sens", "2.5")), ("make the mouse faster", ("sens", "up")),
    ("lower the sensitivity", ("sens", "down")), ("quit the game", ("quit", "")),
    ("what are my lasting instructions", ("persist", "")), ("stop all lasting instructions", ("persist", "off")),
    ("repaint every 30 seconds", ("persist", "every 30")), ("stop repainting", ("persist", "every 0")),
    ("persist: realistic", ("persist", "realistic")), ("unpersist realistic", ("unpersist", "realistic")),
    ("save this place as home", ("save", "home")), ("remember this spot", ("save", "")),
    ("take me back to home", ("load", "home")), ("go to castle", ("load", "castle")),
    ("I want to fly", ("fly", "")),
    # a key back to its usual meaning
    ("unbind E", ("unbind", "e")), ("E back to normal", ("unbind", "e")), ("give me E back", ("unbind", "e")),
    ("free up Q", ("unbind", "q")), ("remove the rule for right click", ("unbind", "mouse right")),
    ("reset the F5 key", ("unbind", "f5")), ("E does what it did before", ("unbind", "e")),
    ("space back to normal", ("unbind", "space")), ("unbind ctrl+E", ("unbind", "ctrl+e")),
    ("make 'A' normal again", ("unbind", "a")),
]
ORDINARY = ["make it night", "a greek temple", "take me to paris", "reset the sky", "clear the fog",
            "a red door ahead", "more trees", "make my crosshair a heart", "realistic", "I want a sword",
            "turn this into gold", "free the bird", "help me build a house", "pause the music", "the door is back",
            "a is back", "go back", "bring back the sun", "take me to a desert city", "save the princess",
            "undo the curse on the village", "restart the fire", "E spawns a green orb", "while I hold P I fly"]
PLAYER = [("make my crosshair a heart", True), ("my hands are on fire", True), ("I'm a robot", True),
          ("I hold a sword", True), ("realistic", False), ("my world is candy", False), ("make everything cool", False),
          ("no people", False), ("I want everything to be candy", False), ("always night", False)]

bad = []
for text, want in COMMANDS:
    got = command_in_words(text, PLACES)
    if got != want:
        bad.append(f"{text!r}: got {got}, want {want}")
for text in ORDINARY:
    got = command_in_words(text, PLACES)
    if got is not None:
        bad.append(f"{text!r}: not a command, got {got}")
for text, want in PLAYER:
    if player_bound(text) != want:
        bad.append(f"player_bound({text!r}) = {player_bound(text)}, want {want}")
if bad:
    print("\n".join(bad))
    raise SystemExit(f"{len(bad)} case(s) wrong")
print(f"{len(COMMANDS)} commands, {len(ORDINARY)} ordinary lines, {len(PLAYER)} scopes: WORDS OK")
