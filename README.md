# Oneiro

Walk inside a dream. Every frame you see is generated live on your GPU by a
world model; there is no game engine, no meshes, no level underneath. You move,
it imagines what comes next. Type in the chat and the dream changes.

## Run

```
setup.cmd      (once: Python env, PyTorch CUDA 12.8, models ~20 GB)
play.cmd       (play.cmd --model 720p --windowed --seed some_picture.jpg)
```

First start of a model compiles GPU kernels for several minutes; later starts are quick.

## Controls

| | |
|---|---|
| WASD, mouse | move, look |
| Click | fire: the dream draws a gun (right click aims; `mouse_buttons: false` turns clicks off) |
| Space | jump |
| Shift / Ctrl | crouch / sprint |
| E | interact (doors, items) |
| Any other key | reaches the dream as the key code it learned from gameplay (R reload, 1-9, Tab, ...) |
| Enter or T | chat · `/` opens chat with a command (T is free for a key rule; Enter stays chat) |
| Esc | release mouse · F1 help · F2 screenshot · F3 HUD · F11 fullscreen |

Drop any picture on the window to walk into it.

### Teach keys in chat

Type what a key should do, and from then on it does it:

- `E spawns a green orb`: a green orb appears where you look.
- `E turns what I'm looking at into fire`: the thing under the crosshair changes.
- `while I hold P I fly`, or `P toggles flying`. The rule is kept now; flight itself arrives with world memory.
- `Q shoots`, `hold C to crouch`, `F is right click`: the key presses the dream's own buttons.
- `R takes me to Paris`: a new place.
- `double tap W to sprint`, `press space twice to fly`, `when I let go of Q it explodes`,
  `hold E to spawn a tree` (a tap of E can do something else): ways of pressing are separate rules.
- `ctrl+E takes me home`, `scroll up selects the next slot`: chords and the wheel are keys too.
- `K takes a screenshot`, `Tab opens the inventory`, `U runs /undo`, `J types 'make it night'`,
  `Space does nothing`: Oneiro's own actions, any chat line, or nothing.

A rule replaces the key's usual meaning. `E back to normal`, `E means interact again`, `unbind E`
or `reset my controls` give keys back; `/rules` lists them, F1 shows them. Esc, Enter and `/` stay
Oneiro's; a rule may take T or F1-F11 (they do their usual thing while the mouse is free).

## Chat

- Describe a change to what you see: `make it night`, `snow everywhere`,
  `put a glowing red door in that wall`, `turn this tree into a crystal`.
- Ask for a place: `switzerland`, `tokyo at night`, `take me to a flooded cathedral`,
  `new world: neon market in the rain`. A line that names a place (country, city, region,
  or a kind of place like forest, beach, castle) takes you there; anything else edits what you see.
- Every command can be said in plain words: `undo that`, `save this place as home`,
  `take me back to home`, `take a screenshot`, `hide the hud`, `make the mouse faster`,
  `restart this world`, `reset everything`. Slash forms work too: `/save NAME` remembers this
  exact moment (on disk, survives restarts), `/go NAME` returns, `/places` lists them, `/undo`
  reverts the last change, `/restart` goes back to the start of this world, `/reset` resets
  everything (key rules, lasting instructions, the first place; saved places stay). `/help` lists all.

### Lasting instructions

Say something meant for good (`realistic`, `always night`, `make my crosshair a heart`, or
`/persist ...`) and it lasts: new pictures follow it, and the view is repainted to follow it while
you stand still (at most every 20 s, fading in). The picture model decides what each one belongs to:
- yours (crosshair, hands, body, what you hold or wear) comes along to every new world;
- the world's (its look, its rules) stays with that world, and a saved place keeps its own.

A thing (`a greek temple`) is placed once rather than kept lasting. `stop the realism` or
`/unpersist 1` ends one; `/persist` lists them.

## How it works

- **Dream:** [Waypoint-1.5](https://huggingface.co/Overworld/Waypoint-1.5-1B) (Overworld, Apache-2.0)
  through [world_engine](https://github.com/Overworldai/world_engine) (GPL-3.0). Each step reads your
  keys and mouse and produces 4 new frames from the last ~10 s of dream.
- **Imagination:** [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (Apache-2.0)
  turns chat into a picture (edit of the current view, or a new place); the dream continues from it.
- **Display:** bursts of 4 frames are spread evenly over time at up to 60 fps and upscaled on the
  GPU to your screen. The dream runs int8 weights on the tensor cores (113 fps possible at 360p on
  an RTX 5060 Ti; bf16 makes 59) and waits when it is ahead of the screen.

Settings live in `oneiro.json` (written on first run): `quant` (`intw8a8` default, `null` = bf16),
`mouse_buttons` (`true`), `start_world` (the first place, painted once and cached in `work/dreams`),
`rules` (key rules typed in chat), `persist` (lasting instructions), `restyle_every_s` (20, 0 = never
repaint), `restyle_idle_s` (rest before a repaint), `hold_seconds` / `double_seconds` (hold and
double-tap timing), `fade_s` / `restyle_fade_s` (how pictures blend in).

## Honest limits (today)

- The dream remembers about 10 seconds. Turn around after a long walk and it may
  re-imagine what was behind you. `/save` + `/go` are the reliable memory.
- Physics, doors: the model does what it learned from recorded gameplay. It has no real
  collision or door state. It was never trained to fly; flight comes with world memory.
- Chat changes take about 3.5 s; the world keeps moving meanwhile, at a lower frame rate. The
  imagination model loads at start ("Waking the picture model...", 15-70 s) so the first change
  is as quick as the rest.
