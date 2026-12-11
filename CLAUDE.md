# Oneiro — notes for working on this code

Oneiro is a walkable dream: every pixel comes from a real-time video world model
(Overworld Waypoint-1.5, via the `world_engine` library). There is no game engine
underneath. Chat changes the world by making a *picture* (FLUX.2 [klein] 4B edits the
current view or paints a new place) that the dream then continues from.

## Layout
- `oneiro/dream.py` — dream thread. Owns the `WorldEngine`; ALL engine calls happen
  here (compiled CUDA graphs are bound to the thread that built them). The UI talks
  to it only through `DreamEngine.request(cmd, *args)` → `_cmd_<cmd>` methods.
- `oneiro/imagine.py` — chat text → picture (klein), on its own painter thread and CUDA stream (the
  dream's stream has priority). klein's text encoder (Qwen3-4B) doubles as a small language model: it
  sorts each chat line by a one-token answer (`decide`: edit / world / always / mine / game / stop),
  spells out lasting instructions (`interpret`) and reads commands said in words (`GAME_COMMANDS`).
- `oneiro/controls.py` — player keys → the button codes Waypoint was trained on
  (Windows VK codes for every key, `VK`; mouse = raw counts × sensitivity per 4-frame step).
  Bound actions translate by meaning: player "crouch" → model Ctrl, player "sprint" → model Shift.
  Rules per way of pressing (press, hold, double, toggle, release), chords ("ctrl+e"), the wheel;
  `tick()` runs every UI frame (a held key turns into a hold there); `idle_seconds()` tells the
  painter when the player rests. `tests/bindings_check.py` covers it.
- `oneiro/rules.py` — key rules typed in chat ("E spawns a green orb", "while I hold P I fly") →
  `Rule(key, when, action, arg, target)`. A rule replaces the key's meaning; a rule restating a key's
  usual meaning ("E means interact again") gives the key back. Actions: edit, spawn, world, keys,
  fly, ui (Oneiro's own), chat (a line, as if typed), none. Saved in `oneiro.json` `rules`; `load()`
  re-parses saved rules from their words. `tests/rules_check.py` holds the sentences that must parse.
- `oneiro/presenter.py` — jitter buffer that spreads each 4-frame burst over the
  measured burst interval; vsynced display picks from it.
- `oneiro/app.py` — pygame-ce `Window` + `_sdl2.video.Renderer` UI, HUD, chat.
- `oneiro/route.py` — chat line → "edit" (change this view) or "world" (paint a new place).
  Edit is the default; only place words (countries, cities, regions, place kinds) or
  "take me to…" teleport. A wrong teleport loses the player's world, a wrong edit does not.
  `command_in_words`: every command said in plain words ("undo that", "unbind E", "save this place
  as home") → the app's command names; `player_bound` is the fallback for lasting-instruction scope.
  Lines the word rules miss reach the painter's language model ("game" → `dream.ui_commands` →
  `app.command_loose`). `tests/words_check.py` covers both.
- `oneiro/bench.py` — headless speed test + contact sheet in `work/bench/`.
- `tests/smoke_ui.py` — headless UI test with a fake dream (no GPU). Run after UI edits.
- CPU checks, run after every change: pyflakes, `smoke_ui`, `rules_check`, `words_check`,
  `bindings_check`, `imagine_cpu_check`, `dream_cpu_check`, `pacing_check`, `settings_guard_check`.
  GPU (only while Oneiro is closed): `first_chat_check` (no hitch over 200 ms after a change).

## Facts that bite
- Waypoint-1.5 has **no text conditioning** (`prompt_conditioning: null`); `set_prompt`
  raises. Text reaches the world only as pictures.
- Each `gen_frame` returns 4 frames (`[4,H,W,3]` uint8); `append_frame` needs 4 frames
  of 16:9. 360p model = 640x360, 720p model = 1280x720.
- `get_state()` clones the whole KV cache (hundreds of MB at 360p, ~4x at 720p): keep
  at most one undo copy, store places on disk (`work/anchors`).
- First run of a model/quant compiles kernels for minutes (inductor cache persists).
- pygame-ce's `Renderer.present()` keeps the GIL through the vsync wait, which starves the
  dream thread (`import torch` took minutes behind "Loading PyTorch", dream rate collapses).
  `app.gil_free_present` calls `SDL_RenderPresent` through ctypes, which releases it.
  `tests/gil_check.py` proves it on a real window; never go back to `self.ren.present()`.
- Default quant is `intw8a8` (gemlite int8): 113 fps vs 59 for bf16 at 360p, same picture.
  A step is mostly reading weights (1.86 B params x 5 passes), so fewer bits = faster.
  gemlite's autotune is cached in `gemlite_config.json`, read from the working directory:
  run from the repo root (play.cmd does).
- The start picture (`start_world` painted by klein) is cached in `work/dreams/start-*.png`.
  After painting it, klein stays loaded if more than 3 GB VRAM is free, else it is freed.
  klein loads before the world starts (status "Waking the picture model...", 15-70 s), so the first
  change takes ~3.5 s like the rest.
- klein's loaders (diffusers `from_pretrained`, transformers) switch torch's process-wide default
  dtype to bf16 while they load. A dream step meanwhile fails the graphs' global-state guard and
  recompiles, and dynamo's `preserve_global_state` then puts back the dtype it started with (bf16)
  after the loader had restored float32: every later step recompiled, 8 fps for minutes
  (`gen step 3456 ms`). Fix: klein loads on the dream thread before `ready`; any later load parks the
  dream (`DreamEngine.held`); `_loop` puts a changed default dtype back before each step and logs
  which threads were alive (`_dtype_back`). Any new model load must go through `held` too.
- The dream makes frames faster (113 fps) than the screen shows them (60 Hz). `presenter.AHEAD`
  makes the dream wait when more than 4 frames are queued; without it ~23 frames/s were
  dropped. `presenter.NATIVE_FPS` = 60 is the pace frames are shown at. The display pace must
  come from the dream's work time per burst (`push(busy=)`), not from the time between pushes:
  once the dream waits for the display, that interval only measures the display, and each hitch
  lowered it for good (46 fps from a dream able to make 87). `tests/pacing_check.py` shows both.
- The first chat change after a launch froze the dream >10 s (36 s in one play): every dream graph
  recompiled. Cause (confirmed with `TORCH_LOGS=recompiles`, `tests/first_chat_check.py`): the graphs
  guard on `torch.utils._pytree.SUPPORTED_NODES`, and importing klein's libraries registers ~107
  output types there (107 -> 214). Fix: `imagine.preimport()` imports klein's classes before the
  dream compiles, and `dream.PytreeFreeze` (installed after warmup) skips later registrations from
  non-torch modules. Removing types afterwards does NOT work: dynamo can also guard on the dict's
  version. `tests/graph_keeper_check.py` (CPU) shows the recompile and the fix. Any new model
  (depth, segmentation, upscaler) must be imported in `preimport` too. Recompile reasons go to
  oneiro.log (`dream._log_recompiles`). `torch_settings_kept` still guards torch settings.
- Warmup also runs steps with 1, 2, 3 held keys: the held-key list's length is a compiled shape,
  and the first presses otherwise hitch ~250 ms each.
- Waypoint was trained on gameplay: a mouse click means "fire" and it draws a gun in hand.
  The player liked that, so `mouse_buttons` defaults to true. They also like seeing their own
  body: don't prompt it away. For world memory the body, hands and gun move with the camera, so
  they must never be stored as part of a place.
- `tests/smoke_ui.py` stubs `save_settings`: the app saves rules to `oneiro.json`, and a test
  must never overwrite the player's settings. The app is the only writer of `oneiro.json`; other
  threads set `dream.settings_changed` and the app saves.
- Lasting instructions (`settings.persist`, items `{"text", "meaning", "scope"}`): scope "player"
  (crosshair, body, what they hold: `imagine.carried`, comes along to every new world) or "world"
  (stays behind: `dream._leave_world`; saved with a place by `/save`, back on `/go`; `/undo` restores
  the list). A *thing* must never be lasting: "greek temple" kept lasting was painted into every
  repaint, so it flashed into the view wherever the player looked. `/persist <thing>` places it once;
  `Imaginer._settle` sorts old undecided items (and drops things) while the player rests.
- Repaints (restyles) run only while the player rests (`restyle_idle_s`), at most every
  `restyle_every_s` (20 s), and fade in (`restyle_fade_s`); a picture moved off the view is dropped.
- `/reset` = everything (key rules, lasting instructions, pictures in flight via `dream.epoch`, the
  launch's first place); `/restart` = back to the start of this world. Saved places stay.
- The language model's answer words must start with different tokens: `_pick` scores only each
  word's first token ("screenshot" and "sensitivity" both start with "s", so they became "snapshot"
  and "mouse"). `tests/imagine_cpu_check.py` checks this with the real tokenizer.
- transformers 5 downloads "hub kernels" at run time; `__main__` sets `USE_HUB_KERNELS=0`.
- `world_engine` and Biome are GPL-3.0; the model weights are Apache-2.0.
- Display is 1366x768: default is borderless fullscreen, frames upscaled on the GPU.
- `work/` (logs, shots, dreams, anchors, bench) and `models/` are not in git.
