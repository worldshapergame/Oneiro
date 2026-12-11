"""Frame pacing.

The dream model produces frames in bursts of 4 (one generation step). Shown as
they arrive they would stutter, so each burst is spread evenly over the time the
dream needs per burst, a small jitter buffer in front of a vsynced display.
Frames are never shown faster than 60 per second (world time = real time). When
the buffer grows, playback speeds up a little to win latency back; past
max_frames the oldest frames are dropped.
"""
from __future__ import annotations

import threading
import time
from collections import deque


NATIVE_FPS = 60  # Waypoint-1.5 inference_fps
AHEAD = 4        # the dream waits while this many frames are queued (see DreamEngine._loop)


class Presenter:
    def __init__(self, max_frames: int = 8):
        self._lock = threading.Lock()
        self._frames: deque = deque()
        self.max_frames = max_frames
        self.batch_interval = 4 / 60  # EMA of the seconds the dream needs per burst
        self._last_push: float | None = None
        self._current = None
        self._due = 0.0
        self.version = 0     # bumps whenever a new frame becomes current
        self.dropped = 0

    def push(self, frames, busy: float | None = None) -> None:
        """Queue one burst. busy = seconds the producer worked on it, its waits left out.
        Without it the time since the last push is used, which is wrong once the producer
        waits for the display: the pace would then measure itself and stick at any rate."""
        now = time.perf_counter()
        with self._lock:
            dt = busy if busy is not None else (
                now - self._last_push if self._last_push is not None else None)
            if dt is not None:
                self.batch_interval += 0.15 * (min(dt, 0.5) - self.batch_interval)
            self._last_push = now
            self._frames.extend(frames)
            while len(self._frames) > self.max_frames:
                self._frames.popleft()
                self.dropped += 1

    def show_now(self, frame) -> None:
        """Replace everything with one frame (world reset, anchor jump)."""
        with self._lock:
            self._frames.clear()
            self._last_push = None
            self._current = frame
            self._due = time.perf_counter()
            self.version += 1

    def queued(self) -> int:
        with self._lock:
            return len(self._frames)

    def pick(self, now: float):
        with self._lock:
            # the model's frames are 1/60 s of world time apart: never play them faster than that
            # (a faster dream would fast-forward the world); slower only when generation lags
            per = max(1 / NATIVE_FPS, self.batch_interval / 4)
            n = len(self._frames)
            if n > self.max_frames - 2:  # close to dropping: win latency back
                per *= 0.75
            # a frame due within the next quarter beat counts as due: at 60 fps on a 60 Hz screen
            # every refresh shows a new frame instead of holding one whenever a refresh comes early
            if n and (self._current is None or now >= self._due - per / 4):
                self._current = self._frames.popleft()
                self.version += 1
                # stay on the beat when on time; restart the beat after a stall
                self._due = self._due + per if now - self._due < per else now + per
            return self._current

    @property
    def fps_estimate(self) -> float:
        return 4 / self.batch_interval if self.batch_interval > 0 else 0.0
