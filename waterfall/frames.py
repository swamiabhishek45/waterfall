"""One replaceable preview per model turn. Only the ordered executor can inject input."""
from __future__ import annotations

import asyncio
import io
import time
from typing import Callable, Optional

from PIL import Image, ImageChops, ImageStat

from .core.observation import ScreenObservation


def changed_at(before: bytes, after: bytes, points) -> bool:
    """Ignore distant animation, compression noise and small cursor highlights."""
    if before == after:
        return False
    with Image.open(io.BytesIO(before)) as a, Image.open(io.BytesIO(after)) as b:
        if a.size != b.size:
            return True
        for x, y in points:
            x, y = round(x), round(y)
            box = max(0, x - 32), max(0, y - 32), min(a.width, x + 32), min(a.height, y + 32)
            delta = ImageChops.difference(a.crop(box).convert("RGB"), b.crop(box).convert("RGB"))
            if max(ImageStat.Stat(delta).mean) > 28:
                return True
    return False


class Preview:
    def __init__(self, capture: Callable[[], Optional[bytes]]):
        self.capture = capture
        self.latest = None
        self._lock = asyncio.Lock()
        self._task = None

    def watch(self, frame: Optional[ScreenObservation]):
        if self._task:
            self._task.cancel()
            self._task = None
        self.latest = None
        if frame and frame.screenshot_jpeg:
            self._task = asyncio.create_task(self._sample(frame.screenshot_jpeg))

    async def _read(self):
        async with self._lock:
            if self.latest and time.monotonic() - self.latest[0] < 0.06:
                return self.latest[1]
            started = time.monotonic()
            data = await asyncio.to_thread(self.capture)
            self.latest = (started, data)
            return data

    async def _sample(self, previous):
        delay = 0.15
        while True:
            await asyncio.sleep(delay)
            current = await self._read()
            delay = min(1.2, delay * 2) if not current or current == previous else 0.15
            previous = current

    async def changed(self, frame, points):
        current = await self._read()
        if not current:
            return True
        pixels = [frame.canvas.to_canvas(*p) for p in points]
        return await asyncio.to_thread(changed_at, frame.screenshot_jpeg, current, pixels)
