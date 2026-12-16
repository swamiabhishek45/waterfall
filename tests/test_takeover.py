"""The takeover monitor pauses when the user grabs the mouse and resumes once they stop."""
import asyncio
import time

from waterfall.app import InputRecorder, TakeoverMonitor


class FakeDesktop:
    def __init__(self):
        self.last_user_input = None  # monotonic time of the user's last input
        self.pos = (100.0, 100.0)

    def user_idle_seconds(self):
        if self.last_user_input is None:
            return 1000.0
        return time.monotonic() - self.last_user_input

    def pointer(self):
        return self.pos


def run_scenario(user_touches_for: float, total: float):
    d = FakeDesktop()
    rec = InputRecorder(d)
    rec.last_injection = time.monotonic() - 5
    events = []
    m = TakeoverMonitor(d, rec, lambda: events.append(("takeover", time.monotonic())),
                        lambda: events.append(("resume", time.monotonic())))

    async def main():
        m.set_active(True)
        start = time.monotonic()
        while time.monotonic() - start < total:
            if time.monotonic() - start < user_touches_for:
                d.last_user_input = time.monotonic()  # the user keeps moving the mouse
            await asyncio.sleep(0.05)
        m.set_active(False)
        await asyncio.sleep(0.15)

    asyncio.run(main())
    return [e[0] for e in events]


def test_pauses_then_resumes_after_user_stops():
    assert run_scenario(user_touches_for=0.5, total=2.6) == ["takeover", "resume"]


def test_no_takeover_without_user_input():
    assert run_scenario(user_touches_for=0.0, total=0.8) == []
