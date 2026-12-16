"""The takeover monitor pauses when the user really grabs the mouse or keyboard, ignores small nudges, and
resumes once they stop."""
import asyncio
import time

from waterfall.app import InputRecorder, TakeoverMonitor


class FakeDesktop:
    def __init__(self, reliable_pointer: bool):
        self.reliable = reliable_pointer
        self.last_user_input = None  # monotonic time of the user's last input
        self.pos = [100.0, 100.0]

    def user_idle_seconds(self):
        if self.last_user_input is None:
            return 1000.0
        return time.monotonic() - self.last_user_input

    def pointer_reliable(self):
        return self.reliable

    def pointer(self):
        return tuple(self.pos)


def run_scenario(user, total: float, reliable_pointer: bool = False, grace: float = 0.0):
    """`user(t, desktop)` is called every 50 ms with seconds since the task started, to simulate input."""
    d = FakeDesktop(reliable_pointer)
    rec = InputRecorder(d)
    rec.last_injection = time.monotonic() - 5
    events = []
    m = TakeoverMonitor(d, rec, lambda: events.append("takeover"), lambda: events.append("resume"))
    m.START_GRACE = grace

    async def main():
        m.set_active(True)
        start = time.monotonic()
        while time.monotonic() - start < total:
            user(time.monotonic() - start, d)
            await asyncio.sleep(0.05)
        m.set_active(False)
        await asyncio.sleep(0.15)

    asyncio.run(main())
    return events


def keeps_using(until):
    def user(t, d):
        if t < until:
            d.last_user_input = time.monotonic()
            d.pos[0] += 5
    return user


def one_jiggle(t, d):
    if 0.3 <= t < 0.35:
        d.last_user_input = time.monotonic()
        d.pos[0] += 1


def test_sustained_use_pauses_then_resumes():
    assert run_scenario(keeps_using(0.6), total=2.8) == ["takeover", "resume"]


def test_a_single_jiggle_is_ignored_without_pointer():
    assert run_scenario(one_jiggle, total=1.0) == []


def test_a_single_jiggle_is_ignored_with_pointer():
    assert run_scenario(one_jiggle, total=1.0, reliable_pointer=True) == []


def test_a_key_press_counts_when_the_pointer_is_known():
    def key(t, d):
        if 0.3 <= t < 0.35:
            d.last_user_input = time.monotonic()  # input, but the pointer didn't move
    assert run_scenario(key, total=2.2, reliable_pointer=True)[:1] == ["takeover"]


def test_real_mouse_movement_counts_with_pointer():
    assert run_scenario(keeps_using(0.5), total=2.6, reliable_pointer=True) == ["takeover", "resume"]


def test_input_right_after_start_is_ignored():
    assert run_scenario(keeps_using(0.4), total=1.2, grace=1.0) == []


def test_no_takeover_without_user_input():
    assert run_scenario(lambda t, d: None, total=0.8) == []
