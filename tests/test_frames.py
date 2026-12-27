import asyncio
import io
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from waterfall.core.actions import Rect, Click, PointTarget, Open
from waterfall.core.agent import AgentController, AgentSettings, AgentUI, Phase, _Outgoing
from waterfall.core.observation import Canvas, ScreenObservation, fingerprint, format_screen
from waterfall.executor import ActionExecutor
from waterfall.frames import Preview, changed_at
from waterfall.perception import PerceptionEngine
from waterfall.platform.base import WindowInfo


DISPLAY = Rect(0, 0, 256, 256)
CANVAS = Canvas.fitting(DISPLAY, 256)
WINDOW = WindowInfo(12, 42, "Demo", "demo", "Test", DISPLAY)
FRAME = ScreenObservation("Demo", CANVAS, pid=42, frame_id=7, window_id=12, window_frame=DISPLAY)


def image(popup=False):
    im = Image.new("RGB", (256, 256), "white")
    if popup:
        im.paste("black", (32, 32, 96, 96))
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    return buf.getvalue()


def test_diffs_are_local_and_sparse_screens_have_fingerprints():
    a, b = image(), image(True)
    assert changed_at(a, b, [(64, 64)])
    assert not changed_at(a, b, [(180, 180)])
    assert fingerprint(replace(FRAME, screenshot_jpeg=a)) != fingerprint(replace(FRAME, screenshot_jpeg=b))
    assert 'frame="7"' in format_screen(FRAME)


def test_preview_stops_and_forgets_pixels():
    async def run():
        capture = Mock(return_value=image())
        preview = Preview(capture)
        frame = replace(FRAME, screenshot_jpeg=image())
        preview.watch(frame)
        await asyncio.sleep(0.22)
        assert preview.latest[1] == frame.screenshot_jpeg
        preview.watch(None)
        assert preview.latest is None
        await asyncio.sleep(0.35)
        capture.assert_called_once()
    asyncio.run(run())


def desktop():
    return SimpleNamespace(frontmost=Mock(return_value=WINDOW), pointer=lambda: (64, 64),
                           move=Mock(), button=Mock(), primary_display=lambda: DISPLAY,
                           capture_jpeg=Mock(return_value=image(True)))


def test_ordered_click_rechecks_window_pixels_and_bound_frame():
    async def run():
        d = desktop()
        p = PerceptionEngine(d)
        p.current_canvas = CANVAS
        p.last_observation = FRAME
        ex = ActionExecutor(d, p)
        click = Click(PointTarget(64, 64))
        ex.source_frame = FRAME
        ex.enqueue(click)
        await ex.drain()
        assert d.button.call_count == 2
        d.button.reset_mock()
        for source, window in [(FRAME, replace(WINDOW, id=44)), (replace(FRAME, frame_id=6), WINDOW),
                               (replace(FRAME, screenshot_jpeg=image()), WINDOW)]:
            d.frontmost.return_value = window
            ex.source_frame = source
            ex.enqueue(click)
            ex.source_frame = FRAME
            ex.enqueue(click)
            await ex.drain()
            assert "Target changed" in " ".join(ex.take_feedback())
            d.button.assert_not_called()
        await ex.shutdown()
    asyncio.run(run())


def test_shutdown_releases_other_inputs_even_when_button_release_fails():
    async def run():
        d = desktop()
        d.button.side_effect = OSError()
        d.key, d.modifier = Mock(), Mock()
        ex = ActionExecutor(d, PerceptionEngine(d))
        started = asyncio.Event()

        async def hold(action, gen):
            ex._held_buttons.append("left")
            ex._held_keys.append("a")
            ex._held_mods.append("ctrl")
            started.set()
            await asyncio.sleep(30)
        ex._execute = hold
        ex.enqueue(Open("demo"))
        await started.wait()
        await ex.shutdown()
        d.key.assert_called_once_with("a", False)
        d.modifier.assert_called_once_with("ctrl", False)
    asyncio.run(run())


def test_restricted_task_suppresses_images_and_stops_before_second_window():
    d = desktop()
    p = PerceptionEngine(d)
    ex = ActionExecutor(d, p)
    ex.restrict_window = True
    session = Mock()
    agent = AgentController(session, p, ex, AgentUI(), AgentSettings)
    agent._unsent_task = "look"
    agent._send(_Outgoing("task"), replace(FRAME, screenshot_jpeg=image(), running_apps=["Private"]), 0)
    assert session.send.call_args.args[1] is None
    assert "Private" not in session.send.call_args.args[0]
    agent._send(_Outgoing("continuation"), replace(FRAME, window_id=20), 0)
    assert agent.phase == Phase.ERROR
    session.send.assert_called_once()
    ex.close()


def test_restricted_click_requires_live_focus_and_in_bounds_point():
    async def run():
        d = desktop()
        d.live_window = Mock(return_value=None)
        p = PerceptionEngine(d)
        p.last_observation = FRAME
        p.current_canvas = CANVAS
        ex = ActionExecutor(d, p)
        ex.restrict_window = True
        ex.source_frame = FRAME
        ex.enqueue(Click(PointTarget(64, 64)))
        await ex.drain()
        assert "Target changed" in " ".join(ex.take_feedback())
        smaller = replace(WINDOW, frame=Rect(0, 0, 50, 50))
        d.live_window.return_value = smaller
        ex.source_frame = replace(FRAME, window_frame=smaller.frame)
        ex.enqueue(Click(PointTarget(64, 64)))
        await ex.drain()
        assert "outside" in " ".join(ex.take_feedback())
        d.button.assert_not_called()
        d.move.assert_not_called()
        await ex.shutdown()
    asyncio.run(run())


def test_microphone_overload_marks_gap_before_latest_audio():
    from waterfall.handsfree import MicrophoneQueue
    q = MicrophoneQueue()
    for _ in range(q.maxsize):
        q.put(b"stale")
    q.put(b"fresh")
    assert q.get_nowait() is None
    assert q.get_nowait() == b"fresh"
    assert q.empty()


def test_active_time_excludes_approval_and_pause(monkeypatch):
    from waterfall.core.agent import ActionExecuting, Perceiving
    agent = AgentController(Mock(), Perceiving(), ActionExecuting(), AgentUI(), AgentSettings)
    timer = Mock(side_effect=[0, 2, 22, 25, 35, 36])
    monkeypatch.setattr("waterfall.core.agent.time", SimpleNamespace(monotonic=timer))
    for phase in (Phase.THINKING, Phase.CONFIRMING, Phase.ACTING, Phase.PAUSED, Phase.THINKING, Phase.IDLE):
        agent._set_phase(phase)
    assert agent.active_seconds == 6
