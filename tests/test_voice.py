"""Speech start/stop detection used by OpenAI voice."""
from waterfall.openai_voice import SpeechGate


def run(levels, pause=0.7):
    g = SpeechGate(pause)
    for i, lv in enumerate(levels):
        if g.feed(lv):
            return i, g
    return None, g


def test_ends_after_pause_following_speech():
    quiet, loud = [150] * 5, [3000] * 10
    end, g = run(quiet + loud + quiet * 3)
    assert g.heard
    assert end == len(quiet) + len(loud) + 6  # 7 quiet chunks of 100 ms = 0.7 s


def test_a_click_is_not_speech():
    end, g = run([150] * 5 + [5000] + [150] * 30)
    assert end is None and not g.heard


def test_steady_noise_raises_the_floor():
    end, g = run([900] * 40)  # a loud fan from the start
    assert not g.heard and g.threshold() >= 2700


# MARK: Hands-free phrases

from waterfall.handsfree import confirmation_reply, is_noise, is_stop_command, strip_wake_word  # noqa: E402


def test_stop_commands():
    for t in ("Stop.", "okay stop", "Please cancel that!", "never mind", "Stop, stop."):
        assert is_stop_command(t), t
    for t in ("stop the video", "cancel my subscription", "open YouTube"):
        assert not is_stop_command(t), t


def test_confirmation_replies():
    assert confirmation_reply("Yes, go ahead.") is True
    assert confirmation_reply("okay") is True
    assert confirmation_reply("Sure, do it") is True
    assert confirmation_reply("No.") is False
    assert confirmation_reply("don't send it") is False
    assert confirmation_reply("do not") is False
    assert confirmation_reply("open the second video and play it now please") is None
    assert confirmation_reply("what is this") is None


def test_wake_word():
    assert strip_wake_word("Waterfall, open YouTube.", "waterfall") == "open YouTube"
    assert strip_wake_word("Hey Waterfall open chrome", "Waterfall") == "open chrome"
    assert strip_wake_word("open chrome", "waterfall") is None
    assert strip_wake_word("open chrome", "") == "open chrome"


def test_noise_transcripts_are_ignored():
    assert is_noise("Thank you.") and is_noise("um") and is_noise("")
    assert not is_noise("Open YouTube")


def test_live_voice_dispatch_deduplicates_final():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from waterfall.app import WaterfallApp

    app = SimpleNamespace(settings=SimpleNamespace(voice_wake_word="", instant_commands=True),
                          bar=Mock(confirmation=None, phase="idle"), _live_command="", _dispatch_voice=Mock(),
                          _can_dispatch_live=lambda _: False)
    for partial in ("Open calculator", "Open calculator, go now", "Open calculator, go now."):
        WaterfallApp._voice_partial(app, partial)
    app._dispatch_voice.assert_called_once_with("Open calculator")
    WaterfallApp._heard(app, "Open calculator go now.")
    app._dispatch_voice.assert_called_once_with("Open calculator")


def test_live_voice_opens_exact_installed_app_once():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from waterfall.app import WaterfallApp
    from waterfall.core.launch import AppEntry

    app = SimpleNamespace(settings=SimpleNamespace(voice_wake_word="", instant_commands=True),
                          bar=Mock(confirmation=None, phase="idle"), _live_command="", _dispatch_voice=Mock(),
                          desktop=SimpleNamespace(installed_apps=lambda: [AppEntry("Calculator", ["calculator"], None)]))
    app._can_dispatch_live = lambda command: WaterfallApp._can_dispatch_live(app, command)
    for partial in ("Open", "Open Calc", "Open Calculator", "Open Calculator."):
        WaterfallApp._voice_partial(app, partial)
    app._dispatch_voice.assert_called_once_with("Open Calculator")
    WaterfallApp._heard(app, "Open Calculator, please.")
    app._dispatch_voice.assert_called_once_with("Open Calculator")
