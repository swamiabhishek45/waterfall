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

    app = SimpleNamespace(settings=SimpleNamespace(voice_wake_word="", instant_commands=True, restrict_window=False),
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

    app = SimpleNamespace(settings=SimpleNamespace(voice_wake_word="", instant_commands=True, restrict_window=False),
                          bar=Mock(confirmation=None, phase="idle"), _live_command="", _dispatch_voice=Mock(),
                          desktop=SimpleNamespace(installed_apps=lambda: [AppEntry("Calculator", ["calculator"], None)]))
    app._can_dispatch_live = lambda command: WaterfallApp._can_dispatch_live(app, command)
    for partial in ("Open", "Open Calc", "Open Calculator", "Open Calculator."):
        WaterfallApp._voice_partial(app, partial)
    app._dispatch_voice.assert_called_once_with("Open Calculator")
    WaterfallApp._heard(app, "Open Calculator, please.")
    app._dispatch_voice.assert_called_once_with("Open Calculator")


def test_speech_leaves_the_input_and_chat_history_alone():
    from unittest.mock import Mock
    from waterfall.app import WaterfallApp

    app = Mock()
    app.settings.voice_wake_word = ""
    app.settings.restrict_window = False
    app.settings.instant_commands = True
    app.bar.confirmation = None
    app.bar.phase = "idle"
    app._live_command = ""
    app._dispatch_voice = lambda text: WaterfallApp._dispatch_voice(app, text)
    WaterfallApp._voice_partial(app, "Scroll down")
    WaterfallApp._heard(app, "Scroll down.")
    app._submit.assert_called_once_with("Scroll down", voice=True)
    assert not app.bar.method_calls
    app._voice_task = True
    WaterfallApp._on_activity(app, "Scroll down")
    app.bar.set_activity.assert_called_once_with("Working…")


def test_local_commands_require_complete_name():
    from waterfall.handsfree import local_command
    apps = {"calculator", "google chrome"}
    assert local_command("open calculator", apps)
    assert local_command("scroll down", apps)
    assert not local_command("open calc", apps)
    assert not local_command("open calculator and add five", apps)
    assert not local_command("delete files", apps)


def test_microphone_filter_recovers_from_startup_and_hum():
    import array
    import math
    from waterfall.handsfree import MicrophoneFilter
    from waterfall.openai_voice import CHUNK_BYTES, CHUNK_MS, RATE, _rms

    audio_filter = MicrophoneFilter()
    gate = SpeechGate(.3)
    count = CHUNK_BYTES // 2
    clipped = array.array("h", [32767] * count).tobytes()
    assert _rms(audio_filter.process(clipped)) == 0
    for frame in range(40):
        def sample(i):
            t = (frame * count + i) / RATE
            return int(4500 * math.sin(2 * math.pi * 50 * t))
        data = array.array("h", (sample(i) for i in range(count))).tobytes()
        level = _rms(audio_filter.process(data))
        gate.feed(level, CHUNK_MS)
    assert level < 100
    assert not gate.heard


def test_restricted_voice_waits_for_complete_request():
    from unittest.mock import Mock
    from waterfall.app import WaterfallApp

    app = Mock()
    app.settings.voice_wake_word = ""
    app.settings.instant_commands = True
    app.settings.restrict_window = True
    app.bar.confirmation = None
    app.bar.phase = "idle"
    app._live_command = ""
    WaterfallApp._voice_partial(app, "Open Calculator")
    app._dispatch_voice.assert_not_called()
    WaterfallApp._voice_partial(app, "stop")
    app._dispatch_voice.assert_called_once_with("stop")


def test_app_grammar_fallback_requires_confident_words_and_launch_intent():
    from waterfall.handsfree import app_command_fallback

    apps = {"calculator"}
    result = {"text": "open calculator", "result": [{"conf": .98}, {"conf": .96}]}
    assert app_command_fallback("open calculates", result, apps) == "open calculator"
    assert not app_command_fallback("close calculator", result, apps)
    assert not app_command_fallback("open calculator and add two", result, apps)
    assert not app_command_fallback("open not", result, apps)
    assert not app_command_fallback("open", {**result, "result": [{"conf": .98}, {"conf": .6}]}, apps)
    assert not app_command_fallback("open", {**result, "text": "open calculator [unk]"}, apps)
