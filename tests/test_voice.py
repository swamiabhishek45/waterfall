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
