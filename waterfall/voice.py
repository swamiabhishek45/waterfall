"""Voice: offline speech-to-text with Vosk (optional: `pip install vosk sounddevice` and a model folder from
alphacephei.com/vosk/models), and replies read aloud with the system's speech tool."""
from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

log = logging.getLogger("waterfall.voice")

DEFAULT_MODEL_DIRS = [
    os.path.expanduser("~/.local/share/waterfall/vosk-model"),
    os.path.expanduser("~/.cache/vosk"),
]


def find_model(configured: str) -> Optional[str]:
    candidates = [configured] if configured else []
    for d in DEFAULT_MODEL_DIRS:
        if os.path.isdir(d):
            subs = [os.path.join(d, s) for s in sorted(os.listdir(d)) if s.startswith("vosk-model")]
            candidates.extend(subs + [d])
    for c in candidates:
        if c and os.path.isdir(c) and (os.path.isdir(os.path.join(c, "am")) or os.path.exists(os.path.join(c, "conf"))):
            return c
    return None


def availability(configured: str) -> tuple:
    """(available, reason when not)."""
    import importlib.util
    if importlib.util.find_spec("vosk") is None or importlib.util.find_spec("sounddevice") is None:
        return False, "Voice input needs the vosk and sounddevice packages (pip install vosk sounddevice)"
    if find_model(configured) is None:
        return False, "Voice input needs a Vosk model: download one from alphacephei.com/vosk/models and set it in Settings"
    return True, ""


class SpeechListener:
    """Listens until a pause of `commit_pause` seconds after speech, then commits the transcript."""

    def __init__(self, model_path: str, on_partial: Callable[[str], None], on_commit: Callable[[str], None],
                 on_level: Callable[[float], None], on_error: Callable[[str], None], commit_pause: float = 0.7):
        self.model_path = model_path
        self.on_partial = on_partial
        self.on_commit = on_commit
        self.on_level = on_level
        self.on_error = on_error
        self.commit_pause = commit_pause
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._model = None

    @property
    def is_listening(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_listening:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="waterfall-voice", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        try:
            import sounddevice as sd
            import vosk
            vosk.SetLogLevel(-1)
            if self._model is None:
                self._model = vosk.Model(self.model_path)
            rate = 16000
            rec = vosk.KaldiRecognizer(self._model, rate)
            audio: "queue.Queue[bytes]" = queue.Queue()

            def callback(indata, frames, t, status):
                audio.put(bytes(indata))

            last_speech = None
            text_so_far = ""
            with sd.RawInputStream(samplerate=rate, blocksize=4000, dtype="int16", channels=1, callback=callback):
                while not self._stop.is_set():
                    try:
                        data = audio.get(timeout=0.2)
                    except queue.Empty:
                        data = b""
                    if data:
                        import array
                        samples = array.array("h", data)
                        peak = max((abs(s) for s in samples), default=0) / 32768
                        self.on_level(min(1.0, peak * 3))
                        if rec.AcceptWaveform(data):
                            part = json.loads(rec.Result()).get("text", "")
                            if part:
                                text_so_far = (text_so_far + " " + part).strip()
                                last_speech = time.monotonic()
                                self.on_partial(text_so_far)
                        else:
                            partial = json.loads(rec.PartialResult()).get("partial", "")
                            if partial:
                                last_speech = time.monotonic()
                                self.on_partial((text_so_far + " " + partial).strip())
                    if last_speech is not None and time.monotonic() - last_speech > self.commit_pause + 0.6:
                        final = json.loads(rec.FinalResult()).get("text", "")
                        text = (text_so_far + " " + final).strip()
                        if text:
                            self.on_commit(text)
                        text_so_far = ""
                        last_speech = None
                        rec = vosk.KaldiRecognizer(self._model, rate)
                        break
        except Exception as e:  # noqa: BLE001
            log.warning("voice failed: %s", e)
            self.on_error(f"Voice input failed: {e}")
        finally:
            self.on_level(0.0)


class ReplySpeaker:
    """Reads replies aloud with spd-say / espeak-ng (Linux) or the Windows speech engine."""

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None

    def speak(self, text: str) -> None:
        self.stop()
        text = text.strip()
        if not text:
            return
        try:
            if sys.platform == "win32":
                script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                          " $s.Speak([Console]::In.ReadToEnd())")
                self._proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", script], stdin=subprocess.PIPE,
                                              creationflags=0x08000000)
                self._proc.stdin.write(text.encode("utf-8"))
                self._proc.stdin.close()
            elif shutil.which("spd-say"):
                self._proc = subprocess.Popen(["spd-say", "--wait", "--", text])
            elif shutil.which("espeak-ng"):
                self._proc = subprocess.Popen(["espeak-ng", "--", text])
            elif shutil.which("espeak"):
                self._proc = subprocess.Popen(["espeak", "--", text])
        except Exception as e:  # noqa: BLE001
            log.info("speech failed: %s", e)

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except OSError:
                pass
            if shutil.which("spd-say") and sys.platform != "win32":
                subprocess.run(["spd-say", "--cancel"], capture_output=True)
        self._proc = None
