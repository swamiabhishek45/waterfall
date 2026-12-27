"""OpenAI voice: live speech-to-text over the Realtime API (words appear while you speak) and replies read
aloud with OpenAI text-to-speech. Same interface as voice.SpeechListener / voice.ReplySpeaker.

Audio sent: 24 kHz mono 16-bit PCM from the default microphone, only while listening. The end of speech is
detected here (an adaptive level threshold), then the buffer is committed and the final transcript returned.
"""
from __future__ import annotations

import array
import asyncio
import base64
import json
import logging
import math
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, List, Optional

log = logging.getLogger("waterfall.openai_voice")

RATE = 24000
CHUNK_MS = 50
CHUNK_BYTES = RATE * 2 * CHUNK_MS // 1000
REALTIME_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
# Streaming models first (words arrive during speech); then models that transcribe on commit.
TRANSCRIBE_MODELS = ("gpt-live-transcribe", "gpt-realtime-whisper", "gpt-transcribe",
                     "gpt-4o-transcribe", "gpt-4o-mini-transcribe")
TTS_MODEL = "gpt-4o-mini-tts"
TTS_VOICE = "alloy"
NO_SPEECH_TIMEOUT = 10.0
MAX_UTTERANCE = 45.0


class TranscriptionRejected(Exception):
    pass


async def connect_transcriber(api_key: str, model_hint: Optional[str] = None, language: Optional[str] = None):
    from websockets.asyncio.client import connect

    async def configure(ws, model):
        transcription = {"model": model}
        if model == "gpt-live-transcribe":
            transcription["delay"] = "low"
        if language:
            if model in ("gpt-live-transcribe", "gpt-transcribe"):
                transcription["languages"] = [language]
            else:
                transcription["language"] = language
        await ws.send(json.dumps({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": RATE}, "transcription": transcription,
            "noise_reduction": {"type": "near_field"}, "turn_detection": None}}}}))
        while True:
            event = json.loads(await ws.recv())
            if event.get("type") == "session.updated":
                return
            if event.get("type") == "error":
                raise TranscriptionRejected((event.get("error") or {}).get("message") or "Session update rejected")

    models = ([model_hint] if model_hint else []) + [model for model in TRANSCRIBE_MODELS if model != model_hint]
    last_error = None
    for model in models:
        ws = await connect(REALTIME_URL, additional_headers={"Authorization": f"Bearer {api_key}"},
                           open_timeout=10, close_timeout=2)
        accepted = False
        try:
            await asyncio.wait_for(configure(ws, model), 8)
            accepted = True
            return ws, model
        except TranscriptionRejected as error:
            last_error = error
            log.info("Realtime session rejected for model %s", model)
        finally:
            if not accepted:
                await ws.close()
    raise RuntimeError(f"OpenAI didn't accept any transcription model ({last_error})")


def recorder_command(rate: int = RATE) -> Optional[List[str]]:
    if not sys.platform.startswith("linux"):
        return None
    for cmd in (["pw-record", "--latency", "25ms", "--rate", str(rate), "--channels", "1", "--format", "s16", "-"],
                ["arecord", "-q", "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "raw"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


def player_command(rate: int = RATE) -> Optional[List[str]]:
    if not sys.platform.startswith("linux"):
        return None
    for cmd in (["pw-play", "--rate", str(rate), "--channels", "1", "--format", "s16", "-"],
                ["aplay", "-q", "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "raw"],
                ["paplay", "--raw", f"--rate={rate}", "--channels=1", "--format=s16le"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


def availability(has_key: bool) -> tuple:
    import importlib.util
    if not has_key:
        return False, "OpenAI voice needs your OpenAI API key (Settings → Provider OpenAI → API key)"
    if importlib.util.find_spec("websockets") is None:
        return False, "OpenAI voice needs the websockets package (pip install websockets)"
    if recorder_command() is None and importlib.util.find_spec("sounddevice") is None:
        return False, "OpenAI voice can't reach the microphone: install pw-record or arecord, or pip install sounddevice"
    return True, ""


def _rms(data: bytes) -> float:
    if len(data) < 2:
        return 0.0
    samples = array.array("h", data[: len(data) - len(data) % 2])
    return math.sqrt(sum(s * s for s in samples) / len(samples))


class SpeechGate:
    """Decides when the user started and stopped talking, from microphone levels. The noise floor adapts
    to the room so a fan or hum doesn't count as speech."""

    def __init__(self, commit_pause: float):
        self.floor: Optional[float] = None
        self.commit_pause = commit_pause
        self.speaking = False
        self.heard = False
        self.speech_ms = 0
        self.silence_ms = 0

    def threshold(self) -> float:
        return max(400.0, (self.floor or 200.0) * 3.0)

    def feed(self, rms: float, ms: int = 100) -> bool:
        """Returns True when an utterance just ended."""
        if self.floor is None:
            self.floor = rms
        loud = rms > self.threshold()
        if not loud:  # quiet chunks teach the noise floor (slowly upward, quickly downward)
            self.floor = self.floor + (rms - self.floor) * (0.05 if rms > self.floor else 0.3)
        if loud:
            self.speech_ms += ms
            self.silence_ms = 0
            if self.speech_ms >= 150:
                self.speaking = self.heard = True
        else:
            if not self.heard:
                self.speech_ms = 0
            self.silence_ms += ms
            if self.heard and self.silence_ms >= self.commit_pause * 1000:
                return True
        return False


class RealtimeListener:
    """Listens once: streams the microphone to OpenAI until the user stops talking, then commits."""

    def __init__(self, api_key_fn: Callable[[], str], on_partial: Callable[[str], None],
                 on_commit: Callable[[str], None], on_level: Callable[[float], None],
                 on_error: Callable[[str], None], commit_pause: float = 0.7, language: Optional[str] = None):
        self.api_key_fn = api_key_fn
        self.on_partial = on_partial
        self.on_commit = on_commit
        self.on_level = on_level
        self.on_error = on_error
        self.commit_pause = max(0.25, commit_pause)
        self.language = language
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.model_in_use: Optional[str] = None

    @property
    def is_listening(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_listening:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._main()), name="waterfall-openai-voice",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    # MARK: Microphone

    def _start_mic(self, out: "queue.Queue"):
        cmd = recorder_command()
        if cmd is not None:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
            closing = threading.Event()  # set before we stop it: its exit code is then not an error

            def pump():
                while True:
                    chunk = proc.stdout.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    out.put(chunk)
                rc = proc.wait()
                if not closing.is_set() and not self._stop.is_set():
                    err = (proc.stderr.read() or b"").decode("utf-8", "replace").strip()
                    out.put(RuntimeError(f"the microphone recorder ({cmd[0]}) stopped unexpectedly (exit {rc})"
                                           + (f": {err[:200]}" if err else "")))

            threading.Thread(target=pump, name="waterfall-mic", daemon=True).start()

            def stop():
                closing.set()
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(1)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            return stop
        import sounddevice as sd
        stream = sd.RawInputStream(samplerate=RATE, blocksize=CHUNK_BYTES // 2, dtype="int16", channels=1,
                                   callback=lambda indata, frames, t, status: out.put(bytes(indata)))
        stream.start()

        def stop_stream():
            stream.stop()
            stream.close()
        return stop_stream

    # MARK: Session

    async def _main(self) -> None:
        stop_mic = None
        ws = None
        try:
            mic: "queue.Queue" = queue.Queue()
            stop_mic = self._start_mic(mic)  # start at once: the first words must not be lost while connecting
            ws, self.model_in_use = await connect_transcriber(self.api_key_fn(), self.model_in_use, self.language)
            await self._stream(ws, mic)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "401" in msg or "invalid_api_key" in msg or "Incorrect API key" in msg:
                msg = "OpenAI rejected the API key — check it in Settings"
            log.warning("openai voice failed: %s", e)
            self.on_error(f"Voice input failed: {msg}")
        finally:
            if stop_mic is not None:
                try:
                    stop_mic()
                except Exception:  # noqa: BLE001
                    pass
            if ws is not None:
                try:
                    await ws.close()
                except Exception:  # noqa: BLE001
                    pass
            self.on_level(0.0)

    async def _stream(self, ws, mic: "queue.Queue") -> None:
        loop = asyncio.get_running_loop()
        gate = SpeechGate(self.commit_pause)
        parts: dict = {}  # item id -> text so far
        order: List[str] = []
        completed: dict = {}
        committed = asyncio.Event()
        done = asyncio.Event()
        started = time.monotonic()
        spoken_at: Optional[float] = None

        def text_now() -> str:
            return " ".join((completed.get(i) or parts.get(i, "")).strip() for i in order).strip()

        async def receiver():
            async for raw in ws:
                ev = json.loads(raw)
                t = ev.get("type", "")
                item = ev.get("item_id")
                if item and item not in order and t.startswith("conversation.item.input_audio_transcription"):
                    order.append(item)
                if t == "conversation.item.input_audio_transcription.delta":
                    parts[item] = parts.get(item, "") + (ev.get("delta") or "")
                    self.on_partial(text_now())
                elif t == "conversation.item.input_audio_transcription.completed":
                    completed[item] = ev.get("transcript") or ""
                    self.on_partial(text_now())
                    if committed.is_set():
                        done.set()
                elif t == "conversation.item.input_audio_transcription.failed" or t == "error":
                    err = ev.get("error") or {}
                    if err.get("code") == "input_audio_buffer_commit_empty":
                        done.set()
                        continue
                    raise RuntimeError(err.get("message") or t)

        recv_task = asyncio.create_task(receiver())
        try:
            while not self._stop.is_set():
                if recv_task.done():
                    recv_task.result()  # surfaces a server error
                    raise RuntimeError("OpenAI closed the transcription session")
                if not gate.heard and time.monotonic() - started > NO_SPEECH_TIMEOUT:
                    self.on_error("Didn't hear anything — click the mic and speak again")
                    return
                try:
                    data = await loop.run_in_executor(None, lambda: mic.get(timeout=0.2))
                except queue.Empty:
                    continue
                if isinstance(data, Exception):
                    raise data
                await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                          "audio": base64.b64encode(data).decode("ascii")}))
                level = _rms(data)
                self.on_level(min(1.0, level / 6000))
                ended = gate.feed(level, int(len(data) / (RATE * 2) * 1000) or 100)
                now = time.monotonic()
                if gate.heard and spoken_at is None:
                    spoken_at = now
                if ended or (spoken_at is not None and now - spoken_at > MAX_UTTERANCE):
                    break
            if self._stop.is_set() and not gate.heard:
                return
            committed.set()
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            done_task = asyncio.create_task(done.wait())
            try:
                finished, _ = await asyncio.wait((done_task, recv_task), timeout=8,
                                                 return_when=asyncio.FIRST_COMPLETED)
                if recv_task in finished:
                    recv_task.result()
                if not done.is_set():
                    raise RuntimeError("OpenAI did not return a final transcript")
            finally:
                done_task.cancel()
            text = " ".join(completed.get(item, "").strip() for item in order).strip()
            if text:
                self.on_commit(text)
            elif gate.heard:
                self.on_error("Couldn't make out what you said — try again")
        finally:
            recv_task.cancel()
            await asyncio.gather(recv_task, return_exceptions=True)


class OpenAISpeaker:
    """Reads replies aloud with OpenAI text-to-speech, streaming audio to the system player."""

    def __init__(self, api_key_fn: Callable[[], str], fallback=None, voice: str = TTS_VOICE):
        self.api_key_fn = api_key_fn
        self.fallback = fallback
        self.voice = voice
        self._proc: Optional[subprocess.Popen] = None
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_speaking(self) -> bool:
        t = self._thread
        p = self._proc
        return (t is not None and t.is_alive()) or (p is not None and p.poll() is None) or (
            self.fallback is not None and getattr(self.fallback, "is_speaking", False))

    def speak(self, text: str) -> None:
        self.stop()
        text = text.strip()
        if not text:
            return
        self._cancel = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(text, self._cancel), name="waterfall-tts", daemon=True)
        self._thread.start()

    def _run(self, text: str, cancel: threading.Event) -> None:
        import httpx
        try:
            body = {"model": TTS_MODEL, "voice": self.voice, "input": text[:4000], "response_format": "pcm",
                    "instructions": "Speak naturally and briskly, like a helpful assistant."}
            headers = {"Authorization": f"Bearer {self.api_key_fn()}"}
            cmd = player_command()
            with httpx.stream("POST", "https://api.openai.com/v1/audio/speech", json=body, headers=headers,
                              timeout=httpx.Timeout(30, read=30)) as r:
                if r.status_code != 200:
                    r.read()
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                if cmd is not None:
                    with self._lock:
                        if cancel.is_set():
                            return
                        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                                      stderr=subprocess.DEVNULL)
                    proc = self._proc
                    for chunk in r.iter_bytes(4800):
                        if cancel.is_set():
                            break
                        try:
                            proc.stdin.write(chunk)
                        except (BrokenPipeError, OSError):
                            break
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                    while proc.poll() is None and not cancel.is_set():
                        time.sleep(0.05)
                    return
                pcm = b"".join(r.iter_bytes())
            if cancel.is_set():
                return
            self._play_windows(pcm)
            end = time.monotonic() + len(pcm) / (RATE * 2)
            while time.monotonic() < end and not cancel.is_set():  # is_speaking covers the playback
                time.sleep(0.05)
        except Exception as e:  # noqa: BLE001
            log.info("openai speech failed (%s); using the system voice", e)
            if self.fallback is not None and not cancel.is_set():
                self.fallback.speak(text)

    def _play_windows(self, pcm: bytes) -> None:
        import wave
        import winsound  # type: ignore[import-not-found]
        f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        with wave.open(f, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm)
        f.close()
        winsound.PlaySound(f.name, winsound.SND_FILENAME | winsound.SND_ASYNC)

    def stop(self) -> None:
        self._cancel.set()
        with self._lock:
            p, self._proc = self._proc, None
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except OSError:
                pass
        if sys.platform == "win32":
            try:
                import winsound  # type: ignore[import-not-found]
                winsound.PlaySound(None, 0)
            except Exception:  # noqa: BLE001
                pass
        if self.fallback is not None:
            self.fallback.stop()
