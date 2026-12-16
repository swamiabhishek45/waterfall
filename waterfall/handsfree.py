"""Hands-free voice: the microphone stays on and every sentence the user says becomes an instruction.

The microphone is read locally all the time, but audio goes to the transcriber only while the user is
speaking (from a short lead-in before the speech was detected to the pause after it), so silence is never
sent anywhere. While Waterfall itself is speaking, the microphone is ignored so it doesn't hear itself.

Transcribers: OpenAI Realtime (words stream in while speaking) or Vosk (offline).
"""
from __future__ import annotations

import asyncio
import base64
import collections
import json
import logging
import queue
import re
import threading
import time
from typing import Callable, List, Optional

from .openai_voice import CHUNK_BYTES, RATE, REALTIME_URL, TRANSCRIBE_MODELS, SpeechGate, _rms, recorder_command

log = logging.getLogger("waterfall.handsfree")

PREROLL_CHUNKS = 6         # 0.6 s of audio before speech was detected, so the first word isn't clipped
MAX_UTTERANCE = 40.0
ECHO_TAIL = 0.7            # keep ignoring the mic this long after Waterfall stops speaking

# What speech recognizers commonly "hear" in noise, coughs or breaths: not instructions.
NOISE_TRANSCRIPTS = {
    "", "uh", "um", "hmm", "mm", "ah", "oh", "huh", "you", "thank you", "thanks", "thank you very much",
    "thanks for watching", "thank you for watching", "bye", "okay", "ok", "the", "a", "so", "yeah",
}


def clean_transcript(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_noise(text: str) -> bool:
    t = re.sub(r"[^\w\s']", "", text.lower()).strip()
    return t in NOISE_TRANSCRIPTS or len(t) < 2


FILLERS = {"please", "ok", "okay", "hey", "waterfall", "now", "just", "uh", "um", "so", "and"}
STOP_PHRASES = {"stop", "stop it", "stop that", "cancel", "cancel it", "cancel that", "halt", "abort", "wait stop",
                "never mind", "nevermind", "stop stop", "forget it", "ruko", "bas"}
YES_START = {"yes", "yeah", "yep", "yup", "sure", "allow", "approve", "confirm", "proceed", "go", "do", "haan", "han",
             "ha", "ji", "correct", "absolutely", "continue"}
NO_START = {"no", "nope", "deny", "don't", "dont", "do not", "cancel", "stop", "nahi", "na", "never", "negative"}


def _words(text: str) -> List[str]:
    return re.findall(r"[\w']+", text.lower())


def is_stop_command(text: str) -> bool:
    """"Stop", "okay stop", "please cancel that" — but not "stop the video" (an instruction)."""
    core = [w for w in _words(text) if w not in FILLERS]
    return " ".join(core) in STOP_PHRASES


def confirmation_reply(text: str) -> Optional[bool]:
    """True / False for a spoken answer to "Allow …?", or None when it isn't one."""
    words = _words(text)
    core = [w for w in words if w not in FILLERS] or words
    if not core or len(core) > 6:
        return None
    if core[0] in NO_START or " ".join(core[:2]) in NO_START:
        return False
    if core[0] in YES_START or (words and words[0] in ("ok", "okay") and len(words) <= 2):
        return True
    return None


def strip_wake_word(text: str, wake: str) -> Optional[str]:
    """The instruction after the wake word, or None when the sentence doesn't start with it. A short lead-in
    is allowed ("hey Waterfall, …", "ok Waterfall …")."""
    wake_words = re.findall(r"[\w']+", wake.lower())
    if not wake_words:
        return text
    tokens = list(re.finditer(r"[\w']+", text))
    words = [t.group(0).lower() for t in tokens]
    n = len(wake_words)
    for skip in range(0, 3):
        if words[skip:skip + n] == wake_words:
            return text[tokens[skip + n - 1].end():].strip(" ,.!?:;-")
    return None


_BACKGROUND: set = set()  # background closes, kept referenced until done


class _OpenAIUtterance:
    WORDS_SETTLED = 0.6
    def __init__(self, api_key: str, model_hint: Optional[str], on_partial: Callable[[str], None]):
        self.api_key = api_key
        self.model_hint = model_hint
        self.on_partial = on_partial
        self.model: Optional[str] = None
        self.ws = None
        self.order: List[str] = []
        self.parts: dict = {}
        self.completed: dict = {}
        self.done = asyncio.Event()
        self.committed = False
        self.error: Optional[str] = None
        self._recv: Optional[asyncio.Task] = None
        self.opened_at = 0.0
        self.last_delta_at = 0.0

    @property
    def alive(self) -> bool:
        return self.ws is not None and self._recv is not None and not self._recv.done() and self.error is None

    def text(self) -> str:
        return clean_transcript(" ".join((self.completed.get(i) or self.parts.get(i, "")) for i in self.order))

    async def open(self) -> None:
        import websockets
        models = ([self.model_hint] if self.model_hint else []) + [m for m in TRANSCRIBE_MODELS if m != self.model_hint]
        last = None
        for model in models:
            ws = await websockets.connect(REALTIME_URL, additional_headers={"Authorization": f"Bearer {self.api_key}"},
                                          max_size=None, open_timeout=10, close_timeout=2)
            await ws.send(json.dumps({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": RATE}, "transcription": {"model": model},
                "noise_reduction": {"type": "near_field"}, "turn_detection": None}}}}))
            while True:
                ev = json.loads(await asyncio.wait_for(ws.recv(), 8))
                if ev.get("type") == "session.updated":
                    self.ws, self.model = ws, model
                    self.opened_at = time.monotonic()
                    self._recv = asyncio.create_task(self._receive())
                    return
                if ev.get("type") == "error":
                    last = (ev.get("error") or {}).get("message")
                    await ws.close()
                    break
        raise RuntimeError(f"OpenAI didn't accept any transcription model ({last})")

    async def _receive(self) -> None:
        try:
            async for raw in self.ws:
                ev = json.loads(raw)
                t = ev.get("type", "")
                item = ev.get("item_id")
                if item and item not in self.order and t.startswith("conversation.item.input_audio_transcription"):
                    self.order.append(item)
                if t == "conversation.item.input_audio_transcription.delta":
                    self.last_delta_at = time.monotonic()
                    self.parts[item] = self.parts.get(item, "") + (ev.get("delta") or "")
                    self.on_partial(self.text())
                elif t == "conversation.item.input_audio_transcription.completed":
                    self.completed[item] = ev.get("transcript") or self.parts.get(item, "")
                    if self.committed:
                        self.done.set()
                elif t in ("error", "conversation.item.input_audio_transcription.failed"):
                    err = ev.get("error") or {}
                    if err.get("code") != "input_audio_buffer_commit_empty":
                        self.error = err.get("message") or t
                    self.done.set()
        except Exception as e:  # noqa: BLE001
            if not self.done.is_set():
                self.error = str(e)
                self.done.set()

    async def append(self, chunk: bytes) -> None:
        await self.ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()}))

    async def finish(self) -> str:
        self.committed = True
        committed_at = time.monotonic()
        await self.ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        # Streaming models deliver every word well before the "completed" event: take the text once words
        # stop arriving (WORDS_SETTLED), or at completion, whichever is first.
        while not self.done.is_set():
            now = time.monotonic()
            if now - committed_at > 8:
                log.info("transcript completion timed out; using the words so far")
                break
            if self.text() and now - committed_at >= 0.3 and now - self.last_delta_at >= self.WORDS_SETTLED:
                break
            await asyncio.sleep(0.05)
        self.close_soon()
        if self.error and not self.text():
            raise RuntimeError(self.error)
        return self.text()

    async def close(self) -> None:
        if self._recv is not None:
            self._recv.cancel()
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:  # noqa: BLE001
                pass

    def close_soon(self) -> None:
        """Closes in the background: the service can take seconds to acknowledge, and nothing waits on it."""
        task = asyncio.get_running_loop().create_task(self.close())
        _BACKGROUND.add(task)
        task.add_done_callback(_BACKGROUND.discard)


class _VoskUtterance:
    alive = True
    opened_at = float("inf")

    def __init__(self, model, on_partial: Callable[[str], None]):
        import vosk
        self.rec = vosk.KaldiRecognizer(model, RATE)
        self.on_partial = on_partial
        self.text_so_far = ""

    async def open(self) -> None:
        return None

    async def append(self, chunk: bytes) -> None:
        if self.rec.AcceptWaveform(chunk):
            part = json.loads(self.rec.Result()).get("text", "")
            if part:
                self.text_so_far = (self.text_so_far + " " + part).strip()
                self.on_partial(self.text_so_far)
        else:
            partial = json.loads(self.rec.PartialResult()).get("partial", "")
            if partial:
                self.on_partial((self.text_so_far + " " + partial).strip())

    async def finish(self) -> str:
        final = json.loads(self.rec.FinalResult()).get("text", "")
        return clean_transcript(self.text_so_far + " " + final)

    async def close(self) -> None:
        return None


class HandsFreeListener:
    """Listens until stopped; calls on_utterance(text) for every sentence spoken."""

    def __init__(self, engine: str, api_key_fn: Callable[[], str], vosk_model_path: Optional[str],
                 on_utterance: Callable[[str], None], on_partial: Callable[[str], None],
                 on_speaking: Callable[[bool], None], on_error: Callable[[str], None],
                 muted: Callable[[], bool], commit_pause: float = 0.8):
        self.engine = engine
        self.api_key_fn = api_key_fn
        self.vosk_model_path = vosk_model_path
        self.on_utterance = on_utterance
        self.on_partial = on_partial
        self.on_speaking = on_speaking
        self.on_error = on_error
        self.muted = muted
        self.commit_pause = max(0.5, commit_pause)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._vosk_model = None
        self._model_hint: Optional[str] = None

    @property
    def is_listening(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_listening:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._main()), name="waterfall-handsfree",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    # MARK: Microphone

    def _start_mic(self, out: "queue.Queue"):
        import subprocess
        cmd = recorder_command()
        if cmd is not None:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
            closing = threading.Event()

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

    # MARK: Loop

    def _new_utterance(self):
        if self.engine == "openai":
            return _OpenAIUtterance(self.api_key_fn(), self._model_hint, self.on_partial)
        if self._vosk_model is None:
            import vosk
            vosk.SetLogLevel(-1)
            self._vosk_model = vosk.Model(self.vosk_model_path)
        return _VoskUtterance(self._vosk_model, self.on_partial)

    WARM_MAX_AGE = 240.0  # reopen a waiting connection after this long, before the service drops it

    async def _prepare(self):
        utt = self._new_utterance()
        await utt.open()
        if getattr(utt, "model", None):
            self._model_hint = utt.model
        return utt

    async def _main(self) -> None:
        stop_mic = None
        failures = 0
        warm: Optional[asyncio.Task] = None
        retry_at = 0.0
        try:
            mic: "queue.Queue" = queue.Queue()
            stop_mic = self._start_mic(mic)
            loop = asyncio.get_running_loop()
            preroll: collections.deque = collections.deque(maxlen=PREROLL_CHUNKS)
            gate = SpeechGate(self.commit_pause)
            utt = None
            spoken_at = 0.0
            muted_until = 0.0
            while not self._stop.is_set():
                # Keep a transcriber connected and ready, so speech is transcribed as it's spoken.
                if utt is None:
                    if warm is not None and warm.done():
                        failed = warm.cancelled() or warm.exception() is not None
                        ready = None if failed else warm.result()
                        if ready is None or not ready.alive or time.monotonic() - ready.opened_at > self.WARM_MAX_AGE:
                            if ready is not None:
                                await ready.close()
                            elif not warm.cancelled():
                                log.info("transcriber connection failed: %s", warm.exception())
                                retry_at = time.monotonic() + 2.0
                            warm = None
                    if warm is None and time.monotonic() >= retry_at:
                        warm = asyncio.create_task(self._prepare())
                try:
                    data = await loop.run_in_executor(None, lambda: mic.get(timeout=0.2))
                except queue.Empty:
                    continue
                if isinstance(data, Exception):
                    raise data
                now = time.monotonic()
                if self.muted():
                    muted_until = now + ECHO_TAIL
                if now < muted_until and utt is None:
                    preroll.clear()
                    floor = gate.floor
                    gate = SpeechGate(self.commit_pause)
                    gate.floor = floor
                    continue
                level = _rms(data)
                was_heard = gate.heard
                ended = gate.feed(level)
                if utt is None:
                    preroll.append(data)
                    if gate.heard and not was_heard:
                        # Speech started: open the transcriber and send the lead-in.
                        self.on_speaking(True)
                        spoken_at = now
                        try:
                            task, warm = warm, None
                            utt = await task if task is not None else await self._prepare()  # usually ready
                            if not utt.alive:
                                utt = await self._prepare()
                            for c in preroll:
                                await utt.append(c)
                            preroll.clear()
                            failures = 0
                        except Exception as e:  # noqa: BLE001
                            failures += 1
                            log.warning("transcriber failed to start: %s", e)
                            utt = None
                            self.on_speaking(False)
                            gate = SpeechGate(self.commit_pause)
                            if failures >= 3:
                                raise
                            self.on_error(f"Couldn't reach the speech service ({e}); still listening")
                    continue
                await utt.append(data)
                if ended or now - spoken_at > MAX_UTTERANCE:
                    current, utt = utt, None
                    floor = gate.floor
                    gate = SpeechGate(self.commit_pause)
                    gate.floor = floor
                    try:
                        text = await current.finish()
                    except Exception as e:  # noqa: BLE001
                        log.warning("transcription failed: %s", e)
                        text = ""
                    self.on_speaking(False)
                    if text and not is_noise(text):
                        self.on_utterance(text)
            if utt is not None:
                try:
                    await asyncio.wait_for(utt.close(), 0.3)
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "401" in msg or "invalid_api_key" in msg or "Incorrect API key" in msg:
                msg = "OpenAI rejected the API key — check it in Settings"
            log.warning("hands-free listening stopped: %s", e)
            self.on_error(f"Hands-free listening stopped: {msg}")
        finally:
            if warm is not None:
                if warm.done() and not warm.cancelled() and warm.exception() is None:
                    try:
                        await asyncio.wait_for(warm.result().close(), 0.3)
                    except Exception:  # noqa: BLE001  (shutting down: no need to wait for the goodbye)
                        pass
                else:
                    warm.cancel()
            if stop_mic is not None:
                try:
                    stop_mic()
                except Exception:  # noqa: BLE001
                    pass
            self.on_speaking(False)
