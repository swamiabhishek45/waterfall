"""Hands-free voice: the microphone stays on and every sentence the user says becomes an instruction.

The microphone is read locally all the time, but audio goes to the transcriber only while the user is
speaking (from a short lead-in before the speech was detected to the pause after it), so silence is never
sent anywhere. While Waterfall itself is speaking, the microphone is ignored so it doesn't hear itself.

Transcribers: OpenAI Realtime (words stream in while speaking) or Vosk (offline).
"""
from __future__ import annotations

import array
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

from .openai_voice import CHUNK_BYTES, CHUNK_MS, RATE, SpeechGate, _rms, connect_transcriber, recorder_command

log = logging.getLogger("waterfall.handsfree")

PREROLL_CHUNKS = 400 // CHUNK_MS  # Include the start of the first word.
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
        self.first_audio_at = None

    @property
    def alive(self) -> bool:
        return self.ws is not None and self._recv is not None and not self._recv.done() and self.error is None

    def text(self) -> str:
        return clean_transcript(" ".join((self.completed.get(i) or self.parts.get(i, "")) for i in self.order))

    async def open(self) -> None:
        self.ws, self.model = await connect_transcriber(self.api_key, self.model_hint)
        self.opened_at = time.monotonic()
        self._recv = asyncio.create_task(self._receive())

    async def _receive(self) -> None:
        try:
            async for raw in self.ws:
                ev = json.loads(raw)
                t = ev.get("type", "")
                item = ev.get("item_id")
                if item and item not in self.order and t.startswith("conversation.item.input_audio_transcription"):
                    self.order.append(item)
                if t == "conversation.item.input_audio_transcription.delta":
                    if not self.parts and self.first_audio_at:
                        log.info("Voice first transcript delta %.0f ms after audio upload began",
                                 (time.monotonic() - self.first_audio_at) * 1000)
                    self.parts[item] = self.parts.get(item, "") + (ev.get("delta") or "")
                    self.on_partial(self.text())
                elif t == "conversation.item.input_audio_transcription.completed":
                    self.completed[item] = ev.get("transcript") or ""
                    if self.committed:
                        self.done.set()
                elif t in ("error", "conversation.item.input_audio_transcription.failed"):
                    err = ev.get("error") or {}
                    if err.get("code") != "input_audio_buffer_commit_empty":
                        self.error = err.get("message") or t
                    self.done.set()
                    return
        except Exception as e:  # noqa: BLE001
            if not self.done.is_set():
                self.error = str(e)
                self.done.set()
        else:
            if not self.done.is_set():
                self.error = "OpenAI closed the transcription session"
                self.done.set()

    async def append(self, chunk: bytes) -> None:
        if self.first_audio_at is None:
            self.first_audio_at = time.monotonic()
        await self.ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()}))

    async def finish(self) -> str:
        self.committed = True
        try:
            await self.ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            await asyncio.wait_for(self.done.wait(), 8)
            if self.error:
                raise RuntimeError(self.error)
            text = clean_transcript(" ".join(self.completed.get(item, "") for item in self.order))
        except (Exception, asyncio.CancelledError):
            self.close_soon()
            raise
        # Each committed turn has its own item. Keep the socket and discard only that turn.
        self.order.clear()
        self.parts.clear()
        self.completed.clear()
        self.done.clear()
        self.committed = False
        self.first_audio_at = None
        return text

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


class MicrophoneFilter:
    """Remove DC and persistent mains interference before measuring speech levels."""

    def __init__(self):
        self.period = [0.0] * (RATE // 50)
        self.offset = 0
        self.previous = 0
        self.recovery_ms = 0
        self.highpass = 0.0

    def process(self, data: bytes) -> bytes:
        samples = array.array("h", data)
        if not samples:
            return data
        # The analog input can start pinned to one rail while the device wakes.
        if abs(sum(samples)) > 30000 * len(samples):
            self.recovery_ms = 200
            self.previous = samples[-1]
            self.highpass = 0.0
            return bytes(len(data))
        adaptation = 0.35 if self.recovery_ms else 0.08
        for i, sample in enumerate(samples):
            self.highpass = 0.98 * (self.highpass + sample - self.previous)
            self.previous = sample
            residual = self.highpass - self.period[self.offset]
            self.period[self.offset] += adaptation * residual
            self.offset = (self.offset + 1) % len(self.period)
            samples[i] = max(-32768, min(32767, round(residual)))
        if self.recovery_ms:
            self.recovery_ms = max(0, self.recovery_ms - CHUNK_MS)
            return bytes(len(data))
        return samples.tobytes()


# Only complete local commands may bypass cloud transcription. Use the full
# vocabulary so unrelated speech isn't forced into the nearest command.
LOCAL_COMMANDS = {"stop", "scroll up", "scroll down", "page up", "page down", "zoom in", "zoom out",
                  "next tab", "previous tab", "new tab", "open a new tab", "open new tab"}


LOCAL_APP_VERBS = ("open ", "open up ", "launch ", "start ", "switch to ")
LOCAL_PROBE_MS = 2500


def app_command_grammar(model, apps: set[str]) -> str:
    """Bias app names locally, with an unknown path for other speech."""
    names = sorted(name for name in apps if 0 < len(name.split()) <= 3 and
                   all(model.vosk_model_find_word(word) >= 0 for word in name.split()))
    return json.dumps(["[unk]", *(verb + name for name in names for verb in LOCAL_APP_VERBS)])


def local_command(text: str, apps: set[str]) -> bool:
    from .core.instant import normalized
    command = normalized(text)
    if command in LOCAL_COMMANDS:
        return True
    return any(command.startswith(verb) and command[len(verb):] in apps
               for verb in LOCAL_APP_VERBS)


def app_command_fallback(transcript: str, result: dict, apps: set[str]) -> str:
    """Accept a focused decode only when the full-vocabulary pass corroborates it."""
    from .core.instant import normalized
    candidate = normalized(result.get("text", ""))
    words = result.get("result", [])
    if (not candidate or not local_command(candidate, apps) or "[unk]" in candidate or
            len(words) != len(candidate.split()) or any(word.get("conf", 0) < 0.8 for word in words)):
        return ""
    heard = normalized(transcript)
    # The general recognizer often gets the verb and misses the app name.
    for verb in LOCAL_APP_VERBS:
        if candidate.startswith(verb):
            prefix = verb.rstrip()
            if heard == prefix or (heard.startswith(verb) and len(heard.split()) <= len(candidate.split())
                                   and not {"and", "then", "not", "don't"} & set(heard.split())):
                return candidate
    return ""


class _VoskUtterance:
    alive = True
    opened_at = float("inf")

    def __init__(self, model, on_partial: Callable[[str], None]):
        import vosk
        self.rec = vosk.KaldiRecognizer(model, RATE)
        self.on_partial = on_partial
        self.text_so_far = ""
        self.partial = ""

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
                self.partial = (self.text_so_far + " " + partial).strip()
                self.on_partial(self.partial)

    async def finish(self) -> str:
        final = json.loads(self.rec.FinalResult()).get("text", "")
        return clean_transcript(self.text_so_far + " " + final)

    async def close(self) -> None:
        return None


class MicrophoneQueue(queue.Queue):
    """Single producer. On overload, mark a gap instead of joining unrelated words."""

    def __init__(self):
        super().__init__(maxsize=1500 // CHUNK_MS)

    def put(self, item, block=True, timeout=None):
        try:
            super().put(item, block=False)
        except queue.Full:
            while True:
                try:
                    self.get_nowait()
                except queue.Empty:
                    break
            super().put(None, block=False)
            super().put(item, block=False)


class HandsFreeListener:
    """Listens until stopped; calls on_utterance(text) for every sentence spoken."""

    def __init__(self, engine: str, api_key_fn: Callable[[], str], vosk_model_path: Optional[str],
                 on_utterance: Callable[[str], None], on_partial: Callable[[str], None],
                 on_speaking: Callable[[bool], None], on_error: Callable[[str], None],
                 muted: Callable[[], bool], commit_pause: float = 0.8,
                 local_apps: Optional[Callable[[], set[str]]] = None):
        self.engine = engine
        self.local_apps = local_apps
        self.api_key_fn = api_key_fn
        self.vosk_model_path = vosk_model_path
        self.on_utterance = on_utterance
        self.on_partial = on_partial
        self.on_speaking = on_speaking
        self.on_error = on_error
        self.muted = muted
        self.commit_pause = max(0.25, commit_pause)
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

    def _local_setup(self):
        import vosk
        vosk.SetLogLevel(-1)
        self._vosk_model = vosk.Model(self.vosk_model_path)
        return self.local_apps()

    def _decode_app(self, transcript, grammar, chunks, apps):
        import vosk
        recognizer = vosk.KaldiRecognizer(self._vosk_model, RATE, grammar)
        recognizer.SetWords(True)
        results = []
        for chunk in chunks:
            if recognizer.AcceptWaveform(chunk):
                results.append(json.loads(recognizer.Result()))
        results.append(json.loads(recognizer.FinalResult()))
        combined = {
            "text": " ".join(result.get("text", "") for result in results),
            "result": [word for result in results for word in result.get("result", [])],
        }
        return app_command_fallback(transcript, combined, apps)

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
        started = time.monotonic()
        await utt.open()
        log.info("Voice connection ready in %.0f ms", (time.monotonic() - started) * 1000)
        if getattr(utt, "model", None):
            self._model_hint = utt.model
        return utt

    async def _main(self) -> None:
        stop_mic = None
        failures = 0
        warm: Optional[asyncio.Future] = None
        retry_at = 0.0
        try:
            mic = MicrophoneQueue()
            discard_until_quiet = False
            quiet_ms = 0
            stop_mic = self._start_mic(mic)
            loop = asyncio.get_running_loop()
            audio_filter = MicrophoneFilter()
            apps = None
            grammar = None
            if self.engine == "openai" and self.local_apps and self.vosk_model_path:
                warm = asyncio.create_task(self._prepare())
                try:
                    apps = await asyncio.to_thread(self._local_setup)
                    grammar = app_command_grammar(self._vosk_model, apps)
                    log.info("Local command recognition ready")
                except Exception as error:
                    log.warning("Local recognition unavailable (%s), using configured service", type(error).__name__)
            def partial(text):
                if local_command(text, apps):
                    self.on_partial(text)

            buffered = []
            preroll: collections.deque = collections.deque(maxlen=PREROLL_CHUNKS)
            gate = SpeechGate(self.commit_pause)
            utt = None
            spoken_at = 0.0
            last_voiced_at = 0.0
            muted_until = 0.0
            utterance_number = 0

            async def finish_cloud(current, number, committed_at):
                try:
                    text = await current.finish()
                except Exception as error:
                    log.warning("Transcription failed (%s)", type(error).__name__)
                    return None
                log.info("Voice final transcript %.0f ms after commit",
                         (time.monotonic() - committed_at) * 1000)
                if (number == utterance_number and not self._stop.is_set() and text and not is_noise(text)):
                    self.on_utterance(text)
                return current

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
                if data is None:
                    # A stalled recognizer lost part of a sentence. Never execute its tail.
                    if utt is not None:
                        await utt.close()
                        utt = None
                    preroll.clear()
                    buffered.clear()
                    self.on_speaking(False)
                    discard_until_quiet = True
                    quiet_ms = 0
                    log.warning("Voice backlog dropped. Waiting for silence.")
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
                data = audio_filter.process(data)
                level = _rms(data)
                if discard_until_quiet:
                    quiet_ms = quiet_ms + CHUNK_MS if level <= gate.threshold() else 0
                    if quiet_ms >= self.commit_pause * 1000:
                        discard_until_quiet = False
                        floor = gate.floor
                        gate = SpeechGate(self.commit_pause)
                        gate.floor = floor
                    continue
                was_heard = gate.heard
                if level > gate.threshold():
                    last_voiced_at = now
                ended = gate.feed(level, CHUNK_MS)
                if utt is None:
                    preroll.append(data)
                    if gate.heard and not was_heard:
                        # Speech started: open the transcriber and send the lead-in.
                        self.on_speaking(True)
                        spoken_at = now
                        utterance_number += 1
                        try:
                            if apps is not None:
                                buffered = list(preroll)
                                utt = _VoskUtterance(self._vosk_model, partial)
                            else:
                                task, warm = warm, None
                                utt = await task if task is not None else await self._prepare()
                                if utt is None or not utt.alive:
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
                if apps is not None and isinstance(utt, _VoskUtterance):
                    buffered.append(data)
                    # Partial words can change as the recognizer hears the app name.
                    if ended or len(buffered) * CHUNK_MS >= LOCAL_PROBE_MS:
                        local_text = await utt.finish()
                        if ended and grammar and not local_command(local_text, apps):
                            try:
                                local_text = await asyncio.to_thread(self._decode_app, local_text, grammar, buffered, apps)
                            except Exception as error:
                                # Static-graph Vosk models may not support a runtime grammar.
                                log.warning("App-name decoding unavailable (%s)", type(error).__name__)
                                grammar = None
                        if ended and local_command(local_text, apps):
                            log.info("Voice command recognized locally (last voiced chunk %.6f, recognition %.0f ms)",
                                     last_voiced_at, (time.monotonic() - last_voiced_at) * 1000)
                            self.on_speaking(False)
                            if not self._stop.is_set():
                                self.on_utterance(local_text)
                            utt = None
                            buffered.clear()
                            floor = gate.floor
                            gate = SpeechGate(self.commit_pause)
                            gate.floor = floor
                            continue
                        task, warm = warm, None
                        log.info("Local voice probe did not match; using cloud transcription")
                        try:
                            utt = await task if task is not None else await self._prepare()
                            if utt is None or not utt.alive:
                                utt = await self._prepare()
                            for chunk in buffered:
                                await utt.append(chunk)
                        except Exception as error:
                            log.warning("Voice fallback failed: %s", type(error).__name__)
                            self.on_error("Cloud transcription unavailable. Local commands are still active.")
                            self.on_speaking(False)
                            utt = None
                            gate = SpeechGate(self.commit_pause)
                            continue
                        finally:
                            buffered.clear()
                if ended or now - spoken_at > MAX_UTTERANCE:
                    current, utt = utt, None
                    floor = gate.floor
                    gate = SpeechGate(self.commit_pause)
                    gate.floor = floor
                    if isinstance(current, _OpenAIUtterance):
                        # Continue reading the microphone while the service finalizes the transcript.
                        self.on_speaking(False)
                        warm = asyncio.create_task(finish_cloud(current, utterance_number, time.monotonic()))
                        continue
                    try:
                        text = await current.finish()
                        log.info("Voice final transcript %.0f ms after commit, silence threshold %.0f ms",
                                 (time.monotonic() - now) * 1000, self.commit_pause * 1000)
                    except Exception as e:  # noqa: BLE001
                        log.warning("transcription failed: %s", e)
                        text = ""
                    self.on_speaking(False)
                    if text and not self._stop.is_set() and not is_noise(text):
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
                        if warm.result() is not None:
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
