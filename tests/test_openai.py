import asyncio
import json

import httpx
import pytest

from waterfall.models.config import LMSTUDIO
from waterfall.models.http import (
    ChatMessage, Jpeg, ModelFailure, NO_RETRY, RequestPlan, StreamEvent, Usage, chat_request, run_transport,
)
from waterfall.openai_voice import connect_transcriber
from waterfall.settings import AppSettings, KeyStore


def openai_plan():
    config = AppSettings().api_config("openai/gpt-6.1-terra", "test-key", "Desktop instructions")
    return RequestPlan(config, [
        ChatMessage("user", ["Earlier input"]),
        ChatMessage("assistant", ["look"]),
        ChatMessage("user", [Jpeg(b"jpeg"), "Current screen"]),
    ])


def test_openai_responses_request_and_compatible_chat():
    plan = openai_plan()
    request = chat_request(plan)
    body = json.loads(request.body)
    assert request.url == "https://api.openai.com/v1/responses"
    assert httpx.Headers(request.headers)["authorization"] == "Bearer test-key"
    assert body["store"] is False
    assert body["instructions"] == "Desktop instructions"
    assert body["reasoning"] == {"effort": "none"}
    assert body["input"][1] == {"role": "assistant", "content": "look"}
    assert body["input"][2]["content"] == [
        {"type": "input_image", "image_url": "data:image/jpeg;base64,anBlZw==", "detail": "auto"},
        {"type": "input_text", "text": "Current screen"},
    ]
    plan.config.sends_images = False
    text_only = json.loads(chat_request(RequestPlan(plan.config, plan.messages)).body)["input"][2]["content"]
    assert isinstance(text_only, str) and text_only.endswith("Current screen")

    compatible = chat_request(RequestPlan(LMSTUDIO.make_config(""), plan.messages))
    assert compatible.url.endswith("/v1/chat/completions")
    assert "messages" in json.loads(compatible.body)


def stream_openai(events, on_event):
    payload = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=payload, headers={
        "Content-Type": "text/event-stream",
    }))

    async def run():
        async with httpx.AsyncClient(transport=transport) as client:
            await run_transport(openai_plan(), client, on_event, NO_RETRY)

    asyncio.run(run())


@pytest.mark.parametrize("terminal, reason", [("completed", "end_turn"), ("incomplete", "max_tokens")])
def test_responses_stream_reports_terminal_reason_and_usage(terminal, reason):
    events = []
    stream_openai([
        {"type": "response.created"},
        {"type": "response.output_text.delta", "delta": "click #1\n"},
        {"type": "response.output_text.done", "text": "click #1\n"},
        {"type": f"response.{terminal}", "response": {
            "usage": {"input_tokens": 10, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 2}},
            "incomplete_details": {"reason": "max_output_tokens"} if terminal == "incomplete" else None,
        }},
    ], events.append)
    assert events == [StreamEvent("started"), StreamEvent("text", "click #1\n"),
                      StreamEvent("usage", Usage(10, 4, 2)), StreamEvent("stop", reason), StreamEvent("finished")]


def test_responses_stream_requires_a_terminal_event():
    events = []
    with pytest.raises(ModelFailure, match="truncated"):
        stream_openai([{"type": "response.output_text.delta", "delta": "click #"}], events.append)
    assert events == [StreamEvent("text", "click #")]


def test_openai_environment_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", " test-key ")
    monkeypatch.delenv("WATERFALL_OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(KeyStore, "_file", lambda _: str(tmp_path / "keys.json"))
    keys = KeyStore()
    keys._keyring = None
    assert keys.get("openai") == "test-key"
    assert not keys.has("custom-openai")
    monkeypatch.setenv("WATERFALL_OPENAI_API_KEY", "override-key")
    assert keys.get("openai") == "override-key"


def test_realtime_prefers_live_model_and_closes_rejected_session(monkeypatch):
    client = pytest.importorskip("websockets.asyncio.client")
    sockets = []

    class Socket:
        def __init__(self, message):
            self.message = message
            self.closed = False

        async def send(self, data):
            self.input = json.loads(data)["session"]["audio"]["input"]

        async def recv(self):
            return json.dumps(self.message)

        async def close(self):
            self.closed = True

    async def connect(url, **kwargs):
        assert url.endswith("?intent=transcription")
        assert kwargs["additional_headers"] == {"Authorization": "Bearer test-key"}
        message = {"type": "session.updated"} if sockets else {"type": "error", "error": {"message": "Unavailable"}}
        socket = Socket(message)
        sockets.append(socket)
        return socket

    monkeypatch.setattr(client, "connect", connect)
    ws, model = asyncio.run(connect_transcriber("test-key", language="en"))
    assert sockets[0].input["transcription"] == {"model": "gpt-live-transcribe", "languages": ["en"], "delay": "low"}
    assert sockets[0].input["turn_detection"] is None
    assert sockets[0].closed
    assert ws is sockets[1]
    assert ws.input["transcription"] == {"model": "gpt-realtime-whisper", "language": "en"}
    assert model == "gpt-realtime-whisper"


def test_handsfree_submits_the_final_transcript(monkeypatch):
    from waterfall import handsfree

    class Socket:
        def __init__(self):
            self.events = asyncio.Queue()
            self.events.put_nowait({"type": "conversation.item.input_audio_transcription.delta",
                                    "item_id": "audio", "delta": "open files"})

        async def send(self, data):
            assert json.loads(data)["type"] == "input_audio_buffer.commit"
            self.events.put_nowait({"type": "conversation.item.input_audio_transcription.completed",
                                    "item_id": "audio", "transcript": "open Files and show Downloads"})

        def __aiter__(self):
            return self

        async def __anext__(self):
            return json.dumps(await self.events.get())

        async def close(self):
            pass

    async def connect(*args):
        return Socket(), "gpt-live-transcribe"

    monkeypatch.setattr(handsfree, "connect_transcriber", connect)
    partials = []

    async def run():
        utterance = handsfree._OpenAIUtterance("test-key", None, partials.append)
        await utterance.open()
        first = await utterance.finish()
        assert utterance.alive and not utterance.text()
        assert await utterance.finish() == first
        await utterance.close()
        return first

    assert asyncio.run(run()) == "open Files and show Downloads"
    assert partials == ["open files"]


def test_screen_pixels_released_and_older_elements_compacted():
    from waterfall.models.http import HTTPModelSession, appending_user, OMITTED_SCREENSHOT
    plan = openai_plan()
    session = HTTPModelSession(lambda: plan.config)
    session._history = [ChatMessage("user", [Jpeg(b"pixels"), "<screen>\n#1 button\n</screen>"])]
    session._forget_image()
    assert not session._history[0].images
    assert OMITTED_SCREENSHOT in session._history[0].blocks
    history = appending_user(["next"], session._history, plan.config.compact_older_screens)
    assert "#1 button" not in history[0].joined_text
