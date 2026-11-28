"""
Tests for the VLLMClient.

The OpenAI SDK client is mocked — no real server is needed. We verify
message construction, result extraction, and error handling.
"""

from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from ocr_toolkit.inference.client import InferenceError, InferenceResult, VLLMClient

# --- helpers ----------------------------------------------------------------

# A representative pre-encoded payload (caller is now responsible for encoding).
_JPEG_PAYLOAD = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAg="
_PNG_PAYLOAD = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="


def _make_client(model: str = "test-model") -> VLLMClient:
    """Build a VLLMClient with a mocked OpenAI client (no network)."""
    client = VLLMClient.__new__(VLLMClient)
    client.model = model
    client._closed = False
    client._repetition_detection = False
    client._client = MagicMock()
    # The SDK call is now awaited, so it must resolve to an awaitable.
    client._client.chat.completions.create = AsyncMock()
    return client


def _mock_response(
    text: str | None = "hello",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = text
    resp.choices[0].finish_reason = finish_reason
    resp.usage = MagicMock()
    resp.usage.prompt_tokens = prompt_tokens
    resp.usage.completion_tokens = completion_tokens
    return resp


# --- tests ------------------------------------------------------------------


async def test_infer_returns_inference_result():
    client = _make_client()
    cast(
        AsyncMock, client._client.chat.completions.create
    ).return_value = _mock_response(
        text="some text",
        finish_reason="stop",
        prompt_tokens=100,
        completion_tokens=50,
    )

    result = await client.infer(_JPEG_PAYLOAD, "test prompt")

    assert isinstance(result, InferenceResult)
    assert result.text == "some text"
    assert result.finish_reason == "stop"
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 50
    assert result.elapsed >= 0.0


async def test_infer_message_structure():
    client = _make_client(model="my-model")
    cast(
        AsyncMock, client._client.chat.completions.create
    ).return_value = _mock_response()

    await client.infer(_JPEG_PAYLOAD, "<|img|>test prompt")

    kwargs = cast(AsyncMock, client._client.chat.completions.create).call_args.kwargs
    assert kwargs["model"] == "my-model"
    assert kwargs["temperature"] == 0.1
    assert kwargs["top_p"] == 1.0

    messages = kwargs["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"

    content = messages[0]["content"]
    assert len(content) == 2
    # Image comes first, then text — matches upstream message order.
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"] == _JPEG_PAYLOAD
    assert content[1]["type"] == "text"
    assert content[1]["text"] == "<|img|>test prompt"


async def test_infer_with_system_prompt():
    client = _make_client()
    cast(
        AsyncMock, client._client.chat.completions.create
    ).return_value = _mock_response()

    await client.infer(_JPEG_PAYLOAD, "prompt", system_prompt="You are helpful.")

    messages = cast(AsyncMock, client._client.chat.completions.create).call_args.kwargs[
        "messages"
    ]
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "You are helpful."
    assert messages[1]["role"] == "user"


async def test_infer_passes_sampling_params():
    client = _make_client()
    cast(
        AsyncMock, client._client.chat.completions.create
    ).return_value = _mock_response()

    await client.infer(
        _JPEG_PAYLOAD,
        "prompt",
        temperature=0.5,
        top_p=0.8,
        max_completion_tokens=4096,
    )

    kwargs = cast(AsyncMock, client._client.chat.completions.create).call_args.kwargs
    assert kwargs["temperature"] == 0.5
    assert kwargs["top_p"] == 0.8
    assert kwargs["max_completion_tokens"] == 4096


async def test_repetition_detection_is_opt_in_and_retains_finish_reason():
    client = _make_client()
    create = cast(AsyncMock, client._client.chat.completions.create)
    create.return_value = _mock_response()
    await client.infer(_JPEG_PAYLOAD, "prompt")
    assert create.call_args.kwargs["extra_body"] is None

    client._repetition_detection = True
    create.return_value = _mock_response(
        text="partial repeated output", finish_reason="repetition", completion_tokens=64
    )
    result = await client.infer(_JPEG_PAYLOAD, "prompt")
    assert create.call_args.kwargs["extra_body"] == {
        "repetition_detection": {
            "min_pattern_size": 1,
            "max_pattern_size": 64,
            "min_count": 32,
        }
    }
    assert result.finish_reason == "repetition"
    assert result.text == "partial repeated output"
    assert result.completion_tokens == 64


async def test_infer_empty_response_raises():
    client = _make_client()
    cast(
        AsyncMock, client._client.chat.completions.create
    ).return_value = _mock_response(
        text=None,
        finish_reason="length",
    )

    with pytest.raises(InferenceError, match="empty content"):
        await client.infer(_JPEG_PAYLOAD, "prompt")


async def test_infer_forwards_png_payload_unchanged():
    """The client is encode-agnostic: it forwards any data URL as-is."""
    client = _make_client()
    cast(
        AsyncMock, client._client.chat.completions.create
    ).return_value = _mock_response()

    await client.infer(_PNG_PAYLOAD, "prompt")

    kwargs = cast(AsyncMock, client._client.chat.completions.create).call_args.kwargs
    content = kwargs["messages"][0]["content"]
    assert content[0]["image_url"]["url"] == _PNG_PAYLOAD


async def test_aclose_is_idempotent():
    """aclose() can be called more than once without error."""
    client = _make_client()
    client._client.close = AsyncMock()

    await client.aclose()
    await client.aclose()

    client._client.close.assert_awaited_once()


async def test_async_context_manager_closes_on_exit():
    """Using the client as an async context manager closes it on exit."""
    client = _make_client()
    client._client.close = AsyncMock()

    async with client as c:
        assert c is client

    client._client.close.assert_awaited_once()


async def test_infer_without_choices_raises_inference_error():
    client = _make_client()
    response = _mock_response()
    response.choices = []
    cast(AsyncMock, client._client.chat.completions.create).return_value = response
    with pytest.raises(InferenceError, match="no completion choices"):
        await client.infer(_JPEG_PAYLOAD, "prompt")


async def test_closed_client_rejects_new_requests():
    client = _make_client()
    client._client.close = AsyncMock()
    await client.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await client.infer(_JPEG_PAYLOAD, "prompt")
