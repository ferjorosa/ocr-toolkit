"""
Thin async client for a vLLM OpenAI-compatible inference server.

The client is **model-agnostic**: it sends a pre-encoded image payload and a
prompt string, and returns the raw response text plus usage metadata.  Image
preprocessing (resize, base64 encode) is the caller's responsibility — this
client is pure HTTP, so many inference calls can be in flight on the event
loop without blocking a thread per request.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass

import httpx
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceResult:
    """
    Result of a single inference call.

    ``finish_reason`` is exposed (not just ``text``) so downstream consumers
    can detect truncation (``"length"``) without re-parsing the response.
    """

    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    elapsed: float


class InferenceError(RuntimeError):
    """Raised when the server returns an empty or malformed response."""


class VLLMClient:
    """
    Async client for a vLLM OpenAI-compatible server.

    Parameters
    ----------
    base_url:
        Base URL of the vLLM server's OpenAI-compatible API.
    api_key:
        API key sent as a bearer token. Defaults to the ``API_KEY``
        environment variable, falling back to ``"0"`` (vLLM does not
        validate the key by default).
    model:
        The ``served-model-name`` configured on the vLLM server.
    timeout:
        Timeout in seconds for HTTP connect, read, write, and pool operations.
    max_retries:
        Transport-level retries (429, 500, 502, 503, 504) with exponential
        backoff, handled by the OpenAI SDK. Content-quality retries
        (truncated JSON, repetition loops) are a separate concern.
    max_connections / max_keepalive_connections:
        ``httpx`` connection-pool limits. Tuned for high concurrency
        against a single vLLM server.
    repetition_detection:
        Opt in to vLLM's token-pattern detector: stop a pattern of 1–64
        tokens repeated 32 consecutive times. Requires server support.
        This stops loops without changing token probabilities.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str | None = None,
        model: str = "rednote-hilab/dots.mocr",
        timeout: float = 300.0,
        max_retries: int = 1,
        max_connections: int = 100,
        max_keepalive_connections: int = 50,
        repetition_detection: bool = False,
    ):
        """
        Initialize the client and its persistent HTTP connection pool.

        See the class docstring for parameter documentation.
        """
        self.model = model
        self._closed = False
        self._repetition_detection = repetition_detection

        request_timeout = httpx.Timeout(timeout)
        http_client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
            ),
            timeout=request_timeout,
        )
        self._client = AsyncOpenAI(
            api_key=api_key or os.environ.get("API_KEY", "0"),
            base_url=base_url,
            http_client=http_client,
            timeout=request_timeout,
            max_retries=max_retries,
        )
        logger.debug("VLLMClient ready: base_url=%s model=%s", base_url, model)

    async def infer(
        self,
        image_payload: str,
        prompt: str,
        *,
        temperature: float = 0.1,
        top_p: float = 1.0,
        max_completion_tokens: int = 32768,
        system_prompt: str | None = None,
    ) -> InferenceResult:
        """
        Run a single async inference call.

        Parameters
        ----------
        image_payload:
            The image as a pre-encoded data URL
            (``data:image/...;base64,...``). The caller is responsible for
            any resizing and base64 encoding — this client is pure HTTP.
        prompt:
            Full prompt text. The caller is responsible for any
            model-specific prefix (e.g. ``"<|img|><|imgpad|><|endofimg|>"``
            for dots.mocr).
        temperature, top_p, max_completion_tokens:
            Sampling parameters. Defaults match dots.mocr's parser defaults.
        system_prompt:
            Optional system message prepended to the conversation.
        """
        if self._closed:
            raise RuntimeError("Inference client is closed")
        messages: list[ChatCompletionMessageParam] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_payload}},
                    {"type": "text", "text": prompt},
                ],
            }
        )

        logger.debug(
            "infer: model=%s temperature=%s max_tokens=%d",
            self.model,
            temperature,
            max_completion_tokens,
        )

        start = time.perf_counter()
        extra_body: dict | None = None
        if self._repetition_detection:
            extra_body = {
                "repetition_detection": {
                    "min_pattern_size": 1,
                    "max_pattern_size": 64,
                    "min_count": 32,
                }
            }
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_completion_tokens=max_completion_tokens,
            extra_body=extra_body,
        )
        elapsed = time.perf_counter() - start

        if not response.choices:
            raise InferenceError("Server returned no completion choices")
        choice = response.choices[0]
        text = choice.message.content
        if text is None:
            raise InferenceError(
                f"Server returned empty content (finish_reason={choice.finish_reason})"
            )

        usage = response.usage
        result = InferenceResult(
            text=text,
            finish_reason=choice.finish_reason or "unknown",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            elapsed=elapsed,
        )
        logger.debug(
            "infer done: finish=%s prompt_tok=%d completion_tok=%d %.2fs",
            result.finish_reason,
            result.prompt_tokens,
            result.completion_tokens,
            result.elapsed,
        )
        return result

    def configuration(self) -> dict[str, object]:
        """Describe output-affecting settings with a hashed server URL."""
        endpoint = str(self._client.base_url).encode("utf-8")
        return {
            "model": self.model,
            "server_url_sha256": hashlib.sha256(endpoint).hexdigest(),
            "repetition_detection": self._repetition_detection,
        }

    async def aclose(self) -> None:
        """
        Close the underlying ``AsyncOpenAI`` client and its HTTP connection pool.

        ``AsyncOpenAI``/``httpx.AsyncClient`` should be closed explicitly to
        avoid leaking connections, especially across multiple runs in a
        long-lived process.  Idempotent — safe to call more than once.
        """
        if self._closed:
            return
        # Closing AsyncOpenAI also closes the httpx.AsyncClient it owns.
        await self._client.close()
        self._closed = True
        logger.debug("VLLMClient closed")

    async def __aenter__(self) -> "VLLMClient":  # noqa: D105
        if self._closed:
            raise RuntimeError("Inference client is closed")
        return self

    async def __aexit__(self, *exc: object) -> None:  # noqa: D105
        await self.aclose()
