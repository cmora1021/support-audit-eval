"""Build the judge request for one case and send it to the Anthropic API."""

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from anthropic import AsyncAnthropic

from judge.prompt import render_user_message
from judge.schema import output_json_schema


@dataclass(frozen=True)
class JudgeResponse:
    """What came back from one judge call, before any grading."""

    raw_text: str
    stop_reason: str | None
    served_model: str
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    latency_s: float


def build_request(
    model: str,
    system_prompt: str,
    policy: str,
    transcript: str,
    max_tokens: int,
    effort: str | None = None,
) -> dict[str, Any]:
    """Keyword arguments for `messages.create`.

    No sampling parameters are sent: the current API rejects `temperature`, so a run is
    made repeatable by the disk cache rather than by temperature 0.
    """
    output_config: dict[str, Any] = {
        "format": {"type": "json_schema", "schema": output_json_schema()}
    }
    if effort:
        output_config["effort"] = effort
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": system_prompt,
        "messages": [{"role": "user", "content": render_user_message(policy, transcript)}],
        "output_config": output_config,
    }


def request_hash(request: dict[str, Any]) -> str:
    """The "prompt hash" of the cache key: everything sent to the API except the model.

    It covers the system prompt, the rendered case, the output schema and the generation
    settings, so changing any of them misses the cache instead of serving a stale answer.
    """
    payload = {key: value for key, value in request.items() if key != "model"}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AnthropicJudge:
    """Async callable that sends one request and returns the raw response.

    The API key is read from ANTHROPIC_API_KEY by the SDK. The client is created on the
    first call, so a run served entirely from cache needs no credentials. Retries with
    exponential backoff (429, 5xx, timeouts) are handled by the SDK; `latency_s` therefore
    includes any time spent backing off.
    """

    def __init__(self, max_retries: int, timeout_seconds: float, client: Any = None):
        self._max_retries = max_retries
        self._timeout_seconds = timeout_seconds
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = AsyncAnthropic(
                max_retries=self._max_retries, timeout=self._timeout_seconds
            )
        return self._client

    async def __call__(self, request: dict[str, Any]) -> JudgeResponse:
        client = self._get_client()
        started = time.perf_counter()
        message = await client.messages.create(**request)
        latency = time.perf_counter() - started

        # Thinking blocks, when present, come before the text block and are not output.
        raw_text = "".join(block.text for block in message.content if block.type == "text")
        usage = message.usage
        return JudgeResponse(
            raw_text=raw_text,
            stop_reason=message.stop_reason,
            served_model=message.model,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", None) or 0,
            cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", None) or 0,
            latency_s=latency,
        )
