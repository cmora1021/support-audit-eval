import asyncio
import inspect
from types import SimpleNamespace

import pytest
from anthropic import AsyncAnthropic

from judge.client import AnthropicJudge, JudgeResponse, build_request, request_hash
from judge.schema import output_json_schema


def make_request(**overrides):
    arguments = {
        "model": "test-model",
        "system_prompt": "You are a judge.",
        "policy": "Refunds within 30 days.",
        "transcript": "Customer: hi\nAgent: hello",
        "max_tokens": 1000,
    }
    arguments.update(overrides)
    return build_request(**arguments)


class FakeMessages:
    def __init__(self, message):
        self.message = message
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.message


def fake_client(message):
    return SimpleNamespace(messages=FakeMessages(message))


def fake_message(text='{"ok": true}', **usage_overrides):
    usage = {
        "input_tokens": 1200,
        "output_tokens": 340,
        "cache_read_input_tokens": None,
        "cache_creation_input_tokens": 0,
    }
    usage.update(usage_overrides)
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason="end_turn",
        model="test-model-20260101",
        usage=SimpleNamespace(**usage),
    )


# --- build_request ----------------------------------------------------------------------


def test_request_carries_prompt_case_and_schema():
    request = make_request()
    assert request["model"] == "test-model"
    assert request["max_tokens"] == 1000
    assert request["system"] == "You are a judge."
    (message,) = request["messages"]
    assert message["role"] == "user"
    assert "Customer: hi\nAgent: hello" in message["content"]
    assert "Refunds within 30 days." in message["content"]
    assert request["output_config"]["format"] == {
        "type": "json_schema",
        "schema": output_json_schema(),
    }


def test_request_sends_no_sampling_parameters():
    # The current API rejects temperature / top_p / top_k outright.
    assert {"temperature", "top_p", "top_k"}.isdisjoint(make_request())


def test_effort_is_sent_only_when_configured():
    assert "effort" not in make_request()["output_config"]
    assert make_request(effort="low")["output_config"]["effort"] == "low"


def test_request_uses_only_parameters_the_installed_sdk_accepts():
    client = AsyncAnthropic(api_key="not-a-real-key")
    accepted = set(inspect.signature(client.messages.create).parameters)
    assert set(make_request(effort="low")) <= accepted


# --- request_hash -----------------------------------------------------------------------


def test_hash_is_stable_for_identical_requests():
    assert request_hash(make_request()) == request_hash(make_request())


def test_hash_ignores_the_model_because_the_cache_key_carries_it_separately():
    assert request_hash(make_request(model="a")) == request_hash(make_request(model="b"))


@pytest.mark.parametrize(
    "change",
    [
        {"system_prompt": "You are a strict judge."},
        {"transcript": "Customer: hi\nAgent: hello!"},
        {"policy": "Refunds within 60 days."},
        {"max_tokens": 2000},
        {"effort": "high"},
    ],
)
def test_hash_changes_when_anything_sent_changes(change):
    assert request_hash(make_request(**change)) != request_hash(make_request())


# --- AnthropicJudge ---------------------------------------------------------------------


def test_judge_returns_text_usage_and_latency():
    client = fake_client(fake_message(text='{"score": 2}'))
    judge = AnthropicJudge(max_retries=0, timeout_seconds=5, client=client)
    request = make_request()

    response = asyncio.run(judge(request))

    assert client.messages.calls == [request]
    assert response.raw_text == '{"score": 2}'  # thinking block skipped
    assert response.stop_reason == "end_turn"
    assert response.served_model == "test-model-20260101"
    assert response.input_tokens == 1200
    assert response.output_tokens == 340
    assert response.cache_read_input_tokens == 0  # None from the API becomes 0
    assert response.cache_creation_input_tokens == 0
    assert response.latency_s >= 0


def test_refusal_with_no_text_block_yields_empty_text():
    message = fake_message()
    message.content = []
    message.stop_reason = "refusal"
    judge = AnthropicJudge(max_retries=0, timeout_seconds=5, client=fake_client(message))

    response = asyncio.run(judge(make_request()))

    assert isinstance(response, JudgeResponse)
    assert response.raw_text == ""
    assert response.stop_reason == "refusal"


def test_api_errors_propagate_to_the_runner():
    class Boom(Exception):
        pass

    class FailingMessages:
        async def create(self, **kwargs):
            raise Boom("rate limited")

    judge = AnthropicJudge(
        max_retries=0, timeout_seconds=5, client=SimpleNamespace(messages=FailingMessages())
    )
    with pytest.raises(Boom):
        asyncio.run(judge(make_request()))


def test_real_client_is_not_built_until_the_first_call():
    # A run served entirely from cache must not need credentials.
    judge = AnthropicJudge(max_retries=0, timeout_seconds=5)
    assert judge._client is None
