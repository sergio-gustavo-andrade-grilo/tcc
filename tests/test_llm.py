import httpx
import pytest

from tcc import llm as llm_mod
from tcc.llm import LLMClient, LLMError


def _ok_payload():
    return {
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
    }


def test_llm_retries_transient_http_429_and_5xx_with_exponential_backoff(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: sleeps.append(s))

    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, text="rate limited")
        if attempts["n"] == 2:
            return httpx.Response(503, text="upstream error")
        return httpx.Response(200, json=_ok_payload())

    client = LLMClient(
        api_key="k",
        model="m",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        max_attempts=3,
        backoff_base_s=1.0,
    )
    msg, stats = client.chat([{"role": "user", "content": "hi"}])

    assert msg["content"] == "ok"
    assert stats["retries"] == 2
    assert sleeps == [1.0, 2.0]


def test_llm_retries_timeout_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: sleeps.append(s))

    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, json=_ok_payload())

    client = LLMClient(
        api_key="k",
        model="m",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        max_attempts=3,
        backoff_base_s=0.5,
    )
    _, stats = client.chat([{"role": "user", "content": "hi"}])

    assert stats["retries"] == 1
    assert sleeps == [0.5]


def test_llm_does_not_retry_non_transient_400(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: sleeps.append(s))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad request")

    client = LLMClient(
        api_key="k",
        model="m",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        max_attempts=3,
        backoff_base_s=1.0,
    )
    with pytest.raises(LLMError, match="HTTP 400"):
        client.chat([{"role": "user", "content": "hi"}])
    assert sleeps == []


def test_llm_raises_after_max_attempts_on_persistent_500(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: sleeps.append(s))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="bad gateway")

    client = LLMClient(
        api_key="k",
        model="m",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        max_attempts=3,
        backoff_base_s=1.0,
    )
    with pytest.raises(LLMError, match="HTTP 502"):
        client.chat([{"role": "user", "content": "hi"}])
    assert sleeps == [1.0, 2.0]


def test_llm_extracts_reasoning_tokens_when_present():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "google/gemini-2.5-pro",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 15,
                    "completion_tokens_details": {"reasoning_tokens": 9},
                },
            },
        )

    client = LLMClient(
        api_key="k",
        model="gemini",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    _, stats = client.chat([{"role": "user", "content": "hi"}])
    assert stats["model"] == "google/gemini-2.5-pro"
    assert stats["reasoning_tokens"] == 9
