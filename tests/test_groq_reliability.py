"""Exercise the official Groq SDK's bounded retry behavior without network."""
import time

import httpx
import pytest
from groq import Groq

from app.services.career_agent import FINAL_SCHEMA
from app.services.llm_client import GroqLLMClient, LLMUnavailable


SUCCESS = {"id": "mock", "object": "chat.completion", "created": 0,
           "model": "openai/gpt-oss-120b", "choices": [{"index": 0,
           "message": {"role": "assistant", "content": '{"answer":"OK","recommended_jobs":[]}'},
           "finish_reason": "stop"}]}


def adapter_for(handler):
    adapter = GroqLLMClient.__new__(GroqLLMClient)
    adapter.model = "openai/gpt-oss-120b"
    adapter.client = Groq(api_key="offline-test", max_retries=1, timeout=2,
                          http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return adapter


def test_429_respects_retry_after_then_succeeds():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "1"}, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json=SUCCESS)

    started = time.perf_counter()
    result = adapter_for(handler).step([], "rules", [], FINAL_SCHEMA)
    assert result.output_text
    assert len(calls) == 2
    assert time.perf_counter() - started >= 0.8


def test_5xx_retried_once_and_permanent_400_not_retried():
    calls = []

    def transient(request):
        calls.append(request)
        return (httpx.Response(503, json={"error": {"message": "unavailable"}})
                if len(calls) == 1 else httpx.Response(200, json=SUCCESS))

    assert adapter_for(transient).step([], "rules", [], FINAL_SCHEMA).output_text
    assert len(calls) == 2

    permanent_calls = []

    def permanent(request):
        permanent_calls.append(request)
        return httpx.Response(400, json={"error": {"message": "invalid input"}})

    with pytest.raises(LLMUnavailable, match="API request failed"):
        adapter_for(permanent).step([], "rules", [], FINAL_SCHEMA)
    assert len(permanent_calls) == 1


def test_timeout_retried_once_then_safe_failure():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("private transport detail", request=request)

    with pytest.raises(LLMUnavailable, match="timed out") as error:
        adapter_for(handler).step([], "rules", [], FINAL_SCHEMA)
    assert "private" not in str(error.value)
    assert len(calls) == 2
