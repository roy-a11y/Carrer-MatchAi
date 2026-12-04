"""Mock the Groq transport while exercising the real provider adapter."""
import json
from types import SimpleNamespace

import httpx
import pytest
from groq import APITimeoutError, Groq, RateLimitError

from app.services.career_agent import FINAL_SCHEMA, TOOLS
from app.services.llm_client import GroqLLMClient, LLMUnavailable


def completion(*, content=None, calls=None):
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class MockCompletions:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def client_with(*responses):
    adapter = GroqLLMClient.__new__(GroqLLMClient)
    adapter.model = "openai/gpt-oss-120b"
    completions = MockCompletions(*responses)
    adapter.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return adapter, completions


def test_groq_function_call_and_tool_response_format():
    call = SimpleNamespace(id="call-42", function=SimpleNamespace(
        name="get_candidate_profile", arguments='{"candidate_id":1}'))
    adapter, transport = client_with(completion(calls=[call]))
    result = adapter.step([{"role": "user", "content": "My profile"}], "system rules", TOOLS,
                          FINAL_SCHEMA, require_tool=True)
    assert result.calls[0].name == "get_candidate_profile"
    assert result.calls[0].call_id == "call-42"
    assert result.output_items[0]["tool_calls"][0]["function"]["arguments"] == '{"candidate_id":1}'
    request = transport.requests[0]
    assert request["model"] == "openai/gpt-oss-120b"
    assert request["tool_choice"] == "required"
    assert request["parallel_tool_calls"] is False
    assert request["tools"][0]["function"]["name"] == "get_candidate_profile"
    assert "response_format" not in request


def test_groq_final_uses_strict_schema_without_tools():
    final = '{"answer":"Done","recommended_jobs":[]}'
    adapter, transport = client_with(completion(content=final))
    result = adapter.step([{"role": "user", "content": "Jobs"}], "rules", [], FINAL_SCHEMA)
    assert result.output_text == final
    assert result.calls == []
    request = transport.requests[0]
    assert request["response_format"]["json_schema"]["strict"] is True
    assert "tools" not in request


def test_groq_tool_turn_followed_by_structured_final():
    final = '{"answer":"Done","recommended_jobs":[]}'
    adapter, transport = client_with(completion(content="I found results"), completion(content=final))
    result = adapter.step([{"role": "user", "content": "Jobs"}], "rules", TOOLS, FINAL_SCHEMA)
    assert result.output_text == final
    assert len(transport.requests) == 2
    assert "tools" in transport.requests[0]
    assert "tools" not in transport.requests[1]
    assert transport.requests[1]["messages"][-1]["content"] == "I found results"


@pytest.mark.parametrize("error", [TimeoutError("secret timeout"), RuntimeError("secret rate limit"),
                                    RuntimeError("secret unauthorized model")])
def test_groq_errors_are_sanitized(error):
    adapter, _ = client_with(error)
    with pytest.raises(LLMUnavailable, match="Groq provider unavailable") as failure:
        adapter.step([], "rules", [], FINAL_SCHEMA)
    assert "secret" not in str(failure.value)


def test_groq_timeout_and_rate_limit_are_classified():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    timeout_adapter, _ = client_with(APITimeoutError(request=request))
    with pytest.raises(LLMUnavailable, match="timed out"):
        timeout_adapter.step([], "rules", [], FINAL_SCHEMA)
    response = httpx.Response(429, request=request)
    rate_adapter, _ = client_with(RateLimitError("secret detail", response=response, body=None))
    with pytest.raises(LLMUnavailable, match="rate limit reached") as error:
        rate_adapter.step([], "rules", [], FINAL_SCHEMA)
    assert "secret" not in str(error.value)


def test_settings_use_only_groq_key(monkeypatch):
    import sys
    from app.services import llm_client

    captured = {}

    class FakeGroq:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_client, "get_settings", lambda: SimpleNamespace(
        groq_api_key="test-key", groq_model="openai/gpt-oss-120b",
        llm_timeout_seconds=12.0, llm_max_retries=1))
    monkeypatch.setitem(sys.modules, "groq", SimpleNamespace(Groq=FakeGroq))
    adapter = GroqLLMClient()
    assert adapter.model == "openai/gpt-oss-120b"
    assert captured == {"api_key": "test-key", "timeout": 12.0, "max_retries": 1}


def test_missing_groq_key_is_safe(monkeypatch):
    from app.services import llm_client
    monkeypatch.setattr(llm_client, "get_settings", lambda: SimpleNamespace(groq_api_key=None))
    with pytest.raises(LLMUnavailable, match="not configured"):
        GroqLLMClient()


def test_official_sdk_serializes_tool_and_structured_requests():
    requests = []

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call-1", "type": "function", "function": {
                    "name": "get_candidate_profile", "arguments": '{"candidate_id":1}'}}]}
            reason = "tool_calls"
        else:
            message = {"role": "assistant", "content": '{"answer":"Done","recommended_jobs":[]}'}
            reason = "stop"
        return httpx.Response(200, json={"id": "mock", "object": "chat.completion", "created": 0,
                                         "model": "openai/gpt-oss-120b", "choices": [{"index": 0,
                                         "message": message, "finish_reason": reason}]})

    adapter = GroqLLMClient.__new__(GroqLLMClient)
    adapter.model = "openai/gpt-oss-120b"
    adapter.client = Groq(api_key="offline-test", http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    first = adapter.step([{"role": "user", "content": "Show my profile"}], "rules", TOOLS,
                         FINAL_SCHEMA, require_tool=True)
    second = adapter.step([{"role": "user", "content": "Show my profile"},
                           *first.output_items,
                           {"role": "tool", "tool_call_id": first.calls[0].call_id,
                            "content": '{"candidate_id":1}'}], "rules", [], FINAL_SCHEMA)
    assert second.output_text == '{"answer":"Done","recommended_jobs":[]}'
    assert requests[0]["tool_choice"] == "required"
    assert "response_format" not in requests[0]
    assert requests[1]["response_format"]["json_schema"]["strict"] is True
    assert requests[1]["messages"][-1]["role"] == "tool"
