"""Groq chat completions boundary; injectable through the agent service."""
from dataclasses import dataclass
from typing import Any

from app.config import get_settings
from app.observability import timed_stage


class LLMUnavailable(RuntimeError):
    """A provider request could not complete safely."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: str
    call_id: str


@dataclass(frozen=True)
class ModelStep:
    calls: list[ToolCall]
    output_text: str
    output_items: list[Any]


class GroqLLMClient:
    def __init__(self) -> None:
        settings = get_settings()
        if not settings.groq_api_key:
            raise LLMUnavailable("LLM is not configured")
        if not (0 < settings.llm_timeout_seconds <= 60 and 0 <= settings.llm_max_retries <= 2):
            raise LLMUnavailable("Invalid LLM timeout or retry configuration")
        try:
            from groq import Groq
        except ImportError as exc:
            raise LLMUnavailable("Groq SDK is not installed") from exc
        self.client = Groq(
            api_key=settings.groq_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        self.model = settings.groq_model

    def step(
        self,
        items: list[Any],
        instructions: str,
        tools: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        require_tool: bool = False,
    ) -> ModelStep:
        import groq

        messages = [{"role": "system", "content": instructions}, *items]
        parameters: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": 1024,
        }
        if tools:
            parameters.update({
                "tools": [{"type": "function", "function": {
                    "name": tool["name"], "description": tool["description"],
                    "parameters": tool["parameters"],
                }} for tool in tools],
                "tool_choice": "required" if require_tool else "auto",
                "parallel_tool_calls": False,
            })
        else:
            # Groq does not currently combine tool use with strict structured output.
            parameters["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "career_agent_answer", "strict": True, "schema": schema},
            }
        try:
            with timed_stage("provider"):
                response = self.client.chat.completions.create(**parameters)
        except groq.APITimeoutError as exc:
            raise LLMUnavailable("Groq request timed out") from exc
        except groq.RateLimitError as exc:
            raise LLMUnavailable("Groq rate limit reached") from exc
        except groq.APIConnectionError as exc:
            raise LLMUnavailable("Groq connection unavailable") from exc
        except groq.APIStatusError as exc:
            raise LLMUnavailable("Groq API request failed") from exc
        except Exception as exc:
            # Never expose provider exception details to API users.
            raise LLMUnavailable("Groq provider unavailable") from exc
        if not response.choices:
            raise LLMUnavailable("Groq returned no completion")
        message = response.choices[0].message
        calls = [ToolCall(call.function.name, call.function.arguments, call.id)
                 for call in (message.tool_calls or [])]
        if tools and not calls:
            # Tool-enabled turns cannot request strict JSON output on Groq.
            # Ask once more without tools for the validated final format.
            next_items = [*items, {"role": "assistant", "content": message.content or ""}]
            return self.step(next_items, instructions, [], schema)
        output_items: list[Any] = []
        if calls:
            output_items.append({
                "role": "assistant", "content": message.content,
                "tool_calls": [{"id": call.call_id, "type": "function", "function": {
                    "name": call.name, "arguments": call.arguments,
                }} for call in calls],
            })
        return ModelStep(calls, message.content or "", output_items)
