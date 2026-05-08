"""Fakes that quack like boto3 bedrock-runtime client. No real AWS calls in tests."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


class FakeClientError(Exception):
    """Mimics botocore.exceptions.ClientError shape."""

    def __init__(self, code: str, message: str = ""):
        self.response = {"Error": {"Code": code, "Message": message}}
        super().__init__(f"{code}: {message}")


def make_converse_response(
    text: str = "hi",
    input_tokens: int = 10,
    output_tokens: int = 5,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    stop_reason: str = "end_turn",
) -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": text}],
            }
        },
        "stopReason": stop_reason,
        "usage": {
            "inputTokens": input_tokens,
            "outputTokens": output_tokens,
            "cacheReadInputTokens": cache_read_tokens,
            "cacheWriteInputTokens": cache_write_tokens,
            "totalTokens": input_tokens + output_tokens,
        },
        "metrics": {"latencyMs": 100},
    }


class FakeBedrockClient:
    """Drop-in for boto3.client('bedrock-runtime'). Plays back queued responses
    or raises queued exceptions. Each call records its kwargs for inspection."""

    def __init__(self, queue: Iterable[Any] | None = None):
        self._queue: list[Any] = list(queue or [])
        self.calls: list[dict[str, Any]] = []

    def queue(self, *items: Any) -> FakeBedrockClient:
        self._queue.extend(items)
        return self

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if not self._queue:
            return make_converse_response()
        item = self._queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item
