"""BedrockClient - the user-facing wrapper.

Wraps a boto3 bedrock-runtime client (or anything quacking like one) and
adds adaptive throttle, cost tracking, and JSON-schema parsing-and-repair.
Uses the Bedrock Converse API (`converse`) which normalizes Anthropic /
Mistral / Cohere / Llama into one shape.

We keep boto3 as a runtime dependency and let users inject their own client
for testing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from bedrock_kit.cost import CostEntry, CostLedger
from bedrock_kit.exceptions import JsonParseError
from bedrock_kit.retry import AdaptiveThrottle
from bedrock_kit.schema import JsonSchema

T = TypeVar("T")


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int

    @classmethod
    def from_converse(cls, raw: dict[str, Any]) -> Usage:
        usage = raw.get("usage", {}) or {}
        return cls(
            input_tokens=int(usage.get("inputTokens", 0)),
            output_tokens=int(usage.get("outputTokens", 0)),
            # Bedrock Converse uses cacheReadInputTokens/cacheWriteInputTokens
            cache_read_tokens=int(usage.get("cacheReadInputTokens", 0)),
            cache_write_tokens=int(usage.get("cacheWriteInputTokens", 0)),
        )


@dataclass
class BedrockResponse:
    text: str
    usage: Usage
    model_id: str
    stop_reason: str
    cost_usd: float
    cache_hit: bool
    parsed: Any = None
    raw: dict[str, Any] = field(default_factory=dict)
    cost_entry: CostEntry | None = None


def _extract_text_from_converse(raw: dict[str, Any]) -> str:
    output = raw.get("output", {}) or {}
    message = output.get("message", {}) or {}
    parts = []
    for block in message.get("content", []) or []:
        text = block.get("text")
        if text:
            parts.append(text)
    return "".join(parts)


class _BotoClientFactory:
    @staticmethod
    def make(region: str, **client_kwargs: Any) -> Any:
        try:
            import boto3  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "boto3 is required for the default BedrockClient. "
                "Install with `pip install bedrock-kit[boto]` or pass `client=` explicitly."
            ) from e
        return boto3.client("bedrock-runtime", region_name=region, **client_kwargs)


class BedrockClient:
    """Wrapper around bedrock-runtime.converse with cost + retry + schema parsing.

        client = BedrockClient(region="us-east-1")
        resp = client.invoke(
            model_id="anthropic.claude-sonnet-4-5",
            messages=[{"role": "user", "content": "hello"}],
            system="You are helpful",
            max_tokens=512,
        )
        resp.text
        resp.cost_usd
        resp.cache_hit

    Inject a fake for testing:

        client = BedrockClient(client=fake_client)
    """

    def __init__(
        self,
        region: str | None = None,
        *,
        client: Any | None = None,
        retry: AdaptiveThrottle | None = None,
        cost_ledger: CostLedger | None = None,
        boto_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if client is None:
            if region is None:
                raise ValueError("either `region` or `client` must be provided")
            client = _BotoClientFactory.make(region, **(boto_kwargs or {}))
        self._client = client
        self._retry = retry or AdaptiveThrottle()
        self._ledger = cost_ledger or CostLedger()

    @property
    def cost_ledger(self) -> CostLedger:
        return self._ledger

    def invoke(
        self,
        model_id: str,
        messages: Sequence[dict[str, Any]],
        *,
        system: str | list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float | None = None,
        top_p: float | None = None,
        stop_sequences: list[str] | None = None,
        response_schema: JsonSchema[T] | None = None,
        additional_model_fields: dict[str, Any] | None = None,
    ) -> BedrockResponse:
        body = self._build_body(
            messages=messages,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_sequences=stop_sequences,
            additional_model_fields=additional_model_fields,
        )

        raw = self._retry.call(self._client.converse, modelId=model_id, **body)
        response = self._build_response(model_id, raw)

        if response_schema is not None:
            response = self._apply_schema(
                response=response,
                model_id=model_id,
                schema=response_schema,
                body=body,
            )

        return response

    def _apply_schema(
        self,
        response: BedrockResponse,
        model_id: str,
        schema: JsonSchema[T],
        body: dict[str, Any],
    ) -> BedrockResponse:
        last_err: Exception | None = None
        for attempt in range(schema.max_repair_attempts + 1):
            try:
                response.parsed = schema.parse(response.text)
                return response
            except JsonParseError as e:
                last_err = e
                if attempt == schema.max_repair_attempts:
                    raise
                # Append a follow-up turn asking the model to fix the output
                followup_messages = list(body["messages"]) + [
                    {"role": "assistant", "content": [{"text": response.text}]},
                    {
                        "role": "user",
                        "content": [{"text": schema.repair_prompt(response.text, e)}],
                    },
                ]
                retry_body = dict(body)
                retry_body["messages"] = followup_messages
                raw = self._retry.call(self._client.converse, modelId=model_id, **retry_body)
                response = self._build_response(model_id, raw)
        # unreachable: the loop either returns or raises
        raise JsonParseError(
            f"schema retries exhausted: {last_err}",
            raw_text=response.text,
            attempts=schema.max_repair_attempts + 1,
        )

    def _build_body(
        self,
        messages: Sequence[dict[str, Any]],
        system: str | list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float | None,
        top_p: float | None,
        stop_sequences: list[str] | None,
        additional_model_fields: dict[str, Any] | None,
    ) -> dict[str, Any]:
        # Normalize messages: callers may pass {"role":..., "content": "string"}
        # but Converse expects content as a list of content blocks.
        norm_messages: list[dict[str, Any]] = []
        for m in messages:
            content = m.get("content")
            if isinstance(content, str):
                norm_messages.append({"role": m["role"], "content": [{"text": content}]})
            else:
                norm_messages.append(dict(m))

        inference_config: dict[str, Any] = {"maxTokens": max_tokens}
        if temperature is not None:
            inference_config["temperature"] = temperature
        if top_p is not None:
            inference_config["topP"] = top_p
        if stop_sequences:
            inference_config["stopSequences"] = list(stop_sequences)

        body: dict[str, Any] = {
            "messages": norm_messages,
            "inferenceConfig": inference_config,
        }
        if system is not None:
            if isinstance(system, str):
                body["system"] = [{"text": system}]
            else:
                body["system"] = list(system)
        if additional_model_fields:
            body["additionalModelRequestFields"] = additional_model_fields
        return body

    def _build_response(self, model_id: str, raw: dict[str, Any]) -> BedrockResponse:
        usage = Usage.from_converse(raw)
        cost_entry = self._ledger.record(
            model_id=model_id,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
        )
        text = _extract_text_from_converse(raw)
        return BedrockResponse(
            text=text,
            usage=usage,
            model_id=model_id,
            stop_reason=str(raw.get("stopReason", "")),
            cost_usd=cost_entry.cost_usd,
            cache_hit=cost_entry.cache_hit,
            parsed=None,
            raw=raw,
            cost_entry=cost_entry,
        )
