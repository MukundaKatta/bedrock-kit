import pytest
from pydantic import BaseModel

from bedrock_kit import (
    AdaptiveThrottle,
    BedrockClient,
    CostLedger,
    JsonParseError,
    JsonSchema,
)
from tests._fakes import FakeBedrockClient, FakeClientError, make_converse_response


def _no_sleep(_: float) -> None:
    pass


def _client_with(*responses):
    fake = FakeBedrockClient().queue(*responses)
    return (
        BedrockClient(client=fake, retry=AdaptiveThrottle(sleep_fn=_no_sleep)),
        fake,
    )


def test_invoke_returns_text_and_usage():
    client, fake = _client_with(
        make_converse_response(text="hello", input_tokens=12, output_tokens=8)
    )
    resp = client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert resp.text == "hello"
    assert resp.usage.input_tokens == 12
    assert resp.usage.output_tokens == 8
    assert resp.cost_usd > 0
    assert resp.cache_hit is False


def test_string_content_normalized_to_blocks():
    client, fake = _client_with(make_converse_response())
    client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        system="be helpful",
    )
    sent = fake.calls[0]
    assert sent["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]
    assert sent["system"] == [{"text": "be helpful"}]


def test_inference_config_passed_through():
    client, fake = _client_with(make_converse_response())
    client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=0.2,
        top_p=0.9,
        stop_sequences=["</end>"],
    )
    cfg = fake.calls[0]["inferenceConfig"]
    assert cfg == {"maxTokens": 256, "temperature": 0.2, "topP": 0.9, "stopSequences": ["</end>"]}


def test_cost_ledger_accumulates_across_invokes():
    ledger = CostLedger()
    fake = FakeBedrockClient().queue(
        make_converse_response(input_tokens=1000, output_tokens=500),
        make_converse_response(input_tokens=1000, output_tokens=500, cache_read_tokens=5000),
    )
    client = BedrockClient(
        client=fake, retry=AdaptiveThrottle(sleep_fn=_no_sleep), cost_ledger=ledger
    )
    for _ in range(2):
        client.invoke(
            model_id="anthropic.claude-sonnet-4-5",
            messages=[{"role": "user", "content": "x"}],
        )
    assert len(ledger.entries) == 2
    assert ledger.entries[1].cache_hit is True


def test_cache_token_fields_propagated():
    client, fake = _client_with(
        make_converse_response(
            input_tokens=100,
            output_tokens=50,
            cache_read_tokens=500,
            cache_write_tokens=200,
        )
    )
    resp = client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "x"}],
    )
    assert resp.usage.cache_read_tokens == 500
    assert resp.usage.cache_write_tokens == 200
    assert resp.cache_hit is True


def test_invoke_retries_on_throttle_then_succeeds():
    fake = FakeBedrockClient().queue(
        FakeClientError("ThrottlingException"),
        make_converse_response(text="ok"),
    )
    client = BedrockClient(client=fake, retry=AdaptiveThrottle(sleep_fn=_no_sleep))
    resp = client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "x"}],
    )
    assert resp.text == "ok"
    assert len(fake.calls) == 2


def test_invoke_does_not_retry_on_validation_error():
    fake = FakeBedrockClient().queue(FakeClientError("ValidationException"))
    client = BedrockClient(client=fake, retry=AdaptiveThrottle(sleep_fn=_no_sleep))
    with pytest.raises(FakeClientError):
        client.invoke(
            model_id="anthropic.claude-sonnet-4-5",
            messages=[{"role": "user", "content": "x"}],
        )


def test_response_schema_parses_clean_json():
    class Out(BaseModel):
        msg: str
        n: int

    client, fake = _client_with(make_converse_response(text='{"msg": "hi", "n": 3}'))
    resp = client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "x"}],
        response_schema=JsonSchema(Out),
    )
    assert isinstance(resp.parsed, Out)
    assert resp.parsed.n == 3


def test_response_schema_retries_with_repair_prompt():
    class Out(BaseModel):
        ok: bool

    fake = FakeBedrockClient().queue(
        make_converse_response(text="not json at all"),
        make_converse_response(text='{"ok": true}'),
    )
    client = BedrockClient(client=fake, retry=AdaptiveThrottle(sleep_fn=_no_sleep))
    resp = client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "x"}],
        response_schema=JsonSchema(Out, max_repair_attempts=2),
    )
    assert resp.parsed.ok is True
    # 2 calls: original + 1 repair
    assert len(fake.calls) == 2
    # follow-up should include the previous assistant turn + repair prompt
    second_msgs = fake.calls[1]["messages"]
    assert len(second_msgs) == 3
    assert second_msgs[1]["role"] == "assistant"
    repair_text = second_msgs[2]["content"][0]["text"]
    assert "Out" in repair_text or "schema" in repair_text


def test_response_schema_gives_up_after_max_repair_attempts():
    class Out(BaseModel):
        ok: bool

    fake = FakeBedrockClient().queue(
        make_converse_response(text="garbage 1"),
        make_converse_response(text="garbage 2"),
    )
    client = BedrockClient(client=fake, retry=AdaptiveThrottle(sleep_fn=_no_sleep))
    with pytest.raises(JsonParseError):
        client.invoke(
            model_id="anthropic.claude-sonnet-4-5",
            messages=[{"role": "user", "content": "x"}],
            response_schema=JsonSchema(Out, max_repair_attempts=1),
        )
    assert len(fake.calls) == 2


def test_region_required_when_no_client():
    with pytest.raises(ValueError, match="region"):
        BedrockClient()


def test_additional_model_fields_passed_through():
    client, fake = _client_with(make_converse_response())
    client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "x"}],
        additional_model_fields={"top_k": 50},
    )
    assert fake.calls[0]["additionalModelRequestFields"] == {"top_k": 50}


def test_stop_reason_propagated():
    client, fake = _client_with(make_converse_response(stop_reason="max_tokens"))
    resp = client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "x"}],
    )
    assert resp.stop_reason == "max_tokens"


def test_raw_response_preserved():
    raw = make_converse_response(text="echo")
    client, _ = _client_with(raw)
    resp = client.invoke(
        model_id="anthropic.claude-sonnet-4-5",
        messages=[{"role": "user", "content": "x"}],
    )
    assert resp.raw == raw
