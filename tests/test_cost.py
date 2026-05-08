import pytest

from bedrock_kit import CostLedger, Pricing, PricingNotFoundError


def test_pricing_basic_input_output():
    p = Pricing(input=3.0, output=15.0)
    # 1M input + 1M output = 3 + 15 = 18
    assert p.cost_for(1_000_000, 1_000_000) == pytest.approx(18.0)


def test_pricing_uses_default_cache_ratios_when_none():
    p = Pricing(input=10.0, output=50.0)
    # cache_read default = 10% of input = 1.0; cache_write default = 1.25 * input = 12.5
    # 1M cache_read + 1M cache_write = 1.0 + 12.5 = 13.5
    cost = p.cost_for(0, 0, cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)
    assert cost == pytest.approx(13.5)


def test_pricing_explicit_cache_rates():
    p = Pricing(input=3.0, output=15.0, cache_read=0.5, cache_write=4.0)
    assert p.cost_for(0, 0, cache_read_tokens=2_000_000) == pytest.approx(1.0)
    assert p.cost_for(0, 0, cache_write_tokens=1_000_000) == pytest.approx(4.0)


def test_ledger_records_and_totals():
    led = CostLedger()
    e1 = led.record("anthropic.claude-sonnet-4-5", 1000, 500)
    e2 = led.record("anthropic.claude-sonnet-4-5", 2000, 1000, cache_read_tokens=5000)
    assert len(led.entries) == 2
    assert led.total_usd == pytest.approx(e1.cost_usd + e2.cost_usd)
    assert led.by_model["anthropic.claude-sonnet-4-5"] == pytest.approx(led.total_usd)


def test_ledger_cache_hit_flag():
    led = CostLedger()
    cold = led.record("anthropic.claude-sonnet-4-5", 1000, 100)
    warm = led.record("anthropic.claude-sonnet-4-5", 100, 100, cache_read_tokens=900)
    assert cold.cache_hit is False
    assert warm.cache_hit is True


def test_ledger_unknown_model_zero_when_not_strict():
    led = CostLedger()
    entry = led.record("some-fake-model", 1000, 500)
    assert entry.cost_usd == 0.0


def test_ledger_unknown_model_raises_when_strict():
    led = CostLedger(strict=True)
    with pytest.raises(PricingNotFoundError):
        led.record("some-fake-model", 1000, 500)


def test_ledger_normalizes_cross_region_inference_profile_id():
    led = CostLedger(strict=True)
    # us.anthropic.claude-sonnet-4-5 should resolve to anthropic.claude-sonnet-4-5
    entry = led.record("us.anthropic.claude-sonnet-4-5", 1_000_000, 0)
    assert entry.cost_usd > 0


def test_ledger_normalizes_arn_model_id():
    led = CostLedger(strict=True)
    arn = "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-5"
    entry = led.record(arn, 1_000_000, 0)
    assert entry.cost_usd > 0


def test_ledger_user_pricing_overrides_default():
    led = CostLedger(pricing={"anthropic.claude-sonnet-4-5": Pricing(input=1.0, output=1.0)})
    entry = led.record("anthropic.claude-sonnet-4-5", 1_000_000, 0)
    assert entry.cost_usd == pytest.approx(1.0)


def test_ledger_to_dict_round_trip():
    led = CostLedger()
    led.record("anthropic.claude-sonnet-4-5", 100, 50)
    d = led.to_dict()
    assert d["n_entries"] == 1
    assert d["total_usd"] == led.total_usd
    assert isinstance(d["entries"], list)
    assert d["entries"][0]["model_id"] == "anthropic.claude-sonnet-4-5"


def test_ledger_to_pandas_columns():
    led = CostLedger()
    led.record("anthropic.claude-sonnet-4-5", 100, 50, cache_read_tokens=10)
    df = led.to_pandas()
    assert "cost_usd" in df.columns
    assert "cache_hit" in df.columns
    assert bool(df.iloc[0]["cache_hit"]) is True


def test_ledger_reset():
    led = CostLedger()
    led.record("anthropic.claude-sonnet-4-5", 100, 50)
    assert led.total_usd > 0
    led.reset()
    assert led.entries == []
    assert led.total_usd == 0.0
