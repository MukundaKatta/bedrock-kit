import random

import pytest

from bedrock_kit import AdaptiveThrottle, ThrottleExhausted
from tests._fakes import FakeClientError


def _no_sleep(_: float) -> None:
    pass


def test_returns_value_when_first_call_succeeds():
    t = AdaptiveThrottle(max_attempts=3, sleep_fn=_no_sleep)
    assert t.call(lambda: 42) == 42


def test_retries_on_throttling_exception_then_succeeds():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise FakeClientError("ThrottlingException", "slow down")
        return "ok"

    t = AdaptiveThrottle(max_attempts=5, sleep_fn=_no_sleep)
    assert t.call(fn) == "ok"
    assert calls["n"] == 3


def test_raises_throttle_exhausted_after_max_attempts():
    def fn():
        raise FakeClientError("ThrottlingException")

    t = AdaptiveThrottle(max_attempts=3, sleep_fn=_no_sleep)
    with pytest.raises(ThrottleExhausted) as exc:
        t.call(fn)
    assert exc.value.attempts == 3
    assert isinstance(exc.value.last_exc, FakeClientError)


def test_does_not_retry_non_throttle_errors():
    def fn():
        raise FakeClientError("ValidationException", "bad input")

    t = AdaptiveThrottle(max_attempts=5, sleep_fn=_no_sleep)
    with pytest.raises(FakeClientError):
        t.call(fn)


def test_also_retry_supports_custom_exception_types():
    class MyTransient(Exception):
        pass

    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 2:
            raise MyTransient("boom")
        return "ok"

    t = AdaptiveThrottle(max_attempts=3, sleep_fn=_no_sleep, also_retry=(MyTransient,))
    assert t.call(fn) == "ok"


def test_delay_is_capped_at_max_delay():
    t = AdaptiveThrottle(
        max_attempts=10, base_delay=1.0, max_delay=4.0, jitter=False, sleep_fn=_no_sleep
    )
    # 1, 2, 4, 4, 4, ...
    assert t._delay_for(0) == 1.0
    assert t._delay_for(1) == 2.0
    assert t._delay_for(2) == 4.0
    assert t._delay_for(5) == 4.0


def test_jitter_keeps_delay_in_range():
    t = AdaptiveThrottle(
        base_delay=1.0,
        max_delay=8.0,
        jitter=True,
        sleep_fn=_no_sleep,
        rng=random.Random(0),
    )
    for i in range(5):
        d = t._delay_for(i)
        cap = min(1.0 * (2**i), 8.0)
        assert 0.0 <= d <= cap


def test_recorded_throttle_codes_all_retried():
    from bedrock_kit.retry import THROTTLE_CODES

    for code in THROTTLE_CODES:
        attempts = {"n": 0}

        def fn(attempts=attempts):
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise FakeClientError(code)  # noqa: B023
            return "ok"

        t = AdaptiveThrottle(max_attempts=3, sleep_fn=_no_sleep)
        assert t.call(fn) == "ok", f"did not retry on {code}"


def test_invalid_max_attempts_raises():
    with pytest.raises(ValueError, match="max_attempts"):
        AdaptiveThrottle(max_attempts=0)


def test_invalid_max_delay_raises():
    with pytest.raises(ValueError, match="max_delay"):
        AdaptiveThrottle(base_delay=10.0, max_delay=1.0)
