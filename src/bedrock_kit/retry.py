"""AdaptiveThrottle - exponential backoff with full jitter for Bedrock throttling.

AWS recommends "full jitter" for throttle retries (delay = uniform(0, base * 2^n)).
This avoids the thundering-herd that "decorrelated jitter" still allows when
many workers retry against the same throttled region.

We retry on:
  * boto3 ClientError with ErrorCode in THROTTLE_CODES
  * any exception in `also_retry` (caller-supplied)

We do NOT retry on validation errors, auth errors, or model-not-found - those
are bugs to fix, not transient failures.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import Any, TypeVar

from bedrock_kit.exceptions import ThrottleExhausted

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Bedrock + STS error codes that mean "back off and retry"
THROTTLE_CODES: frozenset[str] = frozenset({
    "ThrottlingException",
    "Throttling",
    "TooManyRequestsException",
    "RequestLimitExceeded",
    "ServiceUnavailableException",
    "ServiceUnavailable",
    "ProvisionedThroughputExceededException",
    "ModelTimeoutException",
})


def _error_code(exc: BaseException) -> str | None:
    """Extract AWS error code from a botocore ClientError without importing botocore."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = response.get("Error", {}).get("Code")
        if isinstance(code, str):
            return code
    # botocore.exceptions.ClientError also carries operation_name, response.Error.Code
    return None


class AdaptiveThrottle:
    """Retry a callable with exponential backoff + full jitter.

    Construct once, reuse across many calls:

        throttle = AdaptiveThrottle(max_attempts=8, base_delay=0.5, max_delay=30.0)
        result = throttle.call(client.invoke_model, body=...)
    """

    def __init__(
        self,
        max_attempts: int = 6,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        jitter: bool = True,
        also_retry: tuple[type[BaseException], ...] = (),
        sleep_fn: Callable[[float], None] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if base_delay <= 0:
            raise ValueError("base_delay must be > 0")
        if max_delay < base_delay:
            raise ValueError("max_delay must be >= base_delay")
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.jitter = jitter
        self.also_retry = also_retry
        self._sleep = sleep_fn or time.sleep
        self._rng = rng or random.Random()

    def _should_retry(self, exc: BaseException) -> bool:
        if isinstance(exc, self.also_retry):
            return True
        code = _error_code(exc)
        return code in THROTTLE_CODES

    def _delay_for(self, attempt_index: int) -> float:
        """attempt_index is 0-based: 0 is the first retry sleep, 1 is the second, ..."""
        capped = min(self.base_delay * (2**attempt_index), self.max_delay)
        if self.jitter:
            return self._rng.uniform(0.0, capped)
        return capped

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        last_exc: BaseException | None = None
        for attempt in range(self.max_attempts):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - we re-raise selectively
                if not self._should_retry(exc):
                    raise
                last_exc = exc
                if attempt == self.max_attempts - 1:
                    break
                delay = self._delay_for(attempt)
                logger.debug(
                    "throttle: attempt %d/%d failed (%s); sleeping %.2fs",
                    attempt + 1,
                    self.max_attempts,
                    _error_code(exc) or type(exc).__name__,
                    delay,
                )
                self._sleep(delay)
        assert last_exc is not None
        raise ThrottleExhausted(self.max_attempts, last_exc) from last_exc
