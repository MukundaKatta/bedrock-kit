"""bedrock-kit exception hierarchy."""


class BedrockKitError(Exception):
    """Base for all bedrock-kit errors."""


class ThrottleExhausted(BedrockKitError):
    """Raised when AdaptiveThrottle gives up after max_attempts."""

    def __init__(self, attempts: int, last_exc: BaseException):
        self.attempts = attempts
        self.last_exc = last_exc
        super().__init__(f"throttle exhausted after {attempts} attempts: {last_exc}")


class PricingNotFoundError(BedrockKitError):
    """Raised when CostLedger has no pricing for a model and strict=True."""


class JsonParseError(BedrockKitError):
    """Raised when JsonSchema cannot parse/validate a response after retries."""

    def __init__(self, message: str, raw_text: str, attempts: int):
        self.raw_text = raw_text
        self.attempts = attempts
        super().__init__(f"{message} (after {attempts} attempts)")
