"""bedrock-kit - small, opinionated AWS Bedrock client wrapper.

Adds the things every Bedrock production team rebuilds: adaptive throttle,
per-call cost tracking with cache-aware accounting, and structured-output
parse-and-repair. Single-cloud, single-purpose, < 3000 LOC.
"""

from bedrock_kit.client import BedrockClient, BedrockResponse, Usage
from bedrock_kit.cost import CostEntry, CostLedger, Pricing
from bedrock_kit.exceptions import (
    BedrockKitError,
    JsonParseError,
    PricingNotFoundError,
    ThrottleExhausted,
)
from bedrock_kit.retry import AdaptiveThrottle
from bedrock_kit.schema import JsonSchema

__version__ = "0.1.0"

__all__ = [
    "AdaptiveThrottle",
    "BedrockClient",
    "BedrockKitError",
    "BedrockResponse",
    "CostEntry",
    "CostLedger",
    "JsonParseError",
    "JsonSchema",
    "Pricing",
    "PricingNotFoundError",
    "ThrottleExhausted",
    "Usage",
    "__version__",
]
