"""CostLedger - per-call cost accounting with cache-aware token math.

Bedrock returns four token counts on Anthropic models:
  * input_tokens
  * output_tokens
  * cache_creation_input_tokens (when cache_control is set on a block)
  * cache_read_input_tokens (when a previous request hit the cache)

Each has its own price. cache_read is typically 10% of input; cache_creation
is 1.25x input. We compute total cost from all four. Pricing is in USD per
1M tokens, matching how AWS publishes the rates.

The default pricing table covers the popular Anthropic models on Bedrock as
of 2026-Q2. Verify against AWS docs - rates change. You can pass `pricing=`
to override per-model.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from bedrock_kit.exceptions import PricingNotFoundError


@dataclass(frozen=True)
class Pricing:
    """USD per 1,000,000 tokens. cache_* default to standard Anthropic ratios."""

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None

    def cost_for(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        cache_read_rate = self.cache_read if self.cache_read is not None else self.input * 0.1
        cache_write_rate = self.cache_write if self.cache_write is not None else self.input * 1.25
        total = (
            input_tokens * self.input
            + output_tokens * self.output
            + cache_read_tokens * cache_read_rate
            + cache_write_tokens * cache_write_rate
        )
        return total / 1_000_000.0


# Default pricing for popular Bedrock models (USD per 1M tokens).
# Source: aws.amazon.com/bedrock/pricing as of 2026-Q2. VERIFY before billing on these.
DEFAULT_PRICING: dict[str, Pricing] = {
    "anthropic.claude-sonnet-4-5": Pricing(
        input=3.0, output=15.0, cache_read=0.3, cache_write=3.75
    ),
    "anthropic.claude-sonnet-4-5-v1:0": Pricing(
        input=3.0, output=15.0, cache_read=0.3, cache_write=3.75
    ),
    "anthropic.claude-opus-4-7": Pricing(
        input=15.0, output=75.0, cache_read=1.5, cache_write=18.75
    ),
    "anthropic.claude-opus-4-7-v1:0": Pricing(
        input=15.0, output=75.0, cache_read=1.5, cache_write=18.75
    ),
    "anthropic.claude-haiku-4-5": Pricing(
        input=1.0, output=5.0, cache_read=0.1, cache_write=1.25
    ),
    "anthropic.claude-3-5-sonnet-20241022-v2:0": Pricing(
        input=3.0, output=15.0, cache_read=0.3, cache_write=3.75
    ),
    "anthropic.claude-3-5-haiku-20241022-v1:0": Pricing(
        input=0.8, output=4.0, cache_read=0.08, cache_write=1.0
    ),
}


def _normalize_model_id(model_id: str) -> str:
    """Strip arn:aws:bedrock:region::foundation-model/ prefix and inference-profile prefix."""
    if model_id.startswith("arn:aws:bedrock:"):
        # arn:...:foundation-model/anthropic.claude-...   or .../inference-profile/...
        tail = model_id.rsplit("/", 1)[-1]
        return tail
    if model_id.startswith("us.") or model_id.startswith("eu.") or model_id.startswith("apac."):
        # cross-region inference profile prefix
        return model_id.split(".", 1)[1]
    return model_id


@dataclass(frozen=True)
class CostEntry:
    timestamp: datetime
    model_id: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    cache_hit: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "model_id": self.model_id,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cost_usd": self.cost_usd,
            "cache_hit": self.cache_hit,
            "metadata": self.metadata,
        }


class CostLedger:
    """Accumulates per-call cost entries.

        ledger = CostLedger()
        client = BedrockClient(..., cost_ledger=ledger)
        # ... after some invokes:
        ledger.total_usd
        ledger.by_model       # {"anthropic.claude-sonnet-4-5": 0.0234, ...}
        ledger.entries        # list[CostEntry]
        ledger.to_dict()
        ledger.to_pandas()    # requires `pandas` extra
    """

    def __init__(
        self,
        pricing: dict[str, Pricing] | None = None,
        strict: bool = False,
    ) -> None:
        self._pricing = {**DEFAULT_PRICING, **(pricing or {})}
        self.strict = strict
        self._entries: list[CostEntry] = []

    def record(
        self,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> CostEntry:
        cost = self.compute_cost(
            model_id, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens
        )
        entry = CostEntry(
            timestamp=datetime.now(timezone.utc),
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            cost_usd=cost,
            cache_hit=cache_read_tokens > 0,
            metadata=metadata or {},
        )
        self._entries.append(entry)
        return entry

    def compute_cost(
        self,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        pricing = self._lookup(model_id)
        if pricing is None:
            if self.strict:
                raise PricingNotFoundError(f"no pricing for {model_id!r}")
            return 0.0
        return pricing.cost_for(
            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens
        )

    def _lookup(self, model_id: str) -> Pricing | None:
        if model_id in self._pricing:
            return self._pricing[model_id]
        normalized = _normalize_model_id(model_id)
        return self._pricing.get(normalized)

    @property
    def entries(self) -> list[CostEntry]:
        return list(self._entries)

    @property
    def total_usd(self) -> float:
        return sum(e.cost_usd for e in self._entries)

    @property
    def by_model(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for e in self._entries:
            out[e.model_id] = out.get(e.model_id, 0.0) + e.cost_usd
        return out

    def reset(self) -> None:
        self._entries.clear()

    def extend(self, entries: Iterable[CostEntry]) -> None:
        self._entries.extend(entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_usd": self.total_usd,
            "by_model": self.by_model,
            "n_entries": len(self._entries),
            "entries": [e.to_dict() for e in self._entries],
        }

    def to_pandas(self):
        import pandas as pd

        if not self._entries:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "model_id",
                    "input_tokens",
                    "output_tokens",
                    "cache_read_tokens",
                    "cache_write_tokens",
                    "cost_usd",
                    "cache_hit",
                ]
            )
        return pd.DataFrame([e.to_dict() for e in self._entries])
