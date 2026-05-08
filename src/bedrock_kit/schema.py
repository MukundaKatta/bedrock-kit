"""JsonSchema - parse + validate + repair JSON output from Bedrock.

Models still emit invalid JSON sometimes: trailing commas, smart quotes,
markdown fences around the JSON. We do three passes before giving up:

  1. json.loads on the raw text
  2. lightweight repair: strip ```json fences, strip leading/trailing prose,
     trim trailing comma before } or ]
  3. ask the LLM again with the parse error as context (if `repair=True`
     and a retry callback is provided)

Each pass is opt-in. The retry-with-LLM step requires the caller to wire it
in via BedrockClient.invoke; standalone JsonSchema only does passes 1 and 2.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Generic, TypeVar

from bedrock_kit.exceptions import JsonParseError

T = TypeVar("T")


_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?|\n?```\s*$", re.MULTILINE)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", text).strip()


def _extract_first_json_object(text: str) -> str:
    """Find the first balanced {...} or [...] in the text. Useful when the model
    wraps JSON in prose like 'Here you go: { ... } let me know if...'."""
    if not text:
        return text
    open_chars = {"{": "}", "[": "]"}
    for i, ch in enumerate(text):
        if ch in open_chars:
            close = open_chars[ch]
            depth = 0
            in_str = False
            escape = False
            for j in range(i, len(text)):
                c = text[j]
                if escape:
                    escape = False
                    continue
                if c == "\\":
                    escape = True
                    continue
                if c == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if c == ch:
                    depth += 1
                elif c == close:
                    depth -= 1
                    if depth == 0:
                        return text[i : j + 1]
            break
    return text


def _light_repair(text: str) -> str:
    text = _strip_fences(text)
    text = _extract_first_json_object(text)
    text = _TRAILING_COMMA_RE.sub(r"\1", text)
    return text.strip()


def parse_json(text: str, *, repair: bool = True) -> Any:
    """Parse JSON from `text`. With repair=True, try a light repair pass on failure."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        if not repair:
            raise
        repaired = _light_repair(text)
        return json.loads(repaired)


class JsonSchema(Generic[T]):
    """Validate-and-repair wrapper around a pydantic model.

        from pydantic import BaseModel

        class Answer(BaseModel):
            text: str
            confidence: float

        schema = JsonSchema(Answer, repair=True, max_repair_attempts=2)
        parsed: Answer = schema.parse(response_text)

    `max_repair_attempts` is for the LLM-retry path used by BedrockClient.invoke.
    Standalone .parse() does the JSON repair pass once; if you want the LLM
    retry behavior, pass the schema to client.invoke(..., response_schema=schema).
    """

    def __init__(
        self,
        model: type,
        *,
        repair: bool = True,
        max_repair_attempts: int = 2,
        validator: Callable[[Any], T] | None = None,
    ) -> None:
        self.model = model
        self.repair = repair
        self.max_repair_attempts = max_repair_attempts
        self._validator = validator or self._default_validator(model)

    @staticmethod
    def _default_validator(model: type) -> Callable[[Any], Any]:
        # pydantic v2: model.model_validate
        if hasattr(model, "model_validate"):
            return model.model_validate  # type: ignore[no-any-return]
        # dataclass-style or callable
        return lambda obj: model(**obj) if isinstance(obj, dict) else model(obj)

    def parse(self, text: str) -> T:
        """Parse one response. Does NOT call the LLM again - that's BedrockClient's job."""
        attempts = 0
        last_err: Exception | None = None
        candidates = [text]
        if self.repair:
            candidates.append(_light_repair(text))
        for candidate in candidates:
            attempts += 1
            try:
                obj = json.loads(candidate)
                return self._validator(obj)
            except Exception as e:  # noqa: BLE001 - we collect and re-raise
                last_err = e
                continue
        raise JsonParseError(
            f"could not parse response into {self.model.__name__}: {last_err}",
            raw_text=text,
            attempts=attempts,
        )

    def repair_prompt(self, raw: str, error: Exception) -> str:
        """Build a follow-up prompt for the LLM to fix its output."""
        return (
            "Your previous response could not be parsed as valid JSON for the "
            f"{self.model.__name__} schema. The error was:\n\n{error}\n\n"
            f"Your previous output was:\n\n{raw}\n\n"
            "Return ONLY a valid JSON object that matches the schema. No prose, "
            "no markdown fences."
        )
