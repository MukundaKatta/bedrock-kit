import pytest
from pydantic import BaseModel

from bedrock_kit import JsonParseError, JsonSchema
from bedrock_kit.schema import _light_repair, parse_json


class Answer(BaseModel):
    text: str
    confidence: float


def test_parse_clean_json():
    s = JsonSchema(Answer)
    parsed = s.parse('{"text": "hello", "confidence": 0.9}')
    assert parsed.text == "hello"
    assert parsed.confidence == 0.9


def test_parse_strips_markdown_fences():
    s = JsonSchema(Answer)
    parsed = s.parse('```json\n{"text": "hi", "confidence": 0.5}\n```')
    assert parsed.text == "hi"


def test_parse_fixes_trailing_comma():
    s = JsonSchema(Answer)
    parsed = s.parse('{"text": "hi", "confidence": 0.5,}')
    assert parsed.confidence == 0.5


def test_parse_extracts_first_json_object_from_prose():
    s = JsonSchema(Answer)
    parsed = s.parse('Here you go: {"text": "ok", "confidence": 1.0} let me know!')
    assert parsed.text == "ok"


def test_parse_raises_on_invalid_with_repair_off():
    s = JsonSchema(Answer, repair=False)
    with pytest.raises(JsonParseError):
        s.parse("not even json")


def test_parse_raises_on_validation_failure():
    s = JsonSchema(Answer)
    with pytest.raises(JsonParseError):
        s.parse('{"text": "hi"}')  # missing confidence


def test_parse_json_helper_repair():
    out = parse_json('```json\n{"a": 1,}\n```', repair=True)
    assert out == {"a": 1}


def test_parse_json_helper_no_repair_raises():
    import json

    with pytest.raises(json.JSONDecodeError):
        parse_json('{"a": 1,}', repair=False)


def test_light_repair_idempotent_on_clean_json():
    assert _light_repair('{"x": 1}') == '{"x": 1}'


def test_light_repair_handles_array_with_trailing_comma():
    assert _light_repair("[1, 2, 3,]") == "[1, 2, 3]"


def test_repair_prompt_mentions_schema_name():
    s = JsonSchema(Answer)
    prompt = s.repair_prompt("oops", ValueError("not valid"))
    assert "Answer" in prompt
    assert "oops" in prompt


def test_dataclass_works_too():
    from dataclasses import dataclass

    @dataclass
    class Plain:
        x: int
        y: str

    s = JsonSchema(Plain)
    out = s.parse('{"x": 5, "y": "hi"}')
    assert out.x == 5
    assert out.y == "hi"
