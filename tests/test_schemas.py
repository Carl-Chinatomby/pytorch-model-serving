"""Pydantic schema validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from model_serving.schemas.inference import (
    ImageClassificationRequest,
    TextClassificationRequest,
    TextClassificationResponse,
    TextGenerationRequest,
)


class TestTextClassificationRequest:
    def test_valid_text(self) -> None:
        req = TextClassificationRequest(text="Hello world")
        assert req.text == "Hello world"

    def test_rejects_empty_string(self) -> None:
        with pytest.raises(ValidationError):
            TextClassificationRequest(text="")

    def test_rejects_blank_whitespace(self) -> None:
        with pytest.raises(ValidationError):
            TextClassificationRequest(text="   ")

    def test_rejects_too_long(self) -> None:
        with pytest.raises(ValidationError):
            TextClassificationRequest(text="x" * 5001)


class TestTextGenerationRequest:
    def test_defaults(self) -> None:
        req = TextGenerationRequest(prompt="Hello")
        assert req.max_new_tokens == 100
        assert req.temperature == 0.7

    def test_rejects_low_temperature(self) -> None:
        with pytest.raises(ValidationError):
            TextGenerationRequest(prompt="Hello", temperature=0.0)

    def test_rejects_high_temperature(self) -> None:
        with pytest.raises(ValidationError):
            TextGenerationRequest(prompt="Hello", temperature=3.0)

    def test_rejects_negative_tokens(self) -> None:
        with pytest.raises(ValidationError):
            TextGenerationRequest(prompt="Hello", max_new_tokens=0)

    def test_rejects_too_many_tokens(self) -> None:
        with pytest.raises(ValidationError):
            TextGenerationRequest(prompt="Hello", max_new_tokens=501)


class TestImageClassificationRequest:
    def test_valid_request(self) -> None:
        req = ImageClassificationRequest(image_base64="abc123", top_k=3)
        assert req.top_k == 3

    def test_default_top_k(self) -> None:
        req = ImageClassificationRequest(image_base64="abc123")
        assert req.top_k == 5

    def test_rejects_invalid_top_k(self) -> None:
        with pytest.raises(ValidationError):
            ImageClassificationRequest(image_base64="abc123", top_k=0)


class TestResponseSerialization:
    def test_classification_response(self) -> None:
        resp = TextClassificationResponse(
            predictions={"positive": 0.9, "negative": 0.1},
            latency_ms=42.5,
            model_name="bert",
        )
        data = resp.model_dump()
        assert data["predictions"]["positive"] == 0.9
        assert data["latency_ms"] == 42.5
