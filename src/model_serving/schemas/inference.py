"""Pydantic schemas for API request/response validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: Literal["healthy"] = "healthy"
    model_name: str
    model_type: str
    device: str


class ImageClassificationRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image data")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top predictions")


class ImageClassificationResponse(BaseModel):
    predictions: dict[str, float]
    latency_ms: float
    model_name: str


class TextClassificationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text must not be blank")
        return v


class TextClassificationResponse(BaseModel):
    predictions: dict[str, float]
    latency_ms: float
    model_name: str


class TextGenerationRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=100, ge=1, le=500)
    temperature: float = Field(default=0.7, ge=0.1, le=2.0)


class TextGenerationResponse(BaseModel):
    generated_text: str
    prompt: str
    num_tokens_generated: int
    latency_ms: float
    model_name: str
