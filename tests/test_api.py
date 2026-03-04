"""FastAPI endpoint tests with mock model wrappers."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from fastapi.testclient import TestClient
from PIL import Image

from model_serving.models.base import BaseModelWrapper
from model_serving.serving.api import create_app


class MockResNetWrapper(BaseModelWrapper[Any, dict[str, float]]):
    def load_model(self) -> torch.nn.Module:
        return torch.nn.Identity()

    def preprocess(self, raw_input: Any) -> torch.Tensor:
        return torch.zeros(1, 3, 224, 224)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.randn(1, 1000)

    def postprocess(self, output: torch.Tensor) -> dict[str, float]:
        return {"cat": 0.9, "dog": 0.1}


@dataclass
class MockGenerationResult:
    generated_text: str = "The future is bright"
    prompt: str = "The future"
    num_tokens_generated: int = 3


class MockGPT2Wrapper(BaseModelWrapper[Any, MockGenerationResult]):
    max_new_tokens: int = 100
    temperature: float = 0.7

    def load_model(self) -> torch.nn.Module:
        return torch.nn.Identity()

    def preprocess(self, raw_input: Any) -> torch.Tensor:
        return torch.zeros(1, 10)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1, 13)

    def postprocess(self, output: torch.Tensor) -> MockGenerationResult:
        return MockGenerationResult()


def make_config(model_name: str = "resnet") -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(name=model_name),
        serving=SimpleNamespace(host="127.0.0.1", port=8000, workers=1),
    )


def make_test_image_b64() -> str:
    img = Image.new("RGB", (100, 100), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class TestHealthEndpoint:
    def test_health_returns_200(self) -> None:
        wrapper = MockResNetWrapper(model_name="resnet50")
        config = make_config("resnet")
        app = create_app(wrapper, config)
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_name"] == "resnet50"
        assert data["model_type"] == "resnet"


class TestImageEndpoint:
    def test_predict_image_valid(self) -> None:
        wrapper = MockResNetWrapper(model_name="resnet50")
        config = make_config("resnet")
        app = create_app(wrapper, config)
        client = TestClient(app)
        resp = client.post("/predict/image", json={"image_base64": make_test_image_b64()})
        assert resp.status_code == 200
        data = resp.json()
        assert "cat" in data["predictions"]

    def test_predict_image_wrong_model(self) -> None:
        wrapper = MockResNetWrapper(model_name="resnet50")
        config = make_config("bert")
        app = create_app(wrapper, config)
        client = TestClient(app)
        resp = client.post("/predict/image", json={"image_base64": make_test_image_b64()})
        assert resp.status_code == 400


class TestTextEndpoint:
    def test_predict_text_wrong_model(self) -> None:
        wrapper = MockResNetWrapper(model_name="resnet50")
        config = make_config("resnet")
        app = create_app(wrapper, config)
        client = TestClient(app)
        resp = client.post("/predict/text", json={"text": "great product"})
        assert resp.status_code == 400

    def test_predict_text_empty_rejected(self) -> None:
        wrapper = MockResNetWrapper(model_name="resnet50")
        config = make_config("bert")
        app = create_app(wrapper, config)
        client = TestClient(app)
        resp = client.post("/predict/text", json={"text": ""})
        assert resp.status_code == 422


class TestGenerateEndpoint:
    def test_generate_text_valid(self) -> None:
        wrapper = MockGPT2Wrapper(model_name="gpt2")
        config = make_config("gpt2")
        app = create_app(wrapper, config)
        client = TestClient(app)
        resp = client.post("/generate", json={"prompt": "Hello world"})
        assert resp.status_code == 200
        data = resp.json()
        assert "generated_text" in data

    def test_generate_wrong_model(self) -> None:
        wrapper = MockResNetWrapper(model_name="resnet50")
        config = make_config("resnet")
        app = create_app(wrapper, config)
        client = TestClient(app)
        resp = client.post("/generate", json={"prompt": "Hello"})
        assert resp.status_code == 400
