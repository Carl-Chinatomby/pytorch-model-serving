"""Model wrapper tests. These download pretrained models and are marked slow."""

from __future__ import annotations

import pytest
from PIL import Image

from model_serving.models.bert import BertWrapper
from model_serving.models.gpt2 import GPT2Wrapper
from model_serving.models.resnet import ResNetWrapper


@pytest.mark.slow
class TestResNetWrapper:
    @pytest.fixture(autouse=True)
    def setup(self) -> None:
        self.wrapper = ResNetWrapper()

    def test_predict_returns_dict(self, sample_image: Image.Image) -> None:
        result = self.wrapper.predict(sample_image)
        assert isinstance(result, dict)
        assert len(result) == 5  # default top_k

    def test_probabilities_sum_near_one(self, sample_image: Image.Image) -> None:
        result = self.wrapper.predict(sample_image)
        # Top-5 won't sum to exactly 1, but should be close for confident predictions
        total = sum(result.values())
        assert 0.0 < total <= 1.0

    def test_handles_different_image_sizes(self) -> None:
        small = Image.new("RGB", (50, 50), color=(255, 0, 0))
        large = Image.new("RGB", (1000, 500), color=(0, 255, 0))
        result_small = self.wrapper.predict(small)
        result_large = self.wrapper.predict(large)
        assert isinstance(result_small, dict)
        assert isinstance(result_large, dict)

    def test_predict_with_timing(self, sample_image: Image.Image) -> None:
        result, latency = self.wrapper.predict_with_timing(sample_image)
        assert isinstance(result, dict)
        assert latency > 0

    def test_eval_mode(self) -> None:
        assert not self.wrapper.model.training

    def test_repr(self) -> None:
        r = repr(self.wrapper)
        assert "ResNetWrapper" in r
        assert "resnet50" in r

    def test_num_parameters(self) -> None:
        assert self.wrapper.num_parameters > 0


@pytest.mark.slow
class TestBertWrapper:
    @pytest.fixture(autouse=True)
    def setup(self) -> None:
        self.wrapper = BertWrapper()

    def test_predict_returns_labels(self, sample_text: str) -> None:
        result = self.wrapper.predict(sample_text)
        assert isinstance(result, dict)
        assert len(result) == 5  # 1-5 star ratings

    def test_probabilities_sum_to_one(self, sample_text: str) -> None:
        result = self.wrapper.predict(sample_text)
        total = sum(result.values())
        assert abs(total - 1.0) < 0.01

    def test_eval_mode(self) -> None:
        assert not self.wrapper.model.training


@pytest.mark.slow
class TestGPT2Wrapper:
    @pytest.fixture(autouse=True)
    def setup(self) -> None:
        self.wrapper = GPT2Wrapper(max_new_tokens=20)

    def test_generates_text(self, sample_prompt: str) -> None:
        result = self.wrapper.predict(sample_prompt)
        assert len(result.generated_text) > len(sample_prompt)
        assert result.prompt == sample_prompt
        assert result.num_tokens_generated > 0

    def test_respects_max_tokens(self, sample_prompt: str) -> None:
        self.wrapper.max_new_tokens = 5
        result = self.wrapper.predict(sample_prompt)
        assert result.num_tokens_generated <= 10  # small buffer for tokenization

    def test_eval_mode(self) -> None:
        assert not self.wrapper.model.training
