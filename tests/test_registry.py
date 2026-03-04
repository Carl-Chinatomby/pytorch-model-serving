"""Registry pattern tests."""

from __future__ import annotations

import pytest

from model_serving.models.base import BaseModelWrapper
from model_serving.models.registry import ModelRegistry


class TestModelRegistry:
    def test_fresh_registry_is_empty(self) -> None:
        reg = ModelRegistry()
        assert reg.list_models() == []

    def test_register_and_list(self) -> None:
        reg = ModelRegistry()

        @reg.register("test_model")
        class TestModel(BaseModelWrapper):  # type: ignore[type-arg]
            def load_model(self):  # type: ignore[override]
                import torch

                return torch.nn.Identity()

            def preprocess(self, raw_input):  # type: ignore[override]
                return raw_input

            def forward(self, tensor):  # type: ignore[override]
                return tensor

            def postprocess(self, output):  # type: ignore[override]
                return output

        assert "test_model" in reg
        assert reg.list_models() == ["test_model"]

    def test_create_unknown_raises(self) -> None:
        reg = ModelRegistry()
        with pytest.raises(KeyError, match="not registered"):
            reg.create("nonexistent")

    def test_duplicate_registration_raises(self) -> None:
        reg = ModelRegistry()

        @reg.register("dup")
        class Model1(BaseModelWrapper):  # type: ignore[type-arg]
            def load_model(self):  # type: ignore[override]
                import torch

                return torch.nn.Identity()

            def preprocess(self, raw_input):  # type: ignore[override]
                return raw_input

            def forward(self, tensor):  # type: ignore[override]
                return tensor

            def postprocess(self, output):  # type: ignore[override]
                return output

        with pytest.raises(ValueError, match="already registered"):

            @reg.register("dup")
            class Model2(BaseModelWrapper):  # type: ignore[type-arg]
                def load_model(self):  # type: ignore[override]
                    import torch

                    return torch.nn.Identity()

                def preprocess(self, raw_input):  # type: ignore[override]
                    return raw_input

                def forward(self, tensor):  # type: ignore[override]
                    return tensor

                def postprocess(self, output):  # type: ignore[override]
                    return output

    def test_contains(self) -> None:
        reg = ModelRegistry()
        assert "foo" not in reg

    def test_global_registry_has_builtins(self) -> None:
        from model_serving.models import registry

        models = registry.list_models()
        assert "resnet" in models
        assert "bert" in models
        assert "gpt2" in models
