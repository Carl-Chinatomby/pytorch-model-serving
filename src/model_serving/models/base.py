"""Base model wrapper providing a unified interface for all model types."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import torch
from torch import nn

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class BaseModelWrapper(ABC, Generic[InputT, OutputT]):
    """Abstract base class for all model wrappers.

    Provides a consistent interface for loading pretrained models, running
    inference with pre/post processing, and registering forward hooks for
    debugging and profiling.

    Subclasses must implement: load_model, preprocess, forward, postprocess.
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = torch.device(device)
        self.model: nn.Module = self.load_model()
        self.model.to(self.device)
        self.model.eval()
        self._hooks: list[Any] = []

    @abstractmethod
    def load_model(self) -> nn.Module:
        """Load and return the pretrained model."""
        ...

    @abstractmethod
    def preprocess(self, raw_input: InputT) -> torch.Tensor:
        """Convert raw input to model-ready tensor."""
        ...

    @abstractmethod
    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """Run the model forward pass."""
        ...

    @abstractmethod
    def postprocess(self, output: torch.Tensor) -> OutputT:
        """Convert raw model output to human-readable result."""
        ...

    def predict(self, raw_input: InputT) -> OutputT:
        """Full inference pipeline: preprocess -> forward -> postprocess."""
        tensor = self.preprocess(raw_input)
        tensor = tensor.to(self.device)
        with torch.no_grad():
            output = self.forward(tensor)
        return self.postprocess(output)

    def predict_with_timing(self, raw_input: InputT) -> tuple[OutputT, float]:
        """Predict and return (result, latency_seconds)."""
        start = time.perf_counter()
        result = self.predict(raw_input)
        elapsed = time.perf_counter() - start
        return result, elapsed

    def register_hook(self, layer_name: str, hook_fn: Any) -> None:
        """Register a forward hook on a named layer."""
        modules = dict(self.model.named_modules())
        layer = modules.get(layer_name)
        if layer is None:
            available = [n for n, _ in self.model.named_modules() if n]
            raise ValueError(f"Layer '{layer_name}' not found. Available: {available[:10]}...")
        handle = layer.register_forward_hook(hook_fn)
        self._hooks.append(handle)

    def remove_all_hooks(self) -> None:
        """Remove all registered forward hooks."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    @property
    def num_parameters(self) -> int:
        """Total number of model parameters."""
        return sum(p.numel() for p in self.model.parameters())

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model_name='{self.model_name}', "
            f"device='{self.device}', "
            f"params={self.num_parameters:,})"
        )
