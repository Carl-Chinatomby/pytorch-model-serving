"""ResNet50 image classification wrapper."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

from model_serving.models.base import BaseModelWrapper

DEFAULT_TOP_K = 5


class ResNetWrapper(BaseModelWrapper[Image.Image | str | Path, dict[str, float]]):
    """Wraps torchvision ResNet50 for image classification.

    Input: PIL Image, file path, or URL string
    Output: dict mapping class names to probabilities (top-K)
    """

    def __init__(
        self,
        model_name: str = "resnet50",
        device: str = "cpu",
        top_k: int = DEFAULT_TOP_K,
        weights: str = "IMAGENET1K_V2",
    ) -> None:
        self.top_k = top_k
        self.weights_name = weights
        self._categories: list[str] = []
        self._transform: transforms.Compose | None = None
        super().__init__(model_name=model_name, device=device)

    def load_model(self) -> torch.nn.Module:
        weights = models.ResNet50_Weights[self.weights_name]
        model = models.resnet50(weights=weights)
        self._categories = weights.meta["categories"]
        self._transform = weights.transforms()
        return model

    def preprocess(self, raw_input: Image.Image | str | Path) -> torch.Tensor:
        if isinstance(raw_input, (str, Path)):
            image = Image.open(raw_input).convert("RGB")
        else:
            image = raw_input.convert("RGB")
        assert self._transform is not None
        tensor: torch.Tensor = self._transform(image)
        return tensor.unsqueeze(0)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.model(tensor)

    def postprocess(self, output: torch.Tensor) -> dict[str, float]:
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top_probs, top_indices = torch.topk(probabilities, self.top_k)
        return {
            self._categories[idx.item()]: prob.item() for prob, idx in zip(top_probs, top_indices)
        }
