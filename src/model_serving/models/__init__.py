"""Model wrappers and registry. Importing this module registers all built-in models."""

from model_serving.models.base import BaseModelWrapper
from model_serving.models.registry import ModelRegistry, registry
from model_serving.models.resnet import ResNetWrapper

registry.register("resnet")(ResNetWrapper)

__all__ = [
    "BaseModelWrapper",
    "ModelRegistry",
    "ResNetWrapper",
    "registry",
]
