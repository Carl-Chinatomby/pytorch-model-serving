"""Model wrappers and registry. Importing this module registers all built-in models."""

from model_serving.models.base import BaseModelWrapper
from model_serving.models.bert import BertWrapper
from model_serving.models.gpt2 import GPT2Wrapper
from model_serving.models.registry import ModelRegistry, registry
from model_serving.models.resnet import ResNetWrapper

registry.register("resnet")(ResNetWrapper)
registry.register("bert")(BertWrapper)
registry.register("gpt2")(GPT2Wrapper)

__all__ = [
    "BaseModelWrapper",
    "BertWrapper",
    "GPT2Wrapper",
    "ModelRegistry",
    "ResNetWrapper",
    "registry",
]
