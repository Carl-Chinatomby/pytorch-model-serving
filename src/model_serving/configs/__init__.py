"""Structured Hydra configs with type safety via dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hydra.core.config_store import ConfigStore


@dataclass
class ModelConfig:
    name: str = "resnet"
    model_name: str = "resnet50"
    device: str = "cpu"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ServingConfig:
    mode: str = "gradio"
    host: str = "127.0.0.1"
    port: int = 7860
    share: bool = False
    workers: int = 1


@dataclass
class EnvironmentConfig:
    name: str = "local"
    log_level: str = "INFO"
    cache_dir: str = "~/.cache/pytorch-model-serving"
    enable_profiling: bool = False


@dataclass
class ProfilingConfig:
    enabled: bool = False
    log_shapes: bool = True
    log_dtypes: bool = False
    target_layers: list[str] = field(default_factory=list)
    use_torch_profiler: bool = False


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)


def register_configs() -> None:
    """Register all structured configs with Hydra ConfigStore."""
    cs = ConfigStore.instance()
    cs.store(name="config", node=AppConfig)
    cs.store(
        group="model",
        name="resnet",
        node=ModelConfig(
            name="resnet",
            model_name="resnet50",
            params={"top_k": 5, "weights": "IMAGENET1K_V2"},
        ),
    )
    cs.store(
        group="model",
        name="bert",
        node=ModelConfig(
            name="bert",
            model_name="nlptown/bert-base-multilingual-uncased-sentiment",
            params={"max_length": 512},
        ),
    )
    cs.store(
        group="model",
        name="gpt2",
        node=ModelConfig(
            name="gpt2",
            model_name="gpt2",
            params={"max_new_tokens": 100, "temperature": 0.7, "top_k": 50},
        ),
    )
    cs.store(group="serving", name="gradio", node=ServingConfig(mode="gradio", port=7860))
    cs.store(
        group="serving",
        name="api",
        node=ServingConfig(mode="api", host="0.0.0.0", port=8000),
    )
    cs.store(group="environment", name="local", node=EnvironmentConfig(name="local"))
    cs.store(
        group="environment",
        name="production",
        node=EnvironmentConfig(
            name="production",
            log_level="WARNING",
            cache_dir="/opt/models/cache",
            enable_profiling=False,
        ),
    )
