"""Model registry for discovering and instantiating model wrappers."""

from __future__ import annotations

from typing import Any

from model_serving.models.base import BaseModelWrapper


class ModelRegistry:
    """Registry mapping model type names to wrapper classes."""

    def __init__(self) -> None:
        self._registry: dict[str, type[BaseModelWrapper]] = {}  # type: ignore[type-arg]

    def register(self, name: str) -> Any:
        """Decorator to register a model wrapper class."""

        def decorator(cls: type[BaseModelWrapper]) -> type[BaseModelWrapper]:  # type: ignore[type-arg]
            if name in self._registry:
                raise ValueError(f"Model '{name}' already registered")
            if not issubclass(cls, BaseModelWrapper):
                raise TypeError(f"{cls} must be a subclass of BaseModelWrapper")
            self._registry[name] = cls
            return cls

        return decorator

    def create(self, name: str, **kwargs: Any) -> BaseModelWrapper:  # type: ignore[type-arg]
        """Instantiate a registered model wrapper by name."""
        if name not in self._registry:
            raise KeyError(
                f"Model '{name}' not registered. Available: {list(self._registry.keys())}"
            )
        cls = self._registry[name]
        return cls(**kwargs)

    def list_models(self) -> list[str]:
        """Return all registered model names."""
        return sorted(self._registry.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._registry


# Global registry instance
registry = ModelRegistry()
