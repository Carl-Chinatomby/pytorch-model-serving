"""FastAPI inference server with Pydantic validation."""

from __future__ import annotations

import base64
import io
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import hydra
from fastapi import FastAPI, HTTPException
from omegaconf import DictConfig
from PIL import Image

from model_serving.configs import register_configs
from model_serving.models import registry
from model_serving.models.base import BaseModelWrapper
from model_serving.schemas.inference import (
    HealthResponse,
    ImageClassificationRequest,
    ImageClassificationResponse,
    TextClassificationRequest,
    TextClassificationResponse,
    TextGenerationRequest,
    TextGenerationResponse,
)

logger = logging.getLogger(__name__)


def create_app(wrapper: BaseModelWrapper, config: Any) -> FastAPI:  # type: ignore[type-arg]
    """Factory function to create FastAPI app with a loaded model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        logger.info(f"Model loaded: {wrapper}")
        yield
        logger.info("Shutting down")

    app = FastAPI(
        title="PyTorch Model Serving API",
        description="Inference API for PyTorch models",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            model_name=wrapper.model_name,
            model_type=config.model.name,
            device=str(wrapper.device),
        )

    @app.post("/predict/image", response_model=ImageClassificationResponse)
    async def predict_image(
        request: ImageClassificationRequest,
    ) -> ImageClassificationResponse:
        if config.model.name != "resnet":
            raise HTTPException(400, "Image classification requires model=resnet")
        image_bytes = base64.b64decode(request.image_base64)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        result, latency = wrapper.predict_with_timing(image)
        return ImageClassificationResponse(
            predictions=result,
            latency_ms=latency * 1000,
            model_name=wrapper.model_name,
        )

    @app.post("/predict/text", response_model=TextClassificationResponse)
    async def predict_text(
        request: TextClassificationRequest,
    ) -> TextClassificationResponse:
        if config.model.name != "bert":
            raise HTTPException(400, "Text classification requires model=bert")
        result, latency = wrapper.predict_with_timing(request.text)
        return TextClassificationResponse(
            predictions=result,
            latency_ms=latency * 1000,
            model_name=wrapper.model_name,
        )

    @app.post("/generate", response_model=TextGenerationResponse)
    async def generate_text(request: TextGenerationRequest) -> TextGenerationResponse:
        if config.model.name != "gpt2":
            raise HTTPException(400, "Text generation requires model=gpt2")
        wrapper.max_new_tokens = request.max_new_tokens
        wrapper.temperature = request.temperature
        result, latency = wrapper.predict_with_timing(request.prompt)
        return TextGenerationResponse(
            generated_text=result.generated_text,
            prompt=result.prompt,
            num_tokens_generated=result.num_tokens_generated,
            latency_ms=latency * 1000,
            model_name=wrapper.model_name,
        )

    return app


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    import uvicorn

    wrapper = registry.create(
        cfg.model.name,
        model_name=cfg.model.model_name,
        device=cfg.model.device,
        **cfg.model.params,
    )
    app = create_app(wrapper, cfg)
    uvicorn.run(app, host=cfg.serving.host, port=cfg.serving.port, workers=cfg.serving.workers)


if __name__ == "__main__":
    register_configs()
    main()
