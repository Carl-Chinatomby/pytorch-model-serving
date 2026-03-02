"""Gradio UI for interactive model demos."""

from __future__ import annotations

import logging
from typing import Any

import gradio as gr
import hydra
from omegaconf import DictConfig

from model_serving.configs import register_configs
from model_serving.models import registry
from model_serving.models.base import BaseModelWrapper

logger = logging.getLogger(__name__)


def build_resnet_interface(wrapper: BaseModelWrapper) -> gr.Blocks:  # type: ignore[type-arg]
    """Build Gradio Blocks for image classification."""
    with gr.Blocks(title="Image Classification - ResNet50") as demo:
        gr.Markdown("# Image Classification with ResNet50")
        gr.Markdown("Upload an image to classify it using ResNet50 (ImageNet classes).")
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Upload Image")
                classify_btn = gr.Button("Classify", variant="primary")
            with gr.Column():
                label_output = gr.Label(num_top_classes=5, label="Predictions")
                latency_output = gr.Number(label="Latency (ms)", precision=1)

        def classify(image: Any) -> tuple[dict[str, float], float]:
            if image is None:
                return {}, 0.0
            result, latency = wrapper.predict_with_timing(image)
            return result, round(latency * 1000, 1)

        classify_btn.click(
            fn=classify,
            inputs=[image_input],
            outputs=[label_output, latency_output],
        )
    return demo


def build_bert_interface(wrapper: BaseModelWrapper) -> gr.Blocks:  # type: ignore[type-arg]
    """Build Gradio Blocks for text classification."""
    with gr.Blocks(title="Text Classification - BERT") as demo:
        gr.Markdown("# Sentiment Classification with BERT")
        gr.Markdown("Enter text to classify sentiment (1-5 stars).")
        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(
                    lines=4, placeholder="Enter text here...", label="Input Text"
                )
                classify_btn = gr.Button("Classify", variant="primary")
            with gr.Column():
                label_output = gr.Label(num_top_classes=5, label="Sentiment Scores")
                latency_output = gr.Number(label="Latency (ms)", precision=1)

        def classify(text: str) -> tuple[dict[str, float], float]:
            if not text or not text.strip():
                return {}, 0.0
            result, latency = wrapper.predict_with_timing(text)
            return result, round(latency * 1000, 1)

        classify_btn.click(
            fn=classify,
            inputs=[text_input],
            outputs=[label_output, latency_output],
        )
    return demo


def build_gpt2_interface(wrapper: BaseModelWrapper) -> gr.Blocks:  # type: ignore[type-arg]
    """Build Gradio Blocks for text generation."""
    with gr.Blocks(title="Text Generation - GPT-2") as demo:
        gr.Markdown("# Text Generation with GPT-2")
        gr.Markdown("Enter a prompt and generate text continuations.")
        with gr.Row():
            with gr.Column():
                prompt_input = gr.Textbox(
                    lines=3, placeholder="Once upon a time...", label="Prompt"
                )
                with gr.Row():
                    max_tokens_slider = gr.Slider(
                        minimum=10,
                        maximum=300,
                        value=100,
                        step=10,
                        label="Max New Tokens",
                    )
                    temp_slider = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        value=0.7,
                        step=0.1,
                        label="Temperature",
                    )
                generate_btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                text_output = gr.Textbox(lines=8, label="Generated Text")
                with gr.Row():
                    tokens_output = gr.Number(label="Tokens Generated")
                    latency_output = gr.Number(label="Latency (ms)", precision=1)

        def generate(prompt: str, max_tokens: float, temperature: float) -> tuple[str, int, float]:
            if not prompt or not prompt.strip():
                return "", 0, 0.0
            wrapper.max_new_tokens = int(max_tokens)
            wrapper.temperature = temperature
            result, latency = wrapper.predict_with_timing(prompt)
            return (
                result.generated_text,
                result.num_tokens_generated,
                round(latency * 1000, 1),
            )

        generate_btn.click(
            fn=generate,
            inputs=[prompt_input, max_tokens_slider, temp_slider],
            outputs=[text_output, tokens_output, latency_output],
        )
    return demo


INTERFACE_BUILDERS: dict[str, Any] = {
    "resnet": build_resnet_interface,
    "bert": build_bert_interface,
    "gpt2": build_gpt2_interface,
}


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    wrapper = registry.create(
        cfg.model.name,
        model_name=cfg.model.model_name,
        device=cfg.model.device,
        **cfg.model.params,
    )
    builder = INTERFACE_BUILDERS.get(cfg.model.name)
    if builder is None:
        raise ValueError(f"No Gradio interface for model '{cfg.model.name}'")

    demo = builder(wrapper)
    demo.launch(
        server_name=cfg.serving.host,
        server_port=cfg.serving.port,
        share=cfg.serving.share,
    )


if __name__ == "__main__":
    register_configs()
    main()
