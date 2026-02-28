"""GPT-2 text generation wrapper."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_serving.models.base import BaseModelWrapper


@dataclass
class GenerationResult:
    """Structured result for text generation."""

    generated_text: str
    prompt: str
    num_tokens_generated: int


class GPT2Wrapper(BaseModelWrapper[str, GenerationResult]):
    """Wraps HuggingFace GPT-2 for text generation.

    Input: prompt string
    Output: GenerationResult with generated text
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        device: str = "cpu",
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_k: int = 50,
    ) -> None:
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k_sampling = top_k
        self.tokenizer: AutoTokenizer | None = None
        self._last_prompt: str = ""
        super().__init__(model_name=model_name, device=device)

    def load_model(self) -> torch.nn.Module:
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(self.model_name)
        return model

    def preprocess(self, raw_input: str) -> torch.Tensor:
        assert self.tokenizer is not None
        self._last_prompt = raw_input
        encoded = self.tokenizer(raw_input, return_tensors="pt")
        return encoded["input_ids"]

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        assert self.tokenizer is not None
        output_ids = self.model.generate(
            tensor,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k_sampling,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return output_ids

    def postprocess(self, output: torch.Tensor) -> GenerationResult:
        assert self.tokenizer is not None
        generated_text = self.tokenizer.decode(output[0], skip_special_tokens=True)
        prompt_tokens = self.tokenizer(self._last_prompt, return_tensors="pt")["input_ids"]
        num_generated = output.shape[1] - prompt_tokens.shape[1]
        return GenerationResult(
            generated_text=generated_text,
            prompt=self._last_prompt,
            num_tokens_generated=num_generated,
        )
