"""BERT text classification wrapper."""

from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from model_serving.models.base import BaseModelWrapper


class BertWrapper(BaseModelWrapper[str, dict[str, float]]):
    """Wraps HuggingFace BERT for sentiment/text classification.

    Input: raw text string
    Output: dict mapping label names to probabilities
    """

    def __init__(
        self,
        model_name: str = "nlptown/bert-base-multilingual-uncased-sentiment",
        device: str = "cpu",
        max_length: int = 512,
    ) -> None:
        self.max_length = max_length
        self.tokenizer: AutoTokenizer | None = None
        self._last_attention_mask: torch.Tensor | None = None
        super().__init__(model_name=model_name, device=device)

    def load_model(self) -> torch.nn.Module:
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        return model

    def preprocess(self, raw_input: str) -> torch.Tensor:
        assert self.tokenizer is not None
        encoded = self.tokenizer(
            raw_input,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        )
        self._last_attention_mask = encoded["attention_mask"]
        return encoded["input_ids"]

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        assert self._last_attention_mask is not None
        attention_mask = self._last_attention_mask.to(self.device)
        outputs = self.model(input_ids=tensor, attention_mask=attention_mask)
        return outputs.logits

    def postprocess(self, output: torch.Tensor) -> dict[str, float]:
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        id2label = self.model.config.id2label
        return {id2label[i]: prob.item() for i, prob in enumerate(probabilities)}
