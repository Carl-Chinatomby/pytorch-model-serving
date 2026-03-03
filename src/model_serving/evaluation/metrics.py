"""Accuracy and quality metrics for model evaluation."""

from __future__ import annotations


def top_k_accuracy(
    predictions: list[dict[str, float]],
    labels: list[str],
    k: int = 5,
) -> float:
    """Calculate top-K accuracy for classification predictions."""
    if not labels:
        return 0.0
    correct = 0
    for pred, label in zip(predictions, labels):
        top_classes = sorted(pred.keys(), key=lambda x: pred[x], reverse=True)[:k]
        if label in top_classes:
            correct += 1
    return correct / len(labels)
