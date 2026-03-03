"""Evaluation pipeline for benchmarking model performance."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from model_serving.models.base import BaseModelWrapper


@dataclass
class BenchmarkResult:
    """Result of running benchmark on a model."""

    model_name: str
    num_samples: int
    total_time_s: float
    avg_latency_ms: float
    throughput_samples_per_s: float
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def p50_latency_ms(self) -> float:
        sorted_latencies = sorted(self.latencies_ms)
        idx = len(sorted_latencies) // 2
        return sorted_latencies[idx] if sorted_latencies else 0.0

    @property
    def p99_latency_ms(self) -> float:
        sorted_latencies = sorted(self.latencies_ms)
        idx = int(len(sorted_latencies) * 0.99)
        return sorted_latencies[min(idx, len(sorted_latencies) - 1)] if sorted_latencies else 0.0

    def summary(self) -> str:
        return (
            f"Benchmark: {self.model_name}\n"
            f"  Samples: {self.num_samples}\n"
            f"  Total time: {self.total_time_s:.2f}s\n"
            f"  Avg latency: {self.avg_latency_ms:.1f}ms\n"
            f"  P50 latency: {self.p50_latency_ms:.1f}ms\n"
            f"  P99 latency: {self.p99_latency_ms:.1f}ms\n"
            f"  Throughput: {self.throughput_samples_per_s:.1f} samples/s"
        )


def benchmark(
    wrapper: BaseModelWrapper[Any, Any],
    inputs: list[Any],
    warmup_runs: int = 3,
) -> BenchmarkResult:
    """Run benchmark across a list of inputs, returning timing statistics."""
    for inp in inputs[:warmup_runs]:
        wrapper.predict(inp)

    latencies: list[float] = []
    start_total = time.perf_counter()
    for inp in inputs:
        _, latency = wrapper.predict_with_timing(inp)
        latencies.append(latency * 1000)
    total_time = time.perf_counter() - start_total

    return BenchmarkResult(
        model_name=wrapper.model_name,
        num_samples=len(inputs),
        total_time_s=total_time,
        avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        throughput_samples_per_s=len(inputs) / total_time if total_time > 0 else 0.0,
        latencies_ms=latencies,
    )
