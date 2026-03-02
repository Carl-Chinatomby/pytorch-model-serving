"""Forward hooks for debugging, shape logging, and performance profiling."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)


@dataclass
class LayerInfo:
    """Captured information about a single layer's forward pass."""

    layer_name: str
    layer_type: str
    input_shapes: list[tuple[int, ...]]
    output_shape: tuple[int, ...]
    output_dtype: torch.dtype
    num_parameters: int


@dataclass
class ProfilingResult:
    """Aggregated profiling data from a model forward pass."""

    layer_infos: list[LayerInfo] = field(default_factory=list)
    total_parameters: int = 0
    profiler_table: str | None = None

    def summary(self) -> str:
        lines = [f"{'Layer':<40} {'Type':<20} {'Output Shape':<25} {'Params':>10}"]
        lines.append("-" * 95)
        for info in self.layer_infos:
            lines.append(
                f"{info.layer_name:<40} "
                f"{info.layer_type:<20} "
                f"{str(info.output_shape):<25} "
                f"{info.num_parameters:>10,}"
            )
        lines.append("-" * 95)
        lines.append(f"{'Total parameters':>60} {self.total_parameters:>10,}")
        return "\n".join(lines)


def make_shape_logger(
    layer_name: str,
    results: list[LayerInfo],
    log_dtypes: bool = False,
) -> Any:
    """Create a forward hook function that logs tensor shapes."""

    def hook_fn(module: nn.Module, input: Any, output: Any) -> None:
        if isinstance(output, tuple) and len(output) > 0:
            first = output[0]
            out_shape = tuple(first.shape) if isinstance(first, torch.Tensor) else ()
            out_dtype = first.dtype if isinstance(first, torch.Tensor) else torch.float32
        elif isinstance(output, torch.Tensor):
            out_shape = tuple(output.shape)
            out_dtype = output.dtype
        else:
            out_shape = ()
            out_dtype = torch.float32

        input_shapes = []
        for inp in input:
            if isinstance(inp, torch.Tensor):
                input_shapes.append(tuple(inp.shape))

        info = LayerInfo(
            layer_name=layer_name,
            layer_type=module.__class__.__name__,
            input_shapes=input_shapes,
            output_shape=out_shape,
            output_dtype=out_dtype,
            num_parameters=sum(p.numel() for p in module.parameters(recurse=False)),
        )
        results.append(info)

        msg = f"[{layer_name}] {module.__class__.__name__}: {input_shapes} -> {out_shape}"
        if log_dtypes:
            msg += f" (dtype={out_dtype})"
        logger.debug(msg)

    return hook_fn


@contextmanager
def profile_model(
    model: nn.Module,
    target_layers: list[str] | None = None,
    log_dtypes: bool = False,
    use_torch_profiler: bool = False,
) -> Generator[ProfilingResult, None, None]:
    """Context manager that attaches profiling hooks and collects results.

    Usage:
        with profile_model(wrapper.model, target_layers=["layer4", "fc"]) as result:
            wrapper.predict(input_data)
        print(result.summary())
    """
    result = ProfilingResult()
    handles: list[torch.utils.hooks.RemovableHook] = []

    for name, module in model.named_modules():
        if not name:
            continue
        if target_layers and name not in target_layers:
            continue
        hook = make_shape_logger(name, result.layer_infos, log_dtypes)
        handle = module.register_forward_hook(hook)
        handles.append(handle)

    try:
        if use_torch_profiler:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU],
                record_shapes=True,
                profile_memory=True,
            ) as prof:
                yield result
            result.profiler_table = prof.key_averages().table(
                sort_by="cpu_time_total", row_limit=20
            )
        else:
            yield result
    finally:
        for handle in handles:
            handle.remove()
        result.total_parameters = sum(p.numel() for p in model.parameters())
