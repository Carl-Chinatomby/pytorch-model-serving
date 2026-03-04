"""Hook and profiling tests."""

from __future__ import annotations

import torch
from torch import nn

from model_serving.profiling.hooks import LayerInfo, ProfilingResult, profile_model


def make_simple_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 5),
    )


class TestProfileModel:
    def test_captures_layer_info(self) -> None:
        model = make_simple_model()
        model.eval()
        with profile_model(model) as result, torch.no_grad():
            model(torch.randn(1, 10))

        assert len(result.layer_infos) > 0
        assert result.total_parameters > 0

    def test_target_layers_filter(self) -> None:
        model = make_simple_model()
        model.eval()
        with profile_model(model, target_layers=["0"]) as result, torch.no_grad():
            model(torch.randn(1, 10))

        assert len(result.layer_infos) == 1
        assert result.layer_infos[0].layer_name == "0"

    def test_hooks_removed_after_profiling(self) -> None:
        model = make_simple_model()
        model.eval()
        # Count hooks before
        hooks_before = sum(len(m._forward_hooks) for m in model.modules())
        with profile_model(model) as _result, torch.no_grad():
            model(torch.randn(1, 10))

        hooks_after = sum(len(m._forward_hooks) for m in model.modules())
        assert hooks_after == hooks_before

    def test_summary_format(self) -> None:
        model = make_simple_model()
        model.eval()
        with profile_model(model) as result, torch.no_grad():
            model(torch.randn(1, 10))

        summary = result.summary()
        assert "Layer" in summary
        assert "Total parameters" in summary
        assert len(summary.split("\n")) > 3

    def test_torch_profiler_integration(self) -> None:
        model = make_simple_model()
        model.eval()
        with profile_model(model, use_torch_profiler=True) as result, torch.no_grad():
            model(torch.randn(1, 10))

        assert result.profiler_table is not None
        assert len(result.profiler_table) > 0


class TestLayerInfo:
    def test_layer_info_fields(self) -> None:
        info = LayerInfo(
            layer_name="fc1",
            layer_type="Linear",
            input_shapes=[(1, 10)],
            output_shape=(1, 20),
            output_dtype=torch.float32,
            num_parameters=220,
        )
        assert info.layer_name == "fc1"
        assert info.num_parameters == 220


class TestProfilingResult:
    def test_empty_result(self) -> None:
        result = ProfilingResult()
        assert result.layer_infos == []
        assert result.total_parameters == 0
        summary = result.summary()
        assert "Total parameters" in summary
