"""Hydra configuration composition tests."""

from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir

CONFIGS_DIR = str(Path(__file__).parent.parent / "src" / "model_serving" / "configs")


class TestHydraConfigs:
    def test_default_config_loads(self) -> None:
        with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
            cfg = compose(config_name="config")
            assert cfg.model.name == "resnet"
            assert cfg.serving.mode == "gradio"
            assert cfg.environment.name == "local"

    def test_model_group_override_bert(self) -> None:
        with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
            cfg = compose(config_name="config", overrides=["model=bert"])
            assert cfg.model.name == "bert"
            assert "bert" in cfg.model.model_name

    def test_model_group_override_gpt2(self) -> None:
        with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
            cfg = compose(config_name="config", overrides=["model=gpt2"])
            assert cfg.model.name == "gpt2"

    def test_serving_group_override_api(self) -> None:
        with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
            cfg = compose(config_name="config", overrides=["serving=api"])
            assert cfg.serving.mode == "api"
            assert cfg.serving.port == 8000

    def test_environment_group_override_production(self) -> None:
        with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
            cfg = compose(config_name="config", overrides=["environment=production"])
            assert cfg.environment.name == "production"
            assert cfg.environment.log_level == "WARNING"

    def test_cli_field_override(self) -> None:
        with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
            cfg = compose(config_name="config", overrides=["model.device=cuda:0"])
            assert cfg.model.device == "cuda:0"

    def test_multiple_overrides(self) -> None:
        with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
            cfg = compose(
                config_name="config",
                overrides=["model=gpt2", "serving=api", "environment=production"],
            )
            assert cfg.model.name == "gpt2"
            assert cfg.serving.mode == "api"
            assert cfg.environment.name == "production"

    def test_profiling_defaults(self) -> None:
        with initialize_config_dir(config_dir=CONFIGS_DIR, version_base=None):
            cfg = compose(config_name="config")
            assert cfg.profiling.enabled is False
            assert cfg.profiling.log_shapes is True
