# PyTorch Model Serving Toolkit

Production-quality toolkit for serving PyTorch models with Hydra configuration, Gradio UI for researcher demos, and FastAPI for programmatic access.

## Features

- **Three model types**: Image classification (ResNet50), text classification (BERT), text generation (GPT-2)
- **Unified model wrapper** with pre/post processing, forward hooks, and profiling
- **Hydra config system** with hierarchical configs, structured configs, and CLI overrides
- **Gradio UI** for interactive model demos using `gr.Blocks`
- **FastAPI** with Pydantic-validated request/response schemas
- **Modern packaging** with `uv` and `just`
- **54 tests** across models, API, configs, profiling, and schemas
- Runs on CPU — no GPU required

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- [just](https://just.systems/)

### Install

```bash
just install
```

### Launch Gradio Demo

```bash
just demo                          # ResNet50 image classification (default)
just demo model=bert               # BERT sentiment analysis
just demo model=gpt2               # GPT-2 text generation
```

### Launch API Server

```bash
just serve model=bert serving=api
```

### Run Tests

```bash
just test                          # All tests
just test-fast                     # Skip model downloads
just test-cov                      # With coverage report
```

## Architecture

```
Raw Input -> ModelWrapper.preprocess() -> Tensor -> forward() -> Tensor -> postprocess() -> Result
                                                      |
                                              Forward Hooks (shape logging, profiling)
```

All model wrappers inherit from `BaseModelWrapper` and implement four methods: `load_model`, `preprocess`, `forward`, `postprocess`. The `predict()` method chains them together inside `torch.no_grad()`.

## Configuration

Hydra config groups allow switching between models, serving modes, and environments from the CLI:

```bash
# Switch model and serving mode
just serve model=gpt2 serving=api environment=production

# Override specific fields
just demo model=resnet model.device=cuda:0 serving.port=9000

# Enable profiling
just demo model=resnet profiling.enabled=true profiling.target_layers='[layer4,fc]'
```

Config structure:
```
configs/
├── config.yaml          # Main config with defaults
├── model/
│   ├── resnet.yaml      # ResNet50 settings
│   ├── bert.yaml        # BERT settings
│   └── gpt2.yaml        # GPT-2 settings
├── serving/
│   ├── gradio.yaml      # Gradio UI settings
│   └── api.yaml         # FastAPI settings
└── environment/
    ├── local.yaml        # Local development
    └── production.yaml   # Production settings
```

## API Endpoints

| Endpoint | Method | Model | Description |
|----------|--------|-------|-------------|
| `/health` | GET | Any | Health check with model info |
| `/predict/image` | POST | ResNet | Image classification (base64 input) |
| `/predict/text` | POST | BERT | Text sentiment classification |
| `/generate` | POST | GPT-2 | Text generation with temperature control |

## Project Structure

```
pytorch-model-serving/
├── pyproject.toml
├── justfile
├── src/model_serving/
│   ├── models/           # Model wrappers + registry
│   ├── schemas/          # Pydantic request/response models
│   ├── configs/          # Hydra YAML + structured configs
│   ├── serving/          # FastAPI + Gradio apps
│   ├── profiling/        # Forward hooks + torch.profiler
│   └── evaluation/       # Benchmark pipeline + metrics
└── tests/                # 54 tests (fast + slow split)
```

## Development

```bash
just lint                          # Check code style (ruff)
just fix                           # Auto-fix lint + format
just typecheck                     # Run mypy
just check                         # All quality checks
just profile model=resnet          # Profile model inference
```

## License

MIT
