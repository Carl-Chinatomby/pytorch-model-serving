# Default recipe: show available commands
default:
    @just --list

# Install all dependencies including dev
install:
    uv sync --all-extras --dev

# Run the Gradio demo
demo *ARGS:
    uv run python -m model_serving.serving.gradio_app {{ARGS}}

# Run the FastAPI server
serve *ARGS:
    uv run python -m model_serving.serving.api {{ARGS}}

# Run all tests
test:
    uv run pytest tests/ -v --tb=short

# Run tests with coverage
test-cov:
    uv run pytest tests/ -v --cov=src/model_serving --cov-report=term-missing --cov-report=html

# Run only fast tests (skip model downloads)
test-fast:
    uv run pytest tests/ -v -m "not slow"

# Lint and format check
lint:
    uv run ruff check src/ tests/
    uv run ruff format --check src/ tests/

# Auto-fix lint issues and format
fix:
    uv run ruff check --fix src/ tests/
    uv run ruff format src/ tests/

# Type check
typecheck:
    uv run mypy src/model_serving/

# Run all quality checks
check: lint typecheck test

# Profile a model inference
profile *ARGS:
    uv run python -m model_serving.profiling.hooks {{ARGS}}

# Evaluate a model
evaluate *ARGS:
    uv run python -m model_serving.evaluation.pipeline {{ARGS}}
