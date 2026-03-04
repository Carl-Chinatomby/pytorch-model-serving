"""Shared pytest fixtures."""

from __future__ import annotations

import pytest
from PIL import Image


@pytest.fixture
def sample_image() -> Image.Image:
    """Create a simple test image."""
    return Image.new("RGB", (224, 224), color=(128, 64, 32))


@pytest.fixture
def sample_text() -> str:
    return "This restaurant was absolutely wonderful. The food was excellent."


@pytest.fixture
def sample_prompt() -> str:
    return "The future of artificial intelligence is"
