"""Pytest configuration and fixtures."""

import pytest


@pytest.fixture
def mock_gpu_available(monkeypatch):
    """Mock GPU availability."""
    from utils import gpu_utils
    monkeypatch.setattr(gpu_utils, "check_gpu_availability", lambda: True)
    monkeypatch.setattr(gpu_utils, "get_gpu_count", lambda: 1)
