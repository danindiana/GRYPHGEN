"""Integration tests for services."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import status

from src.llm.generator import GenerationResult


@pytest.mark.integration
def test_code_generation_flow(authed_client):
    """Test complete code generation flow (offline with mocked generator)."""
    mock_gen = MagicMock()
    mock_gen.generate = AsyncMock(
        return_value=GenerationResult(
            text="def reverse_string(s: str) -> str:\n    return s[::-1]",
            model="qwen2.5-coder:7b",
            tokens_used=25,
            generation_time=0.05,
            tier="fast",
            reasoning_effort="",
            backend_used="ollama-coder",
        )
    )
    request_data = {
        "prompt": "Create a function to reverse a string",
        "language": "python",
        "include_tests": True,
    }

    with patch("src.services.code_generation.router.get_generator", return_value=mock_gen):
        response = authed_client.post("/api/v1/code/generate", json=request_data)
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    assert data["code"] is not None
    assert "request_id" in data


@pytest.mark.integration
def test_testing_service_flow(client):
    """Test testing service flow."""
    # Generate tests
    request_data = {
        "code": "def add(a, b): return a + b",
        "language": "python",
        "framework": "pytest",
    }

    response = client.post("/api/v1/test/generate", json=request_data)
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    assert "tests" in data
    assert data["test_count"] > 0


@pytest.mark.integration
def test_documentation_generation_flow(client):
    """Test documentation generation flow."""
    request_data = {
        "code": "def factorial(n):\n    if n == 0: return 1\n    return n * factorial(n-1)",
        "language": "python",
        "format": "markdown",
    }

    response = client.post("/api/v1/docs/generate", json=request_data)
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    assert "documentation" in data
    assert len(data["sections"]) > 0
