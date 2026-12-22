"""Unit tests for code generation service."""

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import status

from src.llm.generator import GenerationResult


def test_generate_code_endpoint(authed_client):
    """Test code generation endpoint (offline with mocked generator)."""
    mock_gen = MagicMock()
    mock_gen.generate = AsyncMock(
        return_value=GenerationResult(
            text="def factorial(n: int) -> int:\n    return 1 if n <= 1 else n * factorial(n - 1)",
            model="qwen2.5-coder:7b",
            tokens_used=42,
            generation_time=0.12,
            tier="fast",
            reasoning_effort="",
            backend_used="ollama-coder",
        )
    )
    request_data = {
        "prompt": "Create a Python function to calculate factorial",
        "language": "python",
        "include_tests": True,
        "include_docs": True,
    }

    with patch("src.services.code_generation.router.get_generator", return_value=mock_gen):
        response = authed_client.post("/api/v1/code/generate", json=request_data)
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    assert "request_id" in data
    assert "code" in data
    assert "model_used" in data
    assert data["language"] == "python"


def test_list_models(authed_client):
    """Test listing available models (offline with mocked generator)."""
    mock_gen = MagicMock()
    mock_gen.list_models = AsyncMock(return_value=["thinker:deepseek-r1:14b", "coder:qwen2.5-coder:7b"])
    with patch("src.services.code_generation.router.get_generator", return_value=mock_gen):
        response = authed_client.get("/api/v1/code/models")
    assert response.status_code == status.HTTP_200_OK

    models = response.json()
    assert isinstance(models, list)
    assert len(models) > 0
    assert any(isinstance(m, str) and len(m) > 0 for m in models)


def test_list_languages(client):
    """Test listing supported languages."""
    response = client.get("/api/v1/code/languages")
    assert response.status_code == status.HTTP_200_OK

    languages = response.json()
    assert isinstance(languages, list)
    assert "python" in languages
    assert "javascript" in languages
