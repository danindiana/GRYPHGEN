"""Security and regression tests for agentic hardening fixes."""

import hashlib
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from src.agent.runner import AgentRunner
from src.agent.sandbox import DockerSandbox
from src.agent.tools import _safe_path, dispatch
from src.auth.api_keys import _check, _hash
from src.auth.rate_limit import _SlidingWindow
from src.gryphgen_mcp.gryphgen_server import make_server
from src.llm.generator import GenerationResult


class TestPathTraversalHardening:
    """Verify sibling-prefix and files= payload path traversal are blocked."""

    def test_sibling_prefix_traversal_blocked(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()
        sibling = tmp_path / "workspace_evil"
        sibling.mkdir()
        (sibling / "secret.txt").write_text("top-secret")

        with pytest.raises(PermissionError, match="escapes workspace"):
            _safe_path(ws, "../workspace_evil/secret.txt")

    @pytest.mark.asyncio
    async def test_agent_runner_files_payload_blocks_escape(self, tmp_path):
        runner = AgentRunner()
        with pytest.raises(PermissionError, match="escapes workspace"):
            await runner.run(
                task="noop",
                workspace=tmp_path,
                files={"../escaped.txt": "malicious"},
            )
        assert not (tmp_path.parent / "escaped.txt").exists()


class TestSandboxCommandInjectionHardening:
    """Verify fallback sandbox blocks shell metacharacters and prefix bypasses."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cmd",
        [
            "echo ok; id",
            "echo ok && id",
            "echo ok || id",
            "echo ok | cat",
            "echo $(id)",
            "echo `id`",
            "echo ok\nid",
            "python3evil -c 'print(1)'",
            "git push origin main",
            "",
        ],
    )
    async def test_fallback_rejects_injection(self, tmp_path, cmd):
        sb = DockerSandbox()
        result = await sb._whitelist_fallback(cmd, tmp_path, timeout=5)
        assert "not permitted" in result

    @pytest.mark.asyncio
    async def test_dispatch_missing_args_returns_error(self, tmp_path):
        res = await dispatch("read_file", {}, tmp_path)
        assert "ERROR" in res and "missing" in res
        res2 = await dispatch("write_file", {"path": "a.txt"}, tmp_path)
        assert "ERROR" in res2 and "missing" in res2


class TestAuthAndRateLimitHardening:
    """Verify constant-time API key auth, uppercase hex support, and JWT errors."""

    def test_api_key_uppercase_hash_and_failures(self, monkeypatch):
        key = "grug_test_key_12345"
        upper_digest = hashlib.sha256(key.encode()).hexdigest().upper()
        monkeypatch.setenv("GRYPHGEN_API_KEYS", upper_digest)

        assert _check(key) == key
        assert _hash(key) == upper_digest.lower()

        with pytest.raises(HTTPException) as exc_info:
            _check("grug_wrong_key")
        assert exc_info.value.status_code == 403

        with pytest.raises(HTTPException) as exc_info:
            _check(None)
        assert exc_info.value.status_code == 401

        monkeypatch.setenv("GRYPHGEN_API_KEYS", "")
        with pytest.raises(HTTPException) as exc_info:
            _check(key)
        assert exc_info.value.status_code == 503

    def test_rate_limiter_enforces_limit(self):
        limiter = _SlidingWindow(max_calls=2, window_s=60.0)
        limiter.check("key-a")
        limiter.check("key-a")
        with pytest.raises(HTTPException) as exc_info:
            limiter.check("key-a")
        assert exc_info.value.status_code == 429

    def test_jwt_invalid_token_raises_401_not_attribute_error(self):
        from src.auth.jwt_handler import verify_token

        with pytest.raises(HTTPException) as exc_info:
            verify_token("not.a.valid.jwt")
        assert exc_info.value.status_code == 401


class TestPipelineAndServerHardening:
    """Verify token accounting in tandem strong tier and MCP URL validation."""

    @pytest.mark.asyncio
    async def test_tandem_strong_counts_revision_tokens(self):
        from src.llm import tandem

        analysis = GenerationResult("plan", "thinker", 100, 0.1)
        first_impl = GenerationResult("v1", "coder", 200, 0.1)
        review = GenerationResult("Found a bug: fix it", "thinker", 50, 0.1)
        revised_impl = GenerationResult("v2", "coder", 250, 0.1)

        with (
            patch("src.llm.backends.ollama.THINKER.generate", new_callable=AsyncMock) as m_t,
            patch("src.llm.backends.ollama.CODER.generate", new_callable=AsyncMock) as m_c,
        ):
            m_t.side_effect = [analysis, review]
            m_c.side_effect = [first_impl, revised_impl]
            result = await tandem.run_strong("write a parser", "python")

        assert result.text == "v2"
        assert result.tokens_used == 100 + 200 + 50 + 250

    def test_mcp_server_rejects_non_http_url(self):
        with pytest.raises(ValueError, match="Invalid GRYPHGEN base URL"):
            make_server(api_key="grug_test", base_url="file:///etc/passwd")
