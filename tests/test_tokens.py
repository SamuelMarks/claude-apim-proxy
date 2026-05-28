"""
Test module.
"""

import pytest
from httpx import AsyncClient, ASGITransport
from fastapi import FastAPI
from claude_proxy.routes.tokens import router, estimate_cache_tokens
from unittest.mock import patch, MagicMock
from typing import Any

app = FastAPI()
app.include_router(router)


def test_estimate_cache_tokens() -> None:
    """
    Test test_estimate_cache_tokens.
    """
    # Test simple list
    assert estimate_cache_tokens(["not_a_dict"]) == 0

    # Test dict without cache_control
    assert estimate_cache_tokens({"type": "text", "text": "hello"}) == 0

    # Test dict with cache_control
    data = {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
    # dict_without_cache = {"type": "text", "text": "hello"}
    # len('{"type": "text", "text": "hello"}') = 33 -> 33 // 4 = 8
    assert estimate_cache_tokens(data) == 8

    # Test nested lists and dicts
    nested = [
        {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}},
        {"nested": {"cache_control": True, "k": "v"}},
    ]
    # nested[0] = 8
    # nested[1]['nested'] without cache_control: {"k": "v"}
    # len('{"k": "v"}') = 10 -> 10 // 4 = 2
    # total = 10
    assert estimate_cache_tokens(nested) == 10


@pytest.mark.asyncio
async def test_count_tokens_invalid_json() -> None:
    """
    Test test_count_tokens_invalid_json.
    """
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        response = await ac.post("/v1/messages/count_tokens", content="not json")
    assert response.status_code == 400
    assert response.json() == {"error": "Invalid JSON"}


@pytest.mark.asyncio
async def test_count_tokens_no_messages() -> None:
    """
    Test test_count_tokens_no_messages.
    """
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        response = await ac.post("/v1/messages/count_tokens", json={"other": "data"})
    assert response.status_code == 200
    assert response.json() == {
        "input_tokens": 1,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


@pytest.mark.asyncio
async def test_count_tokens_fallback_error() -> None:
    """
    Test test_count_tokens_fallback_error.
    """
    # anthropic SDK count_tokens should raise an error by default with dummy key (network err)
    # the fallback heuristic returns 100 tokens.
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        response = await ac.post(
            "/v1/messages/count_tokens",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "system": [
                    {
                        "type": "text",
                        "text": "sys",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                "tools": [{"name": "tool", "cache_control": {"type": "ephemeral"}}],
            },
        )
    assert response.status_code == 200
    res_json = response.json()
    assert res_json["input_tokens"] == 100
    assert res_json["cache_creation_input_tokens"] > 0
    assert res_json["cache_read_input_tokens"] > 0


@pytest.mark.asyncio
@patch("claude_proxy.routes.tokens.anthropic_client")
async def test_count_tokens_success(mock_client: MagicMock) -> None:
    """
    Test test_count_tokens_success.
    """
    mock_resp = MagicMock()
    mock_resp.input_tokens = 42

    # We mock the async coroutine
    async def mock_count(*args: Any, **kwargs: Any) -> Any:
        """Mock token count."""
        return mock_resp

    mock_client.messages.count_tokens = mock_count

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        response = await ac.post(
            "/v1/messages/count_tokens",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "model": "claude-3-5-sonnet-20241022",
            },
        )
    assert response.status_code == 200
    res_json = response.json()
    assert res_json["input_tokens"] == 42
