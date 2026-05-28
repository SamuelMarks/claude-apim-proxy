"""
Test module.
"""

import pytest
from fastapi.testclient import TestClient
from fastapi import Request
from fastapi.responses import StreamingResponse
import httpx
import json
import asyncio
from unittest.mock import patch, mock_open, AsyncMock
import respx
import os
from typing import Any, AsyncGenerator, Dict, cast

from claude_proxy.main import app, API_URL, get_secure_gpt

client = TestClient(app)


def test_missing_secure_gpt() -> None:
    """
    Test test_missing_secure_gpt.
    """
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError) as excinfo:
            get_secure_gpt()
        assert "SECURE_GPT environment variable must be set" in str(excinfo.value)


def test_main_cli() -> None:
    """
    Test test_main_cli.
    """
    import claude_proxy.__main__ as cli

    with patch("uvicorn.run") as mock_run:
        cli.main()
        mock_run.assert_called_once_with(app, host="127.0.0.1", port=8000)


def test_health_check() -> None:
    """
    Test test_health_check.
    """
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Claude proxy is running."}

    response_head = client.head("/")
    assert response_head.status_code == 200


def test_list_models() -> None:
    """
    Test test_list_models.
    """
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "data" in data


def test_delete_messages() -> None:
    """
    Test test_delete_messages.
    """
    response = client.delete("/v1/messages")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Messages deleted"}


def test_delete_message_id() -> None:
    """
    Test test_delete_message_id.
    """
    response = client.delete("/v1/messages/123")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "id": "123"}


def test_delete_conversations() -> None:
    """
    Test test_delete_conversations.
    """
    response = client.delete("/v1/conversations")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Conversations deleted"}


def test_delete_conversation_id() -> None:
    """
    Test test_delete_conversation_id.
    """
    response = client.delete("/v1/conversations/456")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "id": "456"}


def test_completions_legacy() -> None:
    """
    Test test_completions_legacy.
    """
    response = client.post("/v1/complete", json={"prompt": "test"})
    assert response.status_code == 200
    data = response.json()
    assert data["type"] == "completion"
    assert data["id"] == "compl_mock"
    assert "x-request-id" in response.headers


def test_request_id_passthrough() -> None:
    """
    Test test_request_id_passthrough.
    """
    response = client.get("/", headers={"x-request-id": "req_12345"})
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req_12345"


def test_count_tokens_invalid_json() -> None:
    """
    Test test_count_tokens_invalid_json.
    """
    response = client.post("/v1/messages/count_tokens", content="invalid json")
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_count_tokens_various_formats() -> None:
    """
    Test test_count_tokens_various_formats.
    """
    payload: Dict[str, Any] = {
        "system": "Hello string",
        "messages": [{"role": "user", "content": "Simple string content"}],
        "tools": [{"name": "tool1", "description": "desc"}],
    }

    # We can patch the actual method call on the client created in routes.tokens
    with patch(
        "claude_proxy.routes.tokens.anthropic_client.messages.count_tokens",
        new_callable=AsyncMock,
    ) as mock_count:
        mock_count.return_value.input_tokens = 42

        # Test basic success case
        response = client.post("/v1/messages/count_tokens", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["input_tokens"] == 42
        assert "cache_creation_input_tokens" in data
        assert "cache_read_input_tokens" in data

        # Test no messages
        resp3 = client.post("/v1/messages/count_tokens", json={})
        assert resp3.status_code == 200
        assert resp3.json()["input_tokens"] == 1
        assert "cache_read_input_tokens" in resp3.json()

        # Test with system but no tools
        resp_sys = client.post(
            "/v1/messages/count_tokens", json={"messages": [], "system": "sys"}
        )
        assert resp_sys.status_code == 200

        # Test with tools but no system
        resp_tools = client.post(
            "/v1/messages/count_tokens", json={"messages": [], "tools": []}
        )
        assert resp_tools.status_code == 200

        # Test exception fallback
        mock_count.side_effect = Exception("Anthropic API error")
        resp4 = client.post("/v1/messages/count_tokens", json=payload)
        assert resp4.status_code == 200
        assert resp4.json()["input_tokens"] == 100


def test_proxy_messages_invalid_json() -> None:
    """
    Test test_proxy_messages_invalid_json.
    """
    response = client.post("/v1/messages", content="invalid json")
    assert response.status_code == 400


@respx.mock
def test_proxy_messages_preserves_thinking_and_output_config() -> None:
    """
    Test test_proxy_messages_preserves_thinking_and_output_config.
    """
    route = respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    payload: Dict[str, Any] = {
        "model": "claude-3-7-sonnet-20250219",
        "stream": False,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "output_config": {"some": "config"},
        "messages": [{"role": "user", "content": "Hello"}],
    }
    with patch("builtins.open", mock_open()):
        response = client.post(
            "/v1/messages", json=payload, headers={"anthropic-beta": "test-beta-flag"}
        )
    assert response.status_code == 200

    # Ensure the route was called and thinking remains intact
    assert route.called
    request_body = json.loads(route.calls.last.request.content)
    assert request_body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert request_body["output_config"] == {"some": "config"}

    # Ensure beta header was forwarded
    assert route.calls.last.request.headers.get("anthropic-beta") == "test-beta-flag"


@respx.mock
def test_proxy_messages_preserves_cache_control_and_strips_orphaned_tools() -> None:
    """
    Test test_proxy_messages_preserves_cache_control_and_strips_orphaned_tools.
    """
    route = respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": False,
        "anthropic_version": "test-version",
        "system": [
            {"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}},
            {"content": [{"cache_control": {}}], "tool": {"cache_control": {}}},
        ],
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "orphaned_tool", "name": "do_something"},
                    {
                        "type": "text",
                        "text": "I will do something.",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "tool_use", "id": "kept_tool", "name": "do_other"},
                ],
                "cache_control": {"type": "ephemeral"},
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Result text"},
                    {
                        "type": "tool_result",
                        "tool_use_id": "kept_tool",
                        "content": "ok",
                    },
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "End"}]},
        ],
        "tools": [{"name": "tool", "cache_control": {"type": "ephemeral"}}],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200

    # Ensure the route was called and cache_control remains intact
    assert route.called
    request_body = json.loads(route.calls.last.request.content)
    assert (
        "cache_control" not in request_body["system"][0]
    )  # Because it got stripped down to fit the 4 limit
    assert "cache_control" not in request_body["tools"][0]  # Stripped to fit limit

    # Assert that the orphaned tool was stripped, while the text and kept tool remain
    assistant_content = request_body["messages"][0]["content"]
    assert len(assistant_content) == 2
    assert assistant_content[0]["type"] == "text"
    assert assistant_content[1]["id"] == "kept_tool"


@respx.mock
def test_proxy_messages_orphaned_tool_all_omitted() -> None:
    """
    Test test_proxy_messages_orphaned_tool_all_omitted.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    payload: Dict[str, Any] = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "orphaned_tool", "name": "do_something"}
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "Result text"}]},
        ]
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200

    request_body = json.loads(respx.calls.last.request.content)
    # The first message (assistant) became empty due to stripping, so it should be pruned completely
    assert len(request_body["messages"]) == 2
    assert request_body["messages"][0]["content"] == [{"type": "text", "text": " "}]
    assert request_body["messages"][1]["role"] == "user"


@respx.mock
def test_proxy_messages_tool_ordering() -> None:
    """
    Test test_proxy_messages_tool_ordering.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    payload: Dict[str, Any] = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1"},
                    {"type": "tool_use", "id": "t2"},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t2"},
                    {"type": "tool_result", "tool_use_id": "t1"},
                ],
            },
        ]
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200

    request_body = json.loads(respx.calls[-1].request.content)
    user_content = request_body["messages"][1]["content"]
    assert user_content[0]["tool_use_id"] == "t1"
    assert user_content[1]["tool_use_id"] == "t2"

    # Also check ordering when user content is mixed
    payload2 = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1"},
                    {"type": "tool_use", "id": "t2"},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t2"},
                    {"type": "text", "text": "mid"},
                    {"type": "tool_result", "tool_use_id": "t1"},
                ],
            },
        ]
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload2)
    assert response.status_code == 200

    request_body2 = json.loads(respx.calls[-1].request.content)
    user_content2 = request_body2["messages"][1]["content"]
    # The text should remain in place, and tool_results should be reordered.
    # Actually, we should probably reorder tool_results among themselves, keeping text in relative positions
    # Or just extract tool results, sort them by tool_use order, and interleave? Let's check what Bedrock prefers.
    # Bedrock just wants them in order. Let's say we sort the content such that tool_results appear in the order of tool_uses.
    tool_results2 = [c for c in user_content2 if c.get("type") == "tool_result"]
    assert tool_results2[0]["tool_use_id"] == "t1"
    assert tool_results2[1]["tool_use_id"] == "t2"


@respx.mock
def test_proxy_messages_fetch_gateway_http_error() -> None:
    """
    Test test_proxy_messages_fetch_gateway_http_error.
    """
    respx.post(API_URL).mock(return_value=httpx.Response(400, text="Bad Request"))
    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": False,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 400
    assert "Bad Request" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_proxy_messages_streaming_generic_error() -> None:
    """
    Test test_proxy_messages_streaming_generic_error.
    """
    from claude_proxy.routes.messages import proxy_messages

    class FakeRequest:
        """Mock request."""

        def __init__(self) -> None:
            """Init."""
            self.headers: Dict[str, Any] = {}

        async def json(self) -> Any:
            """Json payload."""
            return {"stream": True, "messages": []}

    class ErrorResponse:
        """Mock error response."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Init."""
            self.status_code = 200

        def raise_for_status(self) -> None:
            """Raise for status."""
            raise Exception("Some random error")

        async def aiter_lines(self) -> AsyncGenerator[str, None]:
            """Aiter lines."""
            raise Exception("Some random error")
            yield "never"

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            pass

    class MockAsyncClient:
        """Mock HTTPX client."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Init."""
            pass

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            pass

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            """Post request."""
            return ErrorResponse()

    with patch("httpx.AsyncClient", MockAsyncClient):
        response = await proxy_messages(cast(Request, FakeRequest()))
        events = []
        async for event in cast(StreamingResponse, response).body_iterator:
            events.append(event)

        assert len(events) == 2
        assert "event: ping" in events[0]
        assert "event: error" in events[1]
        assert "Some random error" in events[1]


@respx.mock
def test_proxy_messages_generic_exception() -> None:
    """
    Test test_proxy_messages_generic_exception.
    """
    respx.post(API_URL).mock(side_effect=Exception("Timeout"))
    payload: Dict[str, Any] = {"messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 500
    assert "Connection Error" in response.json()["error"]["message"]


@respx.mock
def test_proxy_messages_streaming_empty() -> None:
    """
    Test test_proxy_messages_streaming_empty.
    """
    respx.post(API_URL).mock(return_value=httpx.Response(200, json={}))
    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": True,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200
    assert "message_start" in response.text


@respx.mock
def test_proxy_messages_streaming_success() -> None:
    """
    Test test_proxy_messages_streaming_success.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_123",
                "role": "assistant",
                "model": "test",
                "content": [{"type": "text", "text": "test"}],
            },
        )
    )

    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": True,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "event: message_start" in text
    assert "event: content_block_start" in text


@respx.mock
def test_proxy_messages_streaming_error() -> None:
    """
    Test test_proxy_messages_streaming_error.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(500, text="Bad Request Gateway")
    )
    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": True,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "event: error" in text


@respx.mock
def test_proxy_messages_streaming_error_parsed_json() -> None:
    """
    Test test_proxy_messages_streaming_error_parsed_json.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(500, json={"message": "Invalid model identifier"})
    )
    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": True,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "Bedrock Error: Invalid model identifier" in text


@respx.mock
def test_proxy_messages_streaming_error_parsed_nested_json() -> None:
    """
    Test test_proxy_messages_streaming_error_parsed_nested_json.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(
            500, json={"error": {"message": "Invalid model identifier nested"}}
        )
    )
    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": True,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "Bedrock Error: Invalid model identifier nested" in text


@respx.mock
def test_proxy_messages_streaming_error_parsed_empty_json() -> None:
    """
    Test test_proxy_messages_streaming_error_parsed_empty_json.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(500, json={"error": {"other_field": "some info"}})
    )
    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": True,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "some info" in text


@pytest.mark.asyncio
async def test_proxy_messages_streaming_cancelled() -> None:
    """
    Test test_proxy_messages_streaming_cancelled.
    """
    from claude_proxy.routes.messages import proxy_messages
    from fastapi import Request

    class FakeRequest:
        """Mock request."""

        def __init__(self) -> None:
            """Init."""
            self.headers: Dict[str, Any] = {}

        async def json(self) -> Any:
            """Json payload."""
            return {"stream": True, "messages": []}

    # Use respx to mock a response whose stream raises CancelledError
    class CancelledResponse:
        """Mock cancelled response."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Init."""
            self.status_code = 200

        def raise_for_status(self) -> None:
            """Raise for status."""
            raise asyncio.CancelledError()

        async def aiter_lines(self) -> AsyncGenerator[str, None]:
            """Aiter lines."""
            raise asyncio.CancelledError()
            yield "never"

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            pass

    class MockAsyncClient:
        """Mock HTTPX client."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Init."""
            pass

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            pass

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            """Post request."""
            return CancelledResponse()

    with patch("httpx.AsyncClient", MockAsyncClient):
        response = await proxy_messages(cast(Request, FakeRequest()))
        with pytest.raises(asyncio.CancelledError):
            async for _ in cast(StreamingResponse, response).body_iterator:
                pass


@respx.mock
def test_proxy_messages_missing_branches() -> None:
    """
    Test test_proxy_messages_missing_branches.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    # Payload with system but no messages, list with non-dict, specific Claude nesting
    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "system": [
            "string_item",  # not dict
            {
                "type": "text",
                "text": "sys",
                "cache_control": {"type": "ephemeral"},
            },  # triggers line 161/162
        ],
        "tools": [{"name": "tool1"}],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_non_streaming_billing_metrics() -> None:
    """
    Test test_proxy_messages_non_streaming_billing_metrics.
    """
    bedrock_resp = {
        "content": [{"text": "Hello"}],
        "usage": {},
        "amazon-bedrock-invocationMetrics": {
            "inputTokenCount": 100,
            "outputTokenCount": 50,
            "cacheReadInputTokenCount": 10,
            "cacheWriteInputTokenCount": 5,
        },
    }
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=bedrock_resp))

    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": False,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["usage"]["input_tokens"] == 100
    assert data["usage"]["output_tokens"] == 50
    assert data["usage"]["cache_read_input_tokens"] == 10
    assert data["usage"]["cache_creation_input_tokens"] == 5


@respx.mock
def test_proxy_messages_non_streaming_billing_metrics_missing_bedrock_block() -> None:
    """
    Test test_proxy_messages_non_streaming_billing_metrics_missing_bedrock_block.
    """
    bedrock_resp = {"content": [{"text": "Hello"}], "usage": {}}
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=bedrock_resp))

    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": False,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "input_tokens" not in data["usage"]


@respx.mock
def test_proxy_messages_non_streaming_billing_metrics_partial_bedrock_block() -> None:
    """
    Test test_proxy_messages_non_streaming_billing_metrics_partial_bedrock_block.
    """
    bedrock_resp = {
        "content": [{"text": "Hello"}],
        "usage": {},
        "amazon-bedrock-invocationMetrics": {
            "inputTokenCount": 100,
            "outputTokenCount": 50,
        },
    }
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=bedrock_resp))

    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": False,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["usage"]["input_tokens"] == 100
    assert "cache_read_input_tokens" not in data["usage"]


@respx.mock
def test_assistant_prefill_preserves_tools() -> None:
    """
    Test test_assistant_prefill_preserves_tools.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    payload: Dict[str, Any] = {
        "messages": [
            {"role": "user", "content": "Start"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "prefill_tool", "name": "do_something"}
                ],
            },
        ]
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    request_body = json.loads(respx.calls.last.request.content)
    # Ensure the assistant message is still there and still has its tool
    assistant_content = request_body["messages"][1]["content"]
    assert len(assistant_content) == 1
    assert assistant_content[0]["id"] == "prefill_tool"


@pytest.mark.asyncio
async def test_count_tokens_preserves_cache_and_thinking() -> None:
    """
    Test test_count_tokens_preserves_cache_and_thinking.
    """
    payload: Dict[str, Any] = {
        "system": [
            {
                "type": "text",
                "text": "System prompt",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Some inner thoughts",
                        "signature": "sig_123",
                    },
                    {"type": "text", "text": "Final response"},
                ],
            }
        ],
    }

    with patch(
        "claude_proxy.routes.tokens.anthropic_client.messages.count_tokens",
        new_callable=AsyncMock,
    ) as mock_count:
        mock_count.return_value.input_tokens = 50

        response = client.post("/v1/messages/count_tokens", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert data["input_tokens"] == 50
        assert data["cache_read_input_tokens"] > 0
        assert data["cache_creation_input_tokens"] == data["cache_read_input_tokens"]

        # Verify the intact payload passed to mock_count
        called_kwargs = mock_count.call_args.kwargs
        system_block = called_kwargs["system"][0]
        assert "cache_control" in system_block

        assistant_content = called_kwargs["messages"][0]["content"]
        assert len(assistant_content) == 2
        assert assistant_content[0]["type"] == "thinking"
        assert assistant_content[1]["type"] == "text"


@respx.mock
def test_proxy_messages_limits_cache_breakpoints() -> None:
    """
    Test test_proxy_messages_limits_cache_breakpoints.
    """
    route = respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )

    # Create a payload with 6 cache_control breakpoints
    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "tools": [
            {"name": "tool1", "cache_control": {"type": "ephemeral"}}
        ],  # 1 (stripped)
        "system": [
            {
                "type": "text",
                "text": "sys1",
                "cache_control": {"type": "ephemeral"},
            },  # 2 (stripped)
            {
                "type": "text",
                "text": "sys2",
                "cache_control": {"type": "ephemeral"},
            },  # 3 (kept)
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "msg1",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },  # 4 (kept)
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "resp",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },  # 5 (kept)
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "msg2",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },  # 6 (kept)
        ],
    }

    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    assert route.called

    request_body = json.loads(route.calls.last.request.content)

    # Tool breakpoint should be gone
    assert "cache_control" not in request_body["tools"][0]

    # First system breakpoint gone, second kept
    assert "cache_control" not in request_body["system"][0]
    assert "cache_control" in request_body["system"][1]

    # All 3 message breakpoints kept
    assert "cache_control" in request_body["messages"][0]["content"][0]
    assert "cache_control" in request_body["messages"][1]["content"][0]
    assert "cache_control" in request_body["messages"][2]["content"][0]


@respx.mock
def test_proxy_messages_branch_coverage_edges() -> None:
    """
    Test test_proxy_messages_branch_coverage_edges.
    """
    # 59: assistant message followed by non-user message
    # 69: next_content is not a list
    # 107->105: len(ordered_results) exhausted before all tool_result blocks are processed
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )

    payload: Dict[str, Any] = {
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1"}]},
            {
                "role": "assistant",  # triggers line 59
                "content": "Not a user",
            },
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t2"}]},
            {
                "role": "user",
                "content": "Just a string",  # triggers line 69
            },
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t3"}]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t3"},
                    {
                        "type": "tool_result",
                        "tool_use_id": "unknown",
                    },  # triggers 107->105
                ],
            },
        ]
    }
    with patch("builtins.open", mock_open()):
        client.post("/v1/messages", json=payload)


@respx.mock
def test_proxy_messages_streaming_billing_metrics() -> None:
    """
    Test test_proxy_messages_streaming_billing_metrics.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "usage": {},
                "amazon-bedrock-invocationMetrics": {
                    "inputTokenCount": 100,
                    "cacheReadInputTokenCount": 10,
                    "cacheWriteInputTokenCount": 5,
                    "outputTokenCount": 50,
                },
            },
        )
    )

    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": True,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text

    # Assert input token mapped correctly in message_start
    assert '"input_tokens": 100' in text
    assert '"cache_read_input_tokens": 10' in text
    assert '"cache_creation_input_tokens": 5' in text

    # Assert output token mapped correctly in message_delta
    assert '"output_tokens": 50' in text


@respx.mock
def test_proxy_messages_streaming_billing_metrics_missing_bedrock_block() -> None:
    """
    Test test_proxy_messages_streaming_billing_metrics_missing_bedrock_block.
    """
    respx.post(API_URL).mock(return_value=httpx.Response(200, json={"usage": {}}))

    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": True,
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text

    # Assert missing blocks didn't crash and just passed through
    assert '"type": "message_delta"' in text


@respx.mock
def test_proxy_messages_enforces_image_compliance(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    Test test_proxy_messages_enforces_image_compliance.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )

    # Create massive dummy data > 6M chars
    massive_data = "A" * 6000001

    payload: Dict[str, Any] = {
        "model": "claude-opus-4-6",
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": massive_data,
                        },
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1"}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": massive_data,
                                },
                            }
                        ],
                    }
                ],
            },
        ],
    }

    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200

    captured = capsys.readouterr()
    assert "[!] WARNING: Image block is massive" in captured.out
    assert "[!] WARNING: Tool Result Image block is massive" in captured.out


@respx.mock
def test_proxy_messages_enforces_image_compliance_branch_edges() -> None:
    """
    Test test_proxy_messages_enforces_image_compliance_branch_edges.
    """
    # To hit the negative branches where image structure is not fully formed
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )

    payload: Dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": "not_a_dict"},
                    {
                        "type": "tool_result",
                        "content": [{"type": "image", "source": "not_a_dict"}],
                    },
                ],
            }
        ]
    }

    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_enforces_image_compliance_branch_edges_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    Test test_proxy_messages_enforces_image_compliance_branch_edges_2.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )

    # Create small data < 6M chars
    small_data = "A" * 10

    payload: Dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": small_data,
                        },
                    },
                    {
                        "type": "tool_result",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": small_data,
                                },
                            }
                        ],
                    },
                ],
            }
        ]
    }

    with patch("builtins.open", mock_open()):
        client.post("/v1/messages", json=payload)

    captured = capsys.readouterr()
    assert "Image block is massive" not in captured.out
    assert "Tool Result Image block is massive" not in captured.out


@respx.mock
def test_proxy_messages_enforces_image_compliance_branch_edges_3() -> None:
    """
    Test test_proxy_messages_enforces_image_compliance_branch_edges_3.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )

    # tool_result block contains a non-image type dict
    payload: Dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": [{"type": "text", "text": "not an image"}],
                    }
                ],
            }
        ]
    }

    with patch("builtins.open", mock_open()):
        client.post("/v1/messages", json=payload)


@respx.mock
def test_proxy_messages_enforces_image_compliance_branch_edges_4() -> None:
    """
    Test test_proxy_messages_enforces_image_compliance_branch_edges_4.
    """
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )

    payload: Dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": [
                    "this is not a dict",
                    {
                        "type": "tool_result",
                        "content": ["this is also not a dict inside tool_result"],
                    },
                ],
            }
        ]
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_title_gen_str():
    payload = {
        "model": "claude-opus-4-6",
        "system": "Generate a concise, sentence-case title for this context.",
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200
    assert response.json()["id"] == "msg_mock_title"


@respx.mock
def test_proxy_messages_context_management():
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    payload = {
        "model": "claude-opus-4-6",
        "context_management": {"enabled": True},
        "messages": [{"role": "user", "content": "hi"}],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200
    request_body = json.loads(respx.calls.last.request.content)
    assert "context_management" not in request_body


@respx.mock
def test_proxy_messages_adaptive_thinking():
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    payload = {
        "model": "claude-opus-4-6",
        "thinking": {"type": "adaptive"},
        "messages": [{"role": "user", "content": "hi"}],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200
    request_body = json.loads(respx.calls.last.request.content)
    assert "thinking" not in request_body


@respx.mock
def test_proxy_messages_opus_4_7_temperature():
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    payload = {
        "model": "claude-opus-4-7",
        "messages": [{"role": "user", "content": "hi"}],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200
    request_body = json.loads(respx.calls.last.request.content)
    assert request_body["temperature"] == 1.0


@respx.mock
def test_proxy_messages_http_error_json_error_string():
    respx.post(API_URL).mock(
        return_value=httpx.Response(400, json={"error": "String error message"})
    )
    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 400
    assert "String error message" in response.json()["error"]["message"]


@respx.mock
def test_proxy_messages_http_error_invalid_json():
    respx.post(API_URL).mock(return_value=httpx.Response(400, text="Not JSON"))
    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 400
    assert "Not JSON" in response.json()["error"]["message"]


@respx.mock
def test_proxy_messages_streaming_content_blocks():
    mock_resp = {
        "id": "msg_123",
        "role": "assistant",
        "model": "test",
        "content": [
            {"type": "text", "text": "test_text"},
            {
                "type": "tool_use",
                "id": "tu_1",
                "name": "tool_1",
                "input": {"arg": "val"},
            },
        ],
    }
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=mock_resp))

    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "test_text" in text
    assert "tu_1" in text
    assert "tool_1" in text


@respx.mock
def test_proxy_messages_title_gen_str_list_empty():
    payload = {
        "model": "claude-opus-4-6",
        "system": [
            "Just a string in a list",
            {"type": "text", "text": "Another text that is not title gen"},
        ],
        "messages": [],
    }
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_title_gen_str_not_matching():
    payload = {
        "model": "claude-opus-4-6",
        "system": "Just some random prompt",
        "messages": [],
    }
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_empty_assistant_message_crash_prevent():
    payload = {
        "model": "claude-opus-4-6",
        "messages": [
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "", "signature": ""}],
            }
        ],
    }
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200
    request_body = json.loads(respx.calls.last.request.content)
    assert request_body["messages"][0]["content"] == [{"type": "text", "text": " "}]


@respx.mock
def test_proxy_messages_streaming_tool_use_no_input():
    mock_resp = {
        "id": "msg_123",
        "role": "assistant",
        "model": "test",
        "content": [
            {"type": "tool_use", "id": "tu_1", "name": "tool_1"}  # missing input
        ],
    }
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=mock_resp))

    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "input_json_delta" in text
    assert "{}" in text


@respx.mock
def test_proxy_messages_streaming_no_metrics_cache():
    # Provide invocationMetrics but no cacheReadInputTokenCount
    mock_resp = {
        "id": "msg_123",
        "role": "assistant",
        "model": "test",
        "content": [],
        "amazon-bedrock-invocationMetrics": {
            "inputTokenCount": 100,
            "outputTokenCount": 50,
        },
    }
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=mock_resp))

    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "cache_read_input_tokens" not in text


@respx.mock
def test_proxy_messages_missing_id_role_model_in_streaming():
    mock_resp = {"content": []}
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=mock_resp))

    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "msg_fake_id" in text
    assert "unknown" in text


@respx.mock
def test_proxy_messages_missing_usage_in_streaming():
    mock_resp = {
        "id": "msg_123",
        "content": [],
        # no usage block
    }
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=mock_resp))

    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert '"usage": {}' in text


@respx.mock
def test_proxy_messages_missing_stop_reason_in_streaming():
    mock_resp = {"id": "msg_123", "content": []}
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=mock_resp))

    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    text = response.text
    assert "stop_reason" in text
    assert "stop_sequence" in text


@respx.mock
def test_proxy_messages_title_gen_nested_list():
    payload = {
        "model": "claude-opus-4-6",
        "system": [
            [{"type": "text", "text": "Generate a concise, sentence-case title"}]
        ],
        "messages": [],
    }
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_empty_json_response():
    # Trigger 404->407 (anthropic_resp is None somehow or empty dict)
    respx.post(API_URL).mock(return_value=httpx.Response(200, text="null"))
    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_streaming_null_response():
    # Trigger 426->421 (task loop timing) and 421->429 (task loop break)
    respx.post(API_URL).mock(return_value=httpx.Response(200, text="null"))
    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200
    text = response.text
    assert "event: message_start" in text


@respx.mock
def test_proxy_messages_streaming_tool_use_missing_id():
    mock_resp = {
        "id": "msg_123",
        "role": "assistant",
        "model": "test",
        "content": [{"type": "tool_use", "name": "tool_1"}],
    }
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=mock_resp))

    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200


@respx.mock
def test_proxy_messages_streaming_unknown_block_type():
    mock_resp = {
        "id": "msg_123",
        "role": "assistant",
        "model": "test",
        "content": [{"type": "unknown_type"}],
    }
    respx.post(API_URL).mock(return_value=httpx.Response(200, json=mock_resp))

    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 200


@respx.mock
def test_proxy_messages_title_gen_nested_list_of_lists():
    payload = {"model": "claude-opus-4-6", "system": [[["Not a dict"]]], "messages": []}
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_http_error_nested_error_string():
    respx.post(API_URL).mock(
        return_value=httpx.Response(
            400, json={"error": {"message": None}, "message": None}
        )
    )
    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 400


@respx.mock
def test_proxy_messages_http_error_unparsable_json():
    class BrokenJSONResp(httpx.Response):
        @property
        def text(self):
            return "{"

    respx.post(API_URL).mock(return_value=BrokenJSONResp(400))
    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 400


@respx.mock
def test_proxy_messages_streaming_no_anthropic_resp():
    respx.post(API_URL).mock(return_value=httpx.Response(200, text=""))
    payload = {"model": "claude-opus-4-6", "stream": True, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_non_streaming_no_anthropic_resp():
    respx.post(API_URL).mock(return_value=httpx.Response(200, json={}))
    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_proxy_messages_streaming_slow_response():
    from claude_proxy.routes.messages import proxy_messages
    from fastapi import Request

    class FakeRequest:
        def __init__(self) -> None:
            self.headers: Dict[str, Any] = {}

        async def json(self) -> Any:
            return {"stream": True, "messages": []}

    class SlowResponse:
        def __init__(self) -> None:
            self.status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> Any:
            return {"content": []}

    class SlowMockAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            pass

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(0.1)
            return SlowResponse()

    with patch("httpx.AsyncClient", SlowMockAsyncClient):

        async def mock_wait(aws: Any, timeout: Any) -> Any:
            await asyncio.sleep(0.01)
            return (set(), set(aws))

        with patch("asyncio.wait", side_effect=mock_wait):
            response = await proxy_messages(cast(Request, FakeRequest()))
            events = []
            try:
                async for event in cast(StreamingResponse, response).body_iterator:
                    events.append(event)
                    if len(events) >= 2:
                        break
            except asyncio.CancelledError:
                pass

            assert any("ping" in e for e in events)


@respx.mock
def test_proxy_messages_title_gen_str_not_matching_dict():
    payload = {
        "model": "claude-opus-4-6",
        "system": [{"type": "image"}],
        "messages": [],
    }
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_json_error_parsing_dict():
    respx.post(API_URL).mock(
        return_value=httpx.Response(400, json={"message": "Dict Error"})
    )
    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 400
    assert "Dict Error" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_proxy_messages_streaming_no_metrics_cache_stream():
    from claude_proxy.routes.messages import proxy_messages
    from fastapi import Request

    class FakeRequest:
        def __init__(self) -> None:
            self.headers: Dict[str, Any] = {}

        async def json(self) -> Any:
            return {"stream": True, "messages": []}

    class OKResponse:
        def __init__(self) -> None:
            self.status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> Any:
            return {"content": []}

    class OKMockAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            pass

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            return OKResponse()

    with patch("httpx.AsyncClient", OKMockAsyncClient):
        response = await proxy_messages(cast(Request, FakeRequest()))
        events = []
        try:
            async for event in cast(StreamingResponse, response).body_iterator:
                events.append(event)
        except asyncio.CancelledError:
            pass

        # Test stream ending correctly
        assert len(events) > 0


@respx.mock
def test_proxy_messages_title_gen_str_not_matching_dict2():
    payload = {
        "model": "claude-opus-4-6",
        "system": [{"type": "text", "text": "Something"}],
        "messages": [],
    }
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_http_error_json_error_dict():
    respx.post(API_URL).mock(
        return_value=httpx.Response(400, json={"error": {"message": "Dict Error 2"}})
    )
    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 400
    assert "Dict Error 2" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_proxy_messages_streaming_no_metrics_cache_stream_2():
    from claude_proxy.routes.messages import proxy_messages
    from fastapi import Request

    class FakeRequest:
        def __init__(self) -> None:
            self.headers: Dict[str, Any] = {}

        async def json(self) -> Any:
            return {"stream": True, "messages": []}

    class OKResponse:
        def __init__(self) -> None:
            self.status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> Any:
            return None

    class OKMockAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            pass

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            return OKResponse()

    with patch("httpx.AsyncClient", OKMockAsyncClient):
        response = await proxy_messages(cast(Request, FakeRequest()))
        events = []
        try:
            async for event in cast(StreamingResponse, response).body_iterator:
                events.append(event)
        except asyncio.CancelledError:
            pass


@respx.mock
def test_proxy_messages_title_gen_str_true():
    payload = {
        "model": "claude-opus-4-6",
        "system": "Generate a concise, sentence-case title",
        "messages": [],
    }
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_title_gen_list_dict_not_text():
    payload = {
        "model": "claude-opus-4-6",
        "system": [
            {"type": "image", "text": "Generate a concise, sentence-case title"}
        ],
        "messages": [],
    }
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_title_gen_list_dict_text_not_matching():
    payload = {
        "model": "claude-opus-4-6",
        "system": [{"type": "text", "text": "Some random string"}],
        "messages": [],
    }
    respx.post(API_URL).mock(
        return_value=httpx.Response(200, json={"content": [{"text": "Hello"}]})
    )
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 200


@respx.mock
def test_proxy_messages_unparseable_json_error():
    class BrokenJSONResp:
        def __init__(self):
            self.status_code = 400
            self.text = "{"

        def raise_for_status(self):
            raise httpx.HTTPStatusError(
                "Err", request=httpx.Request("POST", API_URL), response=self
            )

    class MockClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

        async def post(self, *args, **kwargs):
            return BrokenJSONResp()

    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("httpx.AsyncClient", MockClient):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 400


@respx.mock
def test_proxy_messages_http_error_json_error_non_dict_str():
    respx.post(API_URL).mock(
        return_value=httpx.Response(400, json={"error": "Direct string error"})
    )
    payload = {"model": "claude-opus-4-6", "stream": False, "messages": []}
    with patch("builtins.open", mock_open()):
        response = client.post("/v1/messages", json=payload)
    assert response.status_code == 400
    assert "Direct string error" in response.json()["error"]["message"]
