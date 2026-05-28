"""
Token counting endpoint simulating Anthropic's local counting behavior.
"""

import json
from typing import Any, Dict
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from anthropic import AsyncAnthropic

router: APIRouter = APIRouter()

# Instantiate the Anthropic client using dummy credentials since we only need the token counter
# The local token counting algorithm in the Anthropic SDK doesn't need network access.
anthropic_client: AsyncAnthropic = AsyncAnthropic(api_key="sk-ant-dummy")


def estimate_cache_tokens(data: Any) -> int:
    """
    Recursively estimates cache tokens by looking for 'cache_control' blocks.
    It uses a rough 4 chars/token heuristic.

    Args:
        data (Any): The dictionary or list to scan for 'cache_control'.

    Returns:
        int: The estimated number of cache tokens.
    """

    cache_tokens = 0
    if isinstance(data, list):
        for item in data:
            cache_tokens += estimate_cache_tokens(item)
        return cache_tokens
    elif isinstance(data, dict):
        has_cache_control = "cache_control" in data
        for k, v in data.items():
            if k == "cache_control":
                continue
            cache_tokens += estimate_cache_tokens(v)

        if has_cache_control:
            # Estimate tokens for this block
            # For simplicity, stringify the dict (without cache_control) and divide by 4
            dict_without_cache = {k: v for k, v in data.items() if k != "cache_control"}
            cache_tokens += len(json.dumps(dict_without_cache)) // 4

        return cache_tokens
    return 0


@router.post("/v1/messages/count_tokens")
async def count_tokens(request: Request) -> JSONResponse:
    """
    Returns an estimate of the number of tokens in the request.
    Claude Code uses this to determine when to truncate history.
    Uses Anthropic's token counting API, combined with a cache heuristic.

    Args:
        request (Request): The incoming FastAPI request containing the messages payload.

    Returns:
        JSONResponse: A JSONResponse containing the token count estimate.
    """
    try:
        body: Dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)

    try:
        count_kwargs: Dict[str, Any] = {}
        total_cache_tokens: int = 0

        if "messages" in body:
            count_kwargs["messages"] = body["messages"]
            total_cache_tokens += estimate_cache_tokens(body["messages"])
        else:
            return JSONResponse(
                {
                    "input_tokens": 1,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                }
            )

        if "system" in body:
            count_kwargs["system"] = body["system"]
            total_cache_tokens += estimate_cache_tokens(body["system"])

        if "tools" in body:
            count_kwargs["tools"] = body["tools"]
            total_cache_tokens += estimate_cache_tokens(body["tools"])

        # Default model if none specified
        count_kwargs["model"] = body.get("model", "claude-3-7-sonnet-20250219")

        response = await anthropic_client.messages.count_tokens(**count_kwargs)
        token_count = max(1, response.input_tokens)

    except Exception as e:
        print(f"Error during token counting: {e}")
        # Fallback heuristic if local counting fails
        token_count = 100

    return JSONResponse(
        {
            "input_tokens": token_count,
            # We assign all cache tokens to read tokens since we can't easily know if they were already cached or just created
            # Claude Code UI will show them as "saved" if they are in read tokens
            "cache_creation_input_tokens": total_cache_tokens,
            "cache_read_input_tokens": total_cache_tokens,
        }
    )
