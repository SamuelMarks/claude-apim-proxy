"""
Main application module initializing the FastAPI server and routes.
"""

import uuid
from typing import Awaitable, Callable
from fastapi import FastAPI, Request
from fastapi.responses import Response
from claude_proxy.config import API_URL, get_secure_gpt
from claude_proxy.routes import (
    health,
    models,
    tokens,
    messages,
    conversations,
    completions,
)

app: FastAPI = FastAPI(title="Claude Code Enterprise Proxy")


@app.middleware("http")
async def add_request_id_header(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """
    Middleware to ensure an x-request-id header is present in the response.

    Args:
        request (Request): The incoming FastAPI request.
        call_next (Callable[[Request], Awaitable[Response]]): The next middleware or route handler.

    Returns:
        Response: The modified FastAPI response with x-request-id added.
    """
    response: Response = await call_next(request)
    if "x-request-id" not in response.headers:  # pragma: no branch
        req_id: str = request.headers.get("x-request-id", f"req_{uuid.uuid4().hex}")
        response.headers["x-request-id"] = req_id
    return response


app.include_router(health.router)
app.include_router(models.router)
app.include_router(tokens.router)
app.include_router(messages.router)
app.include_router(conversations.router)
app.include_router(completions.router)

# Re-export for tests
__all__ = ["app", "API_URL", "get_secure_gpt"]
