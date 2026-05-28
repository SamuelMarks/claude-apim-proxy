"""
Mock completion endpoints for legacy API clients.
"""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router: APIRouter = APIRouter()


@router.post("/v1/complete")
async def complete(request: Request) -> JSONResponse:
    """
    Mock legacy completions endpoint.
    Some Claude Code internals fall back to it.

    Args:
        request (Request): The incoming FastAPI request.

    Returns:
        JSONResponse: A mocked successful completion response.
    """
    return JSONResponse(
        {
            "type": "completion",
            "id": "compl_mock",
            "completion": "Legacy completion endpoint is mocked by this proxy.",
            "stop_reason": "stop_sequence",
            "model": "claude-2.1",
        }
    )
