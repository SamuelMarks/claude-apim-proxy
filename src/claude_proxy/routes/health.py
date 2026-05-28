"""
Health check endpoints for the Claude Proxy.
"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router: APIRouter = APIRouter()


@router.head("/")
@router.get("/")
async def health_check() -> JSONResponse:
    """
    Returns the health status of the proxy.

    Returns:
        JSONResponse: An OK status if the server is running.
    """
    return JSONResponse({"status": "ok", "message": "Claude proxy is running."})
