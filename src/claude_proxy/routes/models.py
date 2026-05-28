"""
Models endpoint to list available capabilities.
"""

from typing import Dict, Any
import httpx
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from claude_proxy.config import MODEL_MAPPING, API_URL, get_secure_gpt

router: APIRouter = APIRouter()

# Simple in-memory cache to avoid spamming the gateway with model discovery requests
# Maps model ID to its dictionary representation
discovered_models_cache: Dict[str, Dict[str, Any]] = {}


@router.get("/v1/models")
async def list_models() -> JSONResponse:
    """
    Returns the list of available models supported by the proxy.

    It combines the hardcoded MODEL_MAPPING with a dynamic discovery
    attempt against the Stanford gateway (if the gateway supports a models endpoint).

    Returns:
        JSONResponse: A response containing a list of model representations.
    """
    # Start with our known hardcoded mapping
    available_models: Dict[str, Dict[str, Any]] = {
        k: {
            "type": "model",
            "id": k,
            "display_name": k,
            "created_at": "2024-01-01T00:00:00Z",
        }
        for k in MODEL_MAPPING.keys()
    }

    # Add previously discovered models from cache
    available_models.update(discovered_models_cache)

    # Attempt dynamic discovery
    # The Bedrock standard gateway might not support /v1/models natively through the proxy route
    # But if APIM exposes it at the base URL, we can try to fetch it.
    try:
        # Assuming the base API_URL is something like https://.../awssig4claude37/aswsig4claude37
        # We try to hit a theoretical /models or /v1/models endpoint relative to the APIM domain if possible
        # Since we don't know the exact architecture, we will attempt to hit the API_URL but with GET instead of POST.
        # If it's a bedrock proxy, maybe it intercepts GET /models.

        headers = {
            "Ocp-Apim-Subscription-Key": get_secure_gpt(),
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=3.0) as client:
            # We try GET on the API_URL which usually receives POST
            resp = await client.get(API_URL, headers=headers)

            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and "data" in data:
                    for model in data["data"]:
                        if isinstance(model, dict) and "id" in model:
                            m_id = model["id"]
                            # Register it if it doesn't exist
                            if m_id not in available_models:
                                new_model = {
                                    "type": "model",
                                    "id": m_id,
                                    "display_name": model.get("display_name", m_id),
                                    "created_at": model.get(
                                        "created_at", "2024-01-01T00:00:00Z"
                                    ),
                                }
                                available_models[m_id] = new_model
                                discovered_models_cache[m_id] = new_model

                                # Auto-map the Bedrock ARN to itself in the proxy
                                MODEL_MAPPING[m_id] = m_id
    except Exception as e:
        # Silently fail dynamic discovery and fall back to hardcoded + cache
        print(f"Dynamic model discovery failed: {e}")

    return JSONResponse({"data": list(available_models.values()), "has_more": False})
