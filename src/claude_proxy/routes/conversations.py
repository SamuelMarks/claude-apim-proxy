"""
Mock conversations endpoints to satisfy Claude Code conversation management.
"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router: APIRouter = APIRouter()


@router.delete("/v1/conversations")
async def delete_conversations() -> JSONResponse:
    """
    Mock endpoint to support Claude Code's conversation management.

    Returns:
        JSONResponse: A mocked success response.
    """
    return JSONResponse({"status": "ok", "message": "Conversations deleted"})


@router.delete("/v1/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str) -> JSONResponse:
    """
    Mock endpoint to support deleting a specific conversation.

    Args:
        conversation_id (str): The ID of the conversation to delete.

    Returns:
        JSONResponse: A mocked success response containing the ID.
    """
    return JSONResponse({"status": "ok", "id": conversation_id})
