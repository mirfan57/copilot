"""
Sessions router - GET session by conversation_id with full metadata and messages.
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException

from app.core.auth import verify_api_key
from app.core.dependencies import get_db_service
from app.services.database import DatabaseService
from app.utils.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/sessions", tags=["sessions"])


def _to_iso(value: Any) -> Any:
    """Convert datetime-like value to ISO string for JSON; leave None/str as-is."""
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value if isinstance(value, str) else str(value)


def _message_to_response(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Map stored message (role, content, optional timestamp) to API shape with role, content, TimeStamp."""
    ts = msg.get("timestamp") or msg.get("TimeStamp")
    ts = _to_iso(ts) if ts is not None else None
    return {
        "role": str(msg.get("role", "user")),
        "content": str(msg.get("content", "")),
        "TimeStamp": ts,
    }


@router.get(
    "/{conversation_id}",
    summary="Get session by conversation ID",
    response_description="Session with metadata and messages",
    responses={
        200: {"description": "Session found"},
        401: {"description": "Missing or invalid API key"},
        404: {"description": "Session not found"},
        500: {"description": "Internal server error"},
    },
)
async def get_session(
    conversation_id: str,
    _api_key: str = Depends(verify_api_key),
    db_svc: DatabaseService = Depends(get_db_service),
):
    """
    Return a single session by conversation ID.

    **Response includes:**
    - **session_id**: Same as conversation_id.
    - **document_id**: Document UUID for this session.
    - **created_at**: Session creation time (ISO 8601).
    - **updated_at**: Last update time (ISO 8601).
    - **system_prompt**: System prompt used for this conversation.
    - **messages**: List of messages, each with `role`, `content`, and `TimeStamp` (null if not stored).
    """
    if not conversation_id or not conversation_id.strip():
        raise HTTPException(status_code=400, detail="conversation_id is required")

    try:
        session = db_svc.get_session_by_conversation_id(conversation_id.strip())
    except Exception as e:
        logger.exception("Failed to fetch session for conversation_id=%s: %s", conversation_id, e)
        raise HTTPException(status_code=500, detail="Failed to retrieve session")

    if not session:
        raise HTTPException(status_code=404, detail=f"Session not found for conversation_id: {conversation_id}")

    history: List[Dict[str, Any]] = session.get("history") or []
    created = session.get("created_at")
    updated = session.get("updated_at")
    created_at = _to_iso(created)
    updated_at = _to_iso(updated)

    # Coerce to JSON-serializable types (MongoDB may return ObjectId, etc.)
    session_id_val = session.get("conversation_id", conversation_id)
    document_id_val = session.get("document_id")
    system_prompt_val = session.get("system_prompt")

    return {
        "session": {
            "session_id": str(session_id_val) if session_id_val is not None else None,
            "document_id": str(document_id_val) if document_id_val is not None else None,
            "created_at": created_at,
            "updated_at": updated_at,
            "system_prompt": str(system_prompt_val) if system_prompt_val is not None else None,
            "messages": [_message_to_response(m) for m in history],
        }
    }
