"""
Conversation persistence service – single place for appending a turn and saving to DB.

Used by the query router (and any future callers of the chatbot) so persistence
and message-format rules are not duplicated in the HTTP layer.
"""

from typing import Any, Dict, List, Optional

from app.utils.logging_config import get_logger
from app.services.prompts import get_system_prompt

logger = get_logger(__name__)


def _format_user_content(document_id: str, query: str) -> str:
    """Format user message content for stored conversation (shared with chatbot expectations)."""
    return f"Document ID: {document_id}\n\nQuery: {query}"


class ConversationPersistenceService:
    """Appends a single user/assistant turn and persists conversation history to the database."""

    def __init__(self, db_svc: Any) -> None:
        self._db = db_svc

    def save_turn(
        self,
        document_id: str,
        conversation_id: str,
        query: str,
        answer: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """
        Append this turn (user + assistant) and save. New conversations get system prompt.

        Args:
            document_id: Document UUID.
            conversation_id: Conversation thread id.
            query: User query text.
            answer: Assistant reply text.
            conversation_history: Existing history for this conversation, or None/empty for new.
        """
        if not self._db.is_connected():
            return
        try:
            user_content = _format_user_content(document_id, query)
            if not conversation_history:
                system_prompt = get_system_prompt()
                updated_history = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": answer},
                ]
                self._db.save_conversation(
                    document_id=document_id,
                    conversation_id=conversation_id,
                    history=updated_history,
                    system_prompt=system_prompt,
                )
                logger.info(
                    "Saved new conversation with system prompt and %s messages",
                    len(updated_history),
                )
            else:
                updated_history = conversation_history.copy()
                updated_history.extend([
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": answer},
                ])
                self._db.save_conversation(
                    document_id=document_id,
                    conversation_id=conversation_id,
                    history=updated_history,
                )
                logger.info(
                    "Updated existing conversation with %s total messages",
                    len(updated_history),
                )
        except Exception as e:
            logger.warning("Failed to save conversation history: %s", str(e))
