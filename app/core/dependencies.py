"""
Dependency injection container for IRIS Co-Pilot.
Centralized dependency management, shared router helpers (UUID validation, DB, conversation_id).
"""

from typing import Dict, Any, Optional, Callable, TYPE_CHECKING
import logging
from uuid import UUID, uuid4

from fastapi import HTTPException, Path

from app.core.config import get_settings

if TYPE_CHECKING:
    from app.services.database import DatabaseService
    from app.services.vector_service import VectorService
    from app.services.retrieval import RetrievalService
    from app.services.token_tracker import TokenTracker
    from app.services.context_manager import ContextManager
    from app.services.document_processor import DocumentProcessor
    from app.services.chatbot import ChatbotService
    from app.services.content_generation import ContentGenerationService
    from app.services.conversation_persistence import ConversationPersistenceService

logger = logging.getLogger(__name__)


class DependencyContainer:
    """
    Simple dependency injection container for managing service dependencies
    """
    
    def __init__(self):
        self._services: Dict[str, Any] = {}
        self._factories: Dict[str, Callable] = {}
        self._singletons: Dict[str, bool] = {}
        logger.info("DependencyContainer initialized")
    
    def register_singleton(self, name: str, factory: Callable) -> None:
        """
        Register a singleton service with its factory function
        
        Args:
            name: Service name/key
            factory: Factory function to create the service
        """
        self._factories[name] = factory
        self._singletons[name] = True
        logger.debug(f"Registered singleton service: {name}")
    
    def register_transient(self, name: str, factory: Callable) -> None:
        """
        Register a transient service with its factory function
        
        Args:
            name: Service name/key
            factory: Factory function to create the service
        """
        self._factories[name] = factory
        self._singletons[name] = False
        logger.debug(f"Registered transient service: {name}")
    
    def register_instance(self, name: str, instance: Any) -> None:
        """
        Register a pre-created instance as a singleton
        
        Args:
            name: Service name/key
            instance: Pre-created service instance
        """
        self._services[name] = instance
        self._singletons[name] = True
        logger.debug(f"Registered service instance: {name}")
    
    def get(self, name: str) -> Any:
        """
        Get a service instance by name
        
        Args:
            name: Service name/key
            
        Returns:
            Service instance
            
        Raises:
            KeyError: If service is not registered
        """
        if name not in self._factories and name not in self._services:
            raise KeyError(f"Service '{name}' not registered")
        
        # Return existing singleton instance if available
        if self._singletons.get(name, False) and name in self._services:
            return self._services[name]
        
        # Create new instance using factory
        if name in self._factories:
            instance = self._factories[name]()
            
            # Store singleton instances
            if self._singletons.get(name, False):
                self._services[name] = instance
            
            logger.debug(f"Created service instance: {name}")
            return instance
        
        # Return pre-registered instance
        return self._services[name]
    
    def has(self, name: str) -> bool:
        """Check if a service is registered"""
        return name in self._factories or name in self._services
    
    def clear_singletons(self) -> None:
        """Clear all singleton instances (useful for testing)"""
        self._services.clear()
        logger.debug("Cleared all singleton instances")


# Global container instance
_container = DependencyContainer()


def get_container() -> DependencyContainer:
    """Get the global dependency container"""
    return _container


def setup_dependencies() -> DependencyContainer:
    """
    Setup and configure all application dependencies.
    Call once during application startup (e.g. in lifespan).
    Mutates the global container; returns it for convenience.
    """
    container = get_container()
    
    # Import services here to avoid circular imports
    from app.services.database import DatabaseService
    from app.services.vector_service import VectorService
    from app.services.retrieval import RetrievalService
    from app.services.token_tracker import TokenTracker
    from app.services.context_manager import ContextManager
    from app.services.document_processor import DocumentProcessor
    from app.services.chatbot import ChatbotService
    from app.services.content_generation import ContentGenerationService
    from app.services.conversation_persistence import ConversationPersistenceService

    # Register core services as singletons (order matters for injected deps)
    container.register_singleton("context_manager", lambda: ContextManager())
    container.register_singleton("token_tracker", lambda: TokenTracker())
    container.register_singleton("vector_service", lambda: VectorService())
    container.register_singleton("document_processor", lambda: DocumentProcessor())

    def create_retrieval_service():
        return RetrievalService()

    container.register_singleton("retrieval_service", create_retrieval_service)
    container.register_singleton(
        "database",
        lambda: DatabaseService(context_manager=get_container().get("context_manager")),
    )
    container.register_singleton(
        "chatbot",
        lambda: ChatbotService(
            retrieval_service=get_container().get("retrieval_service"),
            token_tracker=get_container().get("token_tracker"),
            context_manager=get_container().get("context_manager"),
        ),
    )
    container.register_singleton(
        "content_generation",
        lambda: ContentGenerationService(chatbot_service=get_container().get("chatbot")),
    )
    container.register_singleton(
        "conversation_persistence",
        lambda: ConversationPersistenceService(get_container().get("database")),
    )

    # Register settings as singleton
    container.register_instance("settings", get_settings())
    
    logger.info("Dependencies configured successfully")
    return container


# Convenience functions for getting common services
def get_db_service() -> 'DatabaseService':
    """Get database service instance from container. Use everywhere (main, routers, health)."""
    return get_container().get("database")


def close_database_connection() -> None:
    """Close the container's database connection. Call on application shutdown."""
    try:
        db = get_container().get("database")
        if db:
            db.close()
    except KeyError:
        pass
    except Exception as e:
        logger.warning("Error closing database connection: %s", e)


def get_vector_service() -> 'VectorService':
    """Get vector service instance (single source of truth from container)."""
    return get_container().get("vector_service")


def cleanup_vector_service() -> None:
    """
    Shutdown the vector service and release resources.
    Call only on application shutdown (e.g. lifespan).
    """
    try:
        vs = get_container().get("vector_service")
        if vs:
            vs.shutdown()
            logger.info("Vector service cleaned up")
    except KeyError:
        pass
    except Exception as e:
        logger.warning("Error cleaning up vector service: %s", e)


def get_retrieval_service() -> 'RetrievalService':
    """Get retrieval service instance"""
    return get_container().get("retrieval_service")


def get_token_tracker() -> 'TokenTracker':
    """Get token tracker instance"""
    return get_container().get("token_tracker")


def get_context_manager() -> 'ContextManager':
    """Get context manager instance"""
    return get_container().get("context_manager")


def get_document_processor() -> 'DocumentProcessor':
    """Get document processor instance"""
    return get_container().get("document_processor")


def get_chatbot_service() -> 'ChatbotService':
    """Get chatbot service instance"""
    return get_container().get("chatbot")


def get_content_generation_service() -> 'ContentGenerationService':
    """Get content generation service instance"""
    return get_container().get("content_generation")


def get_conversation_persistence_service() -> 'ConversationPersistenceService':
    """Get conversation persistence service instance (save_turn for query/content flows)."""
    return get_container().get("conversation_persistence")


def require_db_connected() -> 'DatabaseService':
    """
    Dependency that returns the database service or raises 503 if not connected.
    Use in routers that need a connected DB (sessions, conversations).
    """
    db_svc = get_container().get("database")
    if not db_svc.is_connected():
        raise HTTPException(
            status_code=503,
            detail="Database service unavailable"
        )
    return db_svc


def validate_document_id_uuid(document_id: str) -> str:
    """
    Validate that document_id is a valid UUID. Raises HTTPException 400 if invalid.
    Use in routers for path/query/body document_id parameters.
    """
    try:
        UUID(document_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid document_id format. Must be a valid UUID."
        )
    return document_id


def validated_document_id_path(
    document_id: str = Path(..., description="Document UUID"),
) -> str:
    """
    FastAPI dependency: validates path param document_id as UUID, raises 400 if invalid.
    Use as Depends(validated_document_id_path) for routes with path document_id.
    """
    return validate_document_id_uuid(document_id)


def conversation_id_is_provided(conversation_id: Optional[str]) -> bool:
    """
    Return True if the client sent a usable, non-sentinel conversation id.

    Clients (e.g. JavaScript) sometimes send the literal strings \"undefined\" or \"null\"
    when a value is missing; those must be treated as absent.
    """
    if conversation_id is None:
        return False
    s = str(conversation_id).strip()
    if not s:
        return False
    if s.lower() in ("undefined", "null"):
        return False
    return True


def resolve_conversation_id(conversation_id: Optional[str]) -> str:
    """
    Return conversation_id if provided, otherwise a new UUID string.
    Use in query and content_generation routers for request.conversation_id.
    """
    if conversation_id_is_provided(conversation_id):
        return str(conversation_id).strip()
    return str(uuid4())


def resolve_and_log_conversation_id(conversation_id: Optional[str], log: logging.Logger) -> str:
    """
    Resolve conversation_id (use provided or generate new) and log which was used.
    Shared helper for query and content_generation routers to avoid duplication.
    """
    resolved = resolve_conversation_id(conversation_id)
    if conversation_id_is_provided(conversation_id):
        log.info("Using provided conversation_id: %s", resolved)
    else:
        log.info("Generated new conversation_id: %s", resolved)
    return resolved