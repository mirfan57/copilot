"""
API Key and User ID authentication for IRIS Co-Pilot.
Validates X-API-Key header (format: iris-sk-{24 characters}) and handles X-User-Id header.
If X-User-Id is missing or empty, user_id is left unset (None).
"""

from fastapi import Header, HTTPException, Request
from typing import Optional, Tuple
from app.core.config import get_settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

USER_ID_HEADER = "X-User-Id"


def _is_auth_exempt_path(path: str) -> bool:
    """Return True if path is exempt from auth (health, root, docs)."""
    if path in ["/health", "/"]:
        return True
    if path.endswith("/health"):
        return True
    if path in ["/docs", "/redoc"] or path.startswith("/docs/") or path.startswith("/openapi"):
        return True
    return False


def validate_api_key_format(api_key: str) -> bool:
    """
    Validate API key format: iris-sk-{24 characters} = 32 total
    
    Args:
        api_key: API key to validate
        
    Returns:
        bool: True if format is valid
    """
    if not api_key:
        return False
    
    # Check length (32 characters total)
    if len(api_key) != 32:
        return False
    
    # Check prefix
    if not api_key.startswith("iris-sk-"):
        return False
    
    # Check remaining characters (24 after "iris-sk-")
    remaining = api_key[8:]  # After "iris-sk-"
    if len(remaining) != 24:
        return False
    
    # Check if remaining characters are alphanumeric (optional: can be more permissive)
    return remaining.isalnum() or all(c.isalnum() or c in ['-', '_'] for c in remaining)


async def validate_request_auth(request: Request) -> Tuple[Optional[str], str]:
    """
    Validate X-User-Id (optional) and X-API-Key (required) for the request. Call from auth middleware only.
    Returns (user_id, api_key). If X-User-Id is missing/blank, user_id will be None.
    Raises HTTPException 401 for invalid/missing API key; 500 on unexpected errors.
    """
    try:
        headers = getattr(request, "headers", None)
        if not headers:
            logger.error("Request has no headers object")
            raise HTTPException(status_code=500, detail="Invalid request state")
        raw_user_id = headers.get(USER_ID_HEADER) or headers.get("User-Id")
        if raw_user_id and str(raw_user_id).strip():
            user_id = str(raw_user_id).strip()
        else:
            user_id = None
            logger.info(
                "No X-User-Id provided for %s %s; user_id will be None",
                request.method,
                request.url.path,
            )

        x_api_key = headers.get("X-API-Key")
        if not x_api_key:
            logger.warning(
                "API key missing for %s %s user_id=%s",
                request.method,
                request.url.path,
                user_id,
            )
            raise HTTPException(status_code=401, detail="Missing X-API-Key header")
        if not validate_api_key_format(x_api_key):
            logger.warning("Invalid API key format for user_id=%s", user_id)
            raise HTTPException(
                status_code=401,
                detail="Invalid API key format. Must be: iris-sk-{24 characters} (32 total)"
            )
        settings = get_settings()
        valid_keys = getattr(settings, "valid_api_keys", None)
        if valid_keys is None:
            valid_keys = []
        if not isinstance(valid_keys, (list, set, tuple)):
            valid_keys = list(valid_keys) if valid_keys else []
        if x_api_key not in valid_keys:
            logger.warning("Invalid API key attempted for user_id=%s", user_id)
            raise HTTPException(status_code=401, detail="Invalid API key")

        return user_id, x_api_key
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error during auth validation: %s", e)
        raise HTTPException(status_code=500, detail="Authentication check failed") from e


async def verify_api_key(request: Request) -> str:
    """
    FastAPI dependency: return API key set by auth middleware on request.state.
    Auth middleware runs first and validates X-API-Key and X-User-Id; routers use this for consistent interface.
    """
    if _is_auth_exempt_path(request.url.path):
        return "health_check"
    api_key = getattr(request.state, "api_key", None)
    if not api_key:
        logger.warning(f"API key not set on request.state for {request.method} {request.url.path}")
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")
    return api_key


def extract_azure_credentials(request: Request) -> Optional[dict]:
    """
    Extract Azure OpenAI credentials from request headers.
    Priority: Headers > Environment variables
    
    Args:
        request: FastAPI request object
        
    Returns:
        dict with 'api_key' and 'endpoint' if headers are present, None otherwise
        Format: {'api_key': str, 'endpoint': str} or None
    """
    settings = get_settings()
    
    # Extract from headers (case-insensitive)
    azure_key = None
    azure_endpoint = None
    
    # Check for x-azure-key header
    if "x-azure-key" in request.headers:
        azure_key = request.headers.get("x-azure-key")
    elif "X-Azure-Key" in request.headers:
        azure_key = request.headers.get("X-Azure-Key")
    
    # Check for x-azure-endpoint header
    if "x-azure-endpoint" in request.headers:
        azure_endpoint = request.headers.get("x-azure-endpoint")
    elif "X-Azure-Endpoint" in request.headers:
        azure_endpoint = request.headers.get("X-Azure-Endpoint")
    
    # If both headers are present, use them (header priority)
    if azure_key and azure_endpoint:
        logger.info("✅ Azure credentials: USING REQUEST HEADERS (x-azure-key, x-azure-endpoint)")
        return {
            "api_key": azure_key.strip(),
            "endpoint": azure_endpoint.strip()
        }
    
    # If only one header is present, log warning and use env for both
    if azure_key or azure_endpoint:
        logger.warning("⚠️  Partial Azure credentials in headers - both required. Falling back to .env")
    
    # Fall back to environment variables
    if settings.azure_openai_api_key and settings.azure_openai_base_url:
        logger.info("✅ Azure credentials: USING ENVIRONMENT VARIABLES (.env)")
        return {
            "api_key": settings.azure_openai_api_key,
            "endpoint": settings.azure_openai_base_url
        }
    
    # No credentials available
    logger.warning("❌ No Azure credentials found in headers or environment")
    return None