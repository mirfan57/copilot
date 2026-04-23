"""
Main FastAPI application with CORS configuration and router setup
"""

# Initialize logging first before any other imports (configure_root_logger runs once on import of logging_config)
import logging
from app.utils.logging_config import configure_root_logger
configure_root_logger()

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.openapi.utils import get_openapi
import uvicorn
import time
from contextlib import asynccontextmanager
import httpx

from app.core.config import get_settings
from app.utils.logging_config import get_logger
from app.utils.security import sanitize_error_message
from app.core.auth import _is_auth_exempt_path, validate_request_auth
from app.routers import document_processing, query, content_generation, sessions
from app.core.dependencies import get_db_service, get_vector_service, close_database_connection, cleanup_vector_service
from app.core.rate_limiter import check_rate_limit
from app.services.llm_request_metrics import get_metrics_snapshot

# Initialize settings and logger
settings = get_settings()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager for startup and shutdown events
    """
    # Startup
    logger.info("Starting IRIS Co-Pilot application...")
    
    # Initialize dependency injection container
    try:
        from app.core.dependencies import setup_dependencies
        setup_dependencies()
        logger.info("Dependencies configured successfully")
    except Exception as e:
        logger.error(f"Dependency setup failed: {str(e)}")
    
    # Initialize database service (container singleton)
    try:
        db_service = get_db_service()
        if db_service.is_connected():
            logger.info("Database service initialized successfully")
        else:
            logger.warning("Database service failed to connect")
    except Exception as e:
        logger.error(f"Failed to initialize database service: {str(e)}")
    
    # Check vector service (Qdrant) connectivity at startup
    try:
        logger.info("Checking vector service (Qdrant) connectivity...")
        health = get_vector_service().health_check()
        
        if health.get("qdrant_connected"):
            logger.info(f"✅ Vector service (Qdrant) connected successfully")
        else:
            error_msg = health.get("error", "Unknown error")
            logger.error(f"❌ Vector service (Qdrant) connection failed: {error_msg}")
            logger.error("   Application will continue but document processing will fail!")
            logger.error("   Please check your QDRANT_URL and QDRANT_API_KEY in .env")
    except Exception as e:
        logger.error(f"❌ Failed to check vector service health: {str(e)}")
        logger.error("   Application will continue but document processing may fail!")
    
    # Ensure NLTK data is available (used by document_processor tokenizers)
    try:
        import nltk
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab', quiet=True)
        logger.info("NLTK tokenizer data ready")
    except Exception as e:
        logger.warning(f"NLTK data download failed (document processing may fail): {e}")

    # Check Inference Server connectivity (embedding + reranking models served separately)
    try:
        logger.info(f"Checking Inference Server connectivity at {settings.ml_models_service_url}...")
        ml_response = httpx.get(f"{settings.ml_models_service_url}/health", timeout=10.0)
        ml_health = ml_response.json()
        
        if ml_health.get("embedding_model_loaded"):
            logger.info(f"✅ Inference Server: embedding model loaded ({ml_health.get('embedding_model_name')})")
        else:
            logger.warning("⚠️  Inference Server: embedding model not yet loaded (will be available soon)")
        
        if settings.enable_reranking:
            if ml_health.get("reranking_model_loaded"):
                logger.info(f"✅ Inference Server: reranking model loaded ({ml_health.get('reranking_model_name')})")
            else:
                logger.warning("⚠️  Inference Server: reranking model not yet loaded (will be available soon)")
        else:
            logger.info("Reranking disabled in config")
    except Exception as e:
        logger.warning(f"⚠️  Inference Server not reachable at {settings.ml_models_service_url}: {e}")
        logger.warning("   Embedding/reranking will retry automatically when first needed")
    
    logger.info("Application startup complete")
    
    yield
    
    # Shutdown
    logger.info("Shutting down IRIS Co-Pilot application...")
    
    # Clean up vector service
    try:
        cleanup_vector_service()
    except Exception as e:
        logger.error(f"Error cleaning up vector service: {str(e)}")
    
    # Clean up reranking service HTTP client
    try:
        from app.services.reranking import cleanup_reranking_service
        cleanup_reranking_service()
        logger.info("Reranking service cleaned up")
    except Exception as e:
        logger.error(f"Error cleaning up reranking service: {str(e)}")
    
    # Close database connections
    try:
        close_database_connection()
        logger.info("Database connections closed")
    except Exception as e:
        logger.error(f"Error closing database connections: {str(e)}")
    
    logger.info("Application shutdown complete")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Intelligent document co-pilot for IRIS with LLM-powered querying capabilities and persistent conversation history",
    docs_url="/docs" if settings.enable_swagger_ui else None,
    redoc_url="/redoc" if settings.enable_swagger_ui else None,
    lifespan=lifespan
)

# Define API Key security scheme for Swagger UI
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# Add security scheme to OpenAPI schema
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    
    # Add API information
    openapi_schema["info"]["contact"] = {
        "name": "IRIS Co-Pilot API Support",
        "email": "support@irisbusiness.com"
    }
    openapi_schema["info"]["license"] = {
        "name": "Proprietary",
        "url": "https://irisbusiness.com"
    }
    
    # Add servers
    openapi_schema["servers"] = [
        {
            "url": "https://iriscopilot.prod.irisbusiness.com",
            "description": "Production server"
        },
        {
            "url": "http://localhost:7429",
            "description": "Local development server"
        }
    ]
    
    # Add tags with descriptions
    openapi_schema["tags"] = [
        {
            "name": "Document Processing",
            "description": "Endpoints for uploading, processing, and managing documents"
        },
        {
            "name": "Query",
            "description": "Endpoints for querying processed documents with AI-powered responses"
        },
        {
            "name": "Content Generation",
            "description": "Endpoints for AI-powered content generation based on documents"
        }
    ]
    
    # Add security schemes (X-API-Key required; X-User-Id optional, documented for Redoc/Swagger)
    openapi_schema["components"]["securitySchemes"] = {
        "ApiKeyAuth": {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key",
            "description": "API Key authentication (required). Format: iris-sk-{24 characters} (32 total). Example: iris-sk-123456789012345678901234"
        },
        "UserIdHeader": {
            "type": "apiKey",
            "in": "header",
            "name": "X-User-Id",
            "description": "Optional. User identifier for multi-tenant mode. When set, Qdrant collections are named iris_doc_{user_id} and iris_tables_{user_id}. When omitted, document-scoped collections are used (iris_doc_{document_id})."
        }
    }
    
    # Add global security requirement (makes "Authorize" button appear in Swagger UI; only ApiKeyAuth is enforced)
    openapi_schema["security"] = [{"ApiKeyAuth": []}]
    
    # Apply security to all endpoints except health and root
    for path, path_item in openapi_schema.get("paths", {}).items():
        if path not in ["/health", "/"]:
            for method in path_item.keys():
                if method.lower() in ["get", "post", "put", "delete", "patch"]:
                    if "security" not in path_item[method]:
                        path_item[method]["security"] = [{"ApiKeyAuth": []}]
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

# Configure CORS middleware - Allow all origins
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r".*",
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-User-Id"],
    expose_headers=["X-RateLimit-Limit", "X-RateLimit-Window", "Retry-After"]
)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """
    Enforce X-User-Id and X-API-Key on all non-exempt requests. Set request.state.user_id and request.state.api_key.
    IMPORTANT: Return JSONResponse for HTTPException instead of re-raising. HTTPException raised from
    middleware bubbles past FastAPI's ExceptionMiddleware and is not converted to a proper HTTP response,
    causing nginx to receive no/invalid response and return 502 Bad Gateway.
    """
    if _is_auth_exempt_path(request.url.path):
        return await call_next(request)
    try:
        user_id, api_key = await validate_request_auth(request)
        request.state.user_id = user_id
        request.state.api_key = api_key
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=dict(exc.headers) if getattr(exc, "headers", None) else {},
        )
    except Exception as e:
        logger.exception("Auth middleware error: %s", e)
        return JSONResponse(
            status_code=500,
            content={"detail": "Authentication check failed", "success": False},
        )
    return await call_next(request)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    """
    Middleware to add security headers to all responses
    """
    response = await call_next(request)
    
    # Add security headers
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    
    # Add HSTS header if HTTPS (should be set by nginx in production)
    if request.url.scheme == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    
    # Content Security Policy - exclude /docs and /redoc to allow Swagger UI resources
    is_docs_endpoint = request.url.path in ["/docs", "/redoc"] or request.url.path.startswith("/docs/")
    if not is_docs_endpoint:
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline';"
    
    return response


@app.middleware("http")
async def request_size_middleware(request: Request, call_next):
    """
    Middleware to enforce request size limits
    """
    max_size_bytes = settings.max_request_size_mb * 1024 * 1024
    
    # Check content-length header if present
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_size_bytes:
                logger.warning(f"Request size {content_length} bytes exceeds limit {max_size_bytes} bytes")
                return JSONResponse(
                    status_code=413,
                    content={
                        "success": False,
                        "error": "Request too large",
                        "message": f"Maximum request size is {settings.max_request_size_mb}MB"
                    }
                )
        except ValueError:
            pass  # Invalid content-length, let it proceed
    
    response = await call_next(request)
    return response


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """
    Middleware to enforce rate limiting per IP address
    Must be before log_requests middleware
    """
    try:
        await check_rate_limit(request)
    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={"detail": e.detail},
            headers=dict(e.headers) if getattr(e, "headers", None) else {},
        )
    response = await call_next(request)
    return response


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    Middleware to log all HTTP requests with timing and user_id (excluding health checks).
    Uses root logger so logs always reach the file handler (logs/<service>_<date>.log).
    """
    start_time = time.time()
    is_health_check = request.url.path.endswith("/health") or request.url.path in ["/health", "/"]
    user_id = getattr(request.state, "user_id", None) or request.headers.get("X-User-Id") or "n/a"
    root_log = logging.getLogger()

    if not is_health_check:
        root_log.info(f"Request: {request.method} {request.url} user_id={user_id}")

    response = await call_next(request)
    process_time = time.time() - start_time

    if not is_health_check:
        root_log.info(
            f"Response: {response.status_code} user_id={user_id} processing_time={process_time:.4f}s"
        )

    return response


@app.get("/health")
async def health_check():
    """
    Health check endpoint to verify API is running
    
    Returns:
        dict: Health status information
    """
    logger.debug("Health check requested")
    
    # Basic health status
    health_status = {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
        "timestamp": time.time(),
        "components": {}
    }
    
    # Check database connectivity
    try:
        db_service = get_db_service()
        health_status["components"]["database"] = {
            "status": "healthy" if db_service.is_connected() else "unhealthy",
            "connected": db_service.is_connected()
        }
    except Exception as e:
        health_status["components"]["database"] = {
            "status": "unhealthy",
            "error": str(e)
        }
    
    # Check vector service (Qdrant + embeddings)
    try:
        vector_health = get_vector_service().health_check()
        health_status["components"]["vector_service"] = vector_health
        
        # Update overall status if vector service is unhealthy
        if vector_health.get("error") or not vector_health.get("qdrant_connected"):
            health_status["status"] = "degraded"
            
    except Exception as e:
        health_status["components"]["vector_service"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "degraded"
    
    # Check Inference Server (embedding + reranking)
    try:
        ml_resp = httpx.get(f"{settings.ml_models_service_url}/health", timeout=10.0)
        ml_data = ml_resp.json()
        
        health_status["components"]["inference_server"] = {
            "status": ml_data.get("status", "unknown"),
            "url": settings.ml_models_service_url,
            "embedding_model_loaded": ml_data.get("embedding_model_loaded", False),
            "embedding_model_name": ml_data.get("embedding_model_name"),
            "reranking_enabled": ml_data.get("reranking_enabled", False),
            "reranking_model_loaded": ml_data.get("reranking_model_loaded", False),
            "reranking_model_name": ml_data.get("reranking_model_name"),
            "device": ml_data.get("device"),
        }
        
        if ml_data.get("status") != "healthy":
            health_status["status"] = "degraded"
            
    except Exception as e:
        health_status["components"]["inference_server"] = {
            "status": "unreachable",
            "url": settings.ml_models_service_url,
            "error": str(e)
        }
        health_status["status"] = "degraded"

    # Outbound LLM (Azure OpenAI) chat.completions volume — for IT / quota discussions
    health_status["components"]["llm_outbound_chat_completions"] = get_metrics_snapshot()
    
    return health_status


@app.get("/")
async def root():
    """
    Root endpoint with basic API information
    
    Returns:
        dict: API information
    """
    return {
        "message": f"Welcome to {settings.app_name}",
        "version": settings.app_version,
        "docs_url": "/docs",
        "health_check": "/health"
    }


# Include routers
app.include_router(
    document_processing.router,
    prefix="/api/v1",
    tags=["Document Processing"]
)

app.include_router(
    query.router,
    prefix="/api/v1",
    tags=["Query"]
)

app.include_router(
    content_generation.router,
    prefix="/api/v1",
    tags=["Content Generation"]
)

app.include_router(
    sessions.router,
    prefix="/api/v1",
    tags=["Sessions"]
)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Return HTTP exceptions (e.g. 429 rate limit) with correct status and body."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=dict(exc.headers) if getattr(exc, "headers", None) else {},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Global exception handler for unhandled errors
    Sanitizes error messages to prevent information disclosure
    
    Args:
        request: The request that caused the exception
        exc: The exception that was raised
    
    Returns:
        JSONResponse: Error response with success:false format
    """
    # Log full error details server-side
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    # Return sanitized error message to client
    error_message = sanitize_error_message(exc, debug_mode=settings.debug)
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "message": error_message,
            "request_id": id(request)
        }
    )


if __name__ == "__main__":
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    logger.info(f"Server will run on {settings.host}:{settings.port}")
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
        access_log=True,
        use_colors=False,  # Disable uvicorn colors to use our coloredlogs
        log_config=None,   # Disable uvicorn's logging config to use ours
        timeout_keep_alive=1800,  # Keep connections open longer for heavy processing
    ) 