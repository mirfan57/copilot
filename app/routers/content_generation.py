"""
Content Generation router - handles AI-powered content generation with intelligent information retrieval
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Depends, Request
import time

from app.utils.models import ContentGenerationRequest, ContentGenerationResponse
from app.utils.logging_config import get_logger
from app.core.auth import verify_api_key, extract_azure_credentials
from app.core.dependencies import (
    get_content_generation_service,
    get_db_service,
    get_vector_service,
    get_retrieval_service,
    validate_document_id_uuid,
    resolve_and_log_conversation_id,
    resolve_conversation_id,
)

logger = get_logger(__name__)
router = APIRouter(prefix="/content-generation", tags=["content-generation"])

@router.post(
    "/generate",
    response_model=ContentGenerationResponse,
    summary="Generate AI-powered content from documents",
    response_description="Generated content with sources and metadata",
    responses={
        200: {"description": "Content generated successfully"},
        400: {"description": "Invalid document_id or content request format"},
        401: {"description": "Missing or invalid API key"},
        404: {"description": "Document not found"},
        500: {"description": "Content generation failed"}
    }
)
async def generate_content(
    http_request: Request,
    request: ContentGenerationRequest,
    _api_key: str = Depends(verify_api_key)
):
    """
    Generate comprehensive content using AI with intelligent information retrieval
    
    This endpoint allows users to request AI-generated content based on their processed documents.
    The AI assistant automatically:
    
    1. **Analyzes the content request** to understand what type of content is needed
    2. **Generates targeted search queries** using OpenAI function calling
    3. **Retrieves relevant information** by calling the existing query endpoint
    4. **Synthesizes comprehensive content** combining all gathered information
    
    **Example content requests:**
    - "Generate an MD&A section about Q2 2025 performance and seasonal factors"
    - "Create a risk analysis section covering macroeconomic factors and trade risks"
    - "Write an executive summary highlighting key financial metrics and growth trends"
    - "Generate a competitive analysis section based on the available data"
    
    The system will automatically determine what information to search for and combine 
    multiple data sources to create coherent, professional content.
    
    **Request Body:**
    - `document_id`: UUID of a previously processed document
    - `content_request`: Description of content to generate (1-5000 characters)
    - `conversation_id`: Optional - for maintaining conversation context
    - `enable_reranking`: Optional - override reranking setting
    
    **Optional headers (same as /query):**
    - `X-User-Id`: Multi-tenant user id; must match document processing for correct vector retrieval.
    - `x-azure-key` / `x-azure-endpoint`: Per-request Azure OpenAI overrides when applicable.
    
    **Response includes:**
    - Generated content (markdown format)
    - List of queries used to gather information
    - Sources consulted
    - Token usage and cost
    - File paths to saved content
    
    **Example Usage:**
    ```bash
    curl -X POST "https://api.example.com/api/v1/content-generation/generate" \\
      -H "X-API-Key: iris-sk-123456789012345678901234" \\
      -H "Content-Type: application/json" \\
      -d '{
        "document_id": "123e4567-e89b-12d3-a456-426614174000",
        "content_request": "Generate an MD&A section about Q2 2025 performance"
      }'
    ```
    """
    start_time = time.time()
    resolved_conversation_id: Optional[str] = None

    try:
        logger.info(f"Received content generation request for document {request.document_id}, conversation_id: {request.conversation_id}")
        logger.info(f"Content request: {request.content_request[:200]}{'...' if len(request.content_request) > 200 else ''}")

        validate_document_id_uuid(request.document_id)
        resolved_conversation_id = resolve_and_log_conversation_id(request.conversation_id, logger)

        user_id = getattr(http_request.state, "user_id", None)

        retrieval_service = get_retrieval_service()
        if not retrieval_service._validate_document_exists(request.document_id):
            raise HTTPException(
                status_code=404,
                detail="Document not found or not processed. Please process the document first."
            )

        vector_service = get_vector_service()
        if user_id:
            doc_collection = f"iris_doc_{user_id}"
            table_collection = f"iris_tables_{user_id}"
        else:
            doc_collection = f"iris_doc_{request.document_id}"
            table_collection = f"iris_tables_{request.document_id}"
        try:
            doc_points = vector_service.count_document_points(request.document_id, doc_collection)
            table_points = vector_service.count_document_points(request.document_id, table_collection)
        except Exception as e:
            logger.error(
                "Failed to verify Qdrant points for document %s (user_id=%s, doc_collection=%s, table_collection=%s): %s",
                request.document_id,
                user_id,
                doc_collection,
                table_collection,
                str(e),
            )
            raise HTTPException(
                status_code=500,
                detail=f"Unable to verify document vectors. Error: {str(e)}",
            )

        if doc_points == 0 and table_points == 0:
            logger.warning(
                "No Qdrant points found for document %s (user_id=%s, doc_collection=%s, table_collection=%s). doc_points=%s table_points=%s",
                request.document_id,
                user_id,
                doc_collection,
                table_collection,
                doc_points,
                table_points,
            )
            if user_id:
                detail = (
                    "Document not processed or not found for this user. "
                    "Please process it first and ensure X-User-Id matches."
                )
            else:
                detail = (
                    "Document vectors not found for this document_id. "
                    "Please ensure the document was processed successfully."
                )
            raise HTTPException(status_code=404, detail=detail)

        azure_credentials = extract_azure_credentials(http_request)

        service = get_content_generation_service()
        response = await service.generate_content(
            document_id=request.document_id,
            content_request=request.content_request,
            conversation_id=resolved_conversation_id,
            enable_reranking=request.enable_reranking,
            user_id=user_id,
            azure_credentials=azure_credentials,
        )
        
        logger.info(f"Content generation completed for document {request.document_id} in {response.processing_time:.2f}s")
        logger.info(f"Generated {len(response.queries_used)} queries and consulted {len(response.sources_consulted)} sources")
        logger.info(f"Input tokens: {response.input_tokens}, Output tokens: {response.output_tokens}, Total cost: ${response.cost:.6f}")
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing content generation for document {request.document_id}: {str(e)}")
        fallback_conv = resolved_conversation_id or resolve_conversation_id(request.conversation_id)
        return ContentGenerationResponse(
            success=False,
            generated_content=f"Error generating content: {str(e)}",
            queries_used=[],
            sources_consulted=[],
            processing_time=time.time() - start_time,
            document_id=request.document_id,
            conversation_id=fallback_conv,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            meta_data=[],
            markdown_file_path=None,
            json_file_path=None
        )


@router.get("/health")
async def content_generation_health_check():
    """
    Health check endpoint for the content generation service.
    Verifies service init, database, and vector service (same dependency checks as main health).
    """
    status = "healthy"
    components = {}

    try:
        service = get_content_generation_service()
        components["content_generation"] = {
            "initialized": service is not None,
            "status": "healthy" if service is not None else "unhealthy"
        }
        if service is None:
            status = "degraded"
    except Exception as e:
        logger.warning("Content generation service initialization failed: %s", e)
        components["content_generation"] = {"initialized": False, "status": "unhealthy", "error": str(e)}
        status = "degraded"

    try:
        db_service = get_db_service()
        db_connected = db_service.is_connected()
        components["database"] = {"connected": db_connected, "status": "healthy" if db_connected else "unhealthy"}
        if not db_connected:
            status = "degraded"
    except Exception as e:
        components["database"] = {"connected": False, "status": "unhealthy", "error": str(e)}
        status = "degraded"

    try:
        vector_service = get_vector_service()
        vector_health = vector_service.health_check()
        components["vector_service"] = vector_health
        if vector_health.get("error") or not vector_health.get("qdrant_connected"):
            status = "degraded"
    except Exception as e:
        components["vector_service"] = {"status": "unhealthy", "error": str(e)}
        status = "degraded"

    return {
        "status": status,
        "service": "content-generation",
        "components": components,
        "message": "Content generation service is running and ready to generate AI-powered content using intelligent information retrieval"
    }
