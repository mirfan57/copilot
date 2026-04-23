"""
Query router - handles document querying with intelligent LLM-powered responses
"""

from fastapi import APIRouter, HTTPException, Depends, Request
import time

from app.utils.models import QueryRequest, QueryResponse
from app.utils.logging_config import get_logger
from app.core.auth import verify_api_key, extract_azure_credentials
from app.core.dependencies import (
    get_db_service,
    get_chatbot_service,
    get_conversation_persistence_service,
    get_retrieval_service,
    get_vector_service,
    validate_document_id_uuid,
    resolve_and_log_conversation_id,
)

logger = get_logger(__name__)
router = APIRouter(prefix="/query", tags=["query"])

@router.post(
    "/document",
    response_model=QueryResponse,
    summary="Query a processed document with AI",
    response_description="AI-powered response with context and metadata",
    responses={
        200: {"description": "Query processed successfully"},
        400: {"description": "Invalid document_id or query format"},
        401: {"description": "Missing or invalid API key"},
        404: {"description": "Document not found"},
        500: {"description": "Internal server error"}
    }
)
async def query_document(
    http_request: Request,
    request: QueryRequest,
    _api_key: str = Depends(verify_api_key)
):
    """
    Query a processed document using AI assistant with intelligent information retrieval and persistent conversation history
    
    This endpoint allows users to ask any question about their processed documents.
    The AI assistant automatically determines what type of information retrieval is needed:
    
    - **Text Search**: For general content, concepts, or narrative information
    - **Table Search**: For data, statistics, or structured information in tables  
    - **All Tables**: When needing to understand table structure or compare multiple tables
    
    The AI uses function calling to intelligently gather the right context and provide accurate answers.
    Conversation history is automatically managed using MongoDB for context-aware responses.
    
    **Example queries:**
    - "What is the main topic of this document?"
    - "Show me the sales data from the tables"
    - "What are the key findings and recommendations?"
    - "How many tables are in this document and what do they contain?"
    
    **Request Body:**
    - `document_id`: UUID of a previously processed document
    - `query`: Your question about the document (1-2000 characters)
    - `conversation_id`: Optional - for maintaining conversation context
    - `enable_reranking`: Optional - override reranking setting
    
    **Response includes:**
    - AI-generated answer
    - Sources used (text, tables, pages)
    - Token usage and cost
    - Processing time
    
    **Optional Headers (Azure Credentials):**
    - `x-azure-key`: Azure OpenAI API key (overrides .env if provided)
    - `x-azure-endpoint`: Azure OpenAI endpoint URL (overrides .env if provided)
    - **Priority**: Headers > Environment Variables (.env)
    - **Note**: Both headers must be provided together. If only one is provided, falls back to .env
    
    **Example Usage:**
    ```bash
    # Without Azure headers (uses .env)
    curl -X POST "https://api.example.com/api/v1/query/document" \\
      -H "X-API-Key: iris-sk-123456789012345678901234" \\
      -H "Content-Type: application/json" \\
      -d '{
        "document_id": "123e4567-e89b-12d3-a456-426614174000",
        "query": "What is the main topic of this document?"
      }'
    
    # With Azure headers (overrides .env)
    curl -X POST "https://api.example.com/api/v1/query/document" \\
      -H "X-API-Key: iris-sk-123456789012345678901234" \\
      -H "Content-Type: application/json" \\
      -H "x-azure-key: your-azure-api-key" \\
      -H "x-azure-endpoint: https://your-resource.openai.azure.com" \\
      -d '{
        "document_id": "123e4567-e89b-12d3-a456-426614174000",
        "query": "What is the main topic of this document?"
      }'
    ```
    """
    start_time = time.time()
    
    try:
        logger.info(f"Received query request for document {request.document_id}, conversation_id: {request.conversation_id}, enable_reranking: {request.enable_reranking}")

        validate_document_id_uuid(request.document_id)
        conversation_id = resolve_and_log_conversation_id(request.conversation_id, logger)

        user_id = getattr(http_request.state, "user_id", None)
        
        retrieval_service = get_retrieval_service()
        if not retrieval_service._validate_document_exists(request.document_id):
            raise HTTPException(
                status_code=404,
                detail="Document not found or not processed. Please process the document first."
            )
        
        vector_service = get_vector_service()
        # When user_id is available (normal multi-tenant mode), use per-user
        # collections. When user_id is missing (legacy/anonymous mode), fall
        # back to document-scoped collections derived from document_id so that
        # collection names are deterministic and match processing-time logic.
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
                str(e)
            )
            raise HTTPException(
                status_code=500,
                detail=f"Unable to verify document vectors. Error: {str(e)}"
            )
        
        if doc_points == 0 and table_points == 0:
            logger.warning(
                "No Qdrant points found for document %s (user_id=%s, doc_collection=%s, table_collection=%s). doc_points=%s table_points=%s",
                request.document_id,
                user_id,
                doc_collection,
                table_collection,
                doc_points,
                table_points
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
        
        # Get conversation history from database
        conversation_data = None
        conversation_history = None
        db_svc = get_db_service()
        if db_svc.is_connected():
            try:
                conversation_data = db_svc.get_conversation(
                    document_id=request.document_id,
                    conversation_id=conversation_id
                )
                if conversation_data:
                    conversation_history = conversation_data.get("history", [])
                    stored_system_prompt = conversation_data.get("system_prompt")
                    logger.info(f"Retrieved {len(conversation_history)} messages from conversation history")
                    if stored_system_prompt:
                        logger.info(f"Retrieved stored system prompt for conversation {conversation_id}")
            except Exception as e:
                logger.warning(f"Failed to retrieve conversation history: {str(e)}")
                conversation_history = None
        
        azure_credentials = extract_azure_credentials(http_request)
        
        service = get_chatbot_service()
        chat_response = await service.query_document(
            document_id=request.document_id,
            query=request.query,
            conversation_history=conversation_history,
            session_id=conversation_id,
            enable_reranking=request.enable_reranking,
            azure_credentials=azure_credentials,
            user_id=user_id
        )
        
        # Persist this turn (single place for format and save)
        persistence_svc = get_conversation_persistence_service()
        persistence_svc.save_turn(
            document_id=request.document_id,
            conversation_id=conversation_id,
            query=request.query,
            answer=chat_response.answer,
            conversation_history=conversation_history,
        )
        
        # Prepare response (success/error come from service, not answer wording)
        response = QueryResponse(
            success=chat_response.success,
            answer=chat_response.answer,
            context_used=chat_response.context_used,
            function_calls_made=chat_response.function_calls_made,
            processing_time=time.time() - start_time,
            document_id=request.document_id,
            conversation_id=conversation_id,
            input_tokens=chat_response.input_tokens,
            output_tokens=chat_response.output_tokens,
            cost=chat_response.cost,
            meta_data=chat_response.meta_data
        )
        
        if response.success:
            logger.info(f"Query processed successfully for document {request.document_id} in {response.processing_time:.2f}s - Input tokens: {response.input_tokens}, Output tokens: {response.output_tokens}, Total cost: ${response.cost:.6f}")
        else:
            logger.error(f"Query processing failed for document {request.document_id} in {response.processing_time:.2f}s - Input tokens: {response.input_tokens}, Output tokens: {response.output_tokens}, Total cost: ${response.cost:.6f}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing query for document {request.document_id}: {str(e)}")
        return QueryResponse(
            success=False,
            answer=f"I apologize, but I encountered an error while processing your query: {str(e)}",
            context_used={},
            function_calls_made=[],
            processing_time=time.time() - start_time,
            document_id=request.document_id,
            conversation_id=request.conversation_id or "unknown",
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            meta_data=[]
        )