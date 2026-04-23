"""
Document processing router - handles document ingestion and processing
"""

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from app.core.auth import extract_azure_credentials, verify_api_key
from app.core.config import get_settings
from app.core.dependencies import get_document_processor
from app.utils.document_upload import parse_and_validate_upload
from app.utils.logging_config import get_logger
from app.utils.models import DocumentProcessingResponse

logger = get_logger(__name__)
settings = get_settings()

router = APIRouter()


@router.post(
    "/process-document-intelligence",
    summary="Upload and process a document",
    response_description="Document processing result with document_id and token usage",
    response_model=DocumentProcessingResponse,
    responses={
        200: {
            "description": "Document processed successfully",
            "model": DocumentProcessingResponse
        },
        400: {"description": "Invalid file or validation error"},
        401: {"description": "Missing or invalid API key"},
        413: {"description": "File too large"}
    }
)
async def process_document_intelligence(
    request: Request,
    file: UploadFile = File(..., description="DOCX file (max 150MB). When uploading DOCX, you must also provide the PDF as pdf_file. For PDF-only, send the PDF here."),
    pdf_file: UploadFile = File(default=None, description="PDF file. Required when the main file is DOCX (provide both DOCX and PDF). Omit for PDF-only uploads."),
    store_images: bool = Form(default=False, description="Whether to store images during processing"),
    session_id: Optional[str] = Form(default=None, description="Session ID for callback updates"),
    _api_key: str = Depends(verify_api_key),
    document_processor = Depends(get_document_processor)
):
    """
    Process document intelligence endpoint
    
    Provide both DOCX and PDF: upload the DOCX as `file` and the PDF as `pdf_file`. We use your PDF and run conversion only when needed. For PDF-only processing, send the PDF as `file` and omit `pdf_file`.
    Automatically generates a unique document_id.
    
    **File Requirements:**
    - Both DOCX and PDF are required when uploading a document (DOCX as `file`, PDF as `pdf_file`). For PDF-only, provide the PDF as `file`.
    - Maximum file size: 150MB per file
    
    **Processing Steps:**
    1. File validation (type, size, MIME type)
    2. Text extraction from document
    3. Table detection and extraction
    4. Image extraction (if enabled)
    5. Vector embedding generation
    6. Storage in Qdrant vector database
    
    **Returns:**
    - `document_id`: UUID to use for subsequent queries
    - Processing metadata and statistics
    
    **Headers:**
    - `X-API-Key`: Required. API key (see Authentication).
    - `X-User-Id`: Optional. User identifier for multi-tenant mode. When provided, Qdrant collections are scoped per user (`iris_doc_{user_id}`, `iris_tables_{user_id}`). When omitted, document-scoped collections are used (`iris_doc_{document_id}`).

    **Optional Headers (Azure Credentials):**
    - `x-azure-key`: Azure OpenAI API key (overrides .env if provided)
    - `x-azure-endpoint`: Azure OpenAI endpoint URL (overrides .env if provided)
    - **Priority**: Headers > Environment Variables (.env)
    - **Note**: Both headers must be provided together. If only one is provided, falls back to .env

    **Example Usage:**
    ```bash
    # Upload both DOCX and PDF (required)
    curl -X POST "https://api.example.com/api/v1/process-document-intelligence" \\
      -H "X-API-Key: iris-sk-123456789012345678901234" \\
      -H "X-User-Id: your-user-id" \\
      -F "file=@document.docx" \\
      -F "pdf_file=@document.pdf" \\
      -F "store_images=true"
    ```
    """
    document_id = str(uuid.uuid4())
    logger.info(
        "Document processing started with generated document_id: %s, store_images: %s, session_id: %s",
        document_id, store_images, session_id,
    )

    try:
        upload = await parse_and_validate_upload(
            file=file,
            pdf_file=pdf_file,
            document_id=document_id,
            allowed_file_types_list=settings.allowed_file_types_list,
            mandatory_pdf_size_mb=settings.mandatory_pdf_size_mb,
            max_file_size_bytes=settings.max_file_size,
        )

        logger.info(
            "Processing file: %s with document_id: %s",
            upload.filename_for_processing, document_id,
        )

        user_id = getattr(request.state, "user_id", None)
        if not user_id:
            # Fallback behaviour: for legacy clients that don't send X-User-Id,
            # we will use document-scoped Qdrant collections:
            #   iris_doc_{document_id} / iris_tables_{document_id}
            # This keeps collection naming deterministic instead of inventing a
            # pseudo user id, while still supporting strict multi-tenant mode
            # when user_id is present.
            logger.warning(
                "user_id is missing on request.state in process_document_intelligence; "
                "falling back to document-scoped Qdrant collections using document_id"
            )

        azure_credentials = extract_azure_credentials(request)

        result = await document_processor.process_document(
            document_id=upload.document_id,
            docx_content=upload.docx_content,
            pdf_content=upload.pdf_content,
            docx_filename=upload.docx_filename,
            pdf_filename=upload.pdf_filename,
            filename=upload.filename_for_processing,
            store_images=store_images,
            session_id=session_id,
            azure_credentials=azure_credentials,
            user_id=user_id,
        )

        logger.info("Document processing completed successfully for document_id: %s", document_id)

        token_usage = result.get("token_usage", {})
        processing_time = result.get("processing_time", 0.0)
        conversion_skipped = upload.is_pdf or (upload.pdf_filename is not None)

        return {
            "status": "success",
            "message": "Document processed successfully",
            "document_id": document_id,
            "original_filename": upload.sanitized_filename,
            "processed_filename": upload.filename_for_processing,
            "file_type": "pdf" if conversion_skipped else "docx",
            "conversion_skipped": conversion_skipped,
            "store_images_enabled": store_images,
            "input_tokens": token_usage.get("input_tokens", 0),
            "output_tokens": token_usage.get("output_tokens", 0),
            "total_cost": token_usage.get("total_cost", 0.0),
            "processing_time": processing_time,
            "metadata": result,
        }
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        logger.error(f"Unexpected error processing document {document_id}: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "Internal server error during document processing",
                "message": str(e),
                "document_id": document_id
            }
        )
