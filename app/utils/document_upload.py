"""
Document upload parsing and validation for the document processing endpoint.

Extracts file validation, MIME checks, and DOCX/PDF branching into a single helper
so the router stays thin and logic is testable/reusable.
"""

from dataclasses import dataclass
from typing import List, Optional

from fastapi import HTTPException, UploadFile

from app.utils.security import sanitize_filename, validate_file_mime_type


def _max_file_size_mb(max_file_size_bytes: Optional[int]) -> float:
    """Convert max file size from bytes to MB for error messages."""
    if max_file_size_bytes is None:
        return 0.0
    return max_file_size_bytes / (1024 * 1024)


@dataclass
class DocumentUploadResult:
    """Result of parsing and validating an upload for document processing."""

    document_id: str
    docx_content: Optional[bytes]
    pdf_content: Optional[bytes]
    docx_filename: Optional[str]
    pdf_filename: Optional[str]
    filename_for_processing: str
    sanitized_filename: str
    is_pdf: bool
    file_size_mb: float


async def parse_and_validate_upload(
    file: UploadFile,
    pdf_file: Optional[UploadFile],
    document_id: str,
    allowed_file_types_list: List[str],
    mandatory_pdf_size_mb: float,
    max_file_size_bytes: Optional[int] = None,
) -> DocumentUploadResult:
    """
    Validate the main file and PDF. For DOCX uploads both DOCX and PDF are required; for PDF-only, provide the PDF as file. Returns content and filenames for the processor.

    Raises HTTPException (400/413) on validation errors.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    file_content = await file.read()
    if len(file_content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if max_file_size_bytes is not None and len(file_content) > max_file_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File too large. Maximum size is {_max_file_size_mb(max_file_size_bytes):.0f}MB. "
                f"Uploaded file is {len(file_content) / (1024 * 1024):.1f}MB."
            ),
        )

    sanitized_filename = sanitize_filename(file.filename)
    file_extension = sanitized_filename.lower().split(".")[-1]
    if f".{file_extension}" not in allowed_file_types_list:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed types: {', '.join(allowed_file_types_list)}",
        )

    is_valid, error_msg = validate_file_mime_type(
        file_content, sanitized_filename, allowed_file_types_list
    )
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)

    file_size_mb = len(file_content) / (1024 * 1024)
    is_docx = file_extension == "docx"
    is_pdf = file_extension == "pdf"

    docx_content: Optional[bytes] = None
    pdf_content: Optional[bytes] = None
    docx_filename: Optional[str] = None
    pdf_filename: Optional[str] = None
    filename_for_processing: str = sanitized_filename

    if is_docx and pdf_file and pdf_file.filename:
        sanitized_pdf_filename = sanitize_filename(pdf_file.filename)
        pdf_content = await pdf_file.read()
        if len(pdf_content) == 0:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty")
        pdf_ext = sanitized_pdf_filename.lower().split(".")[-1]
        if pdf_ext != "pdf":
            raise HTTPException(status_code=400, detail="PDF file must have .pdf extension")
        is_valid_pdf, pdf_error = validate_file_mime_type(
            pdf_content, sanitized_pdf_filename, [".pdf"]
        )
        if not is_valid_pdf:
            raise HTTPException(status_code=400, detail=pdf_error)
        docx_content = file_content
        docx_filename = sanitized_filename
        pdf_filename = sanitized_pdf_filename
        filename_for_processing = sanitized_filename

    elif is_docx:
        raise HTTPException(
            status_code=400,
            detail=(
                "Both DOCX and PDF are required. Upload the DOCX as 'file' and the PDF as 'pdf_file'."
            ),
        )

    elif is_pdf:
        pdf_content = file_content
        pdf_filename = sanitized_filename
        filename_for_processing = sanitized_filename

    else:
        docx_content = file_content
        docx_filename = sanitized_filename
        filename_for_processing = sanitized_filename

    return DocumentUploadResult(
        document_id=document_id,
        docx_content=docx_content,
        pdf_content=pdf_content,
        docx_filename=docx_filename,
        pdf_filename=pdf_filename,
        filename_for_processing=filename_for_processing,
        sanitized_filename=sanitized_filename,
        is_pdf=is_pdf,
        file_size_mb=file_size_mb,
    )
