"""
Standardized exception classes and error handling utilities for IRIS Co-Pilot
"""

from typing import Optional, Dict, Any
from enum import Enum


class ErrorCode(Enum):
    """Standard error codes for the application"""
    # Document Processing Errors
    DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"
    DOCUMENT_PROCESSING_FAILED = "DOCUMENT_PROCESSING_FAILED"
    DOCUMENT_VALIDATION_FAILED = "DOCUMENT_VALIDATION_FAILED"
    DOCUMENT_CONVERSION_FAILED = "DOCUMENT_CONVERSION_FAILED"
    
    # File Operation Errors
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    FILE_READ_ERROR = "FILE_READ_ERROR"
    FILE_WRITE_ERROR = "FILE_WRITE_ERROR"
    FILE_PERMISSION_ERROR = "FILE_PERMISSION_ERROR"
    
    # Vector Service Errors
    VECTOR_STORE_ERROR = "VECTOR_STORE_ERROR"
    EMBEDDING_GENERATION_ERROR = "EMBEDDING_GENERATION_ERROR"
    VECTOR_SEARCH_ERROR = "VECTOR_SEARCH_ERROR"
    
    # LLM Service Errors
    LLM_API_ERROR = "LLM_API_ERROR"
    LLM_TIMEOUT_ERROR = "LLM_TIMEOUT_ERROR"
    LLM_QUOTA_EXCEEDED = "LLM_QUOTA_EXCEEDED"
    
    # Database Errors
    DATABASE_CONNECTION_ERROR = "DATABASE_CONNECTION_ERROR"
    DATABASE_QUERY_ERROR = "DATABASE_QUERY_ERROR"
    
    # Validation Errors
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_FORMAT = "INVALID_FORMAT"
    MISSING_REQUIRED_FIELD = "MISSING_REQUIRED_FIELD"
    
    # System Errors
    SYSTEM_TIMEOUT = "SYSTEM_TIMEOUT"
    RESOURCE_EXHAUSTED = "RESOURCE_EXHAUSTED"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"


class BaseError(Exception):
    """Base exception class for all application errors"""
    
    def __init__(
        self, 
        message: str, 
        error_code: ErrorCode, 
        details: Optional[Dict[str, Any]] = None,
        original_error: Optional[Exception] = None
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        self.original_error = original_error
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary format"""
        result = {
            "error_code": self.error_code.value,
            "message": self.message,
            "details": self.details
        }
        if self.original_error:
            result["original_error"] = str(self.original_error)
        return result


class DocumentProcessingError(BaseError):
    """Errors related to document processing operations"""
    pass


class VectorServiceError(BaseError):
    """Errors related to vector operations"""
    pass


class LLMServiceError(BaseError):
    """Errors related to LLM operations"""
    pass


class DatabaseError(BaseError):
    """Errors related to database operations"""
    pass


class ValidationError(BaseError):
    """Errors related to input validation"""
    pass


class SystemError(BaseError):
    """Errors related to system operations"""
    pass


class ErrorResult:
    """Standardized error result for functions that can fail"""
    
    def __init__(self, error: BaseError):
        self.error = error
        self.is_error = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": False,
            "error": self.error.to_dict()
        }


class SuccessResult:
    """Standardized success result for functions"""
    
    def __init__(self, data: Any = None):
        self.data = data
        self.is_error = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": True,
            "data": self.data
        }


# Type alias for function results
Result = SuccessResult | ErrorResult


def handle_error(
    error: Exception, 
    error_code: ErrorCode, 
    context: str = "",
    details: Optional[Dict[str, Any]] = None
) -> ErrorResult:
    """
    Standardized error handling function
    
    Args:
        error: The original exception
        error_code: Standard error code
        context: Context description
        details: Additional error details
        
    Returns:
        ErrorResult with standardized format
    """
    message = f"{context}: {str(error)}" if context else str(error)
    
    # Map to appropriate exception type
    if error_code in [ErrorCode.DOCUMENT_NOT_FOUND, ErrorCode.DOCUMENT_PROCESSING_FAILED, 
                      ErrorCode.DOCUMENT_VALIDATION_FAILED, ErrorCode.DOCUMENT_CONVERSION_FAILED]:
        app_error = DocumentProcessingError(message, error_code, details, error)
    elif error_code in [ErrorCode.VECTOR_STORE_ERROR, ErrorCode.EMBEDDING_GENERATION_ERROR, 
                        ErrorCode.VECTOR_SEARCH_ERROR]:
        app_error = VectorServiceError(message, error_code, details, error)
    elif error_code in [ErrorCode.LLM_API_ERROR, ErrorCode.LLM_TIMEOUT_ERROR, ErrorCode.LLM_QUOTA_EXCEEDED]:
        app_error = LLMServiceError(message, error_code, details, error)
    elif error_code in [ErrorCode.DATABASE_CONNECTION_ERROR, ErrorCode.DATABASE_QUERY_ERROR]:
        app_error = DatabaseError(message, error_code, details, error)
    elif error_code in [ErrorCode.INVALID_INPUT, ErrorCode.INVALID_FORMAT, ErrorCode.MISSING_REQUIRED_FIELD]:
        app_error = ValidationError(message, error_code, details, error)
    else:
        app_error = SystemError(message, error_code, details, error)
    
    return ErrorResult(app_error)


def create_success_result(data: Any = None) -> SuccessResult:
    """Create a standardized success result"""
    return SuccessResult(data) 