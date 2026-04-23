"""
Pydantic models for the IRIS Co-Pilot application

This module contains all Pydantic models used throughout the application,
excluding the configuration model which remains in config.py.
"""

from typing import Dict, List, Optional, Any
from enum import Enum
from pydantic import BaseModel, Field

# Export all models for easy importing
__all__ = [
    "QueryRequest", "QueryResponse",
    "TextSearchResult", "TableSearchResult",
    "ChatMessage", "ChatResponse", "SourceMetadata",
    "ProcessType",
    "ContentGenerationRequest", "ContentGenerationResponse", "GeneratedQuery",
    "BatchDeleteRequest", "DocumentProcessingResponse"
]


# =============================================================================
# Source Metadata Models
# =============================================================================

class SourceMetadata(BaseModel):
    """Model for source metadata"""
    section_title: Optional[str] = Field(None, description="Title of the document section")
    page_number: int = Field(..., description="Page number where content was found")
    source_description: Optional[str] = Field(None, description="Brief description of the source")


# =============================================================================
# Query Models
# =============================================================================

class QueryRequest(BaseModel):
    """Request model for document queries"""
    document_id: str = Field(..., description="UUID of the processed document", examples=["123e4567-e89b-12d3-a456-426614174000"])
    query: str = Field(..., min_length=1, max_length=2000, description="User's query about the document", examples=["What is the main topic of this document?"])
    conversation_id: Optional[str] = Field(default=None, description="User-provided conversation thread identifier (can be any string, auto-generated UUID if not provided) - also used as session_id for callbacks", examples=["conv-123e4567-e89b-12d3-a456-426614174000"])
    enable_reranking: Optional[bool] = Field(default=None, description="Override global reranking setting for this query (None = use config default, True = force enable, False = force disable)", examples=[True])
    
    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "123e4567-e89b-12d3-a456-426614174000",
                "query": "What is the main topic of this document?",
                "conversation_id": "conv-123e4567-e89b-12d3-a456-426614174000",
                "enable_reranking": True
            }
        }


class QueryResponse(BaseModel):
    """Response model for document queries"""
    success: bool = Field(..., description="Whether the query was successful", examples=[True])
    answer: str = Field(..., description="AI assistant's answer to the query", examples=["The main topic of this document is financial analysis and quarterly performance review for Q2 2025."])
    context_used: Dict = Field(..., description="Information about what sources were used to answer the query", examples=[{"text_sources": 3, "table_sources": 1}])
    function_calls_made: List[Dict] = Field(..., description="List of search functions called during processing", examples=[[{"function": "search_text", "query": "main topic"}]])
    processing_time: float = Field(..., description="Time taken to process the query in seconds", examples=[2.45])
    document_id: str = Field(..., description="Document ID that was queried", examples=["123e4567-e89b-12d3-a456-426614174000"])
    conversation_id: str = Field(..., description="Conversation ID for this query thread", examples=["conv-123e4567-e89b-12d3-a456-426614174000"])
    input_tokens: int = Field(..., description="Total input tokens used in the query", examples=[1250])
    output_tokens: int = Field(..., description="Total output tokens generated in the query", examples=[350])
    cost: float = Field(..., description="Total cost of the query in USD", examples=[0.0125])
    meta_data: List[SourceMetadata] = Field(default_factory=list, description="Metadata about all sources used, including section titles and page numbers")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "answer": "The main topic of this document is financial analysis and quarterly performance review for Q2 2025.",
                "context_used": {"text_sources": 3, "table_sources": 1},
                "function_calls_made": [{"function": "search_text", "query": "main topic"}],
                "processing_time": 2.45,
                "document_id": "123e4567-e89b-12d3-a456-426614174000",
                "conversation_id": "conv-123e4567-e89b-12d3-a456-426614174000",
                "input_tokens": 1250,
                "output_tokens": 350,
                "cost": 0.0125,
                "meta_data": [{"section_title": "Executive Summary", "page_number": 1, "source_description": "Introduction section"}]
            }
        }


# =============================================================================
# Retrieval Models
# =============================================================================

class TextSearchResult(BaseModel):
    """Model for text search results"""
    page_number: int = Field(..., description="Page number where content was found")
    content: str = Field(..., description="Text content from the page")
    score: float = Field(..., description="Semantic similarity score")
    relevance_rank: int = Field(..., description="Rank of this result in the search results")


class TableSearchResult(BaseModel):
    """Model for table search results"""
    table_index: int = Field(..., description="Zero-based index of the table")
    content: str = Field(..., description="Plain text content of the table")
    markdown_content: str = Field(..., description="Markdown formatted content of the table")
    score: float = Field(..., description="Semantic similarity score")
    relevance_rank: int = Field(..., description="Rank of this result in the search results")
    table_metadata: Dict = Field(..., description="Metadata about the table structure")


# =============================================================================
# Chatbot Models
# =============================================================================

class ChatMessage(BaseModel):
    """Model for chat messages"""
    role: str = Field(..., description="Message role (system, user, assistant)")
    content: str = Field(..., description="Message content")
    tool_calls: Optional[List[Dict]] = Field(None, description="Tool calls made in this message")
    tool_call_id: Optional[str] = Field(None, description="Tool call ID for tool responses")


class ChatResponse(BaseModel):
    """Model for chat responses"""
    success: bool = Field(True, description="Whether the query completed successfully (no error)")
    error: Optional[str] = Field(None, description="Error message if success is False")
    answer: str = Field(..., description="AI assistant's answer")
    context_used: Dict[str, Any] = Field(..., description="Context information used for the answer")
    function_calls_made: List[Dict[str, Any]] = Field(..., description="Function calls made during processing")
    processing_time: float = Field(..., description="Time taken to process the request")
    input_tokens: int = Field(..., description="Number of input tokens used")
    output_tokens: int = Field(..., description="Number of output tokens generated")
    cost: float = Field(..., description="Cost of the request in USD")
    meta_data: List[SourceMetadata] = Field(default_factory=list, description="Metadata about all sources used, including section titles and page numbers")


# =============================================================================
# Callback Models
# =============================================================================

class ProcessType(str, Enum):
    """Process types for callbacks"""
    PROCESSING = "processing"
    QUERYING = "querying"


# =============================================================================
# Content Generation Models
# =============================================================================

class GeneratedQuery(BaseModel):
    """Model for queries generated by the content generation service"""
    query: str = Field(..., description="The generated search query")
    purpose: str = Field(..., description="Purpose or context of this query")

class ContentGenerationRequest(BaseModel):
    """Request model for content generation"""
    document_id: str = Field(..., description="UUID of the processed document", examples=["123e4567-e89b-12d3-a456-426614174000"])
    content_request: str = Field(..., min_length=1, max_length=5000, description="User's request for content generation (e.g., 'Generate MD&A section about Q2 2025 performance')", examples=["Generate an MD&A section about Q2 2025 performance and seasonal factors"])
    conversation_id: Optional[str] = Field(default=None, description="User-provided conversation thread identifier (can be any string, auto-generated UUID if not provided)", examples=["conv-123e4567-e89b-12d3-a456-426614174000"])
    enable_reranking: Optional[bool] = Field(default=None, description="Override global reranking setting for this query (None = use config default, True = force enable, False = force disable)", examples=[True])
    
    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "123e4567-e89b-12d3-a456-426614174000",
                "content_request": "Generate an MD&A section about Q2 2025 performance and seasonal factors",
                "conversation_id": "conv-123e4567-e89b-12d3-a456-426614174000",
                "enable_reranking": True
            }
        }

class ContentGenerationResponse(BaseModel):
    """Response model for content generation"""
    success: bool = Field(..., description="Whether the content generation was successful")
    generated_content: str = Field(..., description="The AI-generated content based on the request")
    queries_used: List[GeneratedQuery] = Field(..., description="List of queries that were generated and executed to gather information")
    sources_consulted: List[Dict] = Field(..., description="Information about all sources that were consulted during content generation")
    processing_time: float = Field(..., description="Time taken to generate the content in seconds")
    document_id: str = Field(..., description="Document ID that was used for content generation")
    conversation_id: str = Field(..., description="Conversation ID for this content generation request")
    input_tokens: int = Field(..., description="Total input tokens used in the content generation")
    output_tokens: int = Field(..., description="Total output tokens generated in the content generation")
    cost: float = Field(..., description="Total cost of the content generation in USD")
    meta_data: List[SourceMetadata] = Field(default_factory=list, description="Metadata about all sources used, including section titles and page numbers")
    markdown_file_path: Optional[str] = Field(default=None, description="Path to the saved markdown content file")
    json_file_path: Optional[str] = Field(default=None, description="Path to the saved JSON response file")


# =============================================================================
# Document Processing Models
# =============================================================================

class BatchDeleteRequest(BaseModel):
    """Request model for batch document deletion"""
    document_ids: List[str] = Field(..., description="List of document UUIDs to delete", examples=[["123e4567-e89b-12d3-a456-426614174000", "223e4567-e89b-12d3-a456-426614174001"]])
    confirm_deletion: bool = Field(False, description="Must be true to confirm deletion", examples=[True])
    
    class Config:
        json_schema_extra = {
            "example": {
                "document_ids": ["123e4567-e89b-12d3-a456-426614174000", "223e4567-e89b-12d3-a456-426614174001"],
                "confirm_deletion": True
            }
        }


class DocumentProcessingResponse(BaseModel):
    """Response model for document processing endpoint"""
    status: str = Field(..., description="Processing status", examples=["success"])
    message: str = Field(..., description="Processing message", examples=["Document processed successfully"])
    document_id: str = Field(..., description="Unique document identifier (UUID)", examples=["123e4567-e89b-12d3-a456-426614174000"])
    original_filename: str = Field(..., description="Original uploaded filename", examples=["sample_document.docx"])
    processed_filename: str = Field(..., description="Processed filename", examples=["sample_document.docx"])
    file_type: str = Field(..., description="File type (docx or pdf)", examples=["docx"])
    conversion_skipped: bool = Field(..., description="Whether PDF conversion was skipped", examples=[False])
    store_images_enabled: bool = Field(..., description="Whether image storage was enabled", examples=[False])
    input_tokens: int = Field(..., description="Total input tokens used during processing", examples=[1500])
    output_tokens: int = Field(..., description="Total output tokens used during processing", examples=[500])
    total_cost: float = Field(..., description="Total cost in USD for token usage", examples=[0.003])
    processing_time: float = Field(..., description="Total processing time in seconds", examples=[45.32])
    metadata: dict = Field(..., description="Detailed processing metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "message": "Document processed successfully",
                "document_id": "123e4567-e89b-12d3-a456-426614174000",
                "original_filename": "sample_document.docx",
                "processed_filename": "sample_document.docx",
                "file_type": "docx",
                "conversion_skipped": False,
                "store_images_enabled": False,
                "input_tokens": 1500,
                "output_tokens": 500,
                "total_cost": 0.003,
                "processing_time": 45.32,
                "metadata": {}
            }
        } 