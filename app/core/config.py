"""
Application configuration management using Pydantic BaseSettings
"""

import os
from typing import Optional, List
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator
from typing import Literal


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables
    """
    
    # API Configuration
    app_name: str = Field(default="IRIS Co-Pilot", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    debug: bool = Field(default=False, description="Debug mode")
    
    # API Key Authentication
    valid_api_keys_str: Optional[str] = Field(
        default=None,
        alias="VALID_API_KEYS",
        description="Comma-separated list of valid API keys. Format: iris-sk-{24 characters} (32 total)"
    )
    
    @property
    def valid_api_keys(self) -> List[str]:
        """Get valid API keys as a list, with default if not set"""
        if self.valid_api_keys_str:
            parsed = [key.strip() for key in self.valid_api_keys_str.split(',') if key.strip()]
            return parsed if parsed else ["iris-sk-123456789012345678901234"]
        return ["iris-sk-123456789012345678901234"]  # Default test key
    
    # Rate Limiting Configuration
    rate_limit_per_minute: int = Field(
        default=100,
        description="Maximum number of requests allowed per IP per time window"
    )
    rate_limit_window_seconds: int = Field(
        default=60,
        description="Time window in seconds for rate limiting"
    )
    
    # Security Configuration
    allowed_origins_str: Optional[str] = Field(
        default=None,
        alias="ALLOWED_ORIGINS",
        description="Allowed CORS origins (comma-separated). Empty blocks all. Example: https://yourdomain.com,https://app.yourdomain.com"
    )
    
    @property
    def allowed_origins(self) -> List[str]:
        """Get allowed origins as a list"""
        if self.allowed_origins_str:
            return [origin.strip() for origin in self.allowed_origins_str.split(',') if origin.strip()]
        return []
    
    allowed_callback_hosts_str: Optional[str] = Field(
        default=None,
        alias="ALLOWED_CALLBACK_HOSTS",
        description="Allowed callback URL hosts (comma-separated). Empty blocks all. Example: yourdomain.com,app.yourdomain.com"
    )
    
    @property
    def allowed_callback_hosts(self) -> List[str]:
        """Get allowed callback hosts as a list"""
        if self.allowed_callback_hosts_str:
            return [host.strip() for host in self.allowed_callback_hosts_str.split(',') if host.strip()]
        return []
    
    max_request_size_mb: int = Field(
        default=100,
        description="Maximum request body size in MB"
    )
    
    enable_swagger_ui: bool = Field(
        default=True,
        description="Enable Swagger UI at /docs endpoint. Set to False in production for security"
    )
    
    # Server Configuration
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=7429, description="Server port")
    
    # LLM Provider Selection
    llm_provider: Literal["azure", "openrouter"] = Field(
        default="azure",
        description="LLM provider to use. Defaults to Azure OpenAI"
    )

    # Azure OpenAI Configuration
    azure_openai_api_key: Optional[str] = Field(
        default=None,
        description="Azure OpenAI API key"
    )
    azure_openai_base_url: Optional[str] = Field(
        default=None,
        description="Azure OpenAI base URL (e.g., https://<resource>.openai.azure.com)"
    )
    azure_openai_deployment: Optional[str] = Field(
        default=None,
        description="Azure OpenAI deployment name to use as model when provider=azure"
    )

    # OpenRouter API Configuration
    openrouter_api_key: Optional[str] = Field(
        default=None,
        description="OpenRouter API key for LLM access"
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        description="OpenRouter API base URL"
    )
    tool_call_model: str = Field(
        default="gpt-4.1",
        description="LLM model to use for function calling and main interactions"
    )
    final_call_model: str = Field(
        default="gpt-4.1",
        description="LLM model to use for final answer generation and evaluation"
    )
    content_generation_model: str = Field(
        default="gpt-4.1",
        description="LLM model to use for content generation (query generation and synthesis)"
    )
    table_processing_model: str = Field(
        default="gpt-4.1",
        description="LLM model to use for table processing and summarization during document processing"
    )
    
    # File Processing Configuration
    processed_docs_dir: str = Field(
        default="processed_docs",
        description="Directory for storing processed documents"
    )
    max_file_size: int = Field(
        default=150 * 1024 * 1024,  # 150MB
        description="Maximum file size in bytes"
    )
    allowed_file_types: str = Field(
        default=".docx,.pdf",
        description="Allowed file extensions (comma-separated)"
    )
    
    @property
    def allowed_file_types_list(self) -> list[str]:
        """Get allowed file types as a list"""
        if isinstance(self.allowed_file_types, str):
            return [ext.strip() for ext in self.allowed_file_types.split(',') if ext.strip()]
        return self.allowed_file_types
    mandatory_pdf_size_mb: int = Field(
        default=50,
        description="Size threshold in MB above which PDF upload is mandatory for DOCX files"
    )
    
    # Logging Configuration
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format string"
    )
    log_dir: str = Field(default="logs", description="Directory for log files")
    service_name: str = Field(default="iris_copilot", description="Service name used in log filenames (e.g. iris_copilot_2025-02-03.log)")
    
    # Document Processing Configuration
    pdf_dpi: int = Field(default=300, description="DPI for PDF image extraction")
    libreoffice_timeout: int = Field(default=900, description="LibreOffice conversion timeout in seconds (15 minutes)")
    allow_fallback_conversion: bool = Field(default=False, description="Allow fallback text-only conversion when LibreOffice fails")
    store_images: bool = Field(default=False, description="Whether to store images during document processing")
    store_csv_tables: bool = Field(default=True, description="Whether to store CSV table files (not needed with Qdrant semantic search)")
    store_text_contents: bool = Field(default=True, description="Whether to store individual page text files (not needed with Qdrant semantic search)")
    use_metadata_json: bool = Field(default=True, description="Whether to dynamically load table metadata from JSON files for function definitions (faster) vs static function definitions")
    
    # Retrieval Configuration   
    bm25_k1: float = Field(default=1.2, description="BM25 k1 parameter")
    bm25_b: float = Field(default=0.75, description="BM25 b parameter")
    
    # Chatbot Configuration
    max_function_call_iterations: int = Field(
        default=5, 
        description="Maximum number of function call iterations to prevent infinite loops"
    )
    
    # Table Processing Configuration
    table_batch_size_default: int = Field(
        default=5,
        description="Default batch size for table processing when content is large"
    )
    table_batch_max_tokens: int = Field(
        default=4000,
        description="Maximum tokens per batch for table processing (1 token ≈ 4 chars)"
    )
    table_batch_chars_per_token: int = Field(
        default=4,
        description="Estimated characters per token for token calculation"
    )
    table_batch_size_max: int = Field(
        default=10,
        description="Maximum batch size for table processing when content is small"
    )
    max_concurrent_table_batches: int = Field(
        default=30,
        description="Maximum number of table batches to process concurrently to avoid overwhelming the API"
    )

    # Table Classification Configuration
    min_table_cells_threshold: int = Field(
        default=25,
        description="Minimum number of cells (rows * columns) for a table to be classified as core financial statements. Tables smaller than this will be marked as 'Other' unless they are priority tables."
    )
    
    # MongoDB Configuration
    mongo_connection_string: Optional[str] = Field(
        default=None,
        alias="MONGO_CONNECTION_STRING",
        description="Full MongoDB connection string (takes precedence over individual settings)"
    )
    mongo_user: str = Field(default="admin", description="MongoDB username")
    mongo_password: str = Field(default="password", description="MongoDB password")
    mongo_host: str = Field(default="mongo", description="MongoDB host")
    mongo_port: int = Field(default=27017, description="MongoDB port")
    mongo_db_name: str = Field(default="iris_copilot", description="MongoDB database name")
    
    # Qdrant Configuration
    qdrant_url: Optional[str] = Field(
        default=None,
        alias="QDRANT_URL",
        description="Full Qdrant endpoint URL (https://<cluster-id>.<region>.cloud.qdrant.io)"
    )
    qdrant_api_key: Optional[str] = Field(
        default=None,
        alias="QDRANT_API_KEY",
        description="API key for authenticating with managed Qdrant clusters"
    )
    qdrant_host: str = Field(default="qdrant", description="Qdrant host (Docker service name)")
    qdrant_port: int = Field(default=6333, description="Qdrant HTTP API port")
    qdrant_grpc_port: int = Field(default=6334, description="Qdrant gRPC API port")
    qdrant_collection_name: str = Field(default="iris_documents", description="Qdrant collection name for documents")
    
    # Embedding Configuration
    embedding_model_name: str = Field(
        default="Snowflake/snowflake-arctic-embed-s",
        description="Embedding model name (32M params, 384D, optimized for business/financial content)"
    )
    embedding_dimension: int = Field(default=384, description="Embedding vector dimension")
    chunk_size: int = Field(default=400, description="Chunk size in words for document chunking")
    chunk_overlap: int = Field(default=50, description="Chunk overlap in words (10-15%)")
    min_chunk_size: int = Field(default=100, description="Minimum chunk size in words")
    max_chunk_size: int = Field(default=500, description="Maximum chunk size in words")
    
    # Inference Server (serves embedding + reranking models via HTTP)
    ml_models_service_url: str = Field(
        default="http://inference-server:6847",
        description="URL of the inference server (embedding + reranking). Use http://localhost:6847 for local dev."
    )
    
    # Reranking Configuration
    enable_reranking: bool = Field(default=True, description="Enable semantic reranking using cross-encoder models")
    preload_reranking: bool = Field(default=True, description="Preload reranking model during startup (slower startup, faster inference)")
    reranking_model_name: str = Field(
        # default="BAAI/bge-reranker-v2-m3",
        default="cross-encoder/ms-marco-MiniLM-L12-v2",  # Fast and small (~90MB)
        # Alternative models to use (set RERANKING_MODEL_NAME env var):
        # "BAAI/bge-reranker-v2-m3"              # More accurate but large (~1.3GB)
        # "BAAI/bge-reranker-base"               # Medium size
        # "cross-encoder/ms-marco-MiniLM-L-2-v2" # Smallest (~40MB)
        description="Cross-encoder model for reranking. Set RERANKING_MODEL_NAME env var to override."
    )
    rerank_top_k: int = Field(default=50, description="Number of candidates to retrieve for reranking")
    
    @property
    def mongo_url(self) -> str:
        """
        Construct MongoDB connection URI from settings
        """
        if self.mongo_connection_string:
            return self.mongo_connection_string
        return f"mongodb://{self.mongo_user}:{self.mongo_password}@{self.mongo_host}:{self.mongo_port}/{self.mongo_db_name}?authSource=admin"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"  # Allow extra environment variables


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """
    Get application settings instance
    """
    return settings 