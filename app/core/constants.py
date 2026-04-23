"""
Application constants to replace magic numbers and improve maintainability
"""

# Document Processing Constants
class DocumentProcessing:
    # PDF Conversion
    LIBREOFFICE_TIMEOUT_SECONDS = 900  # 15 minutes timeout
    SUBPROCESS_TIMEOUT_SECONDS = 60  # Timeout for subprocess operations (e.g. discovery commands)
    PDF_DPI = 300  # 300 DPI for high quality
    PDF_ZOOM_FACTOR = 300 / 72  # 300 DPI conversion factor
    PDF_A4_WIDTH = 595
    PDF_A4_HEIGHT = 842
    
    # Document Analysis
    WORDS_PER_PAGE_ESTIMATE = 500
    MINIMUM_CONTENT_LENGTH = 10
    
    # Table Detection
    MINIMUM_TABLE_ROWS = 1
    MINIMUM_TABLE_COLUMNS = 2
    NUMERIC_RATIO_HIGH_THRESHOLD = 0.18
    NUMERIC_RATIO_MEDIUM_THRESHOLD = 0.12
    NUMERIC_RATIO_LOW_THRESHOLD = 0.08
    NUMERIC_RATIO_MIN_THRESHOLD = 0.05
    FINANCIAL_MATCHES_HIGH = 3
    FINANCIAL_MATCHES_MEDIUM = 2
    FINANCIAL_MATCHES_LOW = 1
    LABEL_VALUE_RATIO_THRESHOLD = 0.4
    
    # Content Quality Analysis
    REPETITIVE_CONTENT_THRESHOLD = 0.3
    MINIMUM_WORD_COUNT_FOR_REPETITION_CHECK = 20


# Chunking Constants
class Chunking:
    # Chunk Sizes (in words)
    DEFAULT_CHUNK_SIZE = 400
    MIN_CHUNK_SIZE = 100
    MAX_CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # Semantic Chunking
    CHUNKS_PER_PAGE_MIN = 2
    CHUNKS_PER_PAGE_MAX = 3
    SENTENCE_BUFFER = 2  # Extra sentences to look ahead
    
    # Section Analysis
    SECTION_LEVEL_TOP = 1
    SECTION_LEVEL_SUB = 2
    INDENTATION_SPACES_PER_LEVEL = 4
    SPECIFICITY_LEVEL_MULTIPLIER = 10


# Vector Service Constants
class VectorService:
    # Memory Management
    MODEL_CLEANUP_THRESHOLD_SECONDS = 300  # 5 minutes of inactivity
    BATCH_SIZE_DEFAULT = 100
    
    # Search Parameters
    DEFAULT_SCORE_THRESHOLD = 0.1  # Lower threshold for broader search

    # Reranking Parameters
    RERANK_TOP_K = 50  # Number of candidates to retrieve for reranking
    RERANK_FINAL_COUNT = 20  # Final number of results after reranking (what goes to LLM)
    RERANK_MIN_CANDIDATES = 3  # Minimum candidates needed for reranking


# Context Management Constants
class ContextManagement:
    MAX_CONTEXT_TOKENS = 128_000  # 128k tokens
    WARNING_THRESHOLD_RATIO = 0.9  # 90% of max context
    WARNING_TOKENS = int(MAX_CONTEXT_TOKENS * WARNING_THRESHOLD_RATIO)  # 115,200 tokens
    MIN_CONTEXT_BUFFER = 5_000  # Minimum tokens to keep after cleanup
    CHARS_PER_TOKEN_ESTIMATE = 4  # Rough estimation for token counting
    TOKENS_PER_MESSAGE_OVERHEAD = 4  # Role, formatting overhead per message


# LLM Service Constants
class LLMService:
    # Function Calling
    MAX_FUNCTION_CALL_ITERATIONS = 3
    DEFAULT_TEMPERATURE = 1
    
    # Token Costs (per 1M tokens)
    GPT4_INPUT_COST = 2.0  # $2.00
    GPT4_OUTPUT_COST = 8.0  # $8.00
    GPT4_MINI_INPUT_COST = 2.0  # $2.00
    GPT4_MINI_OUTPUT_COST = 8.0  # $8.00


# Database Constants
class Database:
    SERVER_SELECTION_TIMEOUT_MS = 5_000  # 5 seconds
    CONNECTION_RETRY_ATTEMPTS = 3
    CONNECTION_RETRY_DELAY_SECONDS = 2


# File Processing Constants
class FileProcessing:
    MAX_FILE_SIZE_BYTES = 150 * 1024 * 1024  # 150MB
    SUPPORTED_EXTENSIONS = [".docx"]
    
    # Session Management
    SESSION_PREVIEW_LENGTH = 100
    MAX_BATCH_SIZE = 50


# API Response Constants
class APIResponse:
    HTTP_MULTI_STATUS = 207
    
    # Standard Response Keys
    SUCCESS_KEY = "success"
    ERROR_KEY = "error"
    DATA_KEY = "data"
    MESSAGE_KEY = "message"


# Logging Constants
class Logging:
    DEFAULT_LOG_LEVEL = "INFO"
    DEFAULT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
