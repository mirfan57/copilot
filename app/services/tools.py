"""
Tools and schemas for the IRIS Co-Pilot chatbot
Contains function definitions and JSON schemas for LLM function calling
"""

from typing import Dict, List, Optional
import json
from pathlib import Path
import logging

from app.core.constants import VectorService as VectorServiceConstants
from app.core.config import get_settings

logger = logging.getLogger(__name__)


def _load_toc_headers(document_id: str) -> List[str]:
    """
    Load TOC headers for a specific document
    
    Args:
        document_id: The document identifier
        
    Returns:
        List of section headers from the TOC
    """
    settings = get_settings()
    base_dir = Path(settings.processed_docs_dir)
    try:
        toc_file = base_dir / document_id / "original" / "toc.json"
        
        if not toc_file.exists():
            logger.debug(f"No TOC file found for document {document_id}")
            return []
        
        with open(toc_file, 'r', encoding='utf-8') as f:
            toc_dict = json.load(f)
        
        if not toc_dict:
            logger.debug(f"Empty TOC for document {document_id}")
            return []
        
        # Return list of section headers
        return list(toc_dict.keys())
        
    except Exception as e:
        logger.warning(f"Error loading TOC headers for document {document_id}: {str(e)}")
        return []


def _load_table_info(document_id: str) -> Dict[str, str]:
    """
    Load table information (IDs, types, descriptions) for a specific document from JSON file
    
    Args:
        document_id: The document identifier
        
    Returns:
        Dictionary mapping table IDs to their descriptions and types
    """
    settings = get_settings()
    base_dir = Path(settings.processed_docs_dir)
    try:
        table_metadata_file = base_dir / document_id / "table_metadata.json"
        
        if not table_metadata_file.exists():
            logger.debug(f"No table metadata file found for document {document_id}")
            return {}
        
        with open(table_metadata_file, 'r', encoding='utf-8') as f:
            table_metadata = json.load(f)
        
        if not table_metadata:
            logger.debug(f"Empty table metadata for document {document_id}")
            return {}
        
        # Format table information for function definition
        table_info = {}
        for table_id, metadata in table_metadata.items():
            table_type = metadata.get("table_type", "Other")
            description = metadata.get("about", "")
            is_priority = metadata.get("is_priority", False)

            priority_indicator = " [PRIORITY: P&L/Balance Sheet]" if is_priority else ""
            table_info[table_id] = f"{table_type}: {description}{priority_indicator}"
        
        logger.debug(f"Loaded {len(table_info)} table entries from JSON for document {document_id}")
        return table_info
        
    except Exception as e:
        logger.warning(f"Error loading table info for document {document_id}: {str(e)}")
        return {}


def get_function_definitions(document_id: Optional[str] = None) -> List[Dict]:
    """
    Get function definitions for the LLM to use
    
    Args:
        document_id: Optional document ID to load specific TOC headers for semantic search section filtering
    
    Returns:
        List of function definitions in OpenAI format
    """
    settings = get_settings()
    
    # Load TOC headers and table info if document_id is provided and metadata_json is enabled
    toc_headers = []
    table_info = {}
    if document_id:
        toc_headers = _load_toc_headers(document_id)
        if settings.use_metadata_json:
            table_info = _load_table_info(document_id)
    
    # Create section_filters parameter for semantic_search (dynamic with TOC headers)
    if toc_headers:
        section_filters_param = {
            "type": "array",
            "items": {
                "type": "string",
                "enum": toc_headers
            },
            "description": "Optional list of section titles to filter search results. Use when you know which document sections are most relevant to the query. Section titles must match exactly as they appear in the document's table of contents. And choose as many as you want in one go rather than multiple calls."
        }
    else:
        # Fallback for documents without TOC
        section_filters_param = {
            "type": "array",
            "items": {"type": "string"},
            "description": "Optional list of section titles to filter search results. Use when you know which document sections are most relevant to the query. Section titles must match exactly as they appear in the document's table of contents. And choose as many as you want in one go rather than multiple calls."
        }
    
    return [
        {
            "type": "function",
            "function": {
                "name": "combined_search",
                "description": "Comprehensive search combining both semantic content analysis and structured table search. Use this as the primary search method for any query as it provides the most complete results by searching all document content types simultaneously.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What you want to search for in the document"
                        },
                        "chunk_types": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["semantic_chunk", "table_chunk"]
                            },
                            "description": "Type of content to search. If not specified, searches all chunk types.",
                            "default": None
                        },
                        "section_filters": section_filters_param,
                        "data_category": {
                            "type": "string",
                            "enum": ["standalone", "consolidated", "both", "not_applicable"],
                            "description": "Filter tables by data category. 'standalone' for individual company/entity data, 'consolidated' for group-level aggregated data, 'both' for tables showing both types, 'not_applicable' for reference/non-financial data. Defaults to 'consolidated' since most users want group-level financials when not specified.",
                            "default": "consolidated"
                        },
                        "retrieve_priority_tables": {
                            "type": "boolean",
                            "description": "Whether to prioritize P&L and Balance Sheet tables for this query. Set to true for financial analysis queries that need balance sheet or P&L data, false for other tables where u need like employee data etc.",
                            "default": True
                        },
                    },
                    "required": ["query", "data_category"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Perform mathematical calculations, financial analysis, ratios, percentages, and any arithmetic operations. Use this when the user asks for calculations based on financial data or when you need to compute values, ratios, or perform any mathematical operations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Mathematical expression to evaluate. Remember to use the full number instead of leaving thousand etc. For eg: instead of saying 100000 thousand use 100000000. Supports basic arithmetic (+, -, *, /), exponents (**), parentheses, and common mathematical functions like sqrt, abs, round, etc. Example: '(100 + 50) * 0.15' or 'sqrt(144)' or 'round(123.456, 2)'"
                        },
                        "description": {
                            "type": "string",
                            "description": "Description of what calculation is being performed for context (e.g., 'Calculating profit margin', 'Computing growth rate')"
                        }
                    },
                    "required": ["expression", "description"]
                }
            }
        }
    ]


def get_content_generation_functions() -> List[Dict]:
    """
    Get function definitions for content generation
    
    Returns:
        List of function definitions for OpenAI function calling
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "generate_search_queries",
                "description": "Generate relevant search queries to gather information for content generation",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "queries": {
                            "type": "array",
                            "items": {
                                "type": "string"
                            },
                            "description": "List of search queries to execute for gathering information"
                        }
                    },
                    "required": ["queries"]
                }
            }
        }
    ]


def get_evaluation_response_schema() -> Dict:
    """
    Get JSON schema for evaluation response structure
    
    Returns:
        JSON schema for structured evaluation response
    """
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "evaluate_and_respond",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "continue": {
                        "type": "string",
                        "enum": ["yes", "no"],
                        "description": "Whether to continue with another iteration"
                    },
                    "remove_old_context_fully": {
                        "type": "string", 
                        "enum": ["yes", "no"],
                        "description": "Whether to clear message history for next iteration"
                    },
                    "feedback": {
                        "type": "string",
                        "description": "Specific feedback for next iteration if continuing"
                    },
                    "final_answer": {
                        "type": ["string", "null"],
                        "description": "Complete final answer if continue is no, null if continue is yes"
                    }
                },
                "required": ["continue", "remove_old_context_fully", "feedback", "final_answer"],
                "additionalProperties": False
            }
        }
    } 