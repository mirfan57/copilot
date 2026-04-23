"""
Vector-based retrieval service - handles semantic search functionality using Qdrant
"""

import os
import re
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import asyncio
import time

from app.utils.models import TextSearchResult, TableSearchResult
from app.utils.logging_config import get_logger
from app.core.config import settings
from app.core.constants import VectorService as VectorServiceConstants
from app.core.dependencies import get_vector_service

logger = get_logger(__name__)


class RetrievalService:
    """
    Vector-based retrieval service for searching document content using semantic search
    
    This service provides:
    - Semantic vector search functionality using Qdrant
    - TOC-based section navigation
    - Enhanced section-aware search with filtering
    """
    
    def __init__(self):
        self.base_dir = Path(settings.processed_docs_dir)
        self.vector_service = get_vector_service()
        logger.info("RetrievalService initialized with Qdrant vector search")
    
    def _validate_document_exists(self, document_id: str) -> bool:
        """
        Validate that a document exists and has been processed
        
        Args:
            document_id: Unique identifier for the document
            
        Returns:
            bool: True if document exists and is processed
        """
        doc_dir = self.base_dir / document_id
        contents_dir = doc_dir / "contents"
        original_dir = doc_dir / "original"
        
        return (
            doc_dir.exists() and 
            contents_dir.exists() and 
            original_dir.exists()
        )

    def _load_document_pages(self, document_id: str) -> List[Tuple[int, str]]:
        """
        Load all text pages for a document (used for TOC navigation)
        
        Args:
            document_id: Unique identifier for the document
            
        Returns:
            List of tuples (page_number, content)
        """
        contents_dir = self.base_dir / document_id / "contents"
        pages = []
        
        # Get all page files and sort them numerically
        page_files = list(contents_dir.glob("page_*.txt"))
        page_files.sort(key=lambda x: int(re.findall(r'page_(\d+)\.txt', x.name)[0]))
        
        for page_file in page_files:
            try:
                page_num = int(re.findall(r'page_(\d+)\.txt', page_file.name)[0])
                with open(page_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:  # Only include non-empty pages
                        pages.append((page_num, content))
                        logger.debug(f"Loaded page {page_num} with {len(content)} characters")
            except Exception as e:
                logger.warning(f"Error loading page file {page_file}: {str(e)}")
                continue
        
        logger.info(f"Loaded {len(pages)} pages for document {document_id}")
        return pages

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        retry=retry_if_exception_type((Exception,))
    )
    async def use_toc(self, document_id: str, query: str, section_headers: List[str], user_id: Optional[str] = None) -> Dict:
        """
        Use Table of Contents to search within specific document sections
        
        Args:
            document_id: Unique identifier for the document
            query: Search query string
            section_headers: List of section headers to search within
            user_id: Optional user ID for multi-tenant collection
            
        Returns:
            Dict containing search results from specified sections
        """
        try:
            logger.info(f"TOC search for document {document_id} with query: '{query}' in sections: {section_headers}")
            
            # Validate document exists
            if not self._validate_document_exists(document_id):
                return {
                    "error": f"Document {document_id} not found or not processed",
                    "results": [],
                    "sections": []
                }
            
            # Load TOC data
            toc_file = self.base_dir / document_id / "original" / "toc.json"
            if not toc_file.exists():
                logger.warning(f"No TOC file found for document {document_id}")
                return {
                    "error": "Table of Contents not available for this document",
                    "results": [],
                    "sections": []
                }
            
            with open(toc_file, 'r', encoding='utf-8') as f:
                toc_data = json.load(f)
            
            if not toc_data:
                return {
                    "error": "Empty Table of Contents",
                    "results": [],
                    "sections": []
                }
            
            # Find pages for the specified sections
            section_pages = set()
            valid_sections = []
            
            for section_header in section_headers:
                if section_header in toc_data:
                    start_page, end_page = toc_data[section_header]
                    for page in range(start_page, end_page + 1):
                        section_pages.add(page)
                    valid_sections.append(section_header)
                    logger.debug(f"Section '{section_header}' covers pages {start_page}-{end_page}")
                else:
                    logger.warning(f"Section header '{section_header}' not found in TOC")
            
            if not section_pages:
                return {
                    "error": f"No valid sections found for headers: {section_headers}",
                    "results": [],
                    "sections": []
                }
            
            # Load all document pages
            all_pages = self._load_document_pages(document_id)
            
            # Filter pages by section coverage
            section_page_contents = []
            for page_num, content in all_pages:
                if page_num in section_pages:
                    section_page_contents.append((page_num, content))
            
            if not section_page_contents:
                return {
                    "error": "No content found in specified sections",
                    "results": [],
                    "sections": valid_sections
                }
            
            logger.info(f"Using semantic search within {len(section_page_contents)} pages from specified sections")
            semantic_result = await self.semantic_search(
                document_id=document_id,
                query=query,
                score_threshold=VectorServiceConstants.DEFAULT_SCORE_THRESHOLD,
                section_filters=valid_sections,
                user_id=user_id
            )
            
            # Format results for TOC navigation
            results = []
            if semantic_result.get("results"):
                for result in semantic_result["results"]:
                    results.append({
                        "page_number": result.get("page_number", 0),
                        "content": result.get("content", ""),
                        "score": result.get("score", 0.0),
                        "section": result.get("section_title", "Unknown")
                    })
            
            logger.info(f"TOC search completed: {len(results)} results from {len(valid_sections)} sections")
            
            return {
                "results": results,
                "sections": valid_sections,
                "total_pages_searched": len(section_page_contents),
                "search_query": query,
                "results_found": len(results)
            }
            
        except Exception as e:
            logger.error(f"Error in use_toc for document {document_id}: {str(e)}")
            return {
                "error": f"TOC search failed: {str(e)}",
                "results": [],
                "sections": []
            }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        retry=retry_if_exception_type((Exception,))
    )
    async def semantic_search(self, document_id: str, query: str, score_threshold: float = VectorServiceConstants.DEFAULT_SCORE_THRESHOLD, chunk_types: Optional[List[str]] = None, section_filters: Optional[List[str]] = None, enable_reranking: Optional[bool] = None, user_id: Optional[str] = None) -> Dict:
        """
        Perform semantic vector search using Qdrant for contextual relevance with optional section filtering
        
        Args:
            document_id: Unique identifier for the document
            query: Search query text
            score_threshold: Minimum similarity score threshold (default: {VectorServiceConstants.DEFAULT_SCORE_THRESHOLD})
            chunk_types: Optional list of chunk types to filter by
            section_filters: Optional list of section titles to filter by
            enable_reranking: Override global reranking setting (None = use config, True = enable, False = disable)
            user_id: Optional user ID for multi-tenant collection (uses document-scoped collection if None)
            
        Returns:
            Dictionary with search results and metadata
        """
        start_time = time.time()
        
        try:
            logger.info(f"Starting semantic search for document {document_id} with query: '{query[:100]}...'")
            
            # When no chunk_types specified, search all chunk types (no filter)
            if chunk_types is None:
                chunk_types = None  # No filter - search all chunk types
                logger.info("No chunk_types specified, searching all chunk types")
            
            # Log section filtering if provided
            if section_filters:
                logger.info(f"Applying section filters: {section_filters}")
            
            # Validate document exists
            if not self._validate_document_exists(document_id):
                logger.error(f"Document {document_id} not found")
                return {
                    "status": "error",
                    "error": f"Document {document_id} not found or not processed",
                    "results": [],
                    "results_found": 0,
                    "search_type": "semantic_vector"
                }
            
            document_collection_name = f"iris_doc_{user_id}" if user_id else f"iris_doc_{document_id}"
            
            # Check if Qdrant collection exists and has vectors for this document
            collection_stats = self.vector_service.get_collection_stats(collection_name=document_collection_name)
            if collection_stats.get("error") or collection_stats.get("vectors_count", 0) == 0:
                logger.warning(f"No vectors found for semantic search - document may not be processed yet")
                return {
                    "status": "error",
                    "error": f"No vectors found for document {document_id}. Please ensure the document has been processed for vector search.",
                    "results": [],
                    "results_found": 0,
                    "search_type": "semantic_vector"
                }
            
            
            # Determine reranking setting: query override > config default
            use_reranking = enable_reranking if enable_reranking is not None else settings.enable_reranking
            
            # Perform semantic search with reranking based on settings
            search_results = await self.vector_service.search_similar_chunks_with_reranking(
                query=query,
                document_id=document_id,
                limit=VectorServiceConstants.RERANK_FINAL_COUNT,  # Use fixed final count
                score_threshold=score_threshold,
                chunk_types=chunk_types,
                section_filters=section_filters,
                collection_name=document_collection_name,
                enable_reranking=use_reranking,
                rerank_top_k=settings.rerank_top_k
            )
            
            if not search_results:
                logger.info(f"No semantic search results found for query: '{query}'")
                return {
                    "status": "success",
                    "query": query,
                    "results_found": 0,
                    "contexts": [],
                    "search_method": "semantic_vector",
                    "processing_time": time.time() - start_time
                }
            
            # Format results for LLM consumption
            contexts = []
            reranking_applied = False
            for i, result in enumerate(search_results):
                context = {
                    "rank": i + 1,
                    "page_number": result["page_number"],
                    "content": result["content"],
                    "chunk_type": result["chunk_type"],
                    "similarity_score": round(result["score"], 3),
                    "word_count": result["word_count"],
                    "match_type": result.get("match_type", "exact_section"),
                    "section_title": result.get("section_title"),
                    "source": f"Page {result['page_number']} (Chunk {result['payload'].get('chunk_index', 'N/A')})"
                }
                
                # Add reranking information if available
                if result.get("reranked", False):
                    reranking_applied = True
                    context["rerank_score"] = round(result.get("rerank_score", 0.0), 3)
                    context["original_rank"] = result.get("original_rank", i + 1)
                    context["reranking_method"] = result.get("reranking_method", "cross_encoder")
                    if "combined_score" in result:
                        context["combined_score"] = round(result["combined_score"], 3)
                
                contexts.append(context)
            
            # Extract unique page numbers for metadata
            pages_used = sorted(list(set(result["page_number"] for result in search_results)))
            
            logger.info(f"Semantic search completed in {time.time() - start_time:.2f} seconds")
            search_method = "semantic_vector_with_reranking" if reranking_applied else "semantic_vector"
            
            return {
                "status": "success",
                "query": query,
                "results_found": len(search_results),
                "contexts": contexts,
                "pages_used": pages_used,
                "search_method": search_method,
                "reranking_applied": reranking_applied,
                "score_threshold": score_threshold,
                "chunk_types_filter": chunk_types,
                "processing_time": time.time() - start_time
            }
            
        except Exception as e:
            logger.error(f"Error in semantic search for document {document_id}: {str(e)}")
            return {
                "error": f"Semantic search failed: {str(e)}",
                "results": [],
                "results_found": 0,
                "search_type": "semantic_vector"
            }
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        retry=retry_if_exception_type((Exception,))
    )
    async def search_tables(
        self,
        document_id: str,
        query: str,
        table_ids: Optional[List[str]] = None,
        retrieve_priority_tables: bool = True,
        score_threshold: float = VectorServiceConstants.DEFAULT_SCORE_THRESHOLD,
        data_category: str = "consolidated",
        user_id: Optional[str] = None
    ) -> Dict:
        """
        Search specifically within document tables with optional filtering by table IDs and data category

        Args:
            document_id: Unique identifier for the document
            query: Search query text
            table_ids: Optional list of specific table IDs to search (e.g., ["T1", "T3"])
            retrieve_priority_tables: Whether to prioritize P&L and Balance Sheet tables for this query
            score_threshold: Minimum similarity score threshold
            data_category: Filter tables by data category ('standalone', 'consolidated', 'both', 'not_applicable')
            user_id: Optional user ID for multi-tenant collection (uses document-scoped collection if None)

        Returns:
            Dictionary with table search results and metadata
        """
        start_time = time.time()
        
        try:
            logger.info(f"Starting table search for document {document_id} with query: '{query[:100]}...'")
            
            # Validate document exists
            if not self._validate_document_exists(document_id):
                logger.error(f"Document {document_id} not found")
                return {
                    "status": "error",
                    "error": f"Document {document_id} not found or not processed",
                    "tables": [],
                    "results_found": 0,
                    "search_type": "table_search"
                }
            
            table_collection_name = f"iris_tables_{user_id}" if user_id else f"iris_tables_{document_id}"
            
            # Check if table collection exists
            collection_stats = self.vector_service.get_collection_stats(collection_name=table_collection_name)
            if collection_stats.get("error") or collection_stats.get("vectors_count", 0) == 0:
                logger.warning(f"No table vectors found for document {document_id}")
                return {
                    "status": "error",
                    "error": f"No tables found for document {document_id}. Tables may not have been processed yet.",
                    "tables": [],
                    "results_found": 0,
                    "search_type": "table_search"
                }
            
            # Determine reranking setting for tables (use config default)
            use_reranking = settings.enable_reranking

            # Perform vector search in table collection with filtering and reranking
            search_results = await self.vector_service.search_similar_chunks_with_reranking(
                query=query,
                document_id=document_id,
                limit=VectorServiceConstants.RERANK_FINAL_COUNT,  # Use fixed final count
                score_threshold=score_threshold,
                collection_name=table_collection_name,
                data_category=data_category,
                is_priority=True if retrieve_priority_tables else None,  # Filter by priority if requested
                enable_reranking=use_reranking,
                rerank_top_k=settings.rerank_top_k
            )
            
            if not search_results:
                logger.info(f"No table search results found for query: '{query}'")
                return {
                    "status": "success",
                    "query": query,
                    "results_found": 0,
                    "tables": [],
                    "search_method": "table_vector_search_with_reranking",
                    "processing_time": time.time() - start_time
                }
            
            # Process and filter results
            final_results = []

            for result in search_results:
                payload = result.get("payload", {})
                table_id = payload.get("table_id", "")

                # Filter by specific table IDs if provided
                if table_ids and table_id not in table_ids:
                    continue

                # Clean excessive dots from raw content
                raw_content = payload.get("raw_content", payload.get("content", ""))
                if raw_content and "....." in raw_content:  # Quick check for excessive dots
                    raw_content = re.sub(r'\.{10,}', ' ', raw_content)

                table_info = {
                    "table_id": table_id,
                    "content": raw_content,  # Use cleaned raw_content for LLM
                    "about": payload.get("about", ""),
                    "table_type": payload.get("table_type", "Other"),
                    "is_priority": payload.get("is_priority", False),
                    "row_count": payload.get("row_count", 0),
                    "col_count": payload.get("col_count", 0),
                    "page_number": payload.get("page_number", 0),
                    "units": payload.get("units", "not_specified"),
                    "data_category": payload.get("data_category", ""),
                    "similarity_score": round(result["score"], 3),
                    "source": f"Table {table_id}"
                }

                final_results.append(table_info)
            
            logger.info(f"Table search completed in {time.time() - start_time:.2f} seconds")
            
            return {
                "status": "success",
                "query": query,
                "results_found": len(final_results),
                "tables": final_results,
                "search_method": "table_vector_search_with_reranking",
                "score_threshold": score_threshold,
                "processing_time": time.time() - start_time,
                "table_ids_filter": table_ids,
                "data_category_filter": data_category,
                "is_priority_filter": retrieve_priority_tables
            }
            
        except Exception as e:
            logger.error(f"Error in table search for document {document_id}: {str(e)}")
            return {
                "error": f"Table search failed: {str(e)}",
                "tables": [],
                "results_found": 0,
                "search_type": "table_search"
            } 