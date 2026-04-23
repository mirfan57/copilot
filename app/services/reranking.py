"""
Reranking service that delegates to the Inference Server via HTTP

This service provides:
- Cross-encoder reranking via the Inference Server (HTTP)
- Batch reranking for optimal performance
- Intelligent fallback strategies

NOTE: The actual cross-encoder model is loaded and served by the separate
Inference Server (inference-server). This module only makes HTTP calls.
"""

import time
from typing import List, Dict, Any, Optional, Tuple

import httpx
import coloredlogs
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.core.config import get_settings
from app.utils.logging_config import get_logger
from app.core.constants import VectorService as VectorServiceConstants
from app.utils.exceptions import VectorServiceError, ErrorCode

# Setup colored logging
coloredlogs.install(level='INFO', isatty=True)
logger = get_logger(__name__)
settings = get_settings()


class RerankingService:
    """
    Reranking service that calls the Inference Server for cross-encoder scoring.
    No local model loading – all inference is delegated over HTTP.
    """
    
    def __init__(self, model_name: str = None):
        """
        Initialize the reranking service
        
        Args:
            model_name: Model name (informational only – the ML service decides which model to load)
        """
        self.model_name = model_name or settings.reranking_model_name
        self._ml_service_url = settings.ml_models_service_url
        self._http_client: Optional[httpx.AsyncClient] = None
        logger.info(
            f"RerankingService initialized (using Inference Server at {self._ml_service_url}) "
            f"- target model: {self.model_name}"
        )
    
    def __del__(self):
        """Cleanup resources when instance is destroyed"""
        self.cleanup_resources()
    
    def cleanup_resources(self):
        """Close HTTP client"""
        try:
            self._http_client = None
            logger.info("RerankingService HTTP client cleanup completed")
        except Exception as e:
            logger.warning(f"Error during reranking cleanup: {str(e)}")

    async def _get_http_client(self) -> httpx.AsyncClient:
        """Get or create the async HTTP client for inference server calls"""
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                base_url=self._ml_service_url,
                # Allow long-running reranking calls for large result sets
                timeout=httpx.Timeout(1800.0, connect=60.0),
            )
        return self._http_client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError)),
        reraise=True,
    )
    async def _call_rerank_service(self, query: str, documents: List[str]) -> List[float]:
        """
        Call the Inference Server to compute reranking scores with automatic retry.
        
        Args:
            query: Search query
            documents: List of document texts
            
        Returns:
            List of relevance scores
        """
        client = await self._get_http_client()
        response = await client.post(
            "/rerank",
            json={"query": query, "documents": documents},
        )
        response.raise_for_status()
        data = response.json()
        return data["scores"]

    async def rerank_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Rerank search results using cross-encoder model via ML service for improved relevance
        
        Args:
            query: The search query
            results: List of search results to rerank
            top_k: Number of top results to return (defaults to all results)
            
        Returns:
            Reranked list of results with updated scores
        """
        if not results:
            logger.warning("No results provided for reranking")
            return []
        
        if len(results) < VectorServiceConstants.RERANK_MIN_CANDIDATES:
            logger.info(f"Too few candidates ({len(results)}) for reranking, returning original results")
            return results
        
        try:
            start_time = time.time()
            
            logger.info(f"Starting reranking for {len(results)} candidates with query: '{query[:50]}...'")
            
            # Prepare documents for reranking
            documents = []
            valid_indices = []
            for i, result in enumerate(results):
                content = result.get("content", "")
                if content.strip():
                    documents.append(content)
                    valid_indices.append(i)
                else:
                    logger.warning(f"Empty content found in result: {result.get('id', 'unknown')}")
            
            if not documents:
                logger.warning("No valid content found in results for reranking")
                return results
            
            # Call Inference Server for reranking scores
            rerank_start = time.time()
            logger.info(f"Computing reranking scores for {len(documents)} pairs...")
            
            rerank_scores = await self._call_rerank_service(query=query, documents=documents)
            
            rerank_time = time.time() - rerank_start
            logger.info(f"Reranking computation took {rerank_time:.3f} seconds")
            
            # Combine original results with reranking scores
            scored_results = []
            score_idx = 0
            for i, result in enumerate(results):
                enhanced_result = result.copy()
                
                if i in valid_indices and score_idx < len(rerank_scores):
                    rerank_score = rerank_scores[score_idx]
                    score_idx += 1
                    
                    # Add reranking information
                    enhanced_result["rerank_score"] = float(rerank_score)
                    enhanced_result["original_score"] = result.get("score", 0.0)
                    enhanced_result["original_rank"] = i + 1
                    
                    # Calculate combined score (you can adjust the weighting)
                    original_weight = 0.3
                    rerank_weight = 0.7
                    combined_score = (original_weight * result.get("score", 0.0) + 
                                    rerank_weight * float(rerank_score))
                    enhanced_result["combined_score"] = combined_score
                else:
                    # Keep results without valid content at the end
                    enhanced_result["rerank_score"] = 0.0
                    enhanced_result["original_score"] = result.get("score", 0.0)
                    enhanced_result["original_rank"] = i + 1
                    enhanced_result["combined_score"] = result.get("score", 0.0)
                
                scored_results.append(enhanced_result)
            
            # Sort by reranking score (descending)
            scored_results.sort(key=lambda x: x["rerank_score"], reverse=True)
            
            # Update ranks after reranking
            for i, result in enumerate(scored_results):
                result["rerank_rank"] = i + 1
            
            # Apply top_k if specified
            if top_k is not None and top_k > 0:
                scored_results = scored_results[:top_k]
            
            total_time = time.time() - start_time
            logger.info(
                f"Reranking completed in {total_time:.3f} seconds. "
                f"Returned {len(scored_results)} results from {len(results)} candidates"
            )
            
            # Log score improvements
            if len(scored_results) > 0:
                score_improvements = []
                for result in scored_results[:3]:  # Log top 3
                    original_rank = result.get("original_rank", 0)
                    new_rank = result.get("rerank_rank", 0)
                    if original_rank != new_rank:
                        score_improvements.append(f"#{original_rank}→#{new_rank}")
                
                if score_improvements:
                    logger.info(f"Rank improvements: {', '.join(score_improvements)}")
            
            return scored_results
            
        except Exception as e:
            logger.error(f"Error during reranking: {str(e)}")
            logger.warning("Falling back to original results without reranking")
            return results
    
    async def batch_rerank_results(
        self,
        query_results_pairs: List[Tuple[str, List[Dict[str, Any]]]],
        top_k: Optional[int] = None
    ) -> List[List[Dict[str, Any]]]:
        """
        Rerank multiple query-results pairs in batch for efficiency
        
        Args:
            query_results_pairs: List of (query, results) tuples to rerank
            top_k: Number of top results to return for each query
            
        Returns:
            List of reranked results corresponding to each query
        """
        if not query_results_pairs:
            return []
        
        logger.info(f"Starting batch reranking for {len(query_results_pairs)} queries")
        
        try:
            reranked_results = []
            for i, (query, results) in enumerate(query_results_pairs):
                logger.debug(f"Processing query {i+1}/{len(query_results_pairs)}")
                reranked = await self.rerank_results(query, results, top_k)
                reranked_results.append(reranked)
            
            logger.info(f"Batch reranking completed for {len(query_results_pairs)} queries")
            return reranked_results
            
        except Exception as e:
            logger.error(f"Error in batch reranking: {str(e)}")
            # Return original results on error
            return [results for _, results in query_results_pairs]
    
    def preload_model(self):
        """
        No-op: model is preloaded in the Inference Server.
        Kept for backward compatibility.
        """
        logger.info("Model preloading is handled by the Inference Server – skipping")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the reranking model from the inference server
        
        Returns:
            Dictionary with model information
        """
        try:
            response = httpx.get(f"{self._ml_service_url}/health", timeout=10.0)
            ml_health = response.json()
            return {
                "model_name": ml_health.get("reranking_model_name", self.model_name),
                "model_loaded": ml_health.get("reranking_model_loaded", False),
                "device": ml_health.get("device", "unknown"),
                "memory_usage_bytes": ml_health.get("reranking_memory_bytes", 0),
                "last_access": None,
                "cuda_available": False,
                "ml_service_url": self._ml_service_url,
                "ml_service_status": ml_health.get("status", "unknown"),
            }
        except Exception as e:
            logger.warning(f"Could not reach inference server for model info: {e}")
            return {
                "model_name": self.model_name,
                "model_loaded": False,
                "device": "unknown",
                "memory_usage_bytes": 0,
                "last_access": None,
                "cuda_available": False,
                "ml_service_url": self._ml_service_url,
                "ml_service_status": "unreachable",
            }


# Global reranking service instance
_reranking_service = None


def get_reranking_service() -> RerankingService:
    """
    Get or create the global reranking service instance
    
    Returns:
        RerankingService instance
    """
    global _reranking_service
    
    if _reranking_service is None:
        _reranking_service = RerankingService()
    
    return _reranking_service


def cleanup_reranking_service():
    """Cleanup the global reranking service instance"""
    global _reranking_service
    
    if _reranking_service is not None:
        _reranking_service.cleanup_resources()
        _reranking_service = None
        logger.info("Global reranking service cleaned up")
