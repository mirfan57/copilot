"""
Vector embedding service using the Inference Server and Qdrant for document retrieval

This service provides:
- High-quality embeddings via the Inference Server (HTTP)
- Vector storage and retrieval using Qdrant
- Batch processing for efficient handling of large documents
- Advanced search capabilities including section filtering and reranking

NOTE: Embedding generation is delegated to the separate Inference Server
(inference-server) so the main app never loads torch/SentenceTransformer.
"""

import os
import json
from typing import List, Dict, Any, Optional, Set
from pathlib import Path
import asyncio
from contextlib import asynccontextmanager
import time
import gc

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from tqdm import tqdm
from qdrant_client.http.exceptions import ResponseHandlingException
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.core.config import get_settings
from app.utils.logging_config import get_logger
from app.core.constants import VectorService as VectorServiceConstants
from app.utils.exceptions import VectorServiceError, ErrorCode
from app.services.reranking import get_reranking_service

logger = get_logger(__name__)
settings = get_settings()


class VectorService:
    """
    Advanced vector service for document embeddings and similarity search using Qdrant.
    Embedding generation is delegated to the Inference Server via HTTP.
    """
    
    def __init__(self):
        self.client = None
        self.collection_name = settings.qdrant_collection_name
        self._indexed_collections: Set[str] = set()
        self._ml_service_url = settings.ml_models_service_url
        self._http_client: Optional[httpx.AsyncClient] = None
        logger.info("VectorService initialized (embedding model not loaded yet)")
    
    def __del__(self):
        """Cleanup resources when instance is destroyed"""
        self._close_http_client_sync()
    
    def _close_http_client_sync(self):
        """Synchronously mark httpx client for cleanup (actual close is async)"""
        if self._http_client is not None:
            try:
                # Can't await in __del__, so just set to None
                # The client will be garbage collected
                self._http_client = None
            except Exception:
                pass

    async def _get_http_client(self) -> httpx.AsyncClient:
        """Get or create the async HTTP client for inference server calls"""
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                base_url=self._ml_service_url,
                # Allow long-running embedding calls for large documents / batches
                timeout=httpx.Timeout(1800.0, connect=60.0),  # 30min read, 60s connect
            )
        return self._http_client

    def cleanup_resources(self):
        """
        Cleanup resources (inference server HTTP client). Qdrant client is preserved for subsequent requests.
        """
        try:
            self._http_client = None
            logger.info("VectorService HTTP client cleanup completed")
        except Exception as e:
            logger.warning(f"Error during resource cleanup: {str(e)}")
    
    def shutdown(self):
        """
        Shutdown the vector service and close all connections.
        This should ONLY be called on application shutdown, not between requests.
        """
        try:
            logger.info("Shutting down VectorService")
            
            # Cleanup HTTP client
            self.cleanup_resources()
            
            # Close Qdrant client connection
            if self.client is not None:
                try:
                    logger.info("Closing Qdrant client connection")
                    self.client.close()
                    logger.info("Qdrant client closed successfully")
                except Exception as e:
                    logger.warning(f"Error closing Qdrant client: {str(e)}")
                finally:
                    self.client = None
                    
        except Exception as e:
            logger.error(f"Error during VectorService shutdown: {str(e)}")
    
    def _get_client(self) -> QdrantClient:
        """
        Get or create Qdrant client with proper resource management
        Tries cloud connection first, then falls back to local
        """
        # Check if client exists and is still usable
        client_needs_init = self.client is None
        
        # Additional check: if client exists but might be closed, test it
        if not client_needs_init:
            try:
                # Quick test to see if client is still usable
                self.client.get_collections()
            except Exception as e:
                # Client is closed or connection lost, need to recreate
                if "closed" in str(e).lower() or "connection" in str(e).lower():
                    logger.warning(f"Qdrant client is not usable ({str(e)}), recreating connection")
                    self.client = None
                    client_needs_init = True
                else:
                    # Some other error, propagate it
                    raise
        
        if client_needs_init:
            try:
                logger.info(f"Initializing Qdrant client")
                
                # Try cloud connection first if URL and API key are provided
                if settings.qdrant_url and settings.qdrant_api_key:
                    logger.info(f"🔵 Connecting to Qdrant cloud at {settings.qdrant_url}")
                    self.client = QdrantClient(
                        url=settings.qdrant_url,
                        api_key=settings.qdrant_api_key,
                        timeout=120.0
                    )
                    # Test the connection with a simple API call
                    self.client.get_collections()
                    logger.info(f"✅ Connected to Qdrant cloud at {settings.qdrant_url}")
                
                # Fallback to host-based connection
                elif settings.qdrant_host and settings.qdrant_port:
                    logger.info(f"🟢 Connecting to Qdrant local service at {settings.qdrant_host}:{settings.qdrant_port}")
                    self.client = QdrantClient(
                        host=settings.qdrant_host,
                        port=settings.qdrant_port,
                        timeout=120.0
                    )
                    # Test the connection with a simple API call
                    self.client.get_collections()
                    logger.info(f"✅ Connected to Qdrant local service at {settings.qdrant_host}:{settings.qdrant_port}")
                
                # Final fallback to localhost for local development
                else:
                    logger.warning("⚠️  No Qdrant configuration found, trying localhost fallback...")
                    self.client = QdrantClient(
                        host="localhost",
                        port=6333,
                        timeout=120.0
                    )
                    # Test the connection with a simple API call
                    self.client.get_collections()
                    logger.info("✅ Connected to Qdrant at localhost:6333")
                    
            except Exception as e:
                logger.error(f"❌ Failed to connect to Qdrant: {str(e)}")
                if settings.qdrant_url and settings.qdrant_api_key:
                    logger.error("   Qdrant cloud connection failed: Check your URL and API key")
                    logger.error("   Ensure your QDRANT_URL starts with https:// and QDRANT_API_KEY is correct")
                else:
                    logger.error(f"   Local Qdrant connection failed: Check if Qdrant is running at {settings.qdrant_host if settings.qdrant_host else 'localhost'}:{settings.qdrant_port if settings.qdrant_port else 6333}")
                raise
        return self.client
    
    def _preprocess_text(self, text: str, chunk_type: str = "text") -> str:
        """
        Clean and preprocess text for optimal embedding quality
        
        Args:
            text: Input text to preprocess
            chunk_type: Type of chunk (text, table, list)
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
        
        # Basic text cleaning
        text = text.strip()
        
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Handle different content types
        if chunk_type == "table_chunk":
            # For tables, preserve structure but clean formatting
            text = text.replace('\t', ' ')
            text = ' '.join(text.split())
        elif chunk_type == "list_chunk":
            # For lists, normalize bullet points
            text = text.replace('•', '-')
            text = text.replace('*', '-')
        
        return text
    
    def _validate_embedding(self, embedding: List[float]) -> bool:
        """
        Validate embedding quality and handle generation failures
        
        Args:
            embedding: Generated embedding vector
            
        Returns:
            True if embedding is valid
        """
        if not embedding:
            return False
        
        if len(embedding) != settings.embedding_dimension:
            logger.warning(f"Embedding dimension mismatch: expected {settings.embedding_dimension}, got {len(embedding)}")
            return False
        
        # Check for NaN or infinite values
        if any(not isinstance(x, (int, float)) or x != x or abs(x) == float('inf') for x in embedding):
            logger.warning("Embedding contains invalid values (NaN or inf)")
            return False
        
        return True

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError)),
        reraise=True,
    )
    async def _call_embedding_service(self, texts: List[str], normalize: bool = True, batch_size: int = 32) -> List[List[float]]:
        """
        Call the Inference Server to generate embeddings with automatic retry.
        
        Args:
            texts: Preprocessed texts to embed
            normalize: Whether to L2-normalize embeddings
            batch_size: Batch size for encoding
            
        Returns:
            List of embedding vectors
        """
        client = await self._get_http_client()
        response = await client.post(
            "/embeddings",
            json={"texts": texts, "normalize": normalize, "batch_size": batch_size},
        )
        response.raise_for_status()
        data = response.json()
        return data["embeddings"]

    async def generate_embeddings(
        self,
        texts: List[str],
        chunk_types: Optional[List[str]] = None,
        context_info: Optional[Dict[str, Any]] = None,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Generate high-quality vector embeddings via the Inference Server (async)

        Args:
            texts: List of text strings to embed
            chunk_types: Optional list of chunk types for preprocessing
            context_info: Optional context information (document title, page info)
            show_progress: Whether to show progress bar

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        try:
            logger.debug(f"Generating embeddings for {len(texts)} texts with advanced features")

            # Preprocess texts based on chunk types
            processed_texts = []
            for i, text in enumerate(texts):
                chunk_type = chunk_types[i] if chunk_types and i < len(chunk_types) else "text"
                processed_text = self._preprocess_text(text, chunk_type)

                # Add contextual information if available
                if context_info and context_info.get("document_title"):
                    # Prepend document title for better context (but keep it subtle)
                    processed_text = f"Document: {context_info['document_title'][:50]}... {processed_text}"

                processed_texts.append(processed_text)

            # Call Inference Server for embedding generation
            embeddings_list = await self._call_embedding_service(
                texts=processed_texts,
                normalize=True,
                batch_size=32,
            )

            # Validate embeddings
            validated_embeddings = []
            for i, embedding in enumerate(embeddings_list):
                if self._validate_embedding(embedding):
                    validated_embeddings.append(embedding)
                else:
                    logger.warning(f"Invalid embedding generated for text {i}, using fallback")
                    # Create a zero vector as fallback (will be filtered out in search)
                    validated_embeddings.append([0.0] * settings.embedding_dimension)

            logger.debug(f"Generated {len(validated_embeddings)} embeddings of dimension {len(validated_embeddings[0]) if validated_embeddings else 0}")
            return validated_embeddings

        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def create_collection(self, collection_name: str = None, optimize_for_search: bool = True) -> bool:
        """
        Create a Qdrant collection with advanced configuration for optimal performance
        
        Args:
            collection_name: Name of the collection (uses default if None)
            optimize_for_search: Whether to optimize for search performance
            
        Returns:
            True if collection was created or already exists
        """
        if collection_name is None:
            collection_name = self.collection_name
        
        client = self._get_client()
        
        try:
            # Check if collection already exists
            collections = client.get_collections().collections
            existing_names = [col.name for col in collections]
            
            if collection_name in existing_names:
                logger.info(f"Collection '{collection_name}' already exists")
                # Ensure payload indexes are set up
                self.ensure_payload_indexes(collection_name)
                return True
            
            # Create the collection with advanced configuration
            from qdrant_client.http.models import HnswConfigDiff, OptimizersConfigDiff
            
            # Configure HNSW parameters for optimal performance
            hnsw_config = HnswConfigDiff(
                m=16,  # Number of connections per node (balance between accuracy and memory)
                ef_construct=100,  # Size of the dynamic list for construction (higher = better accuracy)
                full_scan_threshold=10000,  # Use full scan for small collections
                max_indexing_threads=2  # Number of threads for indexing
            ) if optimize_for_search else None
            
            # Configure optimizers for better performance
            optimizers_config = OptimizersConfigDiff(
                deleted_threshold=0.2,  # Threshold for rebuilding index
                vacuum_min_vector_number=1000,  # Minimum vectors before cleanup
                default_segment_number=2  # Number of segments to use
            ) if optimize_for_search else None
            
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=settings.embedding_dimension,
                    distance=Distance.COSINE,
                    hnsw_config=hnsw_config
                ),
                optimizers_config=optimizers_config
            )
            
            logger.info(f"Created Qdrant collection: {collection_name} with optimization settings")
            
            # Set up payload indexes for efficient filtering
            self.ensure_payload_indexes(collection_name)
            
            return True
            
        except Exception as e:
            logger.error(f"Error creating collection: {str(e)}")
            raise

    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete a Qdrant collection and remove it from indexed tracking.
        Used to avoid leaving empty collections when processing fails.
        """
        client = self._get_client()
        try:
            client.delete_collection(collection_name=collection_name)
            self._indexed_collections.discard(collection_name)
            logger.info(f"Deleted empty collection: {collection_name}")
            return True
        except Exception as e:
            logger.warning(f"Error deleting collection {collection_name}: {e}")
            return False
    
    def ensure_payload_indexes(self, collection_name: Optional[str] = None) -> None:
        """
        Ensure that required payload indexes exist for the given collection.
        Avoids recreating indexes repeatedly by tracking initialized collections.
        """
        if collection_name is None:
            collection_name = self.collection_name

        try:
            # Always attempt to (re)apply payload index setup.
            # Qdrant's create_payload_index is effectively idempotent per field,
            # and this guarantees that collections created before new index fields
            # (like document_id) were added will be brought up to date on future requests.
            self._setup_payload_indexes(collection_name)
            self._indexed_collections.add(collection_name)
            logger.debug(f"Payload indexes verified for collection: {collection_name}")
        except Exception as e:
            logger.warning(f"Failed to ensure payload indexes for {collection_name}: {e}")

    def _setup_payload_indexes(self, collection_name: str) -> None:
        """
        Create payload indexes for efficient filtering and search performance
        
        Args:
            collection_name: Name of the collection to set up indexes for
        """
        client = self._get_client()
        
        try:
            # Index for document_id filtering
            client.create_payload_index(
                collection_name=collection_name,
                field_name="document_id",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
            # Index for version filtering (multi-tenant)
            client.create_payload_index(
                collection_name=collection_name,
                field_name="version",
                field_schema=models.PayloadSchemaType.INTEGER
            )
            # Index for document_title filtering (versioning by title in iris_doc_* and iris_tables_*)
            client.create_payload_index(
                collection_name=collection_name,
                field_name="document_title",
                field_schema=models.PayloadSchemaType.KEYWORD
            )
            # Index for chunk_type filtering (only for document collections)
            # Table collections don't need chunk_type indexing since they only contain table data
            if not collection_name.startswith("iris_tables_"):
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name="chunk_type",
                    field_schema=models.PayloadSchemaType.KEYWORD
                )
            
            # Index for page_number filtering
            client.create_payload_index(
                collection_name=collection_name,
                field_name="page_number",
                field_schema=models.PayloadSchemaType.INTEGER
            )
            
            # Index for section_title filtering (new for section-aware search)
            client.create_payload_index(
                collection_name=collection_name,
                field_name="section_title",
                field_schema=models.PayloadSchemaType.KEYWORD
            )

            # Index for data_category filtering (Phase 6)
            client.create_payload_index(
                collection_name=collection_name,
                field_name="data_category",
                field_schema=models.PayloadSchemaType.KEYWORD
            )

            # Index for store filtering (Phase 6)
            client.create_payload_index(
                collection_name=collection_name,
                field_name="store",
                field_schema=models.PayloadSchemaType.BOOL
            )

            # Index for is_priority filtering (for table priority filtering)
            client.create_payload_index(
                collection_name=collection_name,
                field_name="is_priority",
                field_schema=models.PayloadSchemaType.BOOL
            )

            logger.info(f"Created payload indexes for collection: {collection_name} (including section_title, data_category, store, and is_priority indexes)")
            
        except Exception as e:
            logger.warning(f"Failed to create some payload indexes: {str(e)}")
            # Continue anyway as the search will still work without indexes (just slower)
    
    async def upsert_points(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]],
        collection_name: str = None,
        document_title: str = None,
        version: int = 1
    ) -> bool:
        """
        Upsert document chunks with embeddings into Qdrant with advanced features
        
        Args:
            document_id: Unique document identifier
            chunks: List of chunk dictionaries with content and metadata
            collection_name: Name of the collection (uses default if None)
            document_title: Optional document title for contextual embeddings
            version: Document version for payload and point IDs (multi-tenant)
            
        Returns:
            True if successful
        """
        if collection_name is None:
            collection_name = self.collection_name
        
        # Ensure payload indexes exist before searching (handles legacy collections missing indexes)
        self.ensure_payload_indexes(collection_name)
        
        if not chunks:
            logger.warning("No chunks provided for upserting")
            return True
        
        client = self._get_client()
        
        try:
            # Extract text content and chunk types for embedding generation
            texts = [chunk['content'] for chunk in chunks]
            chunk_types = [chunk.get('chunk_type', 'text') for chunk in chunks]
            
            # Prepare context information
            context_info = {
                "document_id": document_id,
                "document_title": document_title
            }
            
            # Generate embeddings with advanced features
            logger.debug(f"Generating embeddings for {len(chunks)} chunks with contextual information")
            embeddings = await self.generate_embeddings(
                texts=texts,
                chunk_types=chunk_types,
                context_info=context_info,
                show_progress=False
            )
            
            # Prepare points for Qdrant
            points = []
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                # Create unique point ID using UUID (Qdrant requirement)
                import uuid
                
                # Create deterministic UUID including version for multi-tenant re-uploads
                unique_string = f"{document_id}_{version}_{chunk['document_page']}_{chunk['chunk_index']}"
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_string))
                
                payload = {
                    "document_id": document_id,
                    "version": version,
                    "page_number": chunk['document_page'],
                    "chunk_index": chunk['chunk_index'],
                    "chunk_total": chunk['chunk_total'],
                    "content": chunk['content'],
                    "chunk_type": chunk.get('chunk_type', 'text'),
                    "word_count": chunk.get('word_count', 0),
                    "has_overlap": chunk.get('has_overlap', False),
                    "section_title": chunk.get('section_title', None),
                    "section_hierarchy": chunk.get('section_hierarchy', [])
                }
                
                # Add document title to payload if available
                if document_title:
                    payload["document_title"] = document_title
                
                points.append(PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload
                ))
            
            # Upsert points in batches for efficiency
            batch_size = VectorServiceConstants.BATCH_SIZE_DEFAULT
            successful_batches = 0
            
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                try:
                    client.upsert(
                        collection_name=collection_name,
                        points=batch
                    )
                    successful_batches += 1
                    logger.debug(f"Upserted batch {i//batch_size + 1}/{(len(points) + batch_size - 1)//batch_size}")
                except Exception as batch_error:
                    logger.error(f"Failed to upsert batch {i//batch_size + 1}: {str(batch_error)}")
                    # Continue with other batches
                    continue
            
            if successful_batches == 0:
                raise VectorServiceError(
                    "All batches failed to upsert",
                    ErrorCode.VECTOR_STORE_ERROR,
                    {"total_batches": len(points) // batch_size + 1, "document_id": document_id}
                )
            
            logger.info(f"Successfully upserted {len(points)} points for document {document_id} in {successful_batches} batches")
            return True
            
        except Exception as e:
            logger.error(f"Error upserting points: {str(e)}")
            raise

    async def upsert_table_point(
        self,
        document_id: str,
        table_data: Dict[str, Any],
        collection_name: str = None,
        version: int = 1
    ) -> bool:
        """
        Upsert a single table point into Qdrant with table-specific schema (async version)

        Args:
            document_id: Unique document identifier
            table_data: Dictionary containing table data with keys: table_id, content, about, row_count, col_count
            collection_name: Name of the collection (uses default if None)
            version: Document version for payload and point IDs (multi-tenant)

        Returns:
            True if successful
        """
        if collection_name is None:
            collection_name = self.collection_name

        client = self._get_client()

        try:
            # Create enriched content that includes About and Contains information
            raw_content = table_data.get('content', '')
            if not raw_content.strip():
                logger.warning(f"Empty table content for table {table_data.get('table_id', 'unknown')}")
                return False

            # Build enriched content with metadata
            about = table_data.get('about', '').strip()
            table_type = table_data.get('table_type', '').strip()
            index_col = table_data.get('Index_col', [])
            index_row = table_data.get('Index_row', [])
            units = table_data.get('units', 'not_specified').strip()

            # Create enriched content for embedding (enhanced with headers)
            enriched_content_parts = []

            # Add About section if available
            if about:
                enriched_content_parts.append(f"About: {about}")

            # Add Table Type if available and different from about
            if table_type and table_type.lower() not in about.lower():
                enriched_content_parts.append(f"Type: {table_type}")

            # Add Units information for better searchability
            if units and units != 'not_specified':
                enriched_content_parts.append(f"Units: {units}")

            # Add Header Row information for better searchability
            if index_row and isinstance(index_row, list):
                header_row_text = " | ".join([str(h).strip() for h in index_row if str(h).strip()])
                if header_row_text:
                    enriched_content_parts.append(f"Header Row: {header_row_text}")

            # Add Header Column information for better searchability
            if index_col and isinstance(index_col, list):
                header_col_text = " | ".join([str(h).strip() for h in index_col if str(h).strip()])
                if header_col_text:
                    enriched_content_parts.append(f"Header Col: {header_col_text}")
            
            # Combine all parts with newlines for vector embedding
            enriched_content = "\n".join(enriched_content_parts)
            
            logger.debug(f"Created enriched content for table {table_data.get('table_id', 'unknown')}: {len(enriched_content)} chars")

            # Generate embedding for the enriched content
            embedding = (await self.generate_embeddings(
                texts=[enriched_content],
                show_progress=False
            ))[0]

            # Create unique point ID including version for multi-tenant re-uploads
            import uuid
            unique_string = f"{document_id}_{version}_table_{table_data['table_id']}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_string))

            # Prepare payload for table-specific schema with enhanced metadata
            payload = {
                "document_id": document_id,
                "version": version,
                "table_id": table_data["table_id"],
                "content": enriched_content,  # Store enriched content for consistency
                "raw_content": raw_content,  # Keep raw content as backup for LLM
                "about": table_data["about"],
                "table_type": table_data.get("table_type", "Other"),
                "is_priority": table_data.get("is_priority", False),
                "row_count": table_data.get("row_count", 0),
                "col_count": table_data.get("col_count", 0),
                "Index_col": table_data.get("Index_col", []),  # New field for column headers
                "Index_row": table_data.get("Index_row", []),  # New field for row headers
                "word_count": len(enriched_content.split()) if enriched_content else 0,
                "data_category": table_data.get("data_category", ""),  # Phase 6: Add data category
                "page_number": table_data.get("page_number", None),  # Phase 6: Add page number
                "units": table_data.get("units", "not_specified")  # Add units field
            }

            # Add document title if provided
            if table_data.get("document_title"):
                payload["document_title"] = table_data["document_title"]

            # Create point
            point = PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload
            )

            # Upsert the point
            client.upsert(
                collection_name=collection_name,
                points=[point]
            )

            logger.debug(f"Successfully upserted table summary for {table_data['table_id']}")
            return True

        except Exception as e:
            logger.error(f"Error upserting table point: {str(e)}")
            raise
    
    def delete_document_points(self, document_id: str, collection_name: str = None) -> bool:
        """
        Delete all points for a specific document
        
        Args:
            document_id: Document identifier
            collection_name: Name of the collection (uses default if None)
            
        Returns:
            True if successful
        """
        if collection_name is None:
            collection_name = self.collection_name
        
        client = self._get_client()
        
        try:
            # Delete points with matching document_id
            client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id)
                            )
                        ]
                    )
                )
            )
            
            logger.info(f"Deleted all points for document {document_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting document points: {str(e)}")
            raise

    def count_document_points(self, document_id: str, collection_name: str) -> int:
        """
        Count points for a document_id within a collection.
        
        Args:
            document_id: Document identifier to match in payload
            collection_name: Target Qdrant collection name
        
        Returns:
            int: Number of matching points, or 0 if collection doesn't exist
        """
        if not document_id or not collection_name:
            return 0
        
        client = self._get_client()
        try:
            if not client.collection_exists(collection_name):
                return 0
            
            count_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id)
                    )
                ]
            )
            count_result = client.count(
                collection_name=collection_name,
                count_filter=count_filter,
                exact=True
            )
            if hasattr(count_result, "count"):
                return int(count_result.count or 0)
            if isinstance(count_result, dict):
                return int(count_result.get("count", 0) or 0)
            return 0
        except Exception as e:
            logger.error(
                "Error counting points for document %s in %s: %s",
                document_id,
                collection_name,
                str(e)
            )
            raise

    async def get_max_version_for_document_title(self, document_title: str, user_id: str) -> int:
        """
        Get the maximum version number for documents with the given title in the user's collections.
        Queries both iris_doc_{user_id} and iris_tables_{user_id} by document_title.

        Args:
            document_title: Document title (from filename) to look up.
            user_id: User ID for collection naming.

        Returns:
            Maximum version found across both collections, or 0 if none.
        """
        if not document_title or not user_id:
            return 0

        def _scroll_collection(c_name: str) -> List[int]:
            out: List[int] = []
            try:
                cl = self._get_client()
                if not cl.collection_exists(c_name):
                    return out
                scroll_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_title",
                            match=models.MatchValue(value=document_title)
                        )
                    ]
                )
                offset = None
                while True:
                    records, next_offset = cl.scroll(
                        collection_name=c_name,
                        scroll_filter=scroll_filter,
                        limit=100,
                        with_payload=True,
                        with_vectors=False,
                        offset=offset
                    )
                    for rec in records:
                        payload = getattr(rec, "payload", None) or {}
                        v = payload.get("version")
                        if v is not None:
                            try:
                                out.append(int(v))
                            except (TypeError, ValueError):
                                pass
                    if next_offset is None:
                        break
                    offset = next_offset
            except Exception as e:
                logger.warning(
                    "Failed to get max version from collection %s for document_title=%s: %s",
                    c_name, document_title, e
                )
            return out

        doc_collection = f"iris_doc_{user_id}"
        tables_collection = f"iris_tables_{user_id}"
        versions: List[int] = []
        for coll in (doc_collection, tables_collection):
            versions.extend(await asyncio.to_thread(_scroll_collection, coll))
        return max(versions) if versions else 0
    
    async def search_similar_chunks(
        self,
        query: str,
        document_id: str = None,
        limit: int = VectorServiceConstants.RERANK_FINAL_COUNT,
        score_threshold: float = VectorServiceConstants.DEFAULT_SCORE_THRESHOLD,
        chunk_types: List[str] = None,
        section_filters: Optional[List[str]] = None,
        collection_name: str = None,
        data_category: str = None,
        is_priority: bool = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using vector similarity with section filtering support

        Args:
            query: Search query text
            document_id: Optional document ID to filter results
            limit: Maximum number of results to return
            score_threshold: Minimum similarity score (0-1)
            chunk_types: Optional list of chunk types to filter by
            section_filters: Optional list of section titles to filter by
            collection_name: Name of the collection (uses default if None)
            data_category: Optional data category to filter by ('standalone', 'consolidated', 'both', 'not_applicable')
            is_priority: Optional boolean to filter by priority tables (True for P&L/Balance Sheet, False for others)

        Returns:
            List of similar chunks with metadata and scores
        """
        if collection_name is None:
            collection_name = self.collection_name
        
        # Ensure required payload indexes exist for filtering fields (handles legacy collections)
        self.ensure_payload_indexes(collection_name)
        
        if not query.strip():
            return []
        
        client = self._get_client()
        
        try:
            # Generate embedding for the query with timing
            embedding_start = time.time()
            query_embedding = (await self.generate_embeddings(
                texts=[query],
                show_progress=False
            ))[0]
            embedding_time = time.time() - embedding_start
            logger.debug(f"Query embedding generation took {embedding_time:.3f} seconds")
            
            # Build filter conditions
            filter_start = time.time()
            must_conditions = []
            
            if document_id:
                must_conditions.append(
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id)
                    )
                )
            
            # Only filter by chunk_types for document collections, not table collections
            # Table collections (iris_tables_*) contain only table data, so chunk_type filtering is redundant
            if chunk_types and not collection_name.startswith("iris_tables_"):
                must_conditions.append(
                    models.FieldCondition(
                        key="chunk_type",
                        match=models.MatchAny(any=chunk_types)
                    )
                )
            
            if section_filters:
                must_conditions.append(
                    models.FieldCondition(
                        key="section_title",
                        match=models.MatchAny(any=section_filters)
                    )
                )
            
            if data_category:
                must_conditions.append(
                    models.FieldCondition(
                        key="data_category",
                        match=models.MatchValue(value=data_category)
                    )
                )

            if is_priority is not None:
                must_conditions.append(
                    models.FieldCondition(
                        key="is_priority",
                        match=models.MatchValue(value=is_priority)
                    )
                )

            # Create filter
            search_filter = models.Filter(must=must_conditions) if must_conditions else None
            filter_time = time.time() - filter_start
            logger.debug(f"Filter creation took {filter_time:.3f} seconds")
            
            # Perform vector search with timing
            search_start = time.time()
            if hasattr(client, "search"):
                search_results = client.search(
                    collection_name=collection_name,
                    query_vector=query_embedding,
                    limit=limit,
                    score_threshold=score_threshold,
                    query_filter=search_filter,
                    with_payload=True,
                    with_vectors=False  # Don't return vectors to save bandwidth
                )
            else:
                response = client.query_points(
                    collection_name=collection_name,
                    query=query_embedding,
                    limit=limit,
                    score_threshold=score_threshold,
                    query_filter=search_filter,
                    with_payload=True,
                    with_vectors=False
                )
                search_results = getattr(response, "points", response)
            search_time = time.time() - search_start
            logger.info(f"Qdrant vector search took {search_time:.3f} seconds")
            
            # Format results
            format_start = time.time()
            results = []
            for result in search_results:
                # Use raw_content for table chunks to send original content to LLM
                chunk_type = result.payload.get("chunk_type", "text")
                if chunk_type in ["table_chunk", "table_summary"]:
                    content = result.payload.get("raw_content", result.payload.get("content", ""))
                else:
                    content = result.payload.get("content", "")
                
                chunk_data = {
                    "id": result.id,
                    "score": result.score,
                    "payload": result.payload,
                    "content": content,
                    "page_number": result.payload.get("page_number", 0),
                    "chunk_type": chunk_type,
                    "word_count": result.payload.get("word_count", 0),
                    "section_title": result.payload.get("section_title")
                }
                results.append(chunk_data)
            format_time = time.time() - format_start
            logger.debug(f"Result formatting took {format_time:.3f} seconds")
            
            total_time = embedding_time + search_time + format_time
            logger.info(f"Vector search found {len(results)} results for query: '{query[:50]}...' (total: {total_time:.3f}s)")
            return results
            
        except Exception as e:
            logger.error(f"Error in vector search: {str(e)}")
            raise
    
    async def search_similar_chunks_with_reranking(
        self,
        query: str,
        document_id: str = None,
        limit: int = VectorServiceConstants.RERANK_FINAL_COUNT,
        score_threshold: float = VectorServiceConstants.DEFAULT_SCORE_THRESHOLD,
        chunk_types: List[str] = None,
        section_filters: Optional[List[str]] = None,
        collection_name: str = None,
        data_category: str = None,
        is_priority: bool = None,
        enable_reranking: bool = True,
        rerank_top_k: int = VectorServiceConstants.RERANK_TOP_K
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks with optional reranking for improved relevance

        Args:
            query: Search query text
            document_id: Optional document ID to filter results
            limit: Final number of results to return after reranking (default: RERANK_FINAL_COUNT)
            score_threshold: Minimum similarity score (0-1)
            chunk_types: Optional list of chunk types to filter by
            section_filters: Optional list of section titles to filter by
            collection_name: Name of the collection (uses default if None)
            data_category: Optional data category to filter by ('standalone', 'consolidated', 'both', 'not_applicable')
            is_priority: Optional boolean to filter by priority tables (True for P&L/Balance Sheet, False for others)
            enable_reranking: Whether to apply reranking (default: True)
            rerank_top_k: Number of candidates to retrieve for reranking

        Returns:
            List of similar chunks with metadata and scores, optionally reranked
        """
        try:
            # Determine the number of candidates to retrieve
            retrieval_limit = max(rerank_top_k, limit) if enable_reranking else limit
            
            logger.info(f"🔍 VECTOR SEARCH: Retrieving {retrieval_limit} candidates for reranking (rerank_top_k={rerank_top_k}, limit={limit})")
            
            # Perform initial vector search with more candidates if reranking is enabled
            initial_results = await self.search_similar_chunks(
                query=query,
                document_id=document_id,
                limit=retrieval_limit,
                score_threshold=score_threshold,
                chunk_types=chunk_types,
                section_filters=section_filters,
                collection_name=collection_name,
                data_category=data_category,
                is_priority=is_priority
            )
            
            logger.info(f"📊 INITIAL RESULTS: Found {len(initial_results)} candidates from vector search")
            
            # Apply reranking if enabled and we have enough candidates
            if (enable_reranking and 
                len(initial_results) >= VectorServiceConstants.RERANK_MIN_CANDIDATES):
                
                logger.info(f"🔄 RERANKING: Starting reranking of {len(initial_results)} candidates")
                logger.info(f"Applying reranking to {len(initial_results)} candidates")
                rerank_start = time.time()
                
                try:
                    # Get reranking service and rerank results (now async via ML service)
                    reranking_service = get_reranking_service()
                    reranked_results = await reranking_service.rerank_results(
                        query=query,
                        results=initial_results,
                        top_k=VectorServiceConstants.RERANK_FINAL_COUNT
                    )
                    
                    rerank_time = time.time() - rerank_start
                    logger.info(f"✅ RERANKING COMPLETE: Returned {len(reranked_results)} final results (took {rerank_time:.3f}s)")
                    
                    # Add reranking metadata to results
                    for result in reranked_results:
                        result["reranked"] = True
                        result["reranking_method"] = "cross_encoder"
                    
                    logger.info(f"📤 FINAL OUTPUT: Returning {len(reranked_results)} reranked results to LLM")
                    return reranked_results
                    
                except Exception as e:
                    logger.info(f"❌ RERANKING FAILED: {str(e)} - Falling back to vector search results")
                    logger.warning(f"Reranking failed, falling back to vector search results: {str(e)}")
                    # Fallback to original results if reranking fails
                    fallback_results = initial_results[:VectorServiceConstants.RERANK_FINAL_COUNT]
                    logger.info(f"🔄 FALLBACK: Returning {len(fallback_results)} results from vector search")
                    return fallback_results
            else:
                if enable_reranking:
                    logger.info(f"⚠️ SKIPPING RERANKING: Insufficient candidates ({len(initial_results)} < {VectorServiceConstants.RERANK_MIN_CANDIDATES})")
                    logger.info(f"Skipping reranking: insufficient candidates ({len(initial_results)})")
                else:
                    logger.info(f"🚫 RERANKING DISABLED: Returning {len(initial_results)} results without reranking")
                
                # Add metadata indicating no reranking was applied
                for result in initial_results:
                    result["reranked"] = False
                    result["reranking_method"] = "none"
                
                final_results = initial_results[:VectorServiceConstants.RERANK_FINAL_COUNT]
                logger.info(f"📤 FINAL OUTPUT: Returning {len(final_results)} results to LLM")
                return final_results
                
        except Exception as e:
            logger.error(f"Error in search with reranking: {str(e)}")
            raise
    
    def _get_fallback_sections(self, document_id: str, section_filters: List[str]) -> List[str]:
        """
        Get parent sections for fallback retrieval
        
        Args:
            document_id: Document identifier
            section_filters: Original section filters that didn't return enough results
            
        Returns:
            List of parent section titles for fallback search
        """
        try:
            # Load chunks to get parent section information
            
            chunks_file = Path("processed_docs") / document_id / "chunks" / "chunks_index.json"
            fallback_sections = set()
            
            if chunks_file.exists():
                with open(chunks_file, 'r', encoding='utf-8') as f:
                    chunks_data = json.load(f)
                
                # Look through chunks to find parent sections
                for chunk in chunks_data.get("chunks", []):
                    chunk_section = chunk.get("section_title")
                    if chunk_section in section_filters:
                        # Found a chunk with the requested section, get its parents
                        parent_sections = chunk.get("parent_sections", [])
                        fallback_sections.update(parent_sections)
            else:
                logger.warning(f"Chunks index not found: {chunks_file}")
            
            # Also try to infer parent sections from section naming patterns
            for section in section_filters:
                inferred_parents = self._infer_parent_sections(section)
                fallback_sections.update(inferred_parents)
            
            return list(fallback_sections)
            
        except Exception as e:
            logger.error(f"❌ Error getting fallback sections: {e}")
            return []

    def _infer_parent_sections(self, section_title: str) -> List[str]:
        """
        Infer parent sections from section title patterns
        
        Args:
            section_title: Section title to find parents for
            
        Returns:
            List of inferred parent section titles
        """
        if not section_title:
            return []
        
        parents = []
        
        # Pattern matching for common numbering schemes
        import re
        
        # Decimal numbering (9.1.2 -> 9.1 -> 9)
        decimal_match = re.match(r'^(\d+(?:\.\d+)*)', section_title.strip())
        if decimal_match:
            numbering = decimal_match.group(1)
            parts = numbering.split('.')
            
            # Build parent hierarchy
            for i in range(len(parts) - 1, 0, -1):
                parent_numbering = '.'.join(parts[:i])
                
                # Try to construct likely parent section titles
                # Pattern 1: Just the number (e.g., "9")
                parents.append(parent_numbering)
                
                # Pattern 2: Number with common prefixes
                for prefix in ["Section", "Chapter", "Part"]:
                    parents.append(f"{prefix} {parent_numbering}")
                
                # Pattern 3: Try to match the original section's structure
                # Extract the text part after the number
                text_part = section_title[len(decimal_match.group(1)):].strip()
                if text_part.startswith('.'):
                    text_part = text_part[1:].strip()
                
                # Try to generalize the text part
                if text_part:
                    # Remove specific words that might be subsection-specific
                    general_words = ['statements', 'consolidated', 'separate', 'detailed', 'summary']
                    for word in general_words:
                        if word in text_part.lower():
                            # Create a more general parent title
                            parent_text = text_part.replace(word, '').strip()
                            if parent_text:
                                parents.append(f"{parent_numbering}. {parent_text}")
        
        # Remove duplicates while preserving order
        seen = set()
        unique_parents = []
        for parent in parents:
            if parent not in seen:
                seen.add(parent)
                unique_parents.append(parent)
        
        return unique_parents
    
    def get_collection_stats(self, collection_name: str = None) -> Dict[str, Any]:
        """
        Get statistics about the Qdrant collection

        Args:
            collection_name: Name of the collection (uses default if None)

        Returns:
            Dictionary with collection statistics (or collection_exists=False if missing)
        """
        if collection_name is None:
            collection_name = self.collection_name

        client = self._get_client()

        try:
            if not client.collection_exists(collection_name):
                return {
                    "collection_name": collection_name,
                    "collection_exists": False,
                    "vectors_count": 0,
                    "indexed_vectors_count": 0,
                    "points_count": 0,
                    "segments_count": 0,
                    "config": {"vector_size": None, "distance": None},
                }
            collection_info = client.get_collection(collection_name)

            info_dict: Dict[str, Any] = {}
            if hasattr(collection_info, "model_dump"):
                info_dict = collection_info.model_dump()
            elif hasattr(collection_info, "dict"):
                info_dict = collection_info.dict()

            def _nested_get(source: Dict[str, Any], *keys: str) -> Any:
                """Safely navigate nested dictionaries."""
                current = source
                for key in keys:
                    if not isinstance(current, dict):
                        return None
                    current = current.get(key)
                    if current is None:
                        return None
                return current

            vectors_count = getattr(collection_info, "vectors_count", None)
            if vectors_count is None:
                vectors_count = info_dict.get("vectors_count") or info_dict.get("points_count")

            indexed_vectors_count = getattr(collection_info, "indexed_vectors_count", None)
            if indexed_vectors_count is None:
                indexed_vectors_count = info_dict.get("indexed_vectors_count") or info_dict.get("indexed_points_count")

            points_count = getattr(collection_info, "points_count", None)
            if points_count is None:
                points_count = info_dict.get("points_count") or vectors_count

            segments_count = getattr(collection_info, "segments_count", None)
            if segments_count is None:
                segments_count = info_dict.get("segments_count")

            vector_size = None
            distance_metric = None

            config_obj = getattr(collection_info, "config", None)
            params_obj = getattr(config_obj, "params", None) if config_obj else None
            vectors_obj = getattr(params_obj, "vectors", None) if params_obj else None

            if vectors_obj:
                vector_size = getattr(vectors_obj, "size", None)
                distance_attr = getattr(vectors_obj, "distance", None)
                if distance_attr is not None:
                    distance_metric = getattr(distance_attr, "value", distance_attr)

            if vector_size is None:
                vector_size = _nested_get(info_dict, "config", "params", "vectors", "size")
            if distance_metric is None:
                distance_metric = _nested_get(info_dict, "config", "params", "vectors", "distance")
                if isinstance(distance_metric, dict):
                    distance_metric = distance_metric.get("value")

            stats = {
                "collection_name": collection_name,
                "collection_exists": True,
                "vectors_count": vectors_count or 0,
                "indexed_vectors_count": indexed_vectors_count or 0,
                "points_count": points_count or 0,
                "segments_count": segments_count or 0,
                "config": {
                    "vector_size": vector_size,
                    "distance": distance_metric
                }
            }

            return stats

        except Exception as e:
            logger.error(f"Error getting collection stats: {str(e)}")
            return {"error": str(e)}

    def health_check(self) -> Dict[str, Any]:
        """
        Check the health of Qdrant connection and inference server
        
        Returns:
            Dictionary with health status information
        """
        health_status = {
            "qdrant_connected": False,
            "embedding_model_loaded": False,
            "collection_exists": False,
            "collection_stats": None,
            "error": None
        }
        
        try:
            # Check Qdrant connection
            client = self._get_client()
            collections = client.get_collections()
            health_status["qdrant_connected"] = True
            
            # Check if collection exists
            collection_names = [col.name for col in collections.collections]
            health_status["collection_exists"] = self.collection_name in collection_names
            
            # Get collection stats if it exists
            if health_status["collection_exists"]:
                health_status["collection_stats"] = self.get_collection_stats()
            
            # Check Inference Server connectivity
            try:
                ml_response = httpx.get(f"{self._ml_service_url}/health", timeout=10.0)
                ml_health = ml_response.json()
                health_status["embedding_model_loaded"] = ml_health.get("embedding_model_loaded", False)
                health_status["ml_service_status"] = ml_health.get("status", "unknown")
            except Exception as ml_err:
                logger.warning(f"Inference Server health check failed: {ml_err}")
                health_status["embedding_model_loaded"] = False
                health_status["ml_service_status"] = "unreachable"
            
            logger.debug("VectorService health check completed successfully")
            
        except Exception as e:
            health_status["error"] = str(e)
            logger.error(f"VectorService health check failed: {str(e)}")
        
        return health_status
