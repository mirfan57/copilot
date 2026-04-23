"""
Database service for managing conversation history with MongoDB
"""

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymongo
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.core.dependencies import get_vector_service
from app.utils.logging_config import get_logger
from app.services.context_manager import ContextManager

logger = get_logger(__name__)
settings = get_settings()


class DatabaseService:
    """
    Service for managing MongoDB operations and conversation history
    """

    def __init__(self, context_manager: Optional[ContextManager] = None):
        """
        Initialize MongoDB connection and collections.

        Args:
            context_manager: Optional shared context manager (from container).
                If None, a new instance is created.
        """
        self.client: Optional[MongoClient] = None
        self.db: Optional[Database] = None
        self.conversation_collection: Optional[Collection] = None
        self.context_manager = context_manager or ContextManager()
        self._connect()
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _connect(self) -> None:
        """
        Establish connection to MongoDB with retry logic
        Tries cloud connection first, then falls back to local
        
        Raises:
            Exception: If connection fails after retries
        """
        try:
            # Check for cloud connection string first
            if settings.mongo_connection_string:
                logger.info("🔵 Connecting to MongoDB cloud service")
                # Log connection string format (without exposing credentials)
                if "mongodb+srv://" in settings.mongo_connection_string:
                    logger.info("   Using MongoDB Atlas SRV connection string")
                else:
                    logger.info("   Using MongoDB connection string")
                
                # Create MongoDB client with Atlas-optimized connection parameters
                self.client = MongoClient(
                    settings.mongo_url,
                    serverSelectionTimeoutMS=30000,  # 30 second timeout for Atlas
                    connectTimeoutMS=30000,
                    socketTimeoutMS=30000,
                    maxPoolSize=10,
                    retryWrites=True,
                    retryReads=True,
                    w="majority"  # Write concern for replica sets
                )
            else:
                # Fallback to local connection
                logger.info(f"🟢 Connecting to MongoDB local service at {settings.mongo_host}:{settings.mongo_port}")
                
                # Create MongoDB client with connection timeout
                self.client = MongoClient(
                    settings.mongo_url,
                    serverSelectionTimeoutMS=5000,  # 5 second timeout
                    connectTimeoutMS=5000,
                    socketTimeoutMS=5000
                )
            
            # Test the connection
            self.client.admin.command('ping')
            
            # Get database and collection
            self.db = self.client[settings.mongo_db_name]
            self.conversation_collection = self.db.conversation_history
            
            # Create index on document_id and conversation_id for performance
            self.conversation_collection.create_index([
                ("document_id", pymongo.ASCENDING),
                ("conversation_id", pymongo.ASCENDING)
            ], unique=True)
            
            if settings.mongo_connection_string:
                logger.info("✅ Successfully connected to MongoDB cloud service")
            else:
                logger.info(f"✅ Successfully connected to MongoDB local service at {settings.mongo_host}:{settings.mongo_port}")
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"❌ Failed to connect to MongoDB: {error_msg}")
            
            # Provide specific guidance based on error type
            if settings.mongo_connection_string:
                if "No replica set members found" in error_msg:
                    logger.error("   MongoDB Atlas connection issue: Check your connection string format and network access")
                    logger.error("   Ensure your connection string includes: mongodb+srv://<username>:<password>@<cluster>.mongodb.net/<database>?retryWrites=true&w=majority")
                elif "authentication failed" in error_msg.lower():
                    logger.error("   MongoDB authentication failed: Check your username and password")
                elif "timeout" in error_msg.lower():
                    logger.error("   MongoDB connection timeout: Check your network connection and firewall settings")
                elif "Primary()" in error_msg or "ReplicaSetNoPrimary" in error_msg:
                    logger.error("   Atlas primary unreachable from this host: Allow outbound TCP 27017 and add this server's IP to Atlas Network Access (IP whitelist).")
            else:
                logger.error(f"   Local MongoDB connection failed: Check if MongoDB is running at {settings.mongo_host}:{settings.mongo_port}")
            
            raise
    
    def is_connected(self) -> bool:
        """
        Check if MongoDB connection is active
        
        Returns:
            bool: True if connected, False otherwise
        """
        try:
            if self.client is None:
                return False
            self.client.admin.command('ping')
            return True
        except Exception:
            return False
    
    def reconnect(self) -> None:
        """
        Reconnect to MongoDB if connection is lost
        """
        try:
            if self.client:
                self.client.close()
        except Exception:
            pass
        
        self.client = None
        self.db = None
        self.conversation_collection = None
        self._connect()
    
    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=4))
    def save_conversation(self, document_id: str, conversation_id: str, history: List[Dict[str, Any]], system_prompt: str = None) -> bool:
        """
        Save or update conversation history for a document with context length management
        
        Args:
            document_id: UUID of the document
            conversation_id: Unique identifier for the conversation
            history: List of message objects with role and content
            system_prompt: System prompt used for this conversation (optional)
            
        Returns:
            bool: True if saved successfully, False otherwise
            
        Raises:
            Exception: If database operation fails
        """
        try:
            if not self.is_connected():
                self.reconnect()
            
            # Apply context length management before saving
            managed_history, cleanup_info = self.context_manager.manage_context_length(history)
            
            if cleanup_info["cleanup_performed"]:
                logger.info(f"Context management during save: Cleaned conversation history for {conversation_id} - "
                           f"removed {cleanup_info['messages_removed']} messages "
                           f"({cleanup_info['tokens_removed']} tokens)")
                history = managed_history
            
            # Prepare update data
            update_data = {
                "history": history,
                "updated_at": datetime.utcnow()
            }
            
            # Add system prompt if provided
            if system_prompt:
                update_data["system_prompt"] = system_prompt
            
            # Use upsert to update existing or create new
            result = self.conversation_collection.update_one(
                {
                    "document_id": document_id,
                    "conversation_id": conversation_id
                },
                {
                    "$set": update_data,
                    "$setOnInsert": {
                        "created_at": datetime.utcnow()
                    }
                },
                upsert=True
            )
            
            logger.info(f"Saved conversation history for document {document_id}, conversation {conversation_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving conversation history: {str(e)}")
            raise
    
    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=4))
    def get_conversation(self, document_id: str, conversation_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve conversation history and system prompt for a document and conversation
        
        Args:
            document_id: UUID of the document
            conversation_id: Unique identifier for the conversation
            
        Returns:
            Dict with 'history' and 'system_prompt' keys if found, None otherwise
            
        Raises:
            Exception: If database operation fails
        """
        try:
            if not self.is_connected():
                self.reconnect()
            
            # Find the conversation
            result = self.conversation_collection.find_one(
                {
                    "document_id": document_id,
                    "conversation_id": conversation_id
                },
                {"history": 1, "system_prompt": 1, "_id": 0}  # Return history and system_prompt fields
            )
            
            if result:
                logger.info(f"Retrieved conversation history for document {document_id}, conversation {conversation_id}")
                return {
                    "history": result.get("history", []),
                    "system_prompt": result.get("system_prompt", None)
                }
            else:
                logger.info(f"No conversation history found for document {document_id}, conversation {conversation_id}")
                return None
                
        except Exception as e:
            logger.error(f"Error retrieving conversation history: {str(e)}")
            raise

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=4))
    def get_session_by_conversation_id(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a full session (conversation) by conversation_id only.
        If multiple documents share the same conversation_id, returns the most recently updated.

        Args:
            conversation_id: Unique identifier for the conversation/session.

        Returns:
            Dict with document_id, conversation_id, created_at, updated_at, system_prompt, history;
            None if not found.

        Raises:
            Exception: If database operation fails.
        """
        try:
            if not self.is_connected():
                self.reconnect()

            cursor = self.conversation_collection.find(
                {"conversation_id": conversation_id},
                {"_id": 0}
            ).sort("updated_at", pymongo.DESCENDING).limit(1)
            result = next(cursor, None)

            if result:
                logger.info(f"Retrieved session for conversation_id {conversation_id}")
            else:
                logger.info(f"No session found for conversation_id {conversation_id}")
            return result
        except Exception as e:
            logger.error(f"Error retrieving session by conversation_id: {str(e)}")
            raise

    def get_conversation_list(self, document_id: str) -> List[Dict[str, Any]]:
        """
        Get list of all conversations for a document
        
        Args:
            document_id: UUID of the document
            
        Returns:
            List of conversation metadata
        """
        try:
            if not self.is_connected():
                self.reconnect()
            
            conversations = list(self.conversation_collection.find(
                {"document_id": document_id},
                {
                    "conversation_id": 1,
                    "created_at": 1,
                    "updated_at": 1,
                    "_id": 0
                }
            ).sort("updated_at", -1))
            
            return conversations
            
        except Exception as e:
            logger.error(f"Error retrieving conversation list: {str(e)}")
            return []
    
    def delete_conversation(self, document_id: str, conversation_id: str) -> bool:
        """
        Delete a specific conversation
        
        Args:
            document_id: UUID of the document
            conversation_id: Unique identifier for the conversation
            
        Returns:
            bool: True if deleted successfully, False otherwise
        """
        try:
            if not self.is_connected():
                self.reconnect()
            
            result = self.conversation_collection.delete_one({
                "document_id": document_id,
                "conversation_id": conversation_id
            })
            
            success = result.deleted_count > 0
            if success:
                logger.info(f"Deleted conversation {conversation_id} for document {document_id}")
            else:
                logger.warning(f"No conversation found to delete: {conversation_id} for document {document_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error deleting conversation: {str(e)}")
            return False
    
    def get_conversation_context_stats(self, document_id: str, conversation_id: str) -> Optional[Dict[str, Any]]:
        """
        Get context statistics for a specific conversation
        
        Args:
            document_id: UUID of the document
            conversation_id: Unique identifier for the conversation
            
        Returns:
            Dict with context statistics if conversation exists, None otherwise
        """
        try:
            conversation = self.get_conversation(document_id, conversation_id)
            if conversation and conversation.get("history"):
                history = conversation["history"]
                stats = self.context_manager.get_context_stats(history)
                return stats
            return None
        except Exception as e:
            logger.error(f"Error getting context stats: {str(e)}")
            return None
    
    def close(self) -> None:
        """
        Close MongoDB connection
        """
        try:
            if self.client:
                self.client.close()
                logger.info("MongoDB connection closed")
        except Exception as e:
            logger.error(f"Error closing MongoDB connection: {str(e)}")

    async def delete_document_completely(self, document_id: str) -> Dict[str, Any]:
        """
        Completely delete all data related to a document including:
        - Local processed document files and directories
        - MongoDB conversation history
        - Qdrant vector collection
        - BM25 cache files
        
        Args:
            document_id: Unique identifier for the document to delete
            
        Returns:
            Dictionary with deletion results and statistics
        """
        logger.info(f"Starting complete deletion of document {document_id}")
        start_time = time.time()
        base_dir = Path("processed_docs")
        doc_dir = base_dir / document_id
        metadata_user_id = None
        metadata_path = doc_dir / "metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    metadata_user_id = data.get("user_id")
            except Exception as e:
                logger.warning(f"Could not read metadata.json for {document_id}: {e}")
        
        deletion_results = {
            "document_id": document_id,
            "local_storage": {"deleted": False, "error": None},
            "mongodb_data": {"conversations_deleted": 0, "sessions_deleted": 0, "error": None},
            "qdrant_collection": {"deleted": False, "error": None},
            "bm25_cache": {"deleted": False, "error": None},
            "total_deletion_time": 0
        }
        
        try:
            # 1. Delete local storage (processed documents directory)
            logger.info(f"Deleting local storage for document {document_id}")
            try:
                if doc_dir.exists():
                    shutil.rmtree(doc_dir)
                    deletion_results["local_storage"]["deleted"] = True
                    logger.info(f"Successfully deleted local storage directory: {doc_dir}")
                else:
                    logger.info(f"Local storage directory not found: {doc_dir}")
                    deletion_results["local_storage"]["deleted"] = True
            except Exception as e:
                logger.error(f"Failed to delete local storage: {str(e)}")
                deletion_results["local_storage"]["error"] = str(e)
            
            # 2. Delete MongoDB data (conversation history for this document)
            logger.info(f"Deleting MongoDB data for document {document_id}")
            try:
                if not self.is_connected():
                    self.reconnect()
                result = self.conversation_collection.delete_many({"document_id": document_id})
                conversations_deleted = result.deleted_count
                deletion_results["mongodb_data"]["conversations_deleted"] = conversations_deleted
                deletion_results["mongodb_data"]["sessions_deleted"] = conversations_deleted
                logger.info(f"Successfully deleted {conversations_deleted} MongoDB records for document {document_id}")
            except Exception as e:
                logger.error(f"Failed to delete MongoDB data: {str(e)}")
                deletion_results["mongodb_data"]["error"] = str(e)
            
            # 3. Delete Qdrant: multi-tenant (delete points in user collections) or legacy (delete whole collections)
            logger.info(f"Deleting Qdrant data for document {document_id}")
            try:
                vector_service = get_vector_service()
                client = vector_service._get_client()
                collections = client.get_collections().collections
                existing_names = [col.name for col in collections]

                if metadata_user_id:
                    doc_coll = f"iris_doc_{metadata_user_id}"
                    table_coll = f"iris_tables_{metadata_user_id}"
                    for coll_name in (doc_coll, table_coll):
                        if coll_name in existing_names:
                            try:
                                vector_service.delete_document_points(document_id, collection_name=coll_name)
                                deletion_results["qdrant_collection"]["deleted"] = True
                                logger.info(f"Deleted points for document {document_id} from collection {coll_name}")
                            except Exception as pt_e:
                                logger.warning(f"Failed to delete points from {coll_name}: {pt_e}")
                    if deletion_results["qdrant_collection"]["deleted"]:
                        logger.info(f"Deleted document points from user collections for {document_id}")
                    else:
                        deletion_results["qdrant_collection"]["deleted"] = True
                else:
                    document_collection_name = f"iris_doc_{document_id}"
                    table_collection_name = f"iris_tables_{document_id}"
                    for coll_name in (document_collection_name, table_collection_name):
                        if coll_name in existing_names:
                            try:
                                client.delete_collection(collection_name=coll_name)
                                deletion_results["qdrant_collection"]["deleted"] = True
                                logger.info(f"Deleted legacy collection: {coll_name}")
                            except Exception as del_e:
                                logger.warning(f"Failed to delete collection {coll_name}: {del_e}")
                    if not deletion_results["qdrant_collection"]["deleted"]:
                        deletion_results["qdrant_collection"]["deleted"] = True
            except Exception as e:
                logger.error(f"Failed to delete Qdrant data: {str(e)}")
                deletion_results["qdrant_collection"]["error"] = str(e)
            
            # 4. Delete BM25 cache files
            logger.info(f"Deleting BM25 cache for document {document_id}")
            try:
                from app.core.dependencies import get_retrieval_service
                retrieval_service = get_retrieval_service()

                # Clear cache for this specific document
                retrieval_service.clear_cache(document_id=document_id, clear_disk_cache=True)
                deletion_results["bm25_cache"]["deleted"] = True
                logger.info(f"Successfully cleared BM25 cache for document {document_id}")
                
            except Exception as e:
                logger.error(f"Failed to delete BM25 cache: {str(e)}")
                deletion_results["bm25_cache"]["error"] = str(e)
            
            # Calculate total deletion time
            deletion_results["total_deletion_time"] = time.time() - start_time
            
            # Determine overall success
            all_successful = (
                deletion_results["local_storage"]["deleted"] and
                deletion_results["mongodb_data"]["error"] is None and
                deletion_results["qdrant_collection"]["deleted"] and
                deletion_results["bm25_cache"]["deleted"]
            )
            
            if all_successful:
                logger.info(f"Successfully completed full deletion of document {document_id} in {deletion_results['total_deletion_time']:.2f} seconds")
                deletion_results["status"] = "success"
                deletion_results["message"] = f"Document {document_id} completely deleted from all storage systems"
            else:
                logger.warning(f"Document deletion completed with some errors for document {document_id}")
                deletion_results["status"] = "partial_success"
                deletion_results["message"] = f"Document {document_id} deletion completed with some errors - check individual results"
            
            return deletion_results
            
        except Exception as e:
            logger.error(f"Unexpected error during document deletion: {str(e)}", exc_info=True)
            deletion_results["status"] = "error"
            deletion_results["message"] = f"Unexpected error during deletion: {str(e)}"
            deletion_results["total_deletion_time"] = time.time() - start_time
            return deletion_results


# Database service is provided as a singleton via app.core.dependencies (container).
# Use get_db_service() from dependencies to obtain the shared instance.