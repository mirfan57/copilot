"""
Content Generation Service - handles intelligent content generation with OpenAI function calling.
Uses injected ChatbotService for in-process document query (no HTTP round-trip).
"""

import json
import time
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional
from openai import OpenAI
from tqdm import tqdm

from app.core.config import get_settings
from app.core.dependencies import resolve_conversation_id

from app.services.chatbot import ChatbotService
from app.utils.models import ContentGenerationResponse, GeneratedQuery, SourceMetadata
from app.utils.logging_config import get_logger
from app.utils.exceptions import ValidationError, ErrorCode
from app.services.content_generation_prompts import get_content_generation_prompt, get_content_synthesis_prompt
from app.services.tools import get_content_generation_functions
from app.services.llm_request_metrics import record_outgoing_chat_completion

logger = get_logger(__name__)
settings = get_settings()

class ContentGenerationService:
    """
    Content Generation Service for creating comprehensive content using AI.

    This service:
    1. Analyzes user content requests using OpenAI
    2. Generates relevant search queries via function calling
    3. Calls the chatbot service in-process to gather information (no HTTP)
    4. Combines responses to generate comprehensive content
    """

    def __init__(self, chatbot_service: Optional['ChatbotService'] = None):
        """Initialize the content generation service with optional injected chatbot for in-process query."""
        logger.info("Initializing ContentGenerationService")
        self._chatbot_service = chatbot_service
        if settings.llm_provider == "azure":
            # Azure OpenAI client - use traditional chat completions API
            self.client = OpenAI(
                api_key=settings.azure_openai_api_key,
                base_url=f"{settings.azure_openai_base_url}/openai/v1/"
            )
        else:
            self.client = OpenAI(
                api_key=settings.openrouter_api_key,
                base_url=settings.openrouter_base_url
            )
        
        # Use deployment name as model for Azure
        if settings.llm_provider == "azure" and settings.azure_openai_deployment:
            self.model = settings.azure_openai_deployment
        else:
            self.model = settings.content_generation_model
        logger.info(f"ContentGenerationService initialized with model: {self.model}")
        
        # Create results directory at project root level (same level as app/)
        project_root = Path(__file__).parent.parent.parent  # Go up from services -> app -> project_root
        self.results_dir = project_root / "results" / "content-generation"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Results directory: {self.results_dir.absolute()}")

    async def _execute_single_query(
        self,
        semaphore: asyncio.Semaphore,
        document_id: str,
        query: str,
        conversation_id: str,
        enable_reranking: Optional[bool],
        query_index: int,
        user_id: Optional[str] = None,
        azure_credentials: Optional[Dict[str, Any]] = None,
    ) -> Dict:
        """
        Execute a single query with semaphore control for concurrency limiting
        
        Args:
            semaphore: Asyncio semaphore to limit concurrent queries
            document_id: Document identifier
            query: Search query
            conversation_id: Conversation identifier
            enable_reranking: Whether to enable reranking
            query_index: Index of the query for logging
            user_id: Optional multi-tenant user id (must match document processing)
            azure_credentials: Optional Azure OpenAI credentials from request headers
            
        Returns:
            Query response dictionary with success status and results
        """
        async with semaphore:
            try:
                logger.info(f"Executing query {query_index + 1}: {query}")
                query_response = await self._call_query_endpoint(
                    document_id=document_id,
                    query=query,
                    conversation_id=conversation_id,
                    enable_reranking=enable_reranking,
                    user_id=user_id,
                    azure_credentials=azure_credentials,
                )
                
                if query_response.get("success"):
                    return {
                        "success": True,
                        "query": query,
                        "response": query_response,
                        "index": query_index
                    }
                else:
                    logger.warning(f"Query {query_index + 1} failed: {query}")
                    return {
                        "success": False,
                        "query": query,
                        "error": "Query endpoint returned failure",
                        "index": query_index
                    }
                    
            except Exception as e:
                logger.error(f"Error executing query {query_index + 1} '{query}': {str(e)}")
                return {
                    "success": False,
                    "query": query,
                    "error": str(e),
                    "index": query_index
                }

    async def _call_query_endpoint(
        self,
        document_id: str,
        query: str,
        conversation_id: str,
        enable_reranking: Optional[bool] = None,
        user_id: Optional[str] = None,
        azure_credentials: Optional[Dict[str, Any]] = None,
    ) -> Dict:
        """
        Run document query in-process via the injected chatbot service (no HTTP).

        Args:
            document_id: Document identifier
            query: Search query
            conversation_id: Conversation/session identifier
            enable_reranking: Whether to enable reranking
            user_id: Optional user id for multi-tenant Qdrant collections (must match document processing)
            azure_credentials: Optional Azure OpenAI override from request headers

        Returns:
            Dict with success, answer, context_used, function_calls_made, input_tokens, output_tokens, cost, meta_data.
        """
        if not self._chatbot_service:
            raise ValidationError(
                "ContentGenerationService requires an injected ChatbotService for document query.",
                ErrorCode.EXTERNAL_SERVICE_ERROR,
            )
        try:
            chat_response = await self._chatbot_service.query_document(
                document_id=document_id,
                query=query,
                conversation_history=None,
                session_id=conversation_id,
                enable_reranking=enable_reranking,
                azure_credentials=azure_credentials,
                user_id=user_id,
            )
            return chat_response.model_dump()
        except Exception as e:
            logger.error(f"Error during in-process query: {str(e)}")
            raise

    

    
    def _save_results(self, conversation_id: str, generated_content: str, api_response: Dict) -> tuple[str, str]:
        """
        Save generated content as markdown and API response as JSON
        
        Args:
            conversation_id: Conversation identifier for filename
            generated_content: The generated markdown content
            api_response: Full API response data
            
        Returns:
            Tuple of (markdown_file_path, json_file_path)
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create filenames with conversation_id and timestamp
        md_filename = f"{conversation_id}_{timestamp}_content.md"
        json_filename = f"{conversation_id}_{timestamp}_response.json"
        
        md_file_path = self.results_dir / md_filename
        json_file_path = self.results_dir / json_filename
        
        try:
            # Save markdown content
            with open(md_file_path, 'w', encoding='utf-8') as f:
                # Add metadata header
                f.write(f"# Content Generation Result\n\n")
                f.write(f"**Conversation ID:** {conversation_id}  \n")
                f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n")
                f.write(f"**Document ID:** {api_response.get('document_id', 'N/A')}  \n\n")
                f.write("---\n\n")
                f.write(generated_content)
            
            # Save JSON response
            with open(json_file_path, 'w', encoding='utf-8') as f:
                json.dump(api_response, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Content saved to: {md_file_path}")
            logger.info(f"Response saved to: {json_file_path}")
            
            return str(md_file_path), str(json_file_path)
            
        except Exception as e:
            logger.error(f"Error saving results: {str(e)}")
            return "", ""

    async def generate_content(
        self,
        document_id: str,
        content_request: str,
        conversation_id: Optional[str] = None,
        enable_reranking: Optional[bool] = None,
        user_id: Optional[str] = None,
        azure_credentials: Optional[Dict[str, Any]] = None,
    ) -> ContentGenerationResponse:
        """
        Generate content based on user request using AI and document search
        
        Args:
            document_id: UUID of the processed document
            content_request: User's request for content generation
            conversation_id: Optional conversation identifier
            enable_reranking: Whether to enable reranking for searches
            user_id: Optional user id for multi-tenant Qdrant collections (from X-User-Id)
            azure_credentials: Optional Azure OpenAI override from request headers
            
        Returns:
            ContentGenerationResponse with generated content and metadata
        """
        start_time = time.time()
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost = 0.0
        generated_queries = []
        sources_consulted = []
        all_metadata = []
        
        try:
            logger.info(f"Starting content generation for document {document_id}")
            
            conversation_id = resolve_conversation_id(conversation_id)
            
            # Initialize continuous messages array
            messages = [
                {
                    "role": "user",
                    "content": f"""TASK: Generate search queries for this content request.

            CONTENT REQUEST:
            {content_request}

            {get_content_generation_prompt()}"""
                }
            ]
            
            # Step 1: Generate search queries using OpenAI function calling
            with tqdm(total=1, desc="Generating search queries", leave=False) as pbar:
                record_outgoing_chat_completion("content_generation:search_queries")
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=get_content_generation_functions(),
                    tool_choice="auto",
                    temperature=0.3
                )
                
                # Track tokens and cost
                if hasattr(response, 'usage') and response.usage:
                    total_input_tokens += response.usage.prompt_tokens or 0
                    total_output_tokens += response.usage.completion_tokens or 0
                    total_cost += (response.usage.prompt_tokens or 0) * 0.000015 + (response.usage.completion_tokens or 0) * 0.00006
                
                # Add assistant response to messages
                messages.append(response.choices[0].message.model_dump())
                
                pbar.update(1)
            
            # Extract generated queries from function call or direct response
            if response.choices[0].message.tool_calls:
                # Function calling was used
                tool_call = response.choices[0].message.tool_calls[0]
                if tool_call.function.name == "generate_search_queries":
                    try:
                        function_args = json.loads(tool_call.function.arguments)
                        queries_list = function_args.get("queries", [])
                        
                        for query in queries_list:
                            generated_queries.append(GeneratedQuery(
                                query=query,
                                purpose="Search query for content generation"
                            ))
                        
                        logger.info(f"Generated {len(generated_queries)} search queries via function calling")
                    except json.JSONDecodeError as e:
                        logger.error(f"JSON parsing error in content generation: {str(e)}")
                        logger.error(f"Raw arguments: {tool_call.function.arguments}")
                        # Fallback to direct response processing
                        pass
            
            # If no function calls were made or function calling failed, process direct response
            if not generated_queries and response.choices[0].message.content:
                logger.info("No function calls made, processing direct response")
                # Create a simple query from the content request itself
                generated_queries.append(GeneratedQuery(
                    query=content_request,
                    purpose="Direct content request processing"
                ))
                logger.info("Using direct content request as search query")
            
            if not generated_queries:
                raise ValidationError("No search queries were generated", ErrorCode.PROCESSING_ERROR)
            
            # Step 2: Execute search queries in parallel with concurrency limit
            query_responses = []
            
            # If function calls were made, execute them and add tool responses
            if response.choices[0].message.tool_calls:
                # Create semaphore to limit concurrent queries to maximum 5
                max_concurrent_queries = min(5, len(generated_queries))
                semaphore = asyncio.Semaphore(max_concurrent_queries)
                
                logger.info(f"Executing {len(generated_queries)} queries in parallel (max {max_concurrent_queries} concurrent)")
                
                # Create tasks for parallel execution
                query_tasks = []
                for i, generated_query in enumerate(generated_queries):
                    task = self._execute_single_query(
                        semaphore=semaphore,
                        document_id=document_id,
                        query=generated_query.query,
                        conversation_id=f"{conversation_id}_query_{i}",
                        enable_reranking=enable_reranking,
                        query_index=i,
                        user_id=user_id,
                        azure_credentials=azure_credentials,
                    )
                    query_tasks.append(task)
                
                # Execute all queries in parallel
                with tqdm(total=len(generated_queries), desc="Executing search queries in parallel", leave=False) as pbar:
                    query_results = await asyncio.gather(*query_tasks, return_exceptions=True)
                    
                    # Process results and collect all responses first
                    for i, result in enumerate(query_results):
                        if isinstance(result, Exception):
                            logger.error(f"Query {i+1} failed with exception: {str(result)}")
                        elif result.get("success"):
                            query_response = result["response"]
                            answer = query_response.get("answer", "")
                            query_responses.append({
                                "query": result["query"],
                                "purpose": generated_queries[result["index"]].purpose,
                                "answer": answer,
                                "context_used": query_response.get("context_used", {}),
                                "function_calls_made": query_response.get("function_calls_made", []),
                                "meta_data": query_response.get("meta_data", [])
                            })
                            
                            # Accumulate tokens and costs
                            total_input_tokens += query_response.get("input_tokens", 0)
                            total_output_tokens += query_response.get("output_tokens", 0)
                            total_cost += query_response.get("cost", 0.0)
                            
                            # Collect metadata
                            if query_response.get("meta_data"):
                                all_metadata.extend(query_response["meta_data"])
                            
                            sources_consulted.append({
                                "query": result["query"],
                                "purpose": generated_queries[result["index"]].purpose,
                                "sources_found": len(query_response.get("meta_data", [])),
                                "context_types": list(query_response.get("context_used", {}).keys())
                            })
                        else:
                            logger.warning(f"Query {i+1} failed: {result.get('error', 'Unknown error')}")
                        
                        pbar.update(1)
                
                # Add a single tool response with all the search results
                if query_responses:
                    # Combine all search results into a single tool response
                    combined_results = []
                    for resp in query_responses:
                        combined_results.append(f"Query: {resp['query']}\nAnswer: {resp['answer']}")
                    
                    messages.append({
                        "role": "tool",
                        "tool_call_id": response.choices[0].message.tool_calls[0].id,
                        "content": "\n\n".join(combined_results)
                    })
            
            if not query_responses:
                # Handle case where no valid responses were found
                logger.warning("No valid search responses found")
                return ContentGenerationResponse(
                    success=False,
                    generated_content="I was not able to get the data correctly, so I may not be able to help with that question.",
                    queries_used=generated_queries,
                    sources_consulted=sources_consulted,
                    processing_time=time.time() - start_time,
                    document_id=document_id,
                    conversation_id=conversation_id,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    cost=total_cost,
                    meta_data=[],
                    markdown_file_path=None,
                    json_file_path=None
                )
            
            # Step 3: Generate final content using the continuous messages array
            with tqdm(total=1, desc="Generating final content", leave=False) as pbar:
                
                # Add final user request for content synthesis
                messages.append({
                    "role": "user",
                    "content": f"""{get_content_synthesis_prompt()}

                    Now please generate the requested content based on the search results provided above.
                    USER_REQUEST: {content_request}
                    """
                })
                
                record_outgoing_chat_completion("content_generation:synthesis")
                final_response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.2
                )
                
                # Track final tokens and cost
                if hasattr(final_response, 'usage') and final_response.usage:
                    total_input_tokens += final_response.usage.prompt_tokens or 0
                    total_output_tokens += final_response.usage.completion_tokens or 0
                    total_cost += (final_response.usage.prompt_tokens or 0) * 0.000015 + (final_response.usage.completion_tokens or 0) * 0.00006
                
                generated_content = final_response.choices[0].message.content
                pbar.update(1)
            
            # Prepare metadata (remove duplicates)
            unique_metadata = []
            seen_metadata = set()
            for meta in all_metadata:
                meta_key = (meta.get("section_title"), meta.get("page_number"))
                if meta_key not in seen_metadata:
                    seen_metadata.add(meta_key)
                    unique_metadata.append(SourceMetadata(
                        section_title=meta.get("section_title"),
                        page_number=meta.get("page_number"),
                        source_description=meta.get("source_description")
                    ))
            
            processing_time = time.time() - start_time
            
            logger.info(f"Content generation completed successfully in {processing_time:.2f}s")
            logger.info(f"Total tokens used: {total_input_tokens} input, {total_output_tokens} output")
            logger.info(f"Total cost: ${total_cost:.6f}")
            
            # Save results to files first (before creating response)
            md_path = ""
            json_path = ""
            try:
                # Create temporary response for saving
                temp_response = {
                    "success": True,
                    "generated_content": generated_content,
                    "queries_used": [q.model_dump() for q in generated_queries],
                    "sources_consulted": sources_consulted,
                    "processing_time": processing_time,
                    "document_id": document_id,
                    "conversation_id": conversation_id,
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "cost": total_cost,
                    "meta_data": [m.model_dump() for m in unique_metadata]
                }
                
                md_path, json_path = self._save_results(
                    conversation_id=conversation_id,
                    generated_content=generated_content,
                    api_response=temp_response
                )
                if md_path and json_path:
                    logger.info(f"✅ Results saved successfully:")
                    logger.info(f"   📄 Content: {md_path}")
                    logger.info(f"   📊 Response: {json_path}")
            except Exception as save_error:
                logger.warning(f"Failed to save results to files: {str(save_error)}")
            
            # Create response object with file paths
            response = ContentGenerationResponse(
                success=True,
                generated_content=generated_content,
                queries_used=generated_queries,
                sources_consulted=sources_consulted,
                processing_time=processing_time,
                document_id=document_id,
                conversation_id=conversation_id,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                cost=total_cost,
                meta_data=unique_metadata,
                markdown_file_path=md_path if md_path else None,
                json_file_path=json_path if json_path else None
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Error in content generation: {str(e)}")
            
            # Return error response
            return ContentGenerationResponse(
                success=False,
                generated_content=f"Error generating content: {str(e)}",
                queries_used=generated_queries,
                sources_consulted=sources_consulted,
                processing_time=time.time() - start_time,
                document_id=document_id,
                conversation_id=conversation_id or "unknown",
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                cost=total_cost,
                meta_data=[],
                markdown_file_path=None,
                json_file_path=None
            )
