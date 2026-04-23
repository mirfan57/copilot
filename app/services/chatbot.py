"""
Chatbot service - handles LLM interaction with function calling capabilities
"""

import json
import time
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.core.config import get_settings
from app.core.constants import LLMService, VectorService as VectorServiceConstants
from app.utils.models import ChatMessage, ChatResponse, SourceMetadata
from app.services.retrieval import RetrievalService
from app.services.prompts import get_system_prompt, get_evaluation_prompt, get_user_prompt, get_final_answer_prompt
from app.services.tools import get_function_definitions, get_evaluation_response_schema
from app.services.token_tracker import TokenTracker
from app.services.llm_request_metrics import (
    record_outgoing_chat_completion,
    log_rate_limit_context,
    is_likely_rate_limit_error,
)
from app.services.context_manager import ContextManager
from app.utils.logging_config import get_logger
from app.utils.exceptions import ValidationError, ErrorCode

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class ParsedFunction:
    """Mimics OpenAI function call payload for parsed text-based function calls."""
    name: str
    arguments: str


@dataclass
class ParsedToolCall:
    """Mimics OpenAI tool call structure so the rest of the loop can use .id, .function, .model_dump()."""
    id: str
    function: ParsedFunction

    def model_dump(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


class ChatbotService:
    """
    Chatbot service for handling LLM interactions with function calling
    
    This service provides:
    - Integration with OpenRouter and Claude 3.5 Sonnet
    - Function calling capabilities for document search
    - Context management and conversation handling
    - Proper error handling and retry logic
    """
    
    def __init__(
        self, 
        retrieval_service: Optional['RetrievalService'] = None,
        token_tracker: Optional['TokenTracker'] = None,
        context_manager: Optional['ContextManager'] = None
    ):
        """Initialize the chatbot service with required components"""
        logger.info("Initializing ChatbotService")
        if settings.llm_provider == "azure":
            # Azure OpenAI client - use traditional chat completions API
            deployment_name = settings.azure_openai_deployment or settings.tool_call_model
            self.client = OpenAI(
                api_key=settings.azure_openai_api_key,
                base_url=f"{settings.azure_openai_base_url}/openai/v1/"            
            )
        else:
            # OpenRouter client (fallback)
            self.client = OpenAI(
                api_key=settings.openrouter_api_key,
                base_url=settings.openrouter_base_url
            )
        
        # Use dependency injection for better testability and flexibility
        self.retrieval_service = retrieval_service or RetrievalService()
        self.token_tracker = token_tracker or TokenTracker()
        self.context_manager = context_manager or ContextManager()
        
        # For Azure, we use the deployment name as the model parameter
        if settings.llm_provider == "azure":
            deployment_name = settings.azure_openai_deployment or "gpt-4.1"
            self.tool_call_model = deployment_name
            self.final_call_model = deployment_name
        else:
            self.tool_call_model = settings.tool_call_model
            self.final_call_model = settings.final_call_model
        logger.info("ChatbotService initialized successfully")

    async def _execute_function_call(self, function_name: str, document_id: str, arguments: Dict, enable_reranking: Optional[bool] = None, user_id: Optional[str] = None) -> Dict:
        """
        Execute a function call and return the result
        
        Args:
            function_name: Name of the function to execute
            document_id: Document identifier
            arguments: Function arguments
            
        Returns:
            Function execution result
        """
        try:
            logger.info(f"Executing function: {function_name} with args: {arguments}")
            
            if function_name == "combined_search":
                # Combined search: Perform both semantic search and table search
                chunk_types = arguments.get("chunk_types", None)

                semantic_result = await self.retrieval_service.semantic_search(
                    document_id=document_id,
                    query=arguments["query"],
                    chunk_types=chunk_types,
                    section_filters=arguments.get("section_filters"),
                    enable_reranking=enable_reranking,
                    user_id=user_id
                )

                table_result = await self.retrieval_service.search_tables(
                    document_id=document_id,
                    query=arguments["query"],
                    table_ids=arguments.get("table_ids"),
                    retrieve_priority_tables=arguments.get("retrieve_priority_tables", True),
                    data_category=arguments.get("data_category", "consolidated"),
                    user_id=user_id
                )

                # Combine results
                combined_result = {
                    "status": "success",
                    "query": arguments["query"],
                    "results_found": semantic_result.get("results_found", 0) + table_result.get("results_found", 0),
                    "contexts": semantic_result.get("contexts", []) + table_result.get("tables", []),
                    "semantic_results": semantic_result,
                    "table_results": table_result,
                    "search_type": "combined_search"
                }

                return combined_result
            
            elif function_name == "calculate":
                result = self._execute_calculation(
                    expression=arguments["expression"],
                    description=arguments["description"]
                )
                return result
            
            else:
                raise ValidationError(
                    f"Unknown function: {function_name}",
                    ErrorCode.INVALID_INPUT,
                    {"function_name": function_name, "available_functions": ["combined_search", "calculate"]}
                )
                
        except Exception as e:
            logger.error(f"Error executing function {function_name}: {str(e)}")
            return {
                "error": f"Function execution failed: {str(e)}",
                "function_name": function_name,
                "arguments": arguments
            }
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=8),
        retry=retry_if_exception_type((Exception,))
    )
    async def _call_llm(self, messages: List[Dict], tools: Optional[List[Dict]] = None, response_format: Optional[Dict] = None, model: str = None, call_type: str = "llm_call", client: Optional[OpenAI] = None) -> Dict:
        """
        Make a call to the LLM with retry logic and token tracking
        
        Args:
            messages: List of chat messages
            tools: Optional list of tools for function calling
            response_format: Optional response format for the LLM
            model: Optional model to use (if not provided, uses appropriate default)
            call_type: Type of call for tracking purposes
            
        Returns:
            LLM response
        """
        try:
            # Determine which model to use based on call type and tools
            if model:
                used_model = model
            elif tools or call_type.startswith("main_iteration"):
                used_model = self.tool_call_model
            elif call_type in ["evaluation", "final_answer_generation"]:
                used_model = self.final_call_model
            else:
                used_model = self.tool_call_model  # Default to tool call model
                
            kwargs = {
                "model": used_model,
                "messages": messages,
                "temperature": LLMService.DEFAULT_TEMPERATURE
            }
            
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            
            if response_format:
                kwargs["response_format"] = response_format
            
            # Use provided client or fall back to self.client
            llm_client = client if client is not None else self.client
            record_outgoing_chat_completion(f"chatbot:{call_type}")
            response = llm_client.chat.completions.create(**kwargs)
            logger.debug(f"LLM Kwargs: {kwargs}")
            
            # Track token usage
            if hasattr(response, 'usage') and response.usage:
                usage_data = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
                
                self.token_tracker.track_usage(used_model, usage_data, call_type)
            
            return response
            
        except Exception as e:
            if is_likely_rate_limit_error(e):
                log_rate_limit_context(f"chatbot:{call_type}", e)
            logger.error(f"LLM API call failed: {str(e)}")
            raise
    
    async def query_document(self, document_id: str, query: str, conversation_history: Optional[List[Dict]] = None, session_id: Optional[str] = None, enable_reranking: Optional[bool] = None, azure_credentials: Optional[dict] = None, user_id: Optional[str] = None) -> ChatResponse:
        """
        Query a document using LLM with multi-step function calling capabilities
        
        Args:
            document_id: Unique identifier for the document
            query: User's query
            conversation_history: Optional conversation history
            user_id: Optional user ID for multi-tenant retrieval (collection scoping)
            
        Returns:
            ChatResponse with answer and metadata
        """
        start_time = time.time()
        processing_time = 0.0  # Initialize processing_time at the beginning
        final_answer = ""  # Initialize final_answer at the beginning
        
        try:
            logger.info(f"Processing query for document {document_id}: {query}")
            
            # Create client with provided Azure credentials if available, otherwise use default
            llm_client = self.client
            if azure_credentials and azure_credentials.get("api_key") and azure_credentials.get("endpoint"):
                if settings.llm_provider == "azure":
                    llm_client = OpenAI(
                        api_key=azure_credentials["api_key"],
                        base_url=f"{azure_credentials['endpoint']}/openai/v1/"
                    )
            # Note: Credential source is already logged in extract_azure_credentials()
            
            # Initialize token tracking for this document session
            self.token_tracker.initialize_tracking(document_id)
            
            # Validate document exists
            if not self.retrieval_service._validate_document_exists(document_id):
                processing_time = time.time() - start_time
                session_summary = self.token_tracker.get_session_summary()
                return ChatResponse(
                    success=False,
                    error=f"Document {document_id} not found or not processed. Please ensure the document has been uploaded and processed first.",
                    answer=f"Error: Document {document_id} not found or not processed. Please ensure the document has been uploaded and processed first.",
                    context_used={},
                    function_calls_made=[],
                    processing_time=processing_time,
                    input_tokens=session_summary["input_tokens"],
                    output_tokens=session_summary["output_tokens"],
                    cost=session_summary["cost"],
                    meta_data=[]
                )
            
            # Track function calls made and all contexts
            function_calls_made = []
            all_contexts = {}  # Store all contexts from all iterations
            messages = []
            
            # Check if we have conversation history
            has_conversation_history = conversation_history and len(conversation_history) > 0
            
            if has_conversation_history:
                # Use existing conversation history - system prompt and TOC should already be there
                messages.extend(conversation_history)
                logger.info(f"Using existing conversation history with {len(conversation_history)} messages")
                
                # Apply context length management
                managed_messages, cleanup_info = self.context_manager.manage_context_length(messages)
                
                if cleanup_info["cleanup_performed"]:
                    messages = managed_messages
                    logger.info(f"Context management: Cleaned up conversation history - "
                               f"removed {cleanup_info['messages_removed']} messages "
                               f"({cleanup_info['tokens_removed']} tokens)")
                    
                    # If context was cleaned up, we simply continue with the managed messages

            else:
                # This is a new conversation - add system prompt
                system_prompt = get_system_prompt()
                logger.info(f"Starting new conversation - adding system prompt")
                
                # Add system message
                messages.append({
                    "role": "system",
                    "content": system_prompt
                })
                
            function_call_prompt = get_user_prompt()
            # Prepare user content with document info (TOC headers are now in function definitions)
            user_content = f"Document ID: {document_id}\n\n {function_call_prompt} \n\nQuery: {query}"

            messages.append({
                "role": "user", 
                "content": user_content
            })
            
            # Get function definitions with document-specific TOC headers
            tools = get_function_definitions(document_id)
                
            max_iterations = LLMService.MAX_FUNCTION_CALL_ITERATIONS  # Prevent infinite loops
            iteration_count = 0
            previous_feedback = ""  # Feedback from previous iteration
            evaluation = None  # Initialize evaluation for later reference
            response_error = None  # Set when final answer generation fails (max-iterations path)
                
            # Multi-step function calling loop with context evaluation
            while iteration_count < max_iterations:
                iteration_count += 1
                logger.info(f"LLM iteration {iteration_count}")
                
                if previous_feedback:
                    # Find the last user message and update its content
                    for i in range(len(messages) - 1, -1, -1):
                        if messages[i]["role"] == "user":
                            messages[i]["content"] += f"\n\nFeedback from previous iteration:\n{previous_feedback}"
                            break
                
                # Make LLM call with tools available
                response = await self._call_llm(messages, tools, call_type=f"main_iteration_{iteration_count}", client=llm_client)
                message = response.choices[0].message
                
                logger.info(f"LLM response (iteration {iteration_count}): {message.content}")
                
                # Check if message content contains function call syntax and convert to tool calls
                parsed_function_calls = self._parse_function_syntax_from_content(message.content)
                if parsed_function_calls and not message.tool_calls:
                    logger.info(f"Found {len(parsed_function_calls)} function calls in message content, converting to tool calls")
                    
                    # Convert parsed function calls to structures matching OpenAI tool call shape
                    converted_tool_calls = []
                    for i, func_call in enumerate(parsed_function_calls):
                        call_id = f"parsed_{func_call['name']}_{i}"
                        args_str = json.dumps(func_call["arguments"])
                        converted_tool_calls.append(ParsedToolCall(
                            id=call_id,
                            function=ParsedFunction(name=func_call["name"], arguments=args_str),
                        ))
                    
                    # Replace the message's tool_calls with our converted ones
                    message.tool_calls = converted_tool_calls
                
                if message.tool_calls:
                    logger.info(f"LLM requested {len(message.tool_calls)} function calls")
                    
                    # Add the assistant's message with tool calls
                    messages.append({
                        "role": "assistant",
                        "content": message.content,
                        "tool_calls": [tc.model_dump() for tc in message.tool_calls]
                    })
                    
                    # Execute each function call and collect results
                    iteration_function_calls = []
                    call_index = 0  # Track call index within iteration for unique context keys
                    
                    for tool_call in message.tool_calls:
                        function_name = tool_call.function.name
                        try:
                            arguments = json.loads(tool_call.function.arguments)
                        except json.JSONDecodeError as e:
                            logger.error(f"JSON parsing error for function {function_name}: {str(e)}")
                            logger.error(f"Raw arguments: {tool_call.function.arguments}")
                            # Return error response instead of crashing
                            processing_time = time.time() - start_time
                            self.token_tracker.save_usage(document_id)
                            session_summary = self.token_tracker.get_session_summary()
                            return ChatResponse(
                                success=False,
                                error=str(e),
                                answer=f"I apologize, but I encountered a JSON parsing error while processing your query: {str(e)}",
                                context_used={},
                                function_calls_made=[],
                                processing_time=processing_time,
                                input_tokens=session_summary["input_tokens"],
                                output_tokens=session_summary["output_tokens"],
                                cost=session_summary["cost"],
                                meta_data=[]
                            )
                        
                        logger.info(f"Function call arguments: {arguments}")
                        
                        # Execute function
                        function_result = await self._execute_function_call(function_name, document_id, arguments, enable_reranking, user_id=user_id)
                        
                        logger.debug(f"Function result: {function_result}")
                        
                        # Track function call for this iteration
                        function_call_record = {
                            "iteration": iteration_count,
                            "function_name": function_name,
                            "arguments": arguments,
                            "result_summary": self._summarize_function_result(function_result)
                        }
                        iteration_function_calls.append(function_call_record)
                        function_calls_made.append(function_call_record)
                        
                        # Store context with unique key that includes call index to avoid overwrites
                        context_key = f"{function_name}_iter_{iteration_count}_call_{call_index}"
                        all_contexts[context_key] = function_result
                        call_index += 1  # Increment for next call
                        
                        # Add function result to messages
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(function_result, default=str)
                        })
                        
                        logger.info(f"Executed {function_name} in iteration {iteration_count}, call {call_index}: {function_call_record['result_summary']}")
                    
                    # Evaluate contexts and decide whether to continue
                    evaluation = await self.evaluate_and_respond(
                        query, iteration_function_calls, messages, client=llm_client
                    )
                    
                    if not evaluation.get("continue"):
                        logger.info(f"Iteration loop terminated after {iteration_count} iterations (evaluation: no)")
                        # We have the final answer from the evaluation
                        final_answer = evaluation.get("final_answer") or ""
                        processing_time = time.time() - start_time
                        # No completion callback needed - answer will stream
                        break
                    else:
                        # Use feedback for next iteration
                        if evaluation.get("remove_old_context_fully"):
                            # Rebuild messages - preserve system prompt and initial user query structure
                            if has_conversation_history:
                                # For ongoing conversations, keep conversation history but clear function call context
                                # Find the last user query (not including feedback)
                                last_user_query = f"Document ID: {document_id}\n\nQuery: {query}"
                                messages = conversation_history.copy()
                                messages.append({"role": "user", "content": last_user_query})
                            else:
                                # For new conversations, rebuild with system prompt (TOC headers are now in function definitions)
                                system_prompt = get_system_prompt()
                                
                                user_content = f"Document ID: {document_id}\n\nQuery: {query}"
                                
                                messages = [
                                    {"role": "system", "content": system_prompt},
                                    {"role": "user", "content": user_content}
                                ]
                            
                            logger.info(f"Clearing function call context and continuing to iteration {iteration_count + 1}")
                            # Clear all_contexts
                            all_contexts = {}
                        previous_feedback = evaluation.get("feedback", "")
                        logger.info(f"Continuing to iteration {iteration_count + 1} with feedback: {previous_feedback}")
                else:
                    logger.info("No tool calls, so final answer is the message content")
                    final_answer = message.content
                    processing_time = time.time() - start_time
                    break
            
            # If we completed all iterations without getting final answer, use all accumulated context
            if iteration_count >= max_iterations and (evaluation is None or evaluation.get("continue")):
                logger.warning(f"Reached max iterations ({max_iterations}) without final answer - generating response with accumulated context")

                # Create a final prompt asking the LLM to use all available context to answer the question
                final_prompt = get_final_answer_prompt().format(query=query)
                
                # Add the final prompt to messages
                messages.append({
                    "role": "user",
                    "content": final_prompt
                })
                
                try:
                    # Make final LLM call without tools to generate answer using all context
                    final_response = await self._call_llm(messages, tools=None, call_type="final_answer_generation", client=llm_client)
                    final_answer = final_response.choices[0].message.content
                    logger.info(f"Generated final answer using accumulated context after {max_iterations} iterations")
                except Exception as e:
                    logger.error(f"Error generating final answer with accumulated context: {str(e)}")
                    final_answer = "I apologize, but I encountered an error while generating a response using the available information. However, I was able to gather relevant context from the document during my search."
                    response_error = str(e)
                
                processing_time = time.time() - start_time

            # Save token usage and prepare response
            self.token_tracker.save_usage(document_id)
            session_summary = self.token_tracker.get_session_summary()
            
            # Extract metadata from all contexts
            metadata = self._extract_metadata_from_contexts(all_contexts)

            return ChatResponse(
                success=(response_error is None),
                error=response_error,
                answer=final_answer,
                context_used=all_contexts,
                function_calls_made=function_calls_made,
                processing_time=processing_time,
                input_tokens=session_summary["input_tokens"],
                output_tokens=session_summary["output_tokens"],
                cost=session_summary["cost"],
                meta_data=metadata
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error processing query: {str(e)}")
            # Save token usage even in case of error
            self.token_tracker.save_usage(document_id)
            session_summary = self.token_tracker.get_session_summary()
            return ChatResponse(
                success=False,
                error=str(e),
                answer=f"I apologize, but I encountered an error while processing your query: {str(e)}",
                context_used={},
                function_calls_made=[],
                processing_time=processing_time,
                input_tokens=session_summary["input_tokens"],
                output_tokens=session_summary["output_tokens"],
                cost=session_summary["cost"],
                meta_data=[]
            )
    
    def _execute_calculation(self, expression: str, description: str) -> Dict:
        """
        Execute a mathematical calculation safely
        
        Args:
            expression: Mathematical expression to evaluate
            description: Description of the calculation being performed
            
        Returns:
            Calculation result dictionary
        """
        try:
            
            # Define allowed functions and constants for safe evaluation
            allowed_names = {
                # Mathematical functions
                "abs": abs, "round": round, "min": min, "max": max,
                "sum": sum, "pow": pow, "sqrt": math.sqrt,
                "sin": math.sin, "cos": math.cos, "tan": math.tan,
                "log": math.log, "log10": math.log10, "exp": math.exp,
                "floor": math.floor, "ceil": math.ceil,
                # Mathematical constants
                "pi": math.pi, "e": math.e,
                # Python built-ins that are safe
                "__builtins__": {}
            }
            
            # Clean the expression - remove any potentially dangerous characters
            # Allow only numbers, operators, parentheses, and allowed function names
            if not re.match(r'^[0-9+\-*/().,\s\w]+$', expression):
                raise ValidationError(
                    "Expression contains invalid characters",
                    ErrorCode.INVALID_INPUT,
                    {"expression": expression}
                )
            
            # Evaluate the expression safely
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            
            logger.info(f"Calculation executed: {description} -> {expression} = {result}")
            
            return {
                "result": result,
                "expression": expression,
                "description": description,
                "success": True
            }
            
        except ZeroDivisionError:
            error_msg = "Division by zero error"
            logger.error(f"Calculation error: {error_msg} for expression: {expression}")
            return {
                "error": error_msg,
                "expression": expression,
                "description": description,
                "success": False
            }
        except Exception as e:
            error_msg = f"Calculation error: {str(e)}"
            logger.error(f"Calculation error: {error_msg} for expression: {expression}")
            return {
                "error": error_msg,
                "expression": expression,
                "description": description,
                "success": False
            }

    def _summarize_function_result(self, result: Dict) -> str:
        """
        Create a summary of function result for logging

        Args:
            result: Function execution result

        Returns:
            Summary string
        """
        if "error" in result:
            return f"Error: {result['error']}"

        if result.get("search_type") == "combined_search":
            semantic = result.get("semantic_results") or {}
            table = result.get("table_results") or {}
            n_sections = semantic.get("results_found", 0) or len(semantic.get("contexts", []))
            n_tables = table.get("results_found", 0) or len(table.get("tables", []))
            return f"Found {n_sections} sections and {n_tables} tables"

        if "results" in result:
            return f"Found {len(result['results'])} results"
        elif "tables" in result:
            priority_count = result.get("priority_tables_found", 0)
            total_count = len(result["tables"])
            if priority_count > 0:
                return f"Found {total_count} tables ({priority_count} P&L/Balance Sheet)"
            else:
                return f"Found {total_count} tables"
        elif "result" in result and "expression" in result:
            return f"Calculated: {result['expression']} = {result['result']}"
        else:
            return "Success"

    async def evaluate_and_respond(self, query: str, function_calls: List[Dict], messages: List[Dict], client: Optional[OpenAI] = None) -> Dict:
        """
        Evaluate if current context is enough to answer the question and potentially generate final answer
        
        Args:
            query: Original user query
            function_calls: List of function calls made in this iteration
            messages: Messages from this iteration including tool results
            
        Returns:
            Dict with continue, remove_old_context_fully, feedback, and final_answer (if ready)
        """
        try:
            function_calls_summary = ""
            for call in function_calls:
                function_calls_summary += f"\n- {call['function_name']} with args: {call['arguments']}"
            
            # Get evaluation prompt from prompts.py and format it
            evaluation_prompt_template = get_evaluation_prompt()
            evaluation_prompt = evaluation_prompt_template.format(
                query=query,
                function_calls_summary=function_calls_summary
            )

            # Use the messages directly for evaluation
            evaluation_messages = messages + [{"role": "user", "content": evaluation_prompt}]
            
            # Use structured output for reliable parsing
            response = await self._call_llm(
                messages=evaluation_messages,
                model=settings.final_call_model,
                response_format=get_evaluation_response_schema(),
                call_type="evaluation",
                client=client
            )
            
            logger.info(f"Evaluate and respond response: {response.choices[0].message.content}")
            result = json.loads(response.choices[0].message.content.strip())
            logger.info(f"Evaluate and respond result: continue={result['continue']}, remove_old_context_fully={result['remove_old_context_fully']}")
            
            # Convert continue and remove_old_context_fully to boolean
            result["continue"] = result["continue"].lower() == "yes"
            result["remove_old_context_fully"] = result["remove_old_context_fully"].lower() == "yes"
            
            return result
            
        except Exception as e:
            logger.error(f"Error in evaluate and respond: {str(e)}")
            # Conservative fallback: don't continue, don't remove context
            return {
                "continue": False,
                "remove_old_context_fully": False,
                "feedback": "",
                "final_answer": f"I apologize, but I encountered an error while processing your query: {str(e)}"
            }

    def _get_completion_message(self, function_name: str, function_result: Dict) -> str:
        """
        Generate descriptive completion messages based on function results.

        Args:
            function_name: Name of the executed function
            function_result: Result from the function execution

        Returns:
            Descriptive completion message
        """
        try:
            if function_name == "combined_search":
                semantic = function_result.get("semantic_results") or {}
                table = function_result.get("table_results") or {}
                n_sections = semantic.get("results_found", 0) or len(semantic.get("contexts", []))
                n_tables = table.get("results_found", 0) or len(table.get("tables", []))
                if n_sections > 0 or n_tables > 0:
                    return f"Found {n_sections} sections and {n_tables} tables"
                return "No relevant sections or tables found"

            if function_name == "search_tables":
                results_count = function_result.get("results_found", 0)
                priority_count = function_result.get("priority_tables_found", 0)
                if results_count > 0:
                    if priority_count > 0:
                        return f"Found {results_count} tables including {priority_count} priority financial tables"
                    return f"Found {results_count} relevant tables"
                return "No relevant tables found"

            if function_name == "semantic_search":
                results_count = function_result.get("results_found", 0)
                if results_count > 0:
                    return f"Found {results_count} relevant sections"
                return "No relevant content found"

            if function_name == "calculate":
                if function_result.get("success"):
                    result_value = function_result.get("result")
                    expression = function_result.get("expression")
                    return f"Calculation completed: {expression} = {result_value}"
                error = function_result.get("error", "Calculation failed")
                return f"Calculation error: {error}"

            return f"Function {function_name} completed"

        except Exception as e:
            logger.warning(f"Error generating completion message for {function_name}: {str(e)}")
            return f"Function {function_name} completed"

    def _parse_function_syntax_from_content(self, content: str) -> List[Dict]:
        """
        Parse function call syntax from message content when LLM returns function calls as text
        
        Args:
            content: Message content that may contain function call syntax
            
        Returns:
            List of parsed function calls with name and arguments
        """
        
        try:
            if not content or not isinstance(content, str):
                return []
            
            # Pattern to match function call syntax like:
            # <function=search_tables>
            # <parameter=query>
            # depreciation standalone 2025
            # </parameter>
            # <parameter=retrieve_priority_tables>
            # True
            # </parameter>
            # </function>
            
            function_calls = []
            
            # Find all function blocks
            function_pattern = r'<function=([^>]+)>(.*?)</function>'
            function_matches = re.findall(function_pattern, content, re.DOTALL)
            
            for function_name, function_content in function_matches:
                function_name = function_name.strip()
                
                # Parse parameters within this function
                parameter_pattern = r'<parameter=([^>]+)>(.*?)</parameter>'
                parameter_matches = re.findall(parameter_pattern, function_content, re.DOTALL)
                
                arguments = {}
                for param_name, param_value in parameter_matches:
                    param_name = param_name.strip()
                    param_value = param_value.strip()
                    
                    # Try to parse parameter value as JSON for complex types
                    try:
                        # Handle boolean values
                        if param_value.lower() in ['true', 'false']:
                            arguments[param_name] = param_value.lower() == 'true'
                        # Handle numeric values
                        elif param_value.isdigit():
                            arguments[param_name] = int(param_value)
                        elif param_value.replace('.', '').isdigit():
                            arguments[param_name] = float(param_value)
                        # Handle JSON arrays/objects
                        elif param_value.startswith('[') or param_value.startswith('{'):
                            arguments[param_name] = json.loads(param_value)
                        else:
                            # Default to string
                            arguments[param_name] = param_value
                    except (json.JSONDecodeError, ValueError):
                        # If JSON parsing fails, use as string
                        arguments[param_name] = param_value
                
                if function_name and arguments:
                    function_calls.append({
                        "name": function_name,
                        "arguments": arguments
                    })
                    logger.info(f"Parsed function call: {function_name} with {len(arguments)} parameters")
            
            return function_calls
            
        except Exception as e:
            logger.error(f"Error parsing function syntax from content: {str(e)}")
            return []

    def _extract_metadata_from_contexts(self, all_contexts: Dict[str, Any]) -> List[SourceMetadata]:
        """
        Extract structured metadata from all contexts used during the query
        
        Args:
            all_contexts: Dictionary containing all contexts from function calls
            
        Returns:
            List of SourceMetadata objects with source information
        """
        metadata_list = []
        seen_sources = set()  # To avoid duplicates
        
        try:
            for context_key, context_data in all_contexts.items():
                if not isinstance(context_data, dict):
                    continue
                    
                # Handle search_tables results
                if "tables" in context_data and isinstance(context_data["tables"], list):
                    for table in context_data["tables"]:
                        if isinstance(table, dict):
                            table_id = table.get("table_id", "")
                            table_type = table.get("table_type", "Table")
                            about = table.get("about", "")
                            page_number = table.get("page_number", 0)

                            # Create unique identifier to avoid duplicates
                            source_id = f"table_{table_id}"
                            if source_id not in seen_sources:
                                seen_sources.add(source_id)

                                # Create descriptive source information
                                source_desc = f"{table_type}: {about}" if about else f"{table_type} data"

                                metadata_list.append(SourceMetadata(
                                    section_title=f"Table {table_id} ({table_type})",
                                    page_number=page_number,
                                    source_description=source_desc
                                ))
                
                # Handle semantic_search results
                elif "contexts" in context_data and isinstance(context_data["contexts"], list):
                    for context in context_data["contexts"]:
                        if isinstance(context, dict):
                            page_number = context.get("page_number", 0)
                            section_title = context.get("section_title")
                            content = context.get("content", "")
                            
                            # Create unique identifier to avoid duplicates
                            source_id = f"{section_title}_{page_number}"
                            if source_id not in seen_sources:
                                seen_sources.add(source_id)
                                
                                # Create source description using first 50 chars of content
                                source_desc = content[:50] + "..." if len(content) > 50 else content
                                
                                metadata_list.append(SourceMetadata(
                                    section_title=section_title,
                                    page_number=page_number,
                                    source_description=source_desc
                                ))
                
                # Handle results from other types of searches (like use_toc)
                elif "results" in context_data and isinstance(context_data["results"], list):
                    for result in context_data["results"]:
                        if isinstance(result, dict):
                            page_number = result.get("page_number", 0)
                            section_title = result.get("section", result.get("section_title"))
                            content = result.get("content", "")
                            
                            # Create unique identifier to avoid duplicates
                            source_id = f"{section_title}_{page_number}"
                            if source_id not in seen_sources:
                                seen_sources.add(source_id)
                                
                                # Create source description using first 50 chars of content
                                source_desc = content[:50] + "..." if len(content) > 50 else content
                                
                                metadata_list.append(SourceMetadata(
                                    section_title=section_title,
                                    page_number=page_number,
                                    source_description=source_desc
                                ))
                
                # Handle direct page-based results
                elif "page_number" in context_data:
                    page_number = context_data.get("page_number", 0)
                    section_title = context_data.get("section_title")
                    content = context_data.get("content", "")
                    
                    # Create unique identifier to avoid duplicates
                    source_id = f"{section_title}_{page_number}"
                    if source_id not in seen_sources:
                        seen_sources.add(source_id)
                        
                        # Create source description using first 50 chars of content
                        source_desc = content[:50] + "..." if len(content) > 50 else content
                        
                        metadata_list.append(SourceMetadata(
                            section_title=section_title,
                            page_number=page_number,
                            source_description=source_desc
                        ))
            
            # Sort by page number for consistent ordering
            metadata_list.sort(key=lambda x: (x.page_number, x.section_title or ""))
            
            logger.info(f"Extracted metadata for {len(metadata_list)} unique sources")
            return metadata_list
            
        except Exception as e:
            logger.error(f"Error extracting metadata from contexts: {str(e)}")
            return [] 