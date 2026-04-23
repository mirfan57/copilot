"""
Context length management service for handling conversation history within token limits

This service provides:
- Context length tracking and management
- Automatic removal of old messages when approaching token limits
- Handling of edge cases like oversized first messages
- Token counting and optimization
"""

import tiktoken
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime

from app.utils.logging_config import get_logger
from app.core.constants import ContextManagement

logger = get_logger(__name__)


class ContextManager:
    """
    Context manager for handling conversation history within token limits
    
    Features:
    - Maximum context length: 128k tokens
    - Warning threshold: 90% (115.2k tokens)
    - Automatic cleanup of old messages
    - Preservation of system prompt and recent context
    - Edge case handling for oversized messages
    """
    
    # Constants
    MAX_CONTEXT_TOKENS = ContextManagement.MAX_CONTEXT_TOKENS  # 128k tokens
    WARNING_THRESHOLD = ContextManagement.WARNING_THRESHOLD_RATIO  # 90% of max context
    WARNING_TOKENS = int(MAX_CONTEXT_TOKENS * WARNING_THRESHOLD)  # 115,200 tokens
    MIN_CONTEXT_BUFFER = ContextManagement.MIN_CONTEXT_BUFFER  # Minimum tokens to keep after cleanup
    
    def __init__(self, model_name: str = "cl100k_base"):
        """
        Initialize context manager with tokenizer
        
        Args:
            model_name: Tokenizer model name (default: cl100k_base for GPT-4/Claude compatibility)
        """
        try:
            self.encoding = tiktoken.get_encoding(model_name)
            logger.info(f"ContextManager initialized with {model_name} tokenizer")
        except Exception as e:
            logger.warning(f"Failed to load {model_name} tokenizer, falling back to cl100k_base: {str(e)}")
            self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in a text string
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Number of tokens in the text
        """
        try:
            return len(self.encoding.encode(text))
        except Exception as e:
            logger.error(f"Error counting tokens: {str(e)}")
            # Fallback: rough estimation (4 chars per token on average)
            return len(text) // 4
    
    def count_message_tokens(self, message: Dict[str, Any]) -> int:
        """
        Count tokens in a single message
        
        Args:
            message: Message dictionary with 'role' and 'content' keys
            
        Returns:
            Number of tokens in the message
        """
        try:
            content = message.get("content", "")
            role = message.get("role", "")
            
            # Count content tokens
            content_tokens = self.count_tokens(content)
            
            # Add overhead for role, formatting, etc. (typically 3-4 tokens per message)
            overhead_tokens = 4
            
            # Add tokens for tool calls if present
            tool_call_tokens = 0
            if "tool_calls" in message and message["tool_calls"]:
                for tool_call in message["tool_calls"]:
                    tool_call_tokens += self.count_tokens(str(tool_call))
            
            return content_tokens + overhead_tokens + tool_call_tokens
        except Exception as e:
            logger.error(f"Error counting message tokens: {str(e)}")
            return 0
    
    def count_conversation_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """
        Count total tokens in conversation history
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Total number of tokens in the conversation
        """
        total_tokens = 0
        for message in messages:
            total_tokens += self.count_message_tokens(message)
        
        # Add some overhead for conversation structure
        conversation_overhead = 10
        
        return total_tokens + conversation_overhead
    
    def analyze_context_usage(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze current context usage and provide recommendations
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Dictionary with context usage analysis
        """
        total_tokens = self.count_conversation_tokens(messages)
        usage_percentage = (total_tokens / self.MAX_CONTEXT_TOKENS) * 100
        
        analysis = {
            "total_tokens": total_tokens,
            "max_tokens": self.MAX_CONTEXT_TOKENS,
            "usage_percentage": usage_percentage,
            "warning_threshold": self.WARNING_TOKENS,
            "needs_cleanup": total_tokens >= self.WARNING_TOKENS,
            "approaching_limit": total_tokens >= (self.MAX_CONTEXT_TOKENS * 0.8),  # 80% threshold
            "message_count": len(messages),
            "average_tokens_per_message": total_tokens // max(len(messages), 1)
        }
        
        # Add recommendations
        if analysis["needs_cleanup"]:
            analysis["recommendation"] = "immediate_cleanup"
            analysis["tokens_to_remove"] = total_tokens - (self.WARNING_TOKENS - self.MIN_CONTEXT_BUFFER)
        elif analysis["approaching_limit"]:
            analysis["recommendation"] = "monitor_closely"
        else:
            analysis["recommendation"] = "normal_operation"
        
        return analysis
    
    def _preserve_system_and_recent_messages(self, messages: List[Dict[str, Any]], 
                                           target_tokens: int) -> List[Dict[str, Any]]:
        """
        Preserve system prompt and recent messages while staying under target tokens
        
        Args:
            messages: Original message list
            target_tokens: Target token count after cleanup
            
        Returns:
            Cleaned message list
        """
        if not messages:
            return messages
        
        # Always preserve system message if it exists
        system_messages = [msg for msg in messages if msg.get("role") == "system"]
        non_system_messages = [msg for msg in messages if msg.get("role") != "system"]
        
        # Calculate tokens used by system messages
        system_tokens = sum(self.count_message_tokens(msg) for msg in system_messages)
        
        # Available tokens for conversation history
        available_tokens = target_tokens - system_tokens
        
        if available_tokens <= 0:
            logger.warning("System messages exceed target token count")
            return system_messages
        
        # Start from the end (most recent) and work backwards
        preserved_messages = []
        current_tokens = 0
        
        for message in reversed(non_system_messages):
            message_tokens = self.count_message_tokens(message)
            
            if current_tokens + message_tokens <= available_tokens:
                preserved_messages.insert(0, message)  # Insert at beginning to maintain order
                current_tokens += message_tokens
            else:
                break
        
        # Combine system messages with preserved conversation
        result = system_messages + preserved_messages
        
        logger.info(f"Context cleanup: Preserved {len(result)} messages "
                   f"({system_tokens + current_tokens} tokens) from original {len(messages)} messages")
        
        return result
    
    def manage_context_length(self, messages: List[Dict[str, Any]], 
                            force_cleanup: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Manage conversation context length by removing old messages if necessary
        
        Args:
            messages: List of message dictionaries
            force_cleanup: Force cleanup even if under threshold
            
        Returns:
            Tuple of (cleaned_messages_list, cleanup_info_dict)
        """
        analysis = self.analyze_context_usage(messages)
        
        cleanup_info = {
            "cleanup_performed": False,
            "original_message_count": len(messages),
            "original_token_count": analysis["total_tokens"],
            "final_message_count": len(messages),
            "final_token_count": analysis["total_tokens"],
            "tokens_removed": 0,
            "messages_removed": 0,
            "cleanup_reason": "none"
        }
        
        # Check if cleanup is needed
        if not force_cleanup and not analysis["needs_cleanup"]:
            logger.info(f"Context management: No cleanup needed "
                       f"({analysis['total_tokens']}/{self.MAX_CONTEXT_TOKENS} tokens, "
                       f"{analysis['usage_percentage']:.1f}%)")
            return messages, cleanup_info
        
        # Handle edge case: single message too large
        if len(messages) == 1 and analysis["total_tokens"] > self.MAX_CONTEXT_TOKENS:
            logger.error(f"Single message exceeds maximum context length: "
                        f"{analysis['total_tokens']} > {self.MAX_CONTEXT_TOKENS} tokens")
            
            # Try to truncate the message content if it's not a system message
            if messages[0].get("role") != "system":
                original_content = messages[0]["content"]
                # Keep first part of the message and add truncation notice
                target_chars = len(original_content) * (self.WARNING_TOKENS / analysis["total_tokens"])
                truncated_content = original_content[:int(target_chars)] + "\n\n[Content truncated due to length]"
                
                messages[0]["content"] = truncated_content
                new_tokens = self.count_message_tokens(messages[0])
                
                cleanup_info.update({
                    "cleanup_performed": True,
                    "final_message_count": 1,
                    "final_token_count": new_tokens,
                    "tokens_removed": analysis["total_tokens"] - new_tokens,
                    "cleanup_reason": "single_message_truncation"
                })
                
                logger.warning(f"Truncated oversized message: {analysis['total_tokens']} -> {new_tokens} tokens")
                return messages, cleanup_info
            else:
                cleanup_info["cleanup_reason"] = "system_message_too_large"
                logger.error("System message too large, cannot truncate")
                return messages, cleanup_info
        
        # Perform normal cleanup - preserve recent messages
        target_tokens = self.WARNING_TOKENS - self.MIN_CONTEXT_BUFFER
        cleaned_messages = self._preserve_system_and_recent_messages(messages, target_tokens)
        
        final_analysis = self.analyze_context_usage(cleaned_messages)
        
        cleanup_info.update({
            "cleanup_performed": True,
            "final_message_count": len(cleaned_messages),
            "final_token_count": final_analysis["total_tokens"],
            "tokens_removed": analysis["total_tokens"] - final_analysis["total_tokens"],
            "messages_removed": len(messages) - len(cleaned_messages),
            "cleanup_reason": "automatic_cleanup" if not force_cleanup else "forced_cleanup"
        })
        
        logger.info(f"Context cleanup completed: "
                   f"{cleanup_info['original_message_count']} -> {cleanup_info['final_message_count']} messages, "
                   f"{cleanup_info['original_token_count']} -> {cleanup_info['final_token_count']} tokens")
        
        return cleaned_messages, cleanup_info
    
    def get_context_stats(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get detailed statistics about context usage
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Dictionary with detailed context statistics
        """
        analysis = self.analyze_context_usage(messages)
        
        # Calculate per-role statistics
        role_stats = {}
        for message in messages:
            role = message.get("role", "unknown")
            if role not in role_stats:
                role_stats[role] = {"count": 0, "tokens": 0}
            
            role_stats[role]["count"] += 1
            role_stats[role]["tokens"] += self.count_message_tokens(message)
        
        return {
            **analysis,
            "role_breakdown": role_stats,
            "tokens_until_warning": max(0, self.WARNING_TOKENS - analysis["total_tokens"]),
            "tokens_until_max": max(0, self.MAX_CONTEXT_TOKENS - analysis["total_tokens"]),
            "can_add_tokens": self.MAX_CONTEXT_TOKENS - analysis["total_tokens"]
        } 