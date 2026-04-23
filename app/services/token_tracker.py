"""
Token tracking functionality for the IRIS Co-Pilot chatbot
Handles token usage monitoring, accumulation, and storage with cost calculation
"""

import json
from typing import Dict
from pathlib import Path

from app.utils.logging_config import get_logger

logger = get_logger(__name__)


class TokenTracker:
    """
    Token tracking service for monitoring LLM API usage with cost calculation
    
    Tracks token usage per call, per model, and provides total summaries
    Calculates costs based on model pricing (per 1M tokens)
    Saves token usage data to JSON files for persistence and analysis
    """
    
    # Model pricing per 1M tokens (input/output) - Updated with current OpenRouter pricing (Sep 2025)
    MODEL_PRICING = {
        "anthropic/claude-3.5-sonnet": {
            "input_cost_per_1m": 3.0,   # $3.00 per 1M input tokens
            "output_cost_per_1m": 15.0  # $15.00 per 1M output tokens
        },
        "anthropic/claude-sonnet-4": {
            "input_cost_per_1m": 3.0,   # $3.00 per 1M input tokens
            "output_cost_per_1m": 15.0  # $15.00 per 1M output tokens
        },
        "openai/gpt-4o-mini": {
            "input_cost_per_1m": 0.15,  # $0.15 per 1M input tokens
            "output_cost_per_1m": 0.30  # $0.30 per 1M output tokens
        },
        "openai/gpt-4.1": {
            "input_cost_per_1m": 2.0,   # $2.00 per 1M input tokens
            "output_cost_per_1m": 8.0   # $8.00 per 1M output tokens
        },
        "openai/gpt-4.1-mini": {
            "input_cost_per_1m": 0.4,   # $0.40 per 1M input tokens
            "output_cost_per_1m": 1.60  # $1.60 per 1M output tokens
        },
        "openai/gpt-5-nano": {
            "input_cost_per_1m": 0.05,  # $0.05 per 1M input tokens
            "output_cost_per_1m": 0.40  # $0.40 per 1M output tokens
        },
        "qwen/qwen3-coder-30b-a3b-instruct": {
            "input_cost_per_1m": 0.071,  # $0.071 per 1M input tokens
            "output_cost_per_1m": 0.283  # $0.283 per 1M output tokens
        },
        # Azure OpenAI deployment names with updated pricing
        "gpt-4.1": {
            "input_cost_per_1m": 2.0,   # $2.00 per 1M input tokens
            "output_cost_per_1m": 8.0   # $8.00 per 1M output tokens
        }
    }
    
    def __init__(self):
        self.token_usage = {}
    
    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """
        Calculate cost based on model pricing and token counts
        
        Args:
            model: Model name
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            
        Returns:
            Total cost in USD
        """
        pricing = self.MODEL_PRICING.get(model, self.MODEL_PRICING["gpt-4.1"])
        
        input_cost = (input_tokens / 1_000_000) * pricing["input_cost_per_1m"]
        output_cost = (output_tokens / 1_000_000) * pricing["output_cost_per_1m"]
        
        return input_cost + output_cost
    
    def initialize_tracking(self, document_id: str):
        """
        Initialize token tracking for a document session
        
        Args:
            document_id: Unique identifier for the document
        """
        self.token_usage = {
            "document_id": document_id,
            "calls": [],
            "model_totals": {},
            "grand_total": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "total_cost": 0.0
            }
        }
        logger.info(f"Token tracking initialized for document: {document_id}")
    
    def track_usage(self, model: str, usage_data: Dict, call_type: str = "llm_call"):
        """
        Track token usage and calculate cost for a specific call
        
        Args:
            model: Model name that was used
            usage_data: Usage data from the API response
            call_type: Type of call for tracking purposes
        """
        if not hasattr(self, 'token_usage') or not self.token_usage:
            self.token_usage = {
                "calls": [],
                "model_totals": {},
                "grand_total": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "total_cost": 0.0
                }
            }
        
        input_tokens = usage_data.get("prompt_tokens", 0)
        output_tokens = usage_data.get("completion_tokens", 0)
        total_tokens = usage_data.get("total_tokens", input_tokens + output_tokens)
        
        # Calculate cost based on model pricing
        calculated_cost = self._calculate_cost(model, input_tokens, output_tokens)
        
        # Track individual call
        call_record = {
            "model": model,
            "call_type": call_type,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cost": calculated_cost
        }
        
        self.token_usage["calls"].append(call_record)
        
        # Update model totals
        if model not in self.token_usage["model_totals"]:
            self.token_usage["model_totals"][model] = {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "total_cost": 0.0,
                "call_count": 0
            }
        
        self.token_usage["model_totals"][model]["input_tokens"] += input_tokens
        self.token_usage["model_totals"][model]["output_tokens"] += output_tokens
        self.token_usage["model_totals"][model]["total_tokens"] += total_tokens
        self.token_usage["model_totals"][model]["total_cost"] += calculated_cost
        self.token_usage["model_totals"][model]["call_count"] += 1
        
        # Update grand total
        self.token_usage["grand_total"]["input_tokens"] += input_tokens
        self.token_usage["grand_total"]["output_tokens"] += output_tokens
        self.token_usage["grand_total"]["total_tokens"] += total_tokens
        self.token_usage["grand_total"]["total_cost"] += calculated_cost
        
        logger.info(f"Token usage tracked: {model} - Input: {input_tokens}, Output: {output_tokens}, Total: {total_tokens}, Cost: ${calculated_cost:.6f}")
    
    def save_usage(self, document_id: str) -> str:
        """
        Save token usage to JSON file in processed_docs
        
        Args:
            document_id: Unique identifier for the document
            
        Returns:
            File path where token usage was saved, or None if failed
        """
        try:
            token_usage_file = Path("processed_docs") / document_id / "token_usage.json"
            token_usage_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(token_usage_file, 'w', encoding='utf-8') as f:
                json.dump(self.token_usage, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Token usage saved to {token_usage_file}")
            return str(token_usage_file)
        except Exception as e:
            logger.error(f"Error saving token usage: {str(e)}")
            return None
    
    def get_usage_data(self) -> Dict:
        """
        Get current token usage data
        
        Returns:
            Complete token usage data dictionary
        """
        return self.token_usage.copy() if self.token_usage else {}
    
    def get_usage_summary(self) -> Dict:
        """
        Get a summary of token usage
        
        Returns:
            Summary of token usage with key metrics
        """
        if not self.token_usage:
            return {"error": "No token usage data available"}
        
        return {
            "document_id": self.token_usage.get("document_id"),
            "total_calls": len(self.token_usage.get("calls", [])),
            "models_used": list(self.token_usage.get("model_totals", {}).keys()),
            "grand_total": self.token_usage.get("grand_total", {}),
            "cost_breakdown": self.token_usage.get("model_totals", {})
        }
    
    def get_session_summary(self) -> Dict:
        """
        Get session summary with input tokens, output tokens, and total cost
        
        Returns:
            Dictionary with input_tokens, output_tokens, and cost
        """
        if not self.token_usage or "grand_total" not in self.token_usage:
            return {
                "input_tokens": 0,
                "output_tokens": 0,
                "cost": 0.0
            }
        
        grand_total = self.token_usage["grand_total"]
        return {
            "input_tokens": grand_total.get("input_tokens", 0),
            "output_tokens": grand_total.get("output_tokens", 0),
            "cost": grand_total.get("total_cost", 0.0)
        } 