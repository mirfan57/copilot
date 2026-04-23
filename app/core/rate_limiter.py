"""
Rate limiting service for IRIS Co-Pilot
Tracks requests per IP address and enforces rate limits
"""

import time
from typing import Dict, List, Tuple
from collections import defaultdict
from fastapi import Request, HTTPException
from app.core.config import get_settings
from app.utils.logging_config import get_logger, get_rate_limit_logger

logger = get_logger(__name__)
rate_limit_logger = get_rate_limit_logger()


class RateLimiter:
    """
    Simple in-memory rate limiter using sliding window
    Tracks requests per IP address
    """
    
    def __init__(self):
        self._requests: Dict[str, List[float]] = defaultdict(list)
        self._last_cleanup = time.time()
        self._cleanup_interval = 300  # Clean up every 5 minutes
        
    def get_client_ip(self, request: Request) -> str:
        """
        Get client IP address from request headers or direct connection
        
        Args:
            request: FastAPI request object
            
        Returns:
            str: Client IP address
        """
        # Check X-Real-IP header (set by nginx)
        real_ip = request.headers.get("X-Real-IP")
        if real_ip:
            return real_ip.strip()
        
        # Check X-Forwarded-For header (may contain multiple IPs)
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            # Take the first IP (original client)
            return forwarded_for.split(",")[0].strip()
        
        # Fallback to direct client host
        if request.client:
            return request.client.host
        
        return "unknown"
    
    def is_allowed(self, ip: str, limit: int, window_seconds: int) -> Tuple[bool, int]:
        """
        Check if request is allowed based on rate limit
        
        Args:
            ip: Client IP address
            limit: Maximum number of requests allowed
            window_seconds: Time window in seconds
            
        Returns:
            tuple: (is_allowed, remaining_requests)
        """
        current_time = time.time()
        
        # Clean up old entries periodically
        if current_time - self._last_cleanup > self._cleanup_interval:
            self._cleanup_old_entries(current_time, window_seconds)
            self._last_cleanup = current_time
        
        # Get request timestamps for this IP
        request_times = self._requests[ip]
        
        # Remove requests outside the time window
        cutoff_time = current_time - window_seconds
        request_times[:] = [t for t in request_times if t > cutoff_time]
        
        # Check if limit exceeded
        if len(request_times) >= limit:
            remaining = 0
            return False, remaining
        
        # Add current request
        request_times.append(current_time)
        remaining = limit - len(request_times)
        
        return True, remaining
    
    def _cleanup_old_entries(self, current_time: float, window_seconds: float):
        """Remove old entries to prevent memory leak"""
        cutoff_time = current_time - window_seconds
        ips_to_remove = []
        
        for ip, request_times in self._requests.items():
            # Remove old timestamps
            request_times[:] = [t for t in request_times if t > cutoff_time]
            
            # Remove IP if no recent requests
            if not request_times:
                ips_to_remove.append(ip)
        
        for ip in ips_to_remove:
            del self._requests[ip]
        
        logger.debug(f"Rate limiter cleanup: removed {len(ips_to_remove)} inactive IPs")


# Global rate limiter instance
_rate_limiter = RateLimiter()


def get_rate_limiter() -> RateLimiter:
    """Get global rate limiter instance"""
    return _rate_limiter


async def check_rate_limit(request: Request) -> None:
    """
    FastAPI middleware function to check rate limit
    
    Args:
        request: FastAPI request object
        
    Raises:
        HTTPException: If rate limit exceeded (429)
    """
    # Skip rate limiting for health checks and root endpoint
    if request.url.path in ["/health", "/"] or request.url.path.endswith("/health"):
        return
    
    settings = get_settings()
    rate_limiter = get_rate_limiter()
    
    # Get client IP
    client_ip = rate_limiter.get_client_ip(request)
    
    # Check rate limit
    is_allowed, remaining = rate_limiter.is_allowed(
        ip=client_ip,
        limit=settings.rate_limit_per_minute,
        window_seconds=settings.rate_limit_window_seconds
    )
    
    if not is_allowed:
        rate_limit_logger.warning(
            f"Rate limit exceeded for IP: {client_ip} on {request.method} {request.url.path}"
        )
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Maximum {settings.rate_limit_per_minute} requests per {settings.rate_limit_window_seconds} seconds.",
            headers={
                "X-RateLimit-Limit": str(settings.rate_limit_per_minute),
                "X-RateLimit-Window": str(settings.rate_limit_window_seconds),
                "Retry-After": str(settings.rate_limit_window_seconds)
            }
        )
    
    logger.debug(f"Rate limit check passed for IP: {client_ip}, remaining: {remaining}")

