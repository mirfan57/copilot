"""
Security utility functions for IRIS Co-Pilot
Provides validation and sanitization functions
"""

import re
import os
from typing import List, Optional
from urllib.parse import urlparse
from pathlib import Path

from app.utils.logging_config import get_logger

logger = get_logger(__name__)


def validate_url(url: str, allowed_hosts: List[str]) -> tuple[bool, Optional[str]]:
    """
    Validate URL format and check if host is allowed (SSRF prevention)
    
    Args:
        url: URL to validate
        allowed_hosts: List of allowed hostnames/domains
        
    Returns:
        tuple: (is_valid, error_message)
    """
    if not url:
        return False, "URL is empty"
    
    try:
        parsed = urlparse(url)
        
        # Only allow HTTP and HTTPS schemes
        if parsed.scheme not in ['http', 'https']:
            return False, f"Invalid URL scheme. Only HTTP and HTTPS are allowed."
        
        # Check if hostname is provided
        if not parsed.hostname:
            return False, "URL must contain a valid hostname"
        
        # Block private/internal IP addresses
        hostname = parsed.hostname.lower()
        
        # Check for localhost variations
        if hostname in ['localhost', '127.0.0.1', '0.0.0.0', '::1']:
            return False, "Localhost URLs are not allowed for security reasons"
        
        # Check for private IP ranges
        if is_private_ip(hostname):
            return False, "Private/internal IP addresses are not allowed"
        
        # Check if host is in allowed list
        if allowed_hosts:
            host_allowed = False
            for allowed_host in allowed_hosts:
                allowed_host_lower = allowed_host.lower().strip()
                # Exact match or subdomain match
                if hostname == allowed_host_lower or hostname.endswith('.' + allowed_host_lower):
                    host_allowed = True
                    break
            
            if not host_allowed:
                return False, f"Host '{hostname}' is not in the allowed list"
        
        return True, None
        
    except Exception as e:
        logger.warning(f"URL validation error: {str(e)}")
        return False, f"Invalid URL format: {str(e)}"


def is_private_ip(hostname: str) -> bool:
    """
    Check if hostname is a private/internal IP address
    
    Args:
        hostname: Hostname or IP address to check
        
    Returns:
        bool: True if private IP
    """
    # Check if it's an IP address
    ip_pattern = re.compile(r'^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$')
    match = ip_pattern.match(hostname)
    
    if match:
        parts = [int(x) for x in match.groups()]
        
        # Private IP ranges:
        # 10.0.0.0/8
        # 172.16.0.0/12
        # 192.168.0.0/16
        # 127.0.0.0/8 (localhost)
        
        if parts[0] == 10:
            return True
        if parts[0] == 172 and 16 <= parts[1] <= 31:
            return True
        if parts[0] == 192 and parts[1] == 168:
            return True
        if parts[0] == 127:
            return True
    
    return False


def sanitize_filename(filename: str, max_length: int = 255) -> str:
    """
    Sanitize filename to prevent path traversal and other attacks
    
    Args:
        filename: Original filename
        max_length: Maximum filename length
        
    Returns:
        str: Sanitized filename
    """
    if not filename:
        return "unnamed_file"
    
    # Get just the filename (remove path)
    filename = os.path.basename(filename)
    
    # Remove any path traversal attempts
    filename = filename.replace('..', '').replace('/', '').replace('\\', '')
    
    # Remove or replace dangerous characters
    filename = re.sub(r'[<>:"|?*]', '_', filename)
    
    # Limit length
    if len(filename) > max_length:
        name, ext = os.path.splitext(filename)
        max_name_length = max_length - len(ext)
        filename = name[:max_name_length] + ext
    
    # Ensure it's not empty
    if not filename or filename.strip() == '':
        filename = "unnamed_file"
    
    return filename


def validate_file_mime_type(file_content: bytes, filename: str, allowed_types: List[str]) -> tuple[bool, Optional[str]]:
    """
    Validate file MIME type by checking magic bytes (file signature)
    
    Args:
        file_content: File content as bytes
        filename: Original filename
        allowed_types: List of allowed file extensions (e.g., ['.pdf', '.docx'])
        
    Returns:
        tuple: (is_valid, error_message)
    """
    if not file_content or len(file_content) < 4:
        return False, "File content is too short to validate"
    
    # Get file extension
    ext = Path(filename).suffix.lower()
    
    if ext not in allowed_types:
        return False, f"File extension {ext} is not allowed"
    
    # Check magic bytes (file signatures)
    file_signature = file_content[:8]
    
    # PDF signature: %PDF
    if ext == '.pdf':
        if not file_signature.startswith(b'%PDF'):
            return False, "File does not appear to be a valid PDF (invalid signature)"
    
    # DOCX signature: PK (ZIP format)
    elif ext == '.docx':
        if not file_signature.startswith(b'PK'):
            return False, "File does not appear to be a valid DOCX (invalid signature)"
    
    return True, None


def sanitize_error_message(error: Exception, debug_mode: bool = False) -> str:
    """
    Sanitize error messages to prevent information disclosure
    
    Args:
        error: Exception object
        debug_mode: If True, return detailed error (for development)
        
    Returns:
        str: Sanitized error message
    """
    if debug_mode:
        return str(error)
    
    # Return generic message in production
    error_type = type(error).__name__
    
    if "validation" in error_type.lower() or "value" in str(error).lower():
        return "Invalid input provided"
    elif "not found" in str(error).lower() or "404" in str(error):
        return "Resource not found"
    elif "permission" in str(error).lower() or "unauthorized" in str(error).lower():
        return "Access denied"
    elif "timeout" in str(error).lower():
        return "Request timed out"
    else:
        return "An error occurred processing your request"

