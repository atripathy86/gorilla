"""
Utilities for handling OpenAI-compatible local endpoints as alternatives to cloud APIs.
"""
import os
from typing import Optional, Tuple


def should_use_local_endpoint() -> bool:
    """
    Check if local endpoint should be used based on command line flag or environment variable.
    """
    # Check if the flag was passed via environment variable (set by the main function)
    return os.getenv("BFCL_USE_LOCAL_ENDPOINT", "false").lower() == "true"


def get_openai_compatible_config(
    original_api_key_env: str, 
    original_base_url: str,
    service_name: str = "Unknown"
) -> Tuple[str, str]:
    """
    Get OpenAI-compatible API key and base URL configuration.
    
    Args:
        original_api_key_env: The original API key environment variable name (e.g., "CLAUDE_API_KEY")
        original_base_url: The original base URL for the service
        service_name: Name of the service for debugging/error messages
        
    Returns:
        Tuple of (api_key, base_url)
        
    Raises:
        ValueError: If required environment variables are not set when using local endpoint
    """
    if should_use_local_endpoint():
        # Use OpenAI environment variables for local endpoint
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL", original_base_url)
        
        print(f"DEBUG {service_name}: Using local endpoint - api_key = {api_key}, base_url = {base_url}")
        
        if not api_key or api_key == "EMPTY":
            raise ValueError(
                f"OPENAI_API_KEY must be set and not 'EMPTY' when using local endpoint for {service_name} handler"
            )
        
        return api_key, base_url
    else:
        # Use original service-specific environment variables
        api_key = os.getenv(original_api_key_env)
        
        print(f"DEBUG {service_name}: Using cloud endpoint - api_key = {api_key}, base_url = {original_base_url}")
        
        if not api_key:
            raise ValueError(
                f"{original_api_key_env} environment variable must be set for {service_name} models"
            )
        
        return api_key, original_base_url


def get_openai_client_for_service(
    original_api_key_env: str,
    original_base_url: str,
    service_name: str = "Unknown"
):
    """
    Get an OpenAI client configured for either local endpoint or original service.
    
    Args:
        original_api_key_env: The original API key environment variable name
        original_base_url: The original base URL for the service
        service_name: Name of the service for debugging/error messages
        
    Returns:
        OpenAI client instance
    """
    from openai import OpenAI
    
    api_key, base_url = get_openai_compatible_config(
        original_api_key_env, original_base_url, service_name
    )
    
    return OpenAI(api_key=api_key, base_url=base_url)