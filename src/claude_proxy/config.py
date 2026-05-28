"""
Configuration module for the Claude Proxy application.

This module handles loading environment variables and mapping models.
"""

import os
from typing import Dict, Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configuration
API_URL: str = os.environ.get(
    "APIM_GATEWAY_URL", "https://apim.enterprise.com/awssig4claude37/aswsig4claude37"
)


def get_secure_gpt() -> str:
    """
    Retrieves the SECURE_GPT token from environment variables.

    Raises:
        RuntimeError: If SECURE_GPT is not set.

    Returns:
        str: The secure GPT token.
    """
    val: Optional[str] = os.environ.get("SECURE_GPT")
    if not val:
        raise RuntimeError(
            "SECURE_GPT environment variable must be set in your environment or .env file!"
        )
    return val


# The Enterprise gateway requires a model_id. We map standard anthropic models to bedrock arns.
MODEL_MAPPING: Dict[str, str] = {
    # Claude 4.7 Series
    "claude-opus-4-7": "us.anthropic.claude-opus-4-7",  # Latest Opus
    "claude-sonnet-4-7": "us.anthropic.claude-sonnet-4-6",  # Fallback (4.7 Sonnet doesn't exist yet)
    # Claude 4.6 Series
    "claude-opus-4-6": "us.anthropic.claude-opus-4-6-v1",
    "claude-sonnet-4-6": "us.anthropic.claude-sonnet-4-6",
    # Legacy aliases used by older Claude Code versions
    "claude-4-6-sonnet-20260217": "us.anthropic.claude-sonnet-4-6",
    "claude-4-6-opus-20260205": "us.anthropic.claude-opus-4-6-v1",
    # Claude 4.5 Series
    "claude-4-5-sonnet-20250929": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "claude-4-5-opus-20250929": "us.anthropic.claude-opus-4-5-20251101-v1:0",
    # Claude 3.7 Series
    "claude-3-7-sonnet-20250219": "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
    # Standard Claude 3.5 Series
    "claude-3-5-sonnet-20241022": "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
    "claude-3-5-haiku-20241022": "us.anthropic.claude-3-5-haiku-20241022-v1:0",
    # Standard Claude 3 Series
    "claude-3-opus-20240229": "us.anthropic.claude-3-opus-20240229-v1:0",
}

# Best confirmed-working default model on the Enterprise gateway
DEFAULT_MODEL: str = os.environ.get(
    "DEFAULT_MODEL_ID", "us.anthropic.claude-sonnet-4-6"
)
