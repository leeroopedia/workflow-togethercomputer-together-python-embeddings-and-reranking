"""
Together AI client initialization.

Creates and configures sync/async Together client instances
with API key resolution and connection settings.
"""

from __future__ import annotations

import logging
from typing import Optional

from together import Together, AsyncTogether

logger = logging.getLogger(__name__)


def create_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> Together:
    """Create a synchronous Together client.

    The client provides access to both embeddings and rerank resources.
    If api_key is not provided, it falls back to the TOGETHER_API_KEY
    environment variable.

    Args:
        api_key: Together API key. Falls back to TOGETHER_API_KEY env var.
        base_url: API base URL. Falls back to TOGETHER_BASE_URL env var.
        timeout: Request timeout in seconds.
        max_retries: Maximum number of request retries.

    Returns:
        Configured Together client instance.

    Raises:
        together.error.AuthenticationError: If no API key is found.
    """
    kwargs = {}
    if api_key is not None:
        kwargs["api_key"] = api_key
    if base_url is not None:
        kwargs["base_url"] = base_url
    if timeout is not None:
        kwargs["timeout"] = timeout
    if max_retries is not None:
        kwargs["max_retries"] = max_retries

    client = Together(**kwargs)
    logger.info("Together client initialized (base_url=%s)", client.client.base_url)
    return client


def create_async_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> AsyncTogether:
    """Create an asynchronous Together client.

    Args:
        api_key: Together API key. Falls back to TOGETHER_API_KEY env var.
        base_url: API base URL. Falls back to TOGETHER_BASE_URL env var.
        timeout: Request timeout in seconds.
        max_retries: Maximum number of request retries.

    Returns:
        Configured AsyncTogether client instance.

    Raises:
        together.error.AuthenticationError: If no API key is found.
    """
    kwargs = {}
    if api_key is not None:
        kwargs["api_key"] = api_key
    if base_url is not None:
        kwargs["base_url"] = base_url
    if timeout is not None:
        kwargs["timeout"] = timeout
    if max_retries is not None:
        kwargs["max_retries"] = max_retries

    client = AsyncTogether(**kwargs)
    logger.info("Async Together client initialized")
    return client
