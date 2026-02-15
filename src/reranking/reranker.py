"""
Document reranking via Together AI's rerank API.

Takes a query and candidate documents and re-orders them by relevance
using a cross-encoder model, refining initial retrieval results.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from together import Together, AsyncTogether
from together.types import RerankCreateResponse as RerankResponse

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "Salesforce/Llama-Rank-V1"


def rerank_documents(
    client: Together,
    query: str,
    documents: List[str] | List[Dict[str, Any]],
    model: str = DEFAULT_MODEL,
    top_n: Optional[int] = None,
    return_documents: bool = False,
    rank_fields: Optional[List[str]] = None,
) -> RerankResponse:
    """Rerank documents by relevance to a query.

    Submits a query and candidate documents to the Together AI rerank API.
    The API scores each document using a cross-encoder model and returns
    results ordered by relevance score (highest first).

    Args:
        client: Initialized Together client.
        query: Search query to rank documents against.
        documents: List of document strings, or list of dicts with fields.
        model: Reranking model name.
        top_n: Number of top results to return. None returns all.
        return_documents: Include document content in response.
        rank_fields: Fields to rank on when documents are dicts.

    Returns:
        RerankResponse with results sorted by relevance_score descending.

    Examples:
        >>> from src.client import create_client
        >>> client = create_client()
        >>> response = rerank_documents(
        ...     client,
        ...     query="What is Python?",
        ...     documents=["Python is a language", "Java is a language"],
        ...     top_n=1,
        ... )
        >>> response.results[0].relevance_score > 0
        True
    """
    logger.info(
        "Reranking %d documents against query (model=%s, top_n=%s)",
        len(documents),
        model,
        top_n,
    )

    response = client.rerank.create(
        model=model,
        query=query,
        documents=documents,
        top_n=top_n,
        return_documents=return_documents,
        rank_fields=rank_fields,
    )

    result_count = len(response.results) if response.results else 0
    logger.info("Reranking complete: %d results returned (id=%s)", result_count, response.id)
    return response


async def rerank_documents_async(
    client: AsyncTogether,
    query: str,
    documents: List[str] | List[Dict[str, Any]],
    model: str = DEFAULT_MODEL,
    top_n: Optional[int] = None,
    return_documents: bool = False,
    rank_fields: Optional[List[str]] = None,
) -> RerankResponse:
    """Rerank documents asynchronously.

    Args:
        client: Initialized AsyncTogether client.
        query: Search query to rank documents against.
        documents: List of document strings or dicts.
        model: Reranking model name.
        top_n: Number of top results to return.
        return_documents: Include document content in response.
        rank_fields: Fields to rank on when documents are dicts.

    Returns:
        RerankResponse with results sorted by relevance_score descending.
    """
    logger.info(
        "Async: reranking %d documents (model=%s, top_n=%s)",
        len(documents),
        model,
        top_n,
    )

    response = await client.rerank.create(
        model=model,
        query=query,
        documents=documents,
        top_n=top_n,
        return_documents=return_documents,
        rank_fields=rank_fields,
    )

    result_count = len(response.results) if response.results else 0
    logger.info("Async: reranking complete: %d results returned", result_count)
    return response
