"""
Result integration for combining embeddings and reranking outputs.

Maps reranked indices back to original documents, applies score
thresholds, and provides vector similarity utilities.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

from together.types import RerankCreateResponse as RerankResponse

logger = logging.getLogger(__name__)


def map_reranked_to_documents(
    rerank_response: RerankResponse,
    original_documents: List[str] | List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Map reranked results back to the original documents.

    Uses the index field from each rerank result to look up the
    corresponding document from the original input list.

    Args:
        rerank_response: Response from the rerank API.
        original_documents: The original document list passed to reranking.

    Returns:
        List of dicts with 'document', 'relevance_score', and 'original_index'.
    """
    if not rerank_response.results:
        logger.warning("Rerank response has no results")
        return []

    mapped = []
    for result in rerank_response.results:
        idx = result.index
        if idx < len(original_documents):
            mapped.append({
                "document": original_documents[idx],
                "relevance_score": result.relevance_score,
                "original_index": idx,
            })
        else:
            logger.warning("Rerank result index %d out of range (len=%d)", idx, len(original_documents))

    logger.info("Mapped %d reranked results to original documents", len(mapped))
    return mapped


def filter_by_relevance(
    rerank_response: RerankResponse,
    original_documents: List[str] | List[Dict[str, Any]],
    threshold: float = 0.0,
    top_n: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Filter reranked results by relevance score threshold.

    Args:
        rerank_response: Response from the rerank API.
        original_documents: The original document list.
        threshold: Minimum relevance score to include.
        top_n: Maximum number of results to return after filtering.

    Returns:
        Filtered list of dicts with 'document', 'relevance_score', 'original_index'.
    """
    mapped = map_reranked_to_documents(rerank_response, original_documents)
    filtered = [r for r in mapped if r["relevance_score"] >= threshold]

    if top_n is not None:
        filtered = filtered[:top_n]

    logger.info(
        "Filtered to %d results (threshold=%.4f, top_n=%s)",
        len(filtered),
        threshold,
        top_n,
    )
    return filtered


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector.

    Returns:
        Cosine similarity score between -1 and 1.

    Raises:
        ValueError: If vectors have different lengths.
    """
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector length mismatch: {len(vec_a)} vs {len(vec_b)}"
        )

    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)
