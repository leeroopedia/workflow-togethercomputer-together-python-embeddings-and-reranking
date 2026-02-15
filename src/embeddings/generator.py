"""
Embedding generation via Together AI's embeddings API.

Converts text strings into dense vector representations suitable
for semantic search, similarity computation, and vector indexing.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from together import Together, AsyncTogether
from together.types import Embedding as EmbeddingResponse

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "togethercomputer/m2-bert-80M-8k-retrieval"


def generate_embeddings(
    client: Together,
    texts: str | List[str],
    model: str = DEFAULT_MODEL,
    batch_size: Optional[int] = None,
) -> EmbeddingResponse:
    """Generate embeddings for one or more texts.

    Sends texts to the Together AI embeddings API and returns dense
    vector representations. If batch_size is specified and the input
    exceeds it, texts are sent in batches and results are combined.

    Args:
        client: Initialized Together client.
        texts: Single text string or list of texts to embed.
        model: Embedding model name.
        batch_size: Maximum texts per API request. None sends all at once.

    Returns:
        EmbeddingResponse with embedding vectors in the data field.
        Each item in response.data has .embedding (List[float]) and .index (int).

    Examples:
        >>> from src.client import create_client
        >>> client = create_client()
        >>> response = generate_embeddings(client, ["Hello world"])
        >>> len(response.data[0].embedding)
        768
    """
    if isinstance(texts, str):
        texts = [texts]

    if batch_size is not None and len(texts) > batch_size:
        return _generate_batched(client, texts, model, batch_size)

    logger.info("Generating embeddings for %d texts with model=%s", len(texts), model)
    response = client.embeddings.create(input=texts, model=model)
    logger.info(
        "Received %d embedding vectors (model=%s)",
        len(response.data) if response.data else 0,
        response.model,
    )
    return response


async def generate_embeddings_async(
    client: AsyncTogether,
    texts: str | List[str],
    model: str = DEFAULT_MODEL,
) -> EmbeddingResponse:
    """Generate embeddings asynchronously.

    Args:
        client: Initialized AsyncTogether client.
        texts: Single text string or list of texts to embed.
        model: Embedding model name.

    Returns:
        EmbeddingResponse with embedding vectors.
    """
    if isinstance(texts, str):
        texts = [texts]

    logger.info("Async: generating embeddings for %d texts with model=%s", len(texts), model)
    response = await client.embeddings.create(input=texts, model=model)
    logger.info(
        "Async: received %d embedding vectors (model=%s)",
        len(response.data) if response.data else 0,
        response.model,
    )
    return response


def _generate_batched(
    client: Together,
    texts: List[str],
    model: str,
    batch_size: int,
) -> EmbeddingResponse:
    """Generate embeddings in batches and merge results.

    Args:
        client: Initialized Together client.
        texts: List of texts to embed.
        model: Embedding model name.
        batch_size: Number of texts per batch.

    Returns:
        Merged EmbeddingResponse with all embedding vectors.
    """
    all_data = []
    last_response = None

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        logger.info(
            "Embedding batch %d-%d of %d",
            i + 1,
            min(i + batch_size, len(texts)),
            len(texts),
        )
        response = client.embeddings.create(input=batch, model=model)
        last_response = response

        if response.data:
            for item in response.data:
                item.index = item.index + i
                all_data.append(item)

    if last_response is not None:
        last_response.data = all_data

    return last_response
