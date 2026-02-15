"""
Text preprocessing for embedding and reranking inputs.

Cleans and normalizes text strings before sending them to the
Together AI embeddings or reranking APIs.
"""

from __future__ import annotations

import logging
from typing import List

logger = logging.getLogger(__name__)


def preprocess_texts(
    texts: List[str],
    replace_newlines: bool = True,
    strip_whitespace: bool = True,
    remove_empty: bool = True,
) -> List[str]:
    """Clean and normalize a list of text strings for embedding/reranking.

    Args:
        texts: Raw text strings to preprocess.
        replace_newlines: Replace newline characters with spaces.
        strip_whitespace: Strip leading/trailing whitespace.
        remove_empty: Remove empty strings from the output.

    Returns:
        List of cleaned text strings.

    Examples:
        >>> preprocess_texts(["Hello\\nWorld", "  test  ", ""])
        ['Hello World', 'test']
    """
    original_count = len(texts)
    cleaned = []

    for text in texts:
        if replace_newlines:
            text = text.replace("\n", " ").replace("\r", " ")
        if strip_whitespace:
            text = text.strip()
        if remove_empty and not text:
            continue
        cleaned.append(text)

    removed = original_count - len(cleaned)
    if removed > 0:
        logger.debug("Removed %d empty texts during preprocessing", removed)

    logger.info("Preprocessed %d texts (from %d inputs)", len(cleaned), original_count)
    return cleaned
