"""Tests for the result integration module."""

import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.integration import cosine_similarity, map_reranked_to_documents, filter_by_relevance


def _make_rerank_response(results):
    """Create a mock RerankResponse."""
    mock = MagicMock()
    mock_results = []
    for idx, score in results:
        r = MagicMock()
        r.index = idx
        r.relevance_score = score
        mock_results.append(r)
    mock.results = mock_results
    return mock


def test_cosine_similarity_identical():
    vec = [1.0, 0.0, 0.0]
    assert abs(cosine_similarity(vec, vec) - 1.0) < 1e-6


def test_cosine_similarity_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert abs(cosine_similarity(a, b)) < 1e-6


def test_cosine_similarity_opposite():
    a = [1.0, 0.0]
    b = [-1.0, 0.0]
    assert abs(cosine_similarity(a, b) - (-1.0)) < 1e-6


def test_cosine_similarity_zero_vector():
    a = [0.0, 0.0]
    b = [1.0, 1.0]
    assert cosine_similarity(a, b) == 0.0


def test_map_reranked_to_documents():
    docs = ["doc A", "doc B", "doc C"]
    response = _make_rerank_response([(2, 0.9), (0, 0.7), (1, 0.3)])
    mapped = map_reranked_to_documents(response, docs)

    assert len(mapped) == 3
    assert mapped[0]["document"] == "doc C"
    assert mapped[0]["relevance_score"] == 0.9
    assert mapped[0]["original_index"] == 2


def test_filter_by_relevance():
    docs = ["doc A", "doc B", "doc C"]
    response = _make_rerank_response([(0, 0.9), (2, 0.5), (1, 0.1)])
    filtered = filter_by_relevance(response, docs, threshold=0.4)

    assert len(filtered) == 2
    assert filtered[0]["document"] == "doc A"
    assert filtered[1]["document"] == "doc C"


def test_filter_by_relevance_with_top_n():
    docs = ["doc A", "doc B", "doc C"]
    response = _make_rerank_response([(0, 0.9), (2, 0.5), (1, 0.3)])
    filtered = filter_by_relevance(response, docs, threshold=0.0, top_n=1)

    assert len(filtered) == 1
    assert filtered[0]["document"] == "doc A"
