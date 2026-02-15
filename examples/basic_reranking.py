#!/usr/bin/env python3
"""
Basic example: Rerank documents with Together AI.

Demonstrates how to rerank a set of candidate documents
against a search query.

Requires:
    export TOGETHER_API_KEY="your-api-key"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from together import Together

from src.reranking import rerank_documents
from src.integration import filter_by_relevance


def main() -> None:
    client = Together()

    query = "What are the benefits of exercise?"

    documents = [
        "Regular physical activity can reduce your risk of chronic diseases.",
        "The stock market experienced significant volatility last quarter.",
        "Exercise improves mental health and boosts mood through endorphin release.",
        "A balanced diet is important for maintaining good health.",
        "Running and swimming are excellent cardiovascular exercises.",
        "The new smartphone features a 108MP camera sensor.",
    ]

    print(f"Query: {query}")
    print(f"Documents: {len(documents)}")
    print()

    response = rerank_documents(
        client,
        query=query,
        documents=documents,
        top_n=3,
        return_documents=True,
    )

    print("Top 3 reranked results:")
    results = filter_by_relevance(response, documents)
    for i, result in enumerate(results, 1):
        print(f"  {i}. [score={result['relevance_score']:.4f}] {result['document']}")


if __name__ == "__main__":
    main()
