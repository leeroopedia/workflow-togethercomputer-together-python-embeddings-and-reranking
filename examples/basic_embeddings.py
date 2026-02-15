#!/usr/bin/env python3
"""
Basic example: Generate text embeddings with Together AI.

Demonstrates how to embed a list of texts and compute
pairwise cosine similarity.

Requires:
    export TOGETHER_API_KEY="your-api-key"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from together import Together

from src.embeddings import generate_embeddings
from src.integration import cosine_similarity


def main() -> None:
    client = Together()

    texts = [
        "The quick brown fox jumps over the lazy dog",
        "A fast dark-colored fox leaps above an idle canine",
        "Python is a popular programming language",
    ]

    print("Generating embeddings for 3 texts...")
    response = generate_embeddings(client, texts)

    for item in response.data:
        dim = len(item.embedding) if item.embedding else 0
        print(f"  Text {item.index}: {dim}-dimensional vector")

    # Compare similarity
    emb_0 = response.data[0].embedding
    emb_1 = response.data[1].embedding
    emb_2 = response.data[2].embedding

    print(f"\nSimilarity (text 0 vs text 1): {cosine_similarity(emb_0, emb_1):.4f}")
    print(f"Similarity (text 0 vs text 2): {cosine_similarity(emb_0, emb_2):.4f}")
    print(f"Similarity (text 1 vs text 2): {cosine_similarity(emb_1, emb_2):.4f}")


if __name__ == "__main__":
    main()
