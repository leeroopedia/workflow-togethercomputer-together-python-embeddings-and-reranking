#!/usr/bin/env python3
"""
Example: Full RAG retrieval pipeline.

Demonstrates the complete workflow:
1. Embed a document corpus
2. Find candidates via cosine similarity
3. Rerank candidates with a cross-encoder
4. Return top results for downstream use (e.g., LLM context)

Requires:
    export TOGETHER_API_KEY="your-api-key"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from together import Together

from src.preprocessing import preprocess_texts
from src.embeddings import generate_embeddings
from src.reranking import rerank_documents
from src.integration import cosine_similarity, filter_by_relevance


def main() -> None:
    client = Together()

    # Simulated document corpus
    corpus = [
        "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
        "Neural networks are computing systems inspired by biological neural networks in the brain.",
        "Deep learning uses multiple layers of neural networks to extract high-level features from raw input.",
        "Natural language processing deals with the interaction between computers and human language.",
        "Computer vision is a field of AI that trains computers to interpret visual information.",
        "Reinforcement learning trains agents to make decisions by rewarding desired behaviors.",
        "Transfer learning leverages pre-trained models to solve new but related problems.",
        "The Python programming language was created by Guido van Rossum in 1991.",
        "Docker containers package applications with their dependencies for consistent deployment.",
        "REST APIs use HTTP methods to create, read, update, and delete resources.",
    ]

    query = "How do neural networks learn from data?"
    print(f"Query: {query}")
    print(f"Corpus size: {len(corpus)} documents\n")

    # Step 1: Preprocess
    corpus = preprocess_texts(corpus)

    # Step 2: Embed everything (query + corpus)
    print("Step 1: Generating embeddings...")
    all_texts = [query] + corpus
    emb_response = generate_embeddings(client, all_texts)

    query_emb = emb_response.data[0].embedding
    doc_embeddings = [(i, emb_response.data[i + 1].embedding) for i in range(len(corpus))]

    # Step 3: Compute similarity and select top-5 candidates
    print("Step 2: Computing cosine similarity...")
    scored = [(i, cosine_similarity(query_emb, emb)) for i, emb in doc_embeddings]
    scored.sort(key=lambda x: x[1], reverse=True)

    top_k = 5
    candidates = scored[:top_k]
    print(f"\nTop {top_k} candidates by embedding similarity:")
    for rank, (idx, score) in enumerate(candidates, 1):
        print(f"  {rank}. [sim={score:.4f}] {corpus[idx][:80]}")

    # Step 4: Rerank candidates
    candidate_docs = [corpus[idx] for idx, _ in candidates]
    candidate_indices = [idx for idx, _ in candidates]

    print(f"\nStep 3: Reranking {len(candidate_docs)} candidates...")
    rerank_response = rerank_documents(
        client,
        query=query,
        documents=candidate_docs,
        top_n=3,
        return_documents=True,
    )

    # Step 5: Final results
    results = filter_by_relevance(rerank_response, candidate_docs)
    print("\nFinal top-3 results after reranking:")
    for rank, result in enumerate(results, 1):
        original_idx = candidate_indices[result["original_index"]]
        print(f"  {rank}. [relevance={result['relevance_score']:.4f}] {corpus[original_idx][:80]}")


if __name__ == "__main__":
    main()
