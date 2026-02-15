#!/usr/bin/env python3
"""
Run the full embeddings + reranking pipeline.

Demonstrates the complete RAG retrieval workflow:
1. Preprocess texts
2. Generate embeddings for a document corpus
3. Find candidate documents via cosine similarity
4. Rerank candidates for a query
5. Output the final ranked results

Usage:
    python scripts/run_pipeline.py --query "What is deep learning?" \\
        --documents "Deep learning uses neural networks" "Python is a language" "AI is transforming industries"
    python scripts/run_pipeline.py --query "quantum physics" --documents-file corpus.txt --top-n 3
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.preprocessing import preprocess_texts
from src.embeddings import generate_embeddings
from src.reranking import rerank_documents
from src.integration import map_reranked_to_documents, filter_by_relevance, cosine_similarity
from src.utils import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Search query.",
    )
    parser.add_argument(
        "--documents",
        nargs="+",
        help="Documents (inline).",
    )
    parser.add_argument(
        "--documents-file",
        type=str,
        help="Path to file with one document per line.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=None,
        help="Embedding model name.",
    )
    parser.add_argument(
        "--rerank-model",
        type=str,
        default=None,
        help="Reranking model name.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Number of top results to return after reranking.",
    )
    parser.add_argument(
        "--similarity-top-k",
        type=int,
        default=None,
        help="Number of candidates to pass from embedding similarity to reranker. "
             "None passes all documents.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Minimum relevance score threshold.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write JSON output.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Together API key (overrides env var).",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    emb_config = config.get("embeddings", {})
    rerank_config = config.get("reranking", {})
    client_config = config.get("client", {})
    preprocess_config = config.get("preprocessing", {})

    # Resolve documents
    documents = []
    if args.documents:
        documents = args.documents
    elif args.documents_file:
        doc_path = Path(args.documents_file)
        if not doc_path.exists():
            logger.error("Documents file not found: %s", doc_path)
            sys.exit(1)
        documents = [line for line in doc_path.read_text().strip().splitlines() if line.strip()]
    else:
        logger.error("Provide --documents or --documents-file")
        sys.exit(1)

    if not documents:
        logger.error("No documents provided")
        sys.exit(1)

    # Preprocess
    documents = preprocess_texts(documents, **preprocess_config)

    # Create client
    api_key = args.api_key or client_config.get("api_key")
    client = create_client(
        api_key=api_key,
        base_url=client_config.get("base_url"),
        timeout=client_config.get("timeout"),
        max_retries=client_config.get("max_retries"),
    )

    # Step 1: Generate embeddings for documents and query
    embedding_model = args.embedding_model or emb_config.get("model", "togethercomputer/m2-bert-80M-8k-retrieval")

    logger.info("Step 1: Generating embeddings for %d documents + query", len(documents))
    all_texts = [args.query] + documents
    emb_response = generate_embeddings(client, all_texts, model=embedding_model)

    if not emb_response.data or len(emb_response.data) < 2:
        logger.error("Failed to generate embeddings")
        sys.exit(1)

    query_embedding = emb_response.data[0].embedding
    doc_embeddings = [item.embedding for item in emb_response.data[1:]]

    # Step 2: Compute similarity scores
    logger.info("Step 2: Computing cosine similarity scores")
    similarities = []
    for i, doc_emb in enumerate(doc_embeddings):
        score = cosine_similarity(query_embedding, doc_emb)
        similarities.append((i, score))

    similarities.sort(key=lambda x: x[1], reverse=True)

    # Select candidates for reranking
    top_k = args.similarity_top_k
    if top_k is not None:
        candidate_indices = [idx for idx, _ in similarities[:top_k]]
    else:
        candidate_indices = [idx for idx, _ in similarities]

    candidate_docs = [documents[i] for i in candidate_indices]
    logger.info("Selected %d candidates for reranking", len(candidate_docs))

    # Step 3: Rerank candidates
    rerank_model = args.rerank_model or rerank_config.get("model", "Salesforce/Llama-Rank-V1")
    top_n = args.top_n if args.top_n is not None else rerank_config.get("top_n")

    logger.info("Step 3: Reranking %d candidates", len(candidate_docs))
    rerank_response = rerank_documents(
        client,
        query=args.query,
        documents=candidate_docs,
        model=rerank_model,
        top_n=top_n,
        return_documents=True,
    )

    # Step 4: Integrate results
    logger.info("Step 4: Integrating results")
    filtered = filter_by_relevance(
        rerank_response, candidate_docs, threshold=args.threshold
    )

    # Map back to original document indices
    for result in filtered:
        candidate_idx = result["original_index"]
        result["original_index"] = candidate_indices[candidate_idx]

    output_data = {
        "query": args.query,
        "embedding_model": embedding_model,
        "rerank_model": rerank_model,
        "total_documents": len(documents),
        "candidates_selected": len(candidate_docs),
        "final_results": len(filtered),
        "results": filtered,
    }

    output_json = json.dumps(output_data, indent=2)

    if args.output:
        Path(args.output).write_text(output_json)
        logger.info("Pipeline results written to %s", args.output)
    else:
        print(output_json)

    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
