#!/usr/bin/env python3
"""
Rerank documents by relevance to a query using Together AI.

Reads documents from a file or inline arguments, scores them against
a query, and outputs the reranked results as JSON.

Usage:
    python scripts/run_reranking.py --query "What is machine learning?" \\
        --documents "ML is a subset of AI" "Python is a programming language" "Deep learning uses neural networks"
    python scripts/run_reranking.py --query "quantum computing" --documents-file docs.txt --top-n 3
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.reranking import rerank_documents
from src.integration import map_reranked_to_documents, filter_by_relevance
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
        help="Query to rank documents against.",
    )
    parser.add_argument(
        "--documents",
        nargs="+",
        help="Documents to rerank (inline).",
    )
    parser.add_argument(
        "--documents-file",
        type=str,
        help="Path to file with one document per line.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Reranking model name (overrides config).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Number of top results to return.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum relevance score threshold.",
    )
    parser.add_argument(
        "--return-documents",
        action="store_true",
        help="Include document content in API response.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write JSON output. Prints to stdout if omitted.",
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
    rerank_config = config.get("reranking", {})
    client_config = config.get("client", {})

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

    # Create client
    api_key = args.api_key or client_config.get("api_key")
    client = create_client(
        api_key=api_key,
        base_url=client_config.get("base_url"),
        timeout=client_config.get("timeout"),
        max_retries=client_config.get("max_retries"),
    )

    # Rerank
    model = args.model or rerank_config.get("model", "Salesforce/Llama-Rank-V1")
    top_n = args.top_n if args.top_n is not None else rerank_config.get("top_n")
    return_documents = args.return_documents or rerank_config.get("return_documents", False)

    logger.info("Starting document reranking...")
    response = rerank_documents(
        client,
        query=args.query,
        documents=documents,
        model=model,
        top_n=top_n,
        return_documents=return_documents,
    )

    # Apply threshold filtering
    threshold = args.threshold if args.threshold is not None else rerank_config.get("relevance_threshold", 0.0)
    filtered = filter_by_relevance(response, documents, threshold=threshold)

    # Format output
    output_data = {
        "id": response.id,
        "model": response.model,
        "query": args.query,
        "num_results": len(filtered),
        "results": filtered,
    }

    output_json = json.dumps(output_data, indent=2)

    if args.output:
        Path(args.output).write_text(output_json)
        logger.info("Results written to %s", args.output)
    else:
        print(output_json)

    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()
