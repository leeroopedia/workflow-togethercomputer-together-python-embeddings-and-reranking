#!/usr/bin/env python3
"""
Generate text embeddings using Together AI.

Reads texts from stdin (one per line), a file, or inline arguments
and outputs embedding vectors as JSON.

Usage:
    python scripts/run_embeddings.py --texts "Hello world" "Goodbye world"
    python scripts/run_embeddings.py --input texts.txt --output embeddings.json
    echo "Hello world" | python scripts/run_embeddings.py --model togethercomputer/m2-bert-80M-8k-retrieval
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
        "--texts",
        nargs="+",
        help="Texts to embed (inline).",
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Path to a text file with one text per line.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write JSON output. Prints to stdout if omitted.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Embedding model name (overrides config).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Maximum texts per API request.",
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
    client_config = config.get("client", {})
    preprocess_config = config.get("preprocessing", {})

    # Resolve texts
    texts = []
    if args.texts:
        texts = args.texts
    elif args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            logger.error("Input file not found: %s", input_path)
            sys.exit(1)
        texts = input_path.read_text().strip().splitlines()
    elif not sys.stdin.isatty():
        texts = sys.stdin.read().strip().splitlines()
    else:
        parser.print_help()
        sys.exit(1)

    if not texts:
        logger.error("No input texts provided")
        sys.exit(1)

    # Preprocess
    texts = preprocess_texts(texts, **preprocess_config)

    # Create client
    api_key = args.api_key or client_config.get("api_key")
    client = create_client(
        api_key=api_key,
        base_url=client_config.get("base_url"),
        timeout=client_config.get("timeout"),
        max_retries=client_config.get("max_retries"),
    )

    # Generate embeddings
    model = args.model or emb_config.get("model", "togethercomputer/m2-bert-80M-8k-retrieval")
    batch_size = args.batch_size or emb_config.get("batch_size")

    logger.info("Starting embedding generation...")
    response = generate_embeddings(client, texts, model=model, batch_size=batch_size)

    # Format output
    output_data = {
        "model": response.model,
        "num_embeddings": len(response.data) if response.data else 0,
        "embeddings": [
            {
                "index": item.index,
                "vector_dim": len(item.embedding) if item.embedding else 0,
                "embedding": item.embedding,
            }
            for item in (response.data or [])
        ],
    }

    output_json = json.dumps(output_data, indent=2)

    if args.output:
        Path(args.output).write_text(output_json)
        logger.info("Embeddings written to %s", args.output)
    else:
        print(output_json)

    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()
