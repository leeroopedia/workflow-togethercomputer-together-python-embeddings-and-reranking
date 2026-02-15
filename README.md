# Together AI Embeddings & Reranking

> Generate text embeddings and rerank documents for RAG pipelines using Together AI's Python SDK.

## Overview

### What is this?

This workflow provides a complete retrieval pipeline built on Together AI's embedding and reranking APIs. It converts text into dense vector representations for semantic search, then refines retrieval results using a cross-encoder model that scores documents against a query. These two capabilities form the retrieval backbone of Retrieval-Augmented Generation (RAG) systems.

### Why use this?

Building a semantic search or RAG pipeline requires both a fast initial retrieval stage (embeddings + vector similarity) and a precise refinement stage (reranking). Without this workflow, you would need to:

- Manage embedding model hosting and inference infrastructure yourself
- Implement cross-encoder reranking from scratch or integrate separate services
- Handle batching, preprocessing, and result integration manually

This workflow wraps Together AI's hosted models behind a clean Python interface, so you can focus on your application logic.

### When to use this?

Use this workflow when you need to:

- Build a semantic search system that understands meaning, not just keywords
- Implement the retrieval component of a RAG pipeline
- Rerank candidate documents from BM25 or other initial retrieval methods
- Compute text similarity scores for deduplication, clustering, or recommendations

**Example use cases:**
- Question-answering systems that retrieve relevant context before generating answers
- Document search engines with semantic understanding
- Content recommendation based on text similarity
- Two-stage retrieval: fast embedding lookup followed by precise cross-encoder reranking

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Together AI API key](https://api.together.xyz/)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-togethercomputer-together-python-embeddings-and-reranking.git
cd workflow-togethercomputer-together-python-embeddings-and-reranking
pip install -r requirements.txt
```

### Set your API key

```bash
export TOGETHER_API_KEY="your-api-key-here"
```

### Basic Usage

**Generate embeddings:**
```bash
python scripts/run_embeddings.py --texts "Hello world" "Machine learning is powerful"
```

**Rerank documents:**
```bash
python scripts/run_reranking.py \
    --query "What is deep learning?" \
    --documents "Deep learning uses neural networks" "Python is a language" "AI transforms industries"
```

**Run the full pipeline (embed → similarity → rerank):**
```bash
python scripts/run_pipeline.py \
    --query "How do neural networks learn?" \
    --documents "Neural nets learn from data" "Docker is a container tool" "Backpropagation trains networks"
```

---

## Project Structure

```
workflow-togethercomputer-together-python-embeddings-and-reranking/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default model and pipeline settings
├── src/
│   ├── __init__.py
│   ├── client/                   # Together AI client initialization
│   │   ├── __init__.py
│   │   └── together_client.py
│   ├── preprocessing/            # Text cleaning before embedding/reranking
│   │   ├── __init__.py
│   │   └── text_cleaner.py
│   ├── embeddings/               # Embedding generation via Together API
│   │   ├── __init__.py
│   │   └── generator.py
│   ├── reranking/                # Document reranking via Together API
│   │   ├── __init__.py
│   │   └── reranker.py
│   ├── integration/              # Result mapping, filtering, similarity
│   │   ├── __init__.py
│   │   └── result_mapper.py
│   └── utils/                    # Config loading utilities
│       ├── __init__.py
│       └── config.py
├── scripts/                      # CLI entry points
│   ├── run_embeddings.py         # Generate embeddings
│   ├── run_reranking.py          # Rerank documents
│   └── run_pipeline.py           # Full embed → similarity → rerank pipeline
├── examples/                     # Runnable examples
│   ├── basic_embeddings.py
│   ├── basic_reranking.py
│   └── rag_pipeline.py
└── tests/                        # Unit tests
    ├── __init__.py
    ├── test_preprocessing.py
    ├── test_integration.py
    └── test_config.py
```

**Why this structure?** This is an inference/retrieval workflow, so the code is organized by pipeline stage: preprocessing → embeddings → reranking → integration. Each stage is a separate module with a clear responsibility. Scripts provide CLI entry points, while the `src/` modules can also be imported directly in your own code.

---

## Configuration

All settings are managed via `config/default.yaml`. Override values with CLI flags or by passing a custom config file (`--config path/to/config.yaml`).

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `client.api_key` | Together API key (prefer env var) | `null` (uses `TOGETHER_API_KEY`) |
| `client.timeout` | Request timeout in seconds | `60.0` |
| `client.max_retries` | Max retry attempts | `3` |
| `embeddings.model` | Embedding model name | `togethercomputer/m2-bert-80M-8k-retrieval` |
| `embeddings.batch_size` | Max texts per embedding request | `64` |
| `reranking.model` | Reranking model name | `Salesforce/Llama-Rank-V1` |
| `reranking.top_n` | Number of top results to return | `5` |
| `reranking.return_documents` | Include document text in response | `true` |
| `reranking.relevance_threshold` | Min score to include in results | `0.0` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps, matching the Together AI SDK's retrieval capabilities:

**1. Client Initialization**
A single `Together` client provides access to both the `.embeddings` and `.rerank` resources:

```python
from together import Together
client = Together()  # Uses TOGETHER_API_KEY env var
```

**2. Text Preprocessing**
Clean texts before sending to the API — replace newlines, strip whitespace, remove empties:

```python
from src.preprocessing import preprocess_texts
cleaned = preprocess_texts(["Hello\nworld", "  test  ", ""])
# Result: ["Hello world", "test"]
```

**3. Embedding Generation**
Convert texts to dense vectors for similarity search:

```python
from src.embeddings import generate_embeddings
response = generate_embeddings(client, ["text one", "text two"])
vectors = [item.embedding for item in response.data]
```

**4. Document Reranking**
Score candidate documents against a query using a cross-encoder:

```python
from src.reranking import rerank_documents
response = rerank_documents(
    client,
    query="What is Python?",
    documents=["Python is a language", "Java is a language"],
    top_n=1,
    return_documents=True,
)
```

**5. Result Integration**
Map reranked results back to original documents and filter by score:

```python
from src.integration import filter_by_relevance, cosine_similarity
results = filter_by_relevance(response, documents, threshold=0.5)
```

### Advanced Options

**Batched embeddings** for large corpora:
```bash
python scripts/run_embeddings.py --input large_corpus.txt --batch-size 32 --output embeddings.json
```

**Custom models:**
```bash
python scripts/run_reranking.py --query "..." --documents "..." --model "Salesforce/Llama-Rank-V1"
```

**Two-stage retrieval with similarity cutoff:**
```bash
python scripts/run_pipeline.py --query "..." --documents-file corpus.txt \
    --similarity-top-k 10 --top-n 3 --threshold 0.5
```

**Async usage** (in your own code):
```python
from together import AsyncTogether
from src.embeddings import generate_embeddings_async
from src.reranking import rerank_documents_async

client = AsyncTogether()
emb_response = await generate_embeddings_async(client, texts)
rerank_response = await rerank_documents_async(client, query, documents)
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

The project uses type hints throughout. Format with:
```bash
pip install black
black src/ scripts/ tests/
```

---

## References

- [Together AI Python SDK](https://github.com/togethercomputer/together-python)
- [Together AI API Documentation](https://docs.together.ai)
- [Together AI Rerank Overview](https://docs.together.ai/docs/rerank-overview)
- [Together AI Embeddings Guide](https://docs.together.ai/docs/embeddings-overview)

---

## License

MIT
