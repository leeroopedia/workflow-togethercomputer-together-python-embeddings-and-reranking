"""Tests for the configuration loading module."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config


def test_load_default_config():
    config = load_config()
    assert "client" in config
    assert "embeddings" in config
    assert "reranking" in config
    assert "preprocessing" in config


def test_load_config_embeddings_model():
    config = load_config()
    assert config["embeddings"]["model"] == "togethercomputer/m2-bert-80M-8k-retrieval"


def test_load_config_reranking_model():
    config = load_config()
    assert config["reranking"]["model"] == "Salesforce/Llama-Rank-V1"


def test_load_config_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.yaml")
