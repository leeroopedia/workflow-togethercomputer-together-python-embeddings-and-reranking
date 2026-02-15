"""Tests for the text preprocessing module."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import preprocess_texts


def test_replace_newlines():
    result = preprocess_texts(["hello\nworld", "foo\r\nbar"])
    assert result == ["hello world", "foo  bar"]


def test_strip_whitespace():
    result = preprocess_texts(["  hello  ", "\tworld\t"])
    assert result == ["hello", "world"]


def test_remove_empty():
    result = preprocess_texts(["hello", "", "  ", "world"])
    assert result == ["hello", "world"]


def test_no_remove_empty():
    result = preprocess_texts(["hello", "", "world"], remove_empty=False)
    assert result == ["hello", "", "world"]


def test_no_replace_newlines():
    result = preprocess_texts(["hello\nworld"], replace_newlines=False)
    assert result == ["hello\nworld"]


def test_empty_input():
    result = preprocess_texts([])
    assert result == []
