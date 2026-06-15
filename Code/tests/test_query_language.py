from __future__ import annotations

import sys
from pathlib import Path

import pytest


SYSTEM_DIR = Path(__file__).resolve().parents[1] / "system_process"
sys.path.insert(0, str(SYSTEM_DIR))

from build_index import normalize_query  # noqa: E402


class DummyTranslator:
    def translate(self, text: str) -> str:
        assert text == "xe may mau trang"
        return "white motorbike"


def test_english_query_is_used_directly() -> None:
    search_query, metadata = normalize_query("white car", "en")

    assert search_query == "white car"
    assert metadata == {
        "language": "en",
        "original": "white car",
        "translated": "",
        "search_text": "white car",
    }


def test_vietnamese_query_is_translated_before_search() -> None:
    search_query, metadata = normalize_query("xe may mau trang", "vi", DummyTranslator())

    assert search_query == "white motorbike"
    assert metadata == {
        "language": "vi",
        "original": "xe may mau trang",
        "translated": "white motorbike",
        "search_text": "white motorbike",
    }


def test_vietnamese_query_requires_translator() -> None:
    with pytest.raises(ValueError, match="requires a translator"):
        normalize_query("xe may", "vi")
