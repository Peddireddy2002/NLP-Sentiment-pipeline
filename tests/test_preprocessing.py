"""Unit tests for text preprocessing."""

from __future__ import annotations

import pytest

from src.data.preprocessing import PreprocessorConfig, TextPreprocessor


@pytest.fixture
def preprocessor() -> TextPreprocessor:
    return TextPreprocessor(PreprocessorConfig(remove_stopwords=False))


class TestClean:
    def test_lowercase(self, preprocessor: TextPreprocessor) -> None:
        assert preprocessor.clean("Hello WORLD") == "hello world"

    def test_removes_urls(self, preprocessor: TextPreprocessor) -> None:
        result = preprocessor.clean("Visit https://example.com for info")
        assert "https" not in result
        assert "example.com" not in result

    def test_removes_html(self, preprocessor: TextPreprocessor) -> None:
        result = preprocessor.clean("<b>Bold</b> text")
        assert "<b>" not in result
        assert "bold text" in result

    def test_removes_emails(self, preprocessor: TextPreprocessor) -> None:
        result = preprocessor.clean("Email me at user@domain.com please")
        assert "user@domain.com" not in result

    def test_expands_contractions(self, preprocessor: TextPreprocessor) -> None:
        result = preprocessor.clean("I can't do this")
        assert "cannot" in result

    def test_strips_extra_whitespace(self, preprocessor: TextPreprocessor) -> None:
        result = preprocessor.clean("too   many    spaces")
        assert "  " not in result

    def test_empty_string(self, preprocessor: TextPreprocessor) -> None:
        assert preprocessor.clean("") == ""

    def test_unicode_normalisation(self, preprocessor: TextPreprocessor) -> None:
        # Composed vs decomposed 'é'
        import unicodedata
        composed = "caf\u00e9"
        decomposed = "cafe\u0301"
        p = preprocessor.clean(composed)
        q = preprocessor.clean(decomposed)
        assert p == q

    def test_batch_clean(self, preprocessor: TextPreprocessor) -> None:
        texts = ["Hello World", "UPPER CASE"]
        results = preprocessor.batch_clean(texts)
        assert all(t == t.lower() for t in results)
        assert len(results) == 2


class TestConfig:
    def test_no_lowercase(self) -> None:
        p = TextPreprocessor(PreprocessorConfig(lowercase=False))
        assert p.clean("UPPER") == "UPPER"

    def test_keep_urls(self) -> None:
        p = TextPreprocessor(PreprocessorConfig(remove_urls=False))
        result = p.clean("See https://example.com")
        assert "example.com" in result
