"""Text preprocessing and normalization utilities."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import nltk
import spacy
from loguru import logger
from nltk.corpus import stopwords

# Download required NLTK data on import
for _pkg in ("punkt", "stopwords", "wordnet"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if _pkg == "punkt" else f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)


@dataclass
class PreprocessorConfig:
    lowercase: bool = True
    remove_urls: bool = True
    remove_emails: bool = True
    remove_html: bool = True
    normalize_unicode: bool = True
    remove_extra_whitespace: bool = True
    expand_contractions: bool = True
    remove_stopwords: bool = False          # off by default; BERT handles context
    min_token_length: int = 1
    language: str = "en"
    spacy_model: str = "en_core_web_sm"
    extra_stopwords: list[str] = field(default_factory=list)

    # Regex shortcut references built on first use
    _url_re: re.Pattern = field(init=False, repr=False, default=None)  # type: ignore[assignment]
    _email_re: re.Pattern = field(init=False, repr=False, default=None)  # type: ignore[assignment]
    _html_re: re.Pattern = field(init=False, repr=False, default=None)  # type: ignore[assignment]
    _ws_re: re.Pattern = field(init=False, repr=False, default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._url_re = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
        self._email_re = re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.IGNORECASE)
        self._html_re = re.compile(r"<[^>]+>")
        self._ws_re = re.compile(r"\s+")


# Common English contractions
_CONTRACTIONS: dict[str, str] = {
    "n't": " not", "'re": " are", "'s": " is", "'d": " would",
    "'ll": " will", "'t": " not", "'ve": " have", "'m": " am",
    "can't": "cannot", "won't": "will not",
}


class TextPreprocessor:
    """Configurable text preprocessor with optional spaCy lemmatisation."""

    def __init__(self, config: Optional[PreprocessorConfig] = None) -> None:
        self.cfg = config or PreprocessorConfig()
        self._nlp: Optional[spacy.language.Language] = None
        self._stopwords: set[str] = set(
            stopwords.words(self.cfg.language)
        ) | set(self.cfg.extra_stopwords)

    @property
    def nlp(self) -> spacy.language.Language:
        if self._nlp is None:
            logger.info(f"Loading spaCy model: {self.cfg.spacy_model}")
            self._nlp = spacy.load(self.cfg.spacy_model, disable=["parser", "ner"])
        return self._nlp

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clean(self, text: str) -> str:
        """Full preprocessing pipeline."""
        text = self._normalize_unicode(text)
        text = self._remove_html(text)
        text = self._remove_urls(text)
        text = self._remove_emails(text)
        text = self._expand_contractions(text)
        if self.cfg.lowercase:
            text = text.lower()
        text = self._remove_extra_whitespace(text)
        return text.strip()

    def tokenize(self, text: str, lemmatize: bool = False) -> list[str]:
        """Tokenize (and optionally lemmatize) cleaned text via spaCy."""
        doc = self.nlp(text)
        tokens: list[str] = []
        for tok in doc:
            if tok.is_punct or tok.is_space:
                continue
            if len(tok.text) < self.cfg.min_token_length:
                continue
            if self.cfg.remove_stopwords and tok.lower_ in self._stopwords:
                continue
            tokens.append(tok.lemma_ if lemmatize else tok.text)
        return tokens

    def batch_clean(self, texts: list[str]) -> list[str]:
        return [self.clean(t) for t in texts]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _normalize_unicode(self, text: str) -> str:
        if not self.cfg.normalize_unicode:
            return text
        return unicodedata.normalize("NFKC", text)

    def _remove_html(self, text: str) -> str:
        if not self.cfg.remove_html:
            return text
        return self.cfg._html_re.sub(" ", text)

    def _remove_urls(self, text: str) -> str:
        if not self.cfg.remove_urls:
            return text
        return self.cfg._url_re.sub(" ", text)

    def _remove_emails(self, text: str) -> str:
        if not self.cfg.remove_emails:
            return text
        return self.cfg._email_re.sub(" ", text)

    def _expand_contractions(self, text: str) -> str:
        if not self.cfg.expand_contractions:
            return text
        for contraction, expansion in _CONTRACTIONS.items():
            text = text.replace(contraction, expansion)
        return text

    def _remove_extra_whitespace(self, text: str) -> str:
        if not self.cfg.remove_extra_whitespace:
            return text
        return self.cfg._ws_re.sub(" ", text)


@lru_cache(maxsize=1)
def get_default_preprocessor() -> TextPreprocessor:
    """Singleton preprocessor for use across the codebase."""
    return TextPreprocessor()
