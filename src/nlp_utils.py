from __future__ import annotations

from functools import lru_cache
import re
from typing import Dict, List, Sequence, Tuple

import nltk
from nltk.tokenize import wordpunct_tokenize


nltk_resources: Tuple[Tuple[str, str], ...] = (
    ("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
    ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
    ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ("vader_lexicon", "sentiment/vader_lexicon.zip"),
)

_fallback_sentence_re = re.compile(r"(?<=[.!?])\s+|\n+")


# Check for required NLTK data and optionally download it.
def ensure_nltk_resources(download: bool = False) -> Dict[str, bool]:
    status: Dict[str, bool] = {}
    for package_name, resource_path in nltk_resources:
        try:
            nltk.data.find(resource_path)
            status[package_name] = True
            continue
        except LookupError:
            pass

        if download:
            nltk.download(package_name, quiet=True)

        try:
            nltk.data.find(resource_path)
            status[package_name] = True
        except LookupError:
            status[package_name] = False
    return status


# Split text into sentences with a fallback tokenizer.
def sentence_tokenize(text: object) -> List[str]:
    normalized = "" if text is None else str(text).strip()
    if not normalized:
        return []
    try:
        return [sentence for sentence in nltk.sent_tokenize(normalized) if sentence.strip()]
    except LookupError:
        return [part for part in _fallback_sentence_re.split(normalized) if part.strip()]


# Split text into words with a fallback tokenizer.
def word_tokenize(text: object) -> List[str]:
    normalized = "" if text is None else str(text).strip()
    if not normalized:
        return []
    try:
        return nltk.word_tokenize(normalized)
    except LookupError:
        return wordpunct_tokenize(normalized)


# Tag tokens with part of speech labels, using a fallback if needed.
def pos_tag(tokens: Sequence[str]) -> List[Tuple[str, str]]:
    token_list = list(tokens)
    if not token_list:
        return []
    try:
        return nltk.pos_tag(token_list)
    except LookupError:
        return [(token, _heuristic_pos_tag(token)) for token in token_list]


# Guess a part of speech from simple word endings.
def _heuristic_pos_tag(token: str) -> str:
    lower = token.casefold()
    if lower in {
        "am", "are", "be", "been", "being", "did", "do", "does", "had", "has", "have", "is",
        "was", "were",
    } or lower.endswith(("ed", "ing", "ize", "ise")):
        return "VB"
    if lower.endswith("ly") or lower in {"not", "never", "very", "too"}:
        return "RB"
    if lower.endswith(("able", "al", "ful", "ic", "ive", "less", "ous")):
        return "JJ"
    return "NN"


# Create and cache VADER when its lexicon is available.
@lru_cache(maxsize=1)
def get_vader_analyzer():
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer

        return SentimentIntensityAnalyzer()
    except LookupError:
        return None

