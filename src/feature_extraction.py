from __future__ import annotations

from functools import lru_cache
import re
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

try:
    from spellchecker import SpellChecker
except ImportError:
    SpellChecker = None

try:
    from .nlp_utils import get_vader_analyzer, pos_tag, sentence_tokenize, word_tokenize
except ImportError:
    from nlp_utils import get_vader_analyzer, pos_tag, sentence_tokenize, word_tokenize


basic_feature_names: Tuple[str, ...] = (
    "average_word_length", "average_sentence_length", "word_count", "verb_count",
    "adjective_count", "passive_voice_count", "sentence_count", "content_word_diversity",
    "typo_count", "typo_ratio",
)

additional_feature_names: Tuple[str, ...] = (
    "negation_count", "first_person_pronoun_ratio", "adverb_count",
    "exclamation_mark_count", "sentiment_lexicon_score",
)

all_feature_names: Tuple[str, ...] = basic_feature_names + additional_feature_names

_word_re = re.compile(r"^[A-Za-z]+(?:['’][A-Za-z]+)?$")
_passive_auxiliaries = {"am", "are", "be", "been", "being", "is", "was", "were"}
_negations = {
    "ain't", "barely", "cannot", "can't", "didn't", "doesn't", "don't", "hardly",
    "isn't", "neither", "never", "no", "nobody", "none", "nor", "not", "nothing", "nowhere",
    "n't", "shouldn't", "wasn't", "weren't", "without", "wouldn't",
}
_first_person_pronouns = {
    "i", "i'm", "i've", "i'll", "i'd", "me", "my", "mine", "myself", "we", "we're",
    "we've", "we'll", "we'd", "us", "our", "ours", "ourselves",
}
_fallback_positive = {
    "amazing", "beautiful", "clean", "comfortable", "excellent", "fantastic", "friendly",
    "good", "great", "love", "nice", "perfect", "recommend", "wonderful",
}
_fallback_negative = {
    "awful", "bad", "dirty", "disappointing", "hate", "horrible", "poor", "rude", "terrible",
    "uncomfortable", "worst",
}


# Convert a review value to text, using empty text for None.
def _as_text(review: object) -> str:
    return "" if review is None else str(review)


# Check whether a token contains a word.
def _is_word(token: str) -> bool:
    return bool(_word_re.match(token))


# Keep word tokens from a review.
def _review_words(text: str) -> List[str]:
    return [token for token in word_tokenize(text) if _is_word(token)]


# Create and cache the optional spelling checker.
@lru_cache(maxsize=1)
def _get_spellchecker():
    if SpellChecker is None:
        return None
    return SpellChecker()


# Check whether the spelling checker flags a word.
@lru_cache(maxsize=100_000)
def _is_typo(word: str) -> bool:
    checker = _get_spellchecker()
    if checker is None or len(word) <= 1:
        return False
    try:
        return word.casefold() in checker.unknown([word.casefold()])
    except (AttributeError, TypeError):
        return False


# Count auxiliary verbs followed by past participles.
def _count_passive_voice(tagged_words: Sequence[Tuple[str, str]]) -> int:
    count = 0
    for index, (word, _tag) in enumerate(tagged_words):
        if word.casefold() not in _passive_auxiliaries:
            continue
        look_ahead = index + 1
        while look_ahead < len(tagged_words) and look_ahead <= index + 3:
            next_word, next_tag = tagged_words[look_ahead]
            if next_tag.startswith("RB") or next_word.casefold() in _negations:
                look_ahead += 1
                continue
            if next_tag == "VBN":
                count += 1
            break
    return count


# Score sentiment with VADER or the fallback word lists.
def _sentiment_lexicon_score(text: str, words: Sequence[str]) -> float:
    analyzer = get_vader_analyzer()
    if analyzer is not None:
        return float(analyzer.polarity_scores(text)["compound"])

    lower_words = [word.casefold() for word in words]
    positive = sum(word in _fallback_positive for word in lower_words)
    negative = sum(word in _fallback_negative for word in lower_words)
    return float((positive - negative) / max(len(lower_words), 1))


# Gather text, words, sentences, and part of speech tags.
def _analyze_review(review: object) -> Dict[str, object]:
    text = _as_text(review)
    words = _review_words(text)
    sentences = sentence_tokenize(text)
    tagged_words = pos_tag(words)
    return {
        "text": text, "words": words, "sentences": sentences,
        "tagged_words": tagged_words,
    }


# Calculate the ten basic linguistic features.
def _basic_from_analysis(analysis: Mapping[str, object]) -> np.ndarray:
    words = list(analysis["words"])
    sentences = list(analysis["sentences"])
    tagged_words = list(analysis["tagged_words"])
    word_count = len(words)

    average_word_length = (
        float(sum(len(word) for word in words) / word_count) if word_count else 0.0
    )
    sentence_count = len(sentences)
    if sentence_count:
        words_per_sentence = [len(_review_words(sentence)) for sentence in sentences]
        average_sentence_length = float(sum(words_per_sentence) / sentence_count)
    else:
        average_sentence_length = 0.0

    verb_count = sum(tag.startswith("VB") for _word, tag in tagged_words)
    adjective_count = sum(tag.startswith("JJ") for _word, tag in tagged_words)
    passive_voice_count = _count_passive_voice(tagged_words)
    content_words = [
        word.casefold()
        for word, tag in tagged_words
        if tag.startswith(("NN", "VB", "JJ", "RB"))
    ]
    content_word_diversity = (
        float(len(set(content_words)) / len(content_words)) if content_words else 0.0
    )
    typo_count = sum(_is_typo(word) for word in words)
    typo_ratio = float(typo_count / word_count) if word_count else 0.0

    return np.asarray(
        [
            average_word_length, average_sentence_length, float(word_count), float(verb_count),
            float(adjective_count), float(passive_voice_count), float(sentence_count),
            content_word_diversity, float(typo_count), typo_ratio,
        ],
        dtype=float,
    )


# Calculate the five additional linguistic features.
def _additional_from_analysis(analysis: Mapping[str, object]) -> np.ndarray:
    text = str(analysis["text"])
    words = list(analysis["words"])
    tagged_words = list(analysis["tagged_words"])
    lower_words = [word.casefold() for word in words]
    word_count = len(words)

    negation_count = sum(word in _negations for word in lower_words)
    first_person_count = sum(word in _first_person_pronouns for word in lower_words)
    first_person_ratio = float(first_person_count / word_count) if word_count else 0.0
    adverb_count = sum(tag.startswith("RB") for _word, tag in tagged_words)
    sentiment_score = _sentiment_lexicon_score(text, words)

    return np.asarray(
        [
            float(negation_count), first_person_ratio, float(adverb_count),
            float(text.count("!")), sentiment_score,
        ],
        dtype=float,
    )


# Extract the basic feature vector for one review.
def extract_basic_features(review: object) -> np.ndarray:
    return _basic_from_analysis(_analyze_review(review))


# Extract the additional feature vector for one review.
def extract_additional_features(review: object) -> np.ndarray:
    return _additional_from_analysis(_analyze_review(review))


# Combine all linguistic features for one review.
def extract_all_features(review: object) -> np.ndarray:
    analysis = _analyze_review(review)
    return np.concatenate((_basic_from_analysis(analysis), _additional_from_analysis(analysis)))


# Treat one review string as a single item.
def _review_list(reviews: Iterable[object]) -> List[object]:
    if isinstance(reviews, str):
        return [reviews]
    return list(reviews)


# Build basic, additional, and combined review matrices.
def build_feature_matrices(reviews: Iterable[object]) -> Dict[str, np.ndarray]:
    review_list = _review_list(reviews)
    if not review_list:
        all_features = np.empty((0, len(all_feature_names)), dtype=float)
    else:
        all_features = np.vstack([extract_all_features(review) for review in review_list])
    return {
        "basic": all_features[:, : len(basic_feature_names)],
        "additional": all_features[:, len(basic_feature_names) :],
        "all_linguistic": all_features,
    }

