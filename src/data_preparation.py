from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, Iterable, Tuple, Union

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from .nlp_utils import sentence_tokenize, word_tokenize
except ImportError:
    from nlp_utils import sentence_tokenize, word_tokenize


default_sample_per_class = 3_000
default_random_state = 42

_review_candidates = (
    "review", "reviews", "review_text", "reviewtext", "text", "hotel_review",
)
_rating_candidates = ("rating", "ratings", "star_rating", "stars", "score")


# Normalize a CSV column name for matching.
def _normalized_column_name(column: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(column).casefold()).strip("_")


# Find the review or rating column from common names.
def _find_column(columns: Iterable[object], candidates: Iterable[str], kind: str) -> object:
    column_list = list(columns)
    normalized = {_normalized_column_name(column): column for column in column_list}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]

    for normalized_name, original_name in normalized.items():
        if kind == "review" and "review" in normalized_name:
            return original_name
        if kind == "rating" and ("rating" in normalized_name or "star" in normalized_name):
            return original_name


# Load reviews and ratings, then remove invalid or duplicate rows.
def load_and_clean_data(path: Union[str, Path]) -> pd.DataFrame:
    csv_path = Path(path)
    data = pd.read_csv(csv_path)
    review_column = _find_column(data.columns, _review_candidates, "review")
    rating_column = _find_column(data.columns, _rating_candidates, "rating")

    cleaned = data[[review_column, rating_column]].rename(
        columns={review_column: "review", rating_column: "rating"}
    )
    cleaned = cleaned.dropna(subset=["review", "rating"]).copy()
    cleaned["review"] = cleaned["review"].astype(str).str.strip()
    cleaned = cleaned.loc[cleaned["review"].ne("")].copy()
    cleaned["rating"] = pd.to_numeric(cleaned["rating"], errors="coerce")
    cleaned = cleaned.dropna(subset=["rating"]).copy()

    # Compare reviews without case or repeated whitespace when removing duplicates.
    normalized_reviews = (
        cleaned["review"].str.replace(r"\s+", " ", regex=True).str.casefold()
    )
    cleaned = cleaned.loc[~normalized_reviews.duplicated()].copy()
    return cleaned.reset_index(drop=True)


# Map one and two stars to negative and four and five to positive.
def create_sentiment_labels(df: pd.DataFrame) -> pd.DataFrame:
    labeled = df.copy()
    ratings = pd.to_numeric(labeled["rating"], errors="coerce")
    valid = ratings.isin([1, 2, 4, 5])
    labeled = labeled.loc[valid].copy()
    labeled["rating"] = ratings.loc[valid].astype(int)
    labeled["sentiment"] = (labeled["rating"] >= 4).astype(int)
    return labeled.reset_index(drop=True)


# Sample the same number of reviews from each sentiment class.
def create_balanced_sample(
    df: pd.DataFrame, sample_per_class: int = default_sample_per_class,
    random_state: int = default_random_state,
) -> pd.DataFrame:
    negative = df.loc[df["sentiment"] == 0].sample(n=sample_per_class, random_state=random_state)
    positive = df.loc[df["sentiment"] == 1].sample(n=sample_per_class, random_state=random_state)
    sample = pd.concat([negative, positive], ignore_index=True)
    return sample.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


# Add word and sentence tokens to each review.
def tokenize_reviews(df: pd.DataFrame) -> pd.DataFrame:
    tokenized = df.copy()
    reviews = tokenized["review"].fillna("").astype(str)
    tokenized["word_tokens"] = reviews.map(word_tokenize)
    tokenized["sentence_tokens"] = reviews.map(sentence_tokenize)
    return tokenized


# Split reviews into stratified train, validation, and test sets.
def split_data(
    df: pd.DataFrame, random_state: int = default_random_state
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, remaining = train_test_split(
        df, test_size=0.40, random_state=random_state, stratify=df["sentiment"],
    )
    validation, test = train_test_split(
        remaining, test_size=0.50, random_state=random_state, stratify=remaining["sentiment"],
    )
    return (
        train.reset_index(drop=True), validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


# Count the sentiment labels in each data split.
def split_summary(
    train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame
) -> Dict[str, Dict[str, int]]:
    result: Dict[str, Dict[str, int]] = {}
    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        counts = frame["sentiment"].value_counts()
        result[name] = {
            "total": int(len(frame)), "negative": int(counts.get(0, 0)),
            "positive": int(counts.get(1, 0)),
        }
    return result

