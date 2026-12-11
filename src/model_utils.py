"""Shared fitting, inference, and persistence for review representations."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Tuple, Union

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

try:
    from .nlp_utils import word_tokenize
except ImportError:  # Support running src/gui.py directly.
    from nlp_utils import word_tokenize


default_vector_size = 100
default_epochs = 40
default_random_state = 42
max_tokens = 256


# Convert review inputs to a list of strings.
def as_review_list(reviews: Iterable[object]) -> List[str]:
    if isinstance(reviews, str):
        return [reviews]
    return ["" if review is None else str(review) for review in reviews]


# Tokenize and lowercase one review.
def _tokens(review: object) -> List[str]:
    return [token.casefold() for token in word_tokenize(review) if token.strip()]


# Import the Doc2Vec types when they are needed.
def _doc2vec_types():
    from gensim.models.doc2vec import Doc2Vec, TaggedDocument
    return Doc2Vec, TaggedDocument


# Train Doc2Vec on the supplied reviews.
def train_doc2vec(
    training_reviews: Iterable[object], vector_size: int = default_vector_size,
    epochs: int = default_epochs, random_state: int = default_random_state,
    window: int = 5, min_count: int = 2, workers: int = 1,
):
    Doc2Vec, TaggedDocument = _doc2vec_types()
    review_list = as_review_list(training_reviews)
    documents = [
        TaggedDocument(words=_tokens(review), tags=[f"TRAIN_{index}"])
        for index, review in enumerate(review_list)
    ]
    model = Doc2Vec(
        vector_size=vector_size, window=window, min_count=min_count, workers=workers,
        epochs=epochs, seed=random_state, dm=1,
    )
    model.build_vocab(documents)
    model.train(documents, total_examples=model.corpus_count, epochs=model.epochs)
    model.hotel_review_training_count = len(review_list)
    model.hotel_review_training_tag_prefix = "TRAIN_"
    model.hotel_review_inference_epochs = max(20, epochs)
    model.hotel_review_inference_seed = random_state
    return model


# Infer a Doc2Vec vector for one review.
def infer_review_vector(model: object, review: object) -> np.ndarray:
    tokens = _tokens(review)
    if not tokens:
        return np.zeros(model.vector_size, dtype=float)
    model.random.seed(int(getattr(model, "hotel_review_inference_seed", default_random_state)))
    epochs = int(getattr(model, "hotel_review_inference_epochs", default_epochs))
    return np.asarray(model.infer_vector(tokens, epochs=epochs), dtype=float)


# Get stored training vectors or infer new review vectors.
def get_doc2vec_vectors(
    reviews: Iterable[object], *, model: object, training: bool = False,
) -> np.ndarray:
    review_list = as_review_list(reviews)
    if not review_list:
        return np.empty((0, model.vector_size), dtype=float)
    if training:
        prefix = str(getattr(model, "hotel_review_training_tag_prefix", "TRAIN_"))
        return np.vstack([
            np.asarray(model.dv[f"{prefix}{index}"], dtype=float)
            for index in range(len(review_list))
        ])
    return np.vstack([infer_review_vector(model, review) for review in review_list])


# Save a fitted Doc2Vec model.
def save_doc2vec(model: object, path: Union[str, Path]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(destination))


# Load a saved Doc2Vec model.
def load_doc2vec(path: Union[str, Path]):
    Doc2Vec, _ = _doc2vec_types()
    source = Path(path)
    return Doc2Vec.load(str(source))


# Load and cache a tokenizer and transformer model.
@lru_cache(maxsize=4)
def _load_transformer(task: str, model_name: str, revision: str = None):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    kwargs = {"revision": revision} if revision is not None else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    model_class = AutoModel if task == "embeddings" else AutoModelForSequenceClassification
    model = model_class.from_pretrained(model_name, **kwargs)
    model.eval()
    return tokenizer, model


# Run transformer inference in batches.
def _transformer_batches(
    reviews: Iterable[object], task: str, model_name: str,
    revision: str = None, batch_size: int = 16,
):
    import torch

    review_list = as_review_list(reviews)
    tokenizer, model = _load_transformer(task, model_name, revision)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with torch.inference_mode():
        for start in range(0, len(review_list), batch_size):
            tokens = tokenizer(
                review_list[start:start + batch_size], padding=True, truncation=True,
                max_length=max_tokens, return_tensors="pt",
            )
            yield model(**tokens), tokens, model
    if not review_list:
        yield None, None, model


# Mean pool frozen BERT token states into review vectors.
def get_bert_vectors(
    reviews: Iterable[object], *, model_name: str, batch_size: int = 16,
) -> np.ndarray:
    """Mean-pool non-padding token states from a frozen encoder."""
    vectors = []
    width = None
    for output, tokens, model in _transformer_batches(
        reviews, "embeddings", model_name, batch_size=batch_size
    ):
        width = model.config.hidden_size
        if output is None:
            continue
        hidden = output.last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        vectors.append(pooled.numpy())
    return np.vstack(vectors) if vectors else np.empty((0, width))


# Return positive minus negative DistilBERT logit scores.
def get_distilbert_scores(
    reviews: Iterable[object], *, model_name: str, revision: str,
    batch_size: int = 16,
) -> np.ndarray:
    """Return positive-minus-negative logit margins."""
    scores = []
    for output, _, model in _transformer_batches(
        reviews, "classification", model_name, revision, batch_size
    ):
        labels = {label.lower(): int(index) for index, label in model.config.id2label.items()}
        if output is not None:
            logits = output.logits
            margins = logits[:, labels["positive"]] - logits[:, labels["negative"]]
            scores.extend(margins.tolist())
    return np.asarray(scores, dtype=float).reshape(-1, 1)


class ScoreThreshold:
    """Binary classifier for a one-column score matrix."""

    # Store the decision threshold for one score column.
    def __init__(self, threshold: float):
        self.threshold = float(threshold)
        self.n_features_in_ = 1

    # Classify scores using the stored threshold.
    def predict(self, scores: object) -> np.ndarray:
        matrix = np.asarray(scores, dtype=float)
        return (matrix[:, 0] > self.threshold).astype(int)


# Old joblib bundles refer to the former class name.
DistilBertThreshold = ScoreThreshold


# Choose a score threshold using validation accuracy.
def select_threshold(scores: object, labels: Iterable[int]) -> Tuple[ScoreThreshold, dict]:
    matrix = np.asarray(scores, dtype=float)
    y = np.asarray(list(labels), dtype=int)
    # Include a threshold below every score so the all-positive rule is considered.
    candidates = np.r_[np.nextafter(matrix[:, 0].min(), -np.inf), np.unique(matrix[:, 0])]
    best = max(
        (ScoreThreshold(value) for value in candidates),
        key=lambda estimator: accuracy_score(y, estimator.predict(matrix)),
    )
    predictions = best.predict(matrix)
    return best, {
        "best_params": {"threshold": best.threshold},
        "validation_metrics": {
            "accuracy": float(accuracy_score(y, predictions)),
            "f1": float(f1_score(y, predictions, zero_division=0)),
        },
    }
