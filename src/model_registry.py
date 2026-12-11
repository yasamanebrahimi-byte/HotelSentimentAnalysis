"""Model catalog and the single entry point for representation operations.

To add a representation, register a ModelSpec with an encoder (and optionally
fit/save/load functions). Training and GUI inference both use this catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Union

import numpy as np

try:
    from . import model_utils
except ImportError:  # Support running src/gui.py directly.
    import model_utils


default_bert_model = "google/bert_uncased_L-2_H-128_A-2"
distilbert_model_name = "krimits/distilbert-hotel-reviews"
distilbert_revision = "7306aebcaaebc00d579f5d0a91001ae376f18158"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    feature_set: str
    display_name: str
    encode: Callable[..., np.ndarray]
    fit: Optional[Callable[..., object]] = None
    save: Optional[Callable[[object, Union[str, Path]], None]] = None
    load: Optional[Callable[[Union[str, Path]], object]] = None
    model_name: Optional[str] = None
    revision: Optional[str] = None
    feature_prefix: Optional[str] = None
    score_name: Optional[str] = None
    select: Optional[Callable[..., object]] = None
    classifier: Optional[str] = None
    artifact_id: Optional[str] = None


model_registry: Dict[str, ModelSpec] = {}


# Add a representation to the model catalog.
def register_model(spec: ModelSpec) -> None:
    model_registry[spec.name] = spec


# Look up a registered model by name.
def get_model(name: str) -> ModelSpec:
    return model_registry[name]


# Find the model that produces a feature set.
def get_model_for_feature_set(feature_set: str) -> Optional[ModelSpec]:
    return next(
        (spec for spec in model_registry.values() if spec.feature_set == feature_set),
        None,
    )


# Encode reviews with a registered model.
def encode_model(name: str, reviews: Iterable[object], **kwargs) -> np.ndarray:
    spec = get_model(name)
    if spec.model_name is not None:
        kwargs.setdefault("model_name", spec.model_name)
    if spec.revision is not None:
        kwargs.setdefault("revision", spec.revision)
    return spec.encode(reviews, **kwargs)


# Fit a registered model on reviews.
def fit_model(name: str, reviews: Iterable[object], **kwargs) -> object:
    spec = get_model(name)
    return spec.fit(reviews, **kwargs)


# Save a fitted representation through its registered handler.
def save_model(name: str, model: object, path: Union[str, Path]) -> None:
    spec = get_model(name)
    spec.save(model, path)


# Load a fitted representation through its registered handler.
def load_model(name: str, path: Union[str, Path]) -> object:
    spec = get_model(name)
    return spec.load(path)


register_model(ModelSpec(
    name="doc2vec", feature_set="doc2vec", display_name="Doc2Vec vectors",
    encode=model_utils.get_doc2vec_vectors, fit=model_utils.train_doc2vec,
    save=model_utils.save_doc2vec, load=model_utils.load_doc2vec,
))
register_model(ModelSpec(
    name="bert", feature_set="bert", display_name="Frozen BERT embeddings",
    encode=model_utils.get_bert_vectors, model_name=default_bert_model,
    feature_prefix="bert",
))
register_model(ModelSpec(
    name="distilbert", feature_set="distilbert_score",
    display_name="Pretrained hotel-review DistilBERT",
    encode=model_utils.get_distilbert_scores,
    model_name=distilbert_model_name, revision=distilbert_revision,
    score_name="distilbert_logit_margin", select=model_utils.select_threshold,
    classifier="pretrained_distilbert", artifact_id="pretrained_distilbert__hotel_reviews",
))
