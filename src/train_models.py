from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple, Union

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .feature_extraction import all_feature_names, basic_feature_names
    from .model_registry import model_registry
except ImportError:
    from feature_extraction import all_feature_names, basic_feature_names
    from model_registry import model_registry


feature_set_order: Tuple[str, ...] = (
    "basic_linguistic", "vader_only", "doc2vec", "bert", "combined",
)
feature_set_display_names: Dict[str, str] = {
    "basic_linguistic": "10 basic linguistic features",
    "vader_only": "VADER compound score only",
    "doc2vec": "Doc2Vec vectors",
    "bert": "Frozen BERT embeddings",
    "combined": "All 15 linguistic features + Doc2Vec",
    "distilbert_score": "Pretrained hotel-review DistilBERT",
}
classifier_order: Tuple[str, ...] = ("logistic_regression",)
classifier_display_names: Dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "pretrained_distilbert": "DistilBERT",
}
for _spec in model_registry.values():
    feature_set_display_names.setdefault(_spec.feature_set, _spec.display_name)
    if _spec.classifier:
        classifier_display_names.setdefault(_spec.classifier, _spec.display_name)
model_bundle_version = 1


# Convert a numeric feature matrix to an array.
def _as_2d_array(matrix: object) -> np.ndarray:
    result = np.asarray(matrix, dtype=float)
    return result


# Name the Doc2Vec vector columns.
def _doc_feature_names(width: int) -> List[str]:
    return [f"doc2vec_{index:03d}" for index in range(width)]


# Assemble each model's feature matrices.
def build_feature_sets(
    train_linguistic: Mapping[str, object], validation_linguistic: Mapping[str, object],
    test_linguistic: Mapping[str, object], train_doc2vec: object, validation_doc2vec: object,
    test_doc2vec: object, train_bert: object = None, validation_bert: object = None,
    test_bert: object = None,
    extra_feature_sets: Mapping[str, Mapping[str, object]] = None,
) -> Dict[str, Dict[str, object]]:
    train_basic = _as_2d_array(train_linguistic["basic"])
    validation_basic = _as_2d_array(validation_linguistic["basic"])
    test_basic = _as_2d_array(test_linguistic["basic"])
    train_all = _as_2d_array(train_linguistic["all_linguistic"])
    validation_all = _as_2d_array(
        validation_linguistic["all_linguistic"]
    )
    test_all = _as_2d_array(test_linguistic["all_linguistic"])
    train_doc = _as_2d_array(train_doc2vec)
    validation_doc = _as_2d_array(validation_doc2vec)
    test_doc = _as_2d_array(test_doc2vec)

    doc_width = train_doc.shape[1]

    vader_index = all_feature_names.index("sentiment_lexicon_score")
    feature_sets = {
        "basic_linguistic": {
            "train": train_basic, "validation": validation_basic, "test": test_basic,
            "feature_names": list(basic_feature_names),
        },
        "vader_only": {
            "train": train_all[:, [vader_index]],
            "validation": validation_all[:, [vader_index]],
            "test": test_all[:, [vader_index]],
            "feature_names": [all_feature_names[vader_index]],
        },
        "doc2vec": {
            "train": train_doc, "validation": validation_doc, "test": test_doc,
            "feature_names": _doc_feature_names(doc_width),
        },
        "combined": {
            "train": np.hstack((train_all, train_doc)),
            "validation": np.hstack((validation_all, validation_doc)),
            "test": np.hstack((test_all, test_doc)),
            "feature_names": list(all_feature_names) + _doc_feature_names(doc_width),
        },
    }
    if any(value is not None for value in (train_bert, validation_bert, test_bert)):
        bert_matrices = [
            _as_2d_array(value)
            for value in (train_bert, validation_bert, test_bert)
        ]
        feature_sets["bert"] = {
            "train": bert_matrices[0], "validation": bert_matrices[1],
            "test": bert_matrices[2],
            "feature_names": [f"bert_{index:03d}" for index in range(bert_matrices[0].shape[1])],
        }
    for name, matrices in (extra_feature_sets or {}).items():
        checked = {
            split: _as_2d_array(matrices[split])
            for split in ("train", "validation", "test")
        }
        feature_names = list(matrices["feature_names"])
        feature_sets[name] = {**checked, "feature_names": feature_names}
    return feature_sets


# Convert training and validation features and labels to arrays.
def _validate_training_inputs(
    X_train: object, y_train: Iterable[int], X_validation: object,
    y_validation: Iterable[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_matrix = _as_2d_array(X_train)
    validation_matrix = _as_2d_array(X_validation)
    train_labels = np.asarray(list(y_train), dtype=int)
    validation_labels = np.asarray(list(y_validation), dtype=int)
    return train_matrix, train_labels, validation_matrix, validation_labels


# Calculate classification metrics on validation labels.
def _validation_metrics(y_true: np.ndarray, predictions: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }


# Choose the best regularization value on validation data.
def _train_linear_classifier(
    classifier_factory: object, X_train: object, y_train: Iterable[int],
    X_validation: object, y_validation: Iterable[int],
    c_values: Sequence[float], random_state: int,
) -> Tuple[Pipeline, Dict[str, object]]:
    train_matrix, train_labels, validation_matrix, validation_labels = _validate_training_inputs(
        X_train, y_train, X_validation, y_validation
    )
    best_model = None
    best_info: Dict[str, object] = {}
    best_f1 = -1.0
    for c_value in c_values:
        candidate = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", classifier_factory(float(c_value), random_state)),
        ])
        candidate.fit(train_matrix, train_labels)
        metrics = _validation_metrics(validation_labels, candidate.predict(validation_matrix))
        if metrics["f1"] > best_f1:
            best_model = candidate
            best_f1 = metrics["f1"]
            best_info = {"best_params": {"C": float(c_value)}, "validation_metrics": metrics}
    return best_model, best_info


# Train and tune a logistic regression classifier.
def train_logistic_regression(
    X_train: object, y_train: Iterable[int], X_validation: object,
    y_validation: Iterable[int],
    c_values: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
    random_state: int = 42,
) -> Tuple[Pipeline, Dict[str, object]]:
    return _train_linear_classifier(
        lambda c, seed: LogisticRegression(
            C=c, max_iter=2_000, random_state=seed, solver="liblinear"
        ), X_train, y_train, X_validation, y_validation, c_values, random_state,
    )


classifier_trainers = {
    "logistic_regression": train_logistic_regression,
}


# Train each classifier for every available feature set.
def train_all_models(
    feature_sets: Mapping[str, Mapping[str, object]], y_train: Iterable[int],
    y_validation: Iterable[int],
    random_state: int = 42,
) -> Dict[str, object]:
    train_labels = np.asarray(list(y_train), dtype=int)
    validation_labels = np.asarray(list(y_validation), dtype=int)
    trained: Dict[str, Dict[str, object]] = {}
    for feature_set in (*feature_set_order, *(name for name in feature_sets if name not in feature_set_order)):
        if feature_set not in feature_sets:
            continue
        matrices = feature_sets[feature_set]
        feature_names = list(matrices["feature_names"])
        for classifier_name in classifier_order:
            estimator, selection = classifier_trainers[classifier_name](
                matrices["train"], train_labels, matrices["validation"], validation_labels,
                random_state=random_state,
            )

            model_id = f"{classifier_name}__{feature_set}"
            trained[model_id] = {
                "model_id": model_id, "classifier": classifier_name, "feature_set": feature_set,
                "estimator": estimator, "feature_names": feature_names, **selection,
            }

    return {
        "bundle_version": model_bundle_version, "models": trained,
        "feature_set_display_names": dict(feature_set_display_names),
        "classifier_display_names": dict(classifier_display_names),
    }


# Yield artifacts from a model bundle.
def iter_model_artifacts(models: Mapping[str, object]) -> Iterator[Dict[str, object]]:
    model_mapping = models.get("models", models)
    for artifact in model_mapping.values():
        yield dict(artifact)


# Save a bundle of trained classifiers.
def save_models(models: Mapping[str, object], path: Union[str, Path]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(models), destination)


# Load a saved classifier bundle.
def load_models(path: Union[str, Path]) -> Dict[str, object]:
    source = Path(path)
    # Allow bundles saved before the representation modules were consolidated.
    import sys
    try:
        from . import model_utils
    except ImportError:
        import model_utils
    sys.modules.setdefault("src.distilbert_model", model_utils)
    sys.modules.setdefault("distilbert_model", model_utils)
    models = joblib.load(source)
    return dict(models)

