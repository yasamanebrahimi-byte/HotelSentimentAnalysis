from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, Iterable, List, Mapping, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)

try:
    from .feature_extraction import all_feature_names
    from .train_models import (
        classifier_display_names, feature_set_display_names, iter_model_artifacts,
    )
except ImportError:
    from feature_extraction import all_feature_names
    from train_models import (
        classifier_display_names, feature_set_display_names, iter_model_artifacts,
    )


# Convert a binary label to readable sentiment text.
def _label_name(label: int) -> str:
    return "Positive" if int(label) == 1 else "Negative"


# Calculate predictions and classification metrics for one model.
def evaluate_model(model: object, X_test: object, y_test: Iterable[int]) -> Dict[str, object]:
    matrix = np.asarray(X_test, dtype=float)
    labels = np.asarray(list(y_test), dtype=int)

    predictions = np.asarray(model.predict(matrix), dtype=int)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "predictions": predictions,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]),
    }


# Evaluate each saved model on its test and optional training and validation matrices.
def evaluate_all_models(
    models: Mapping[str, object], feature_sets: Mapping[str, Mapping[str, object]],
    y_test: Iterable[int], y_train: Iterable[int] = None,
    y_validation: Iterable[int] = None,
) -> Dict[str, object]:
    test_labels = np.asarray(list(y_test), dtype=int)
    split_labels = {
        split: np.asarray(list(labels), dtype=int)
        for split, labels in (("train", y_train), ("validation", y_validation))
        if labels is not None
    }
    rows: List[Dict[str, object]] = []
    predictions: Dict[str, np.ndarray] = {}
    matrices: Dict[str, np.ndarray] = {}

    for artifact in iter_model_artifacts(models):
        model_id = str(artifact["model_id"])
        classifier_id = str(artifact["classifier"])
        feature_set_id = str(artifact["feature_set"])
        split_matrices = feature_sets[feature_set_id]

        result = evaluate_model(artifact["estimator"], split_matrices["test"], test_labels)
        predictions[model_id] = np.asarray(result["predictions"], dtype=int)
        matrices[model_id] = np.asarray(result["confusion_matrix"], dtype=int)
        split_metrics = {"validation_f1": artifact.get("validation_metrics", {}).get("f1")}
        for split, labels in split_labels.items():
            scores = evaluate_model(artifact["estimator"], split_matrices[split], labels)
            split_metrics.update({
                f"{split}_{name}": scores[name]
                for name in ("accuracy", "precision", "recall", "f1")
            })
        rows.append(
            {
                "model_id": model_id,
                "classifier": classifier_display_names.get(classifier_id, classifier_id),
                "classifier_id": classifier_id,
                "feature_set": feature_set_display_names.get(feature_set_id, feature_set_id),
                "feature_set_id": feature_set_id,
                "accuracy": result["accuracy"],
                "precision": result["precision"],
                "recall": result["recall"],
                "f1": result["f1"],
                **split_metrics,
                "best_params": str(artifact.get("best_params", {})),
            }
        )

    return {
        "metrics": rows, "predictions": predictions, "confusion_matrices": matrices,
    }


# Write model metrics to a CSV file.
def save_metrics(
    results: Union[Mapping[str, object], Sequence[Mapping[str, object]], pd.DataFrame],
    path: Union[str, Path],
) -> pd.DataFrame:
    if isinstance(results, pd.DataFrame):
        metrics = results.copy()
    elif isinstance(results, Mapping):
        metrics = pd.DataFrame(results.get("metrics", []))
    else:
        metrics = pd.DataFrame(results)

    columns = [
        "model_id", "classifier", "classifier_id", "feature_set", "feature_set_id",
        "accuracy", "precision", "recall", "f1",
        "train_accuracy", "train_precision", "train_recall", "train_f1",
        "validation_accuracy", "validation_precision", "validation_recall", "validation_f1",
        "best_params",
    ]
    metrics = metrics.reindex(columns=columns)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(destination, index=False)
    return metrics


# Replace filename unsafe characters with underscores.
def _safe_filename(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_")


# Save each model's confusion matrix as a CSV file.
def save_confusion_matrices(
    results: Mapping[str, object], directory: Union[str, Path]
) -> List[Path]:
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    matrices = results.get("confusion_matrices", {})

    for model_id, matrix in matrices.items():
        matrix_array = np.asarray(matrix, dtype=int)
        filename = f"{_safe_filename(str(model_id))}.csv"
        path = destination / filename
        pd.DataFrame(
            matrix_array, index=["actual_negative", "actual_positive"],
            columns=["predicted_negative", "predicted_positive"],
        ).to_csv(path, index_label="actual_label")
        saved.append(path)
    return saved


# Save reviews that each model classified incorrectly.
def save_error_analysis(
    reviews: Iterable[object], y_test: Iterable[int], results: Mapping[str, object],
    path: Union[str, Path],
) -> pd.DataFrame:
    review_list = ["" if review is None else str(review) for review in reviews]
    labels = np.asarray(list(y_test), dtype=int)

    metrics_by_id = {
        str(row["model_id"]): row
        for row in results.get("metrics", [])
        if isinstance(row, Mapping) and "model_id" in row
    }
    prediction_mapping = results.get("predictions", {})

    errors: List[Dict[str, object]] = []
    for model_id, prediction_values in prediction_mapping.items():
        predictions = np.asarray(prediction_values, dtype=int)
        metadata = metrics_by_id.get(str(model_id), {})
        for index in np.flatnonzero(predictions != labels):
            errors.append(
                {
                    "review_index": int(index), "review": review_list[int(index)],
                    "true_label": _label_name(int(labels[index])),
                    "predicted_label": _label_name(int(predictions[index])),
                    "true_label_value": int(labels[index]),
                    "predicted_label_value": int(predictions[index]),
                    "classifier": metadata.get("classifier", ""),
                    "classifier_id": metadata.get("classifier_id", ""),
                    "feature_set": metadata.get("feature_set", ""),
                    "feature_set_id": metadata.get("feature_set_id", ""),
                    "model_id": str(model_id),
                }
            )

    error_frame = pd.DataFrame(
        errors,
        columns=[
            "review_index", "review", "true_label", "predicted_label", "true_label_value",
            "predicted_label_value", "classifier", "classifier_id", "feature_set", "feature_set_id",
            "model_id",
        ],
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    error_frame.to_csv(destination, index=False)
    return error_frame


# Save reviews where paired model predictions differ.
def save_disagreements(
    reviews: Iterable[object], y_test: Iterable[int], results: Mapping[str, object],
    path: Union[str, Path],
) -> pd.DataFrame:
    """Record paired predictions on the same held-out reviews for inspection."""
    review_list = [str(review) for review in reviews]
    labels = np.asarray(list(y_test), dtype=int)
    predictions = results["predictions"]
    rows = []
    for classifier in ("logistic_regression",):
        for left, right in (("doc2vec", "bert"), ("doc2vec", "combined")):
            left_id, right_id = f"{classifier}__{left}", f"{classifier}__{right}"
            if left_id not in predictions or right_id not in predictions:
                continue
            left_values = np.asarray(predictions[left_id], dtype=int)
            right_values = np.asarray(predictions[right_id], dtype=int)
            for index in np.flatnonzero(left_values != right_values):
                rows.append({
                    "review_index": int(index), "review": review_list[index],
                    "true_label": _label_name(labels[index]), "classifier": classifier,
                    "left_model": left_id, "left_prediction": _label_name(left_values[index]),
                    "right_model": right_id, "right_prediction": _label_name(right_values[index]),
                })
    frame = pd.DataFrame(rows, columns=[
        "review_index", "review", "true_label", "classifier", "left_model",
        "left_prediction", "right_model", "right_prediction",
    ])
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame


# Collect linear model coefficients for named features.
def extract_feature_contributions(models: Mapping[str, object]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    linguistic_names = set(all_feature_names)
    for artifact in iter_model_artifacts(models):
        estimator = artifact["estimator"]
        classifier = getattr(estimator, "named_steps", {}).get("classifier")
        coefficients = getattr(classifier, "coef_", None)
        if coefficients is None:
            continue
        coefficient_row = np.asarray(coefficients, dtype=float)
        if coefficient_row.ndim != 2 or coefficient_row.shape[0] != 1:
            continue
        feature_names = list(artifact.get("feature_names", []))
        if len(feature_names) != coefficient_row.shape[1]:
            continue
        for feature_name, coefficient in zip(feature_names, coefficient_row[0]):
            rows.append(
                {
                    "model_id": artifact["model_id"],
                    "classifier": classifier_display_names.get(
                        str(artifact["classifier"]), str(artifact["classifier"])
                    ),
                    "feature_set": feature_set_display_names.get(
                        str(artifact["feature_set"]), str(artifact["feature_set"])
                    ),
                    "feature_name": feature_name,
                    "feature_group": (
                        "linguistic" if feature_name in linguistic_names else
                        "bert" if feature_name.startswith("bert_") else "doc2vec"
                    ),
                    "coefficient": float(coefficient),
                    "absolute_coefficient": float(abs(coefficient)),
                }
            )
    contributions = pd.DataFrame(rows)
    if not contributions.empty:
        contributions = contributions.sort_values(
            ["model_id", "absolute_coefficient"], ascending=[True, False]
        ).reset_index(drop=True)
    return contributions


# Write feature coefficients to a CSV file.
def save_feature_contributions(
    models: Mapping[str, object], path: Union[str, Path]
) -> pd.DataFrame:
    contributions = extract_feature_contributions(models)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    contributions.to_csv(destination, index=False)
    return contributions

