from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Mapping, Optional, Tuple, Union

import numpy as np

try:
    from .feature_extraction import build_feature_matrices
    from .model_registry import (
        default_bert_model, model_registry, encode_model, get_model_for_feature_set, load_model,
    )
    from .train_models import (
        classifier_display_names, classifier_order, feature_set_display_names,
        feature_set_order, iter_model_artifacts, load_models,
    )
except ImportError:
    from feature_extraction import build_feature_matrices
    from model_registry import (
        default_bert_model, model_registry, encode_model, get_model_for_feature_set, load_model,
    )
    from train_models import (
        classifier_display_names, classifier_order, feature_set_display_names,
        feature_set_order, iter_model_artifacts, load_models,
    )


project_root = Path(__file__).resolve().parents[1]
default_models_path = project_root / "models" / "classifiers.joblib"
default_doc2vec_path = project_root / "models" / "doc2vec.model"


# Get the model artifacts from a saved bundle.
def _model_mapping(model_bundle: Mapping[str, object]) -> Mapping[str, object]:
    models = model_bundle.get("models", model_bundle)
    return models


# Build readable GUI choices for saved models.
def available_model_choices(model_bundle: Mapping[str, object]) -> List[Tuple[str, str]]:
    artifacts = {
        str(artifact["model_id"]): artifact for artifact in iter_model_artifacts(model_bundle)
    }
    choices: List[Tuple[str, str]] = []
    for classifier_id in classifier_order:
        for feature_set_id in feature_set_order:
            model_id = f"{classifier_id}__{feature_set_id}"
            if model_id not in artifacts:
                continue
            label = (
                f"{classifier_display_names.get(classifier_id, classifier_id)} — "
                f"{feature_set_display_names.get(feature_set_id, feature_set_id)}"
            )
            choices.append((model_id, label))
    for model_id in sorted(set(artifacts).difference({choice[0] for choice in choices})):
        artifact = artifacts[model_id]
        if artifact.get("classifier") == "pretrained_distilbert":
            choices.append((model_id, "DistilBERT - pretrained hotel-review sentiment"))
            continue
        choices.append(
            (
                model_id,
                f"{artifact.get('classifier', '')} — {artifact.get('feature_set', '')}",
            )
        )
    return choices


# Build the feature row needed by an older model bundle.
def _representation_for_review(
    review: str, feature_set: str, doc2vec_model: Optional[object],
    bert_model_name: str = default_bert_model,
) -> np.ndarray:
    linguistic = build_feature_matrices([review])
    if feature_set == "basic_linguistic":
        return linguistic["basic"]
    if feature_set == "vader_only":
        return linguistic["all_linguistic"][:, [-1]]
    registered = get_model_for_feature_set(feature_set)
    if registered is not None and registered.name != "doc2vec":
        kwargs = {"model_name": bert_model_name} if registered.name == "bert" else {}
        return encode_model(registered.name, [review], **kwargs)

    if feature_set in {"doc2vec", "combined"}:
        doc_vector = encode_model("doc2vec", [review], model=doc2vec_model)
        if feature_set == "doc2vec":
            return doc_vector
        return np.hstack((linguistic["all_linguistic"], doc_vector))


# Predict a review's sentiment with the selected saved model.
def predict_sentiment(
    review: str, model_id: str, model_bundle: Mapping[str, object],
    doc2vec_model: Optional[object] = None,
    fitted_models: Optional[Mapping[str, object]] = None,
) -> str:
    models = _model_mapping(model_bundle)
    artifact = models[model_id]

    registered = get_model_for_feature_set(str(artifact["feature_set"]))
    if registered is not None:
        kwargs = {}
        if registered.fit is not None:
            fitted = doc2vec_model if registered.name == "doc2vec" else (
                fitted_models or {}
            ).get(registered.name)
            kwargs["model"] = fitted
        if "model_name" in artifact:
            kwargs["model_name"] = str(artifact["model_name"])
        elif registered.name == "bert":
            kwargs["model_name"] = str(model_bundle.get("bert_model_name", default_bert_model))
        if "revision" in artifact:
            kwargs["revision"] = str(artifact["revision"])
        representation = encode_model(registered.name, [review], **kwargs)
    else:
        representation = _representation_for_review(
            review, str(artifact["feature_set"]), doc2vec_model,
            str(model_bundle.get("bert_model_name", default_bert_model)),
        )
    estimator = artifact["estimator"]
    prediction = int(estimator.predict(representation)[0])
    return "Positive" if prediction == 1 else "Negative"


# Load saved models and open the prediction window.
def launch_gui(
    models_path: Union[str, Path] = default_models_path,
    doc2vec_path: Union[str, Path] = default_doc2vec_path,
) -> None:
    import tkinter as tk
    from tkinter import messagebox, ttk

    model_bundle = load_models(models_path)
    choices = available_model_choices(model_bundle)
    requires_doc2vec = any(
        artifact["feature_set"] in {"doc2vec", "combined"}
        for artifact in iter_model_artifacts(model_bundle)
    )
    doc2vec_model = load_model("doc2vec", doc2vec_path) if requires_doc2vec else None
    fitted_models = {}
    representation_paths = model_bundle.get("representation_paths", {})
    for spec in model_registry.values():
        if spec.name == "doc2vec" or spec.fit is None:
            continue
        if any(artifact["feature_set"] == spec.feature_set for artifact in iter_model_artifacts(model_bundle)):
            filename = representation_paths.get(spec.name, f"{spec.name}.model")
            fitted_models[spec.name] = load_model(spec.name, Path(models_path).parent / filename)

    root = tk.Tk()
    root.title("Hotel Review Sentiment Classifier")
    root.minsize(720, 470)

    container = ttk.Frame(root, padding=16)
    container.grid(row=0, column=0, sticky="nsew")
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    container.columnconfigure(0, weight=1)
    container.rowconfigure(1, weight=1)

    ttk.Label(container, text="Enter a hotel review:").grid(
        row=0, column=0, sticky="w", pady=(0, 6)
    )
    review_input = tk.Text(container, height=12, wrap="word")
    review_input.grid(row=1, column=0, sticky="nsew")

    ttk.Label(container, text="Trained model:").grid(row=2, column=0, sticky="w", pady=(14, 6))
    labels_to_ids = {label: model_id for model_id, label in choices}
    selected_label = tk.StringVar(value=choices[0][1])
    selector = ttk.Combobox(
        container, textvariable=selected_label, values=list(labels_to_ids.keys()),
        state="readonly",
    )
    selector.grid(row=3, column=0, sticky="ew")

    result_text = tk.StringVar(value="Prediction: —")

    # Show a prediction or an error for the entered review.
    def on_predict() -> None:
        try:
            result = predict_sentiment(
                review_input.get("1.0", "end-1c"), labels_to_ids[selected_label.get()],
                model_bundle, doc2vec_model, fitted_models,
            )
            result_text.set(f"Prediction: {result}")
        except Exception as exc:
            result_text.set("Prediction: —")
            messagebox.showerror("Prediction unavailable", str(exc), parent=root)

    ttk.Button(container, text="Predict sentiment", command=on_predict).grid(
        row=4, column=0, sticky="w", pady=(14, 8)
    )
    ttk.Label(container, textvariable=result_text, font=("TkDefaultFont", 12, "bold")).grid(
        row=5, column=0, sticky="w"
    )
    root.mainloop()


# Parse saved model paths for the GUI.
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the hotel-review sentiment GUI.")
    parser.add_argument("--models-path", type=Path, default=default_models_path)
    parser.add_argument("--doc2vec-path", type=Path, default=default_doc2vec_path)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    launch_gui(args.models_path, args.doc2vec_path)

