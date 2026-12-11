from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict

from src.data_preparation import (
    default_random_state, create_balanced_sample, create_sentiment_labels,
    load_and_clean_data, split_data, split_summary, tokenize_reviews,
)
from src.evaluate_models import (
    evaluate_all_models, save_confusion_matrices, save_error_analysis,
    save_disagreements, save_feature_contributions, save_metrics,
)
from src.feature_extraction import build_feature_matrices
from src.model_registry import default_bert_model, model_registry, encode_model, fit_model, save_model
from src.model_utils import default_epochs, default_vector_size
from src.nlp_utils import ensure_nltk_resources
from src.train_models import build_feature_sets, save_models, train_all_models


project_root = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


# Parse command line settings for the training workflow.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate hotel-review feature setups "
            "with logistic regression and pretrained DistilBERT."
        )
    )
    parser.add_argument(
        "--data-path", type=Path,
        default=project_root / "data" / "tripadvisor_hotel_reviews.csv",
        help="Path to the TripAdvisor review CSV.",
    )
    parser.add_argument(
        "--models-dir", type=Path, default=project_root / "models",
        help="Directory for doc2vec.model and classifiers.joblib.",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=project_root / "results",
        help="Directory for metrics, confusion matrices, and error analysis.",
    )
    parser.add_argument(
        "--random-state", type=int, default=default_random_state,
        help="Random seed used for sampling, splitting, and model training.",
    )
    parser.add_argument(
        "--doc2vec-vector-size", type=int, default=default_vector_size,
        help="Doc2Vec embedding dimension (default: %(default)s).",
    )
    parser.add_argument(
        "--doc2vec-epochs", type=int, default=default_epochs,
        help="Doc2Vec training epochs (default: %(default)s).",
    )
    parser.add_argument(
        "--doc2vec-min-count", type=int, default=2,
        help="Minimum Doc2Vec token frequency (default: %(default)s).",
    )
    parser.add_argument(
        "--doc2vec-workers", type=int, default=1,
        help="Doc2Vec workers; 1 gives the most reproducible experiment.",
    )
    parser.add_argument(
        "--bert-model", default=default_bert_model,
        help="Pretrained frozen BERT encoder (default: %(default)s).",
    )
    parser.add_argument(
        "--download-nltk", action="store_true",
        help="Download missing NLTK tokenizer, POS-tagger, and VADER data first.",
    )
    return parser.parse_args()


# Prepare reviews, train models, and save evaluation results.
def run_workflow(args: argparse.Namespace) -> Dict[str, object]:
    nltk_status = ensure_nltk_resources(download=args.download_nltk)
    missing_resources = [name for name, installed in nltk_status.items() if not installed]
    if missing_resources:
        logger.warning(
            "Some NLTK data is unavailable (%s). The code has limited fallbacks, "
            "but run again with --download-nltk for the intended tokenizer, POS, "
            "and VADER features.",
            ", ".join(missing_resources),
        )

    logger.info("Loading and cleaning %s", args.data_path)
    cleaned = load_and_clean_data(args.data_path)
    labeled = create_sentiment_labels(cleaned)
    balanced = create_balanced_sample(labeled, random_state=args.random_state)
    tokenized = tokenize_reviews(balanced)
    train, validation, test = split_data(tokenized, random_state=args.random_state)
    logger.info("Stratified split: %s", split_summary(train, validation, test))

    logger.info("Extracting the 15 linguistic features")
    train_linguistic = build_feature_matrices(train["review"])
    validation_linguistic = build_feature_matrices(validation["review"])
    test_linguistic = build_feature_matrices(test["review"])

    # Fit Doc2Vec only on training reviews so test reviews do not affect its vocabulary.
    logger.info("Training Doc2Vec on %d training reviews only", len(train))
    doc2vec = fit_model("doc2vec",
        train["review"], vector_size=args.doc2vec_vector_size,
        epochs=args.doc2vec_epochs, random_state=args.random_state,
        min_count=args.doc2vec_min_count, workers=args.doc2vec_workers,
    )
    args.models_dir.mkdir(parents=True, exist_ok=True)
    doc2vec_path = args.models_dir / "doc2vec.model"
    save_model("doc2vec", doc2vec, doc2vec_path)

    train_doc2vec_vectors = encode_model("doc2vec", train["review"], model=doc2vec, training=True)
    validation_doc2vec_vectors = encode_model("doc2vec", validation["review"], model=doc2vec)
    test_doc2vec_vectors = encode_model("doc2vec", test["review"], model=doc2vec)
    extra_features = {}
    score_features = {}
    representation_paths = {"doc2vec": doc2vec_path.name}
    # Frozen encoders can process every split together before their vectors are separated.
    all_reviews = list(train["review"]) + list(validation["review"]) + list(test["review"])
    train_end, validation_end = len(train), len(train) + len(validation)
    for spec in model_registry.values():
        if spec.name == "doc2vec":
            continue
        logger.info("Encoding reviews with %s", spec.display_name)
        options = {"model_name": args.bert_model} if spec.name == "bert" else {}
        if spec.fit is not None:
            fitted = fit_model(spec.name, train["review"])
            saved_path = args.models_dir / f"{spec.name}.model"
            save_model(spec.name, fitted, saved_path)
            representation_paths[spec.name] = saved_path.name
            train_vectors = encode_model(
                spec.name, train["review"], model=fitted, training=True,
            )
            validation_vectors = encode_model(spec.name, validation["review"], model=fitted)
            test_vectors = encode_model(spec.name, test["review"], model=fitted)
            vectors = None
        else:
            train_vectors = validation_vectors = test_vectors = None
        if spec.select is None:
            if spec.fit is None:
                vectors = encode_model(spec.name, all_reviews, **options)
                train_vectors = vectors[:train_end]
                validation_vectors = vectors[train_end:validation_end]
                test_vectors = vectors[validation_end:]
            extra_features[spec.feature_set] = {
                "train": train_vectors,
                "validation": validation_vectors,
                "test": test_vectors,
                "feature_names": [
                    f"{spec.feature_prefix}_{index:03d}" for index in range(train_vectors.shape[1])
                ],
            }
        else:
            score_features[spec.name] = {
                "spec": spec,
                "train": encode_model(spec.name, train["review"], **options),
                "validation": encode_model(spec.name, validation["review"], **options),
                "test": encode_model(spec.name, test["review"], **options),
            }
    feature_sets = build_feature_sets(
        train_linguistic, validation_linguistic, test_linguistic,
        train_doc2vec_vectors, validation_doc2vec_vectors,
        test_doc2vec_vectors, extra_feature_sets=extra_features,
    )

    logger.info("Training logistic regression comparisons")
    models = train_all_models(
        feature_sets, train["sentiment"], validation["sentiment"],
        random_state=args.random_state,
    )
    models["bert_model_name"] = args.bert_model
    models["representation_paths"] = representation_paths
    for entry in score_features.values():
        spec = entry["spec"]
        estimator, selection = spec.select(entry["validation"], validation["sentiment"])
        feature_sets[spec.feature_set] = {
            "train": entry["train"],
            "validation": entry["validation"], "test": entry["test"],
            "feature_names": [spec.score_name],
        }
        model_id = spec.artifact_id or f"{spec.classifier}__{spec.feature_set}"
        models["models"][model_id] = {
            "model_id": model_id, "classifier": spec.classifier,
            "feature_set": spec.feature_set, "estimator": estimator,
            "feature_names": [spec.score_name],
            "model_name": spec.model_name, "revision": spec.revision,
            **selection,
        }
    classifiers_path = args.models_dir / "classifiers.joblib"
    save_models(models, classifiers_path)

    logger.info("Evaluating selected models on the training, validation, and held-out test splits")
    evaluation = evaluate_all_models(
        models, feature_sets, test["sentiment"],
        y_train=train["sentiment"], y_validation=validation["sentiment"],
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    metrics = save_metrics(evaluation, args.results_dir / "metrics.csv")
    matrix_paths = save_confusion_matrices(evaluation, args.results_dir / "confusion_matrices")
    errors = save_error_analysis(
        test["review"], test["sentiment"], evaluation,
        args.results_dir / "error_analysis.csv",
    )
    save_disagreements(
        test["review"], test["sentiment"], evaluation,
        args.results_dir / "disagreements.csv",
    )
    contributions = save_feature_contributions(
        models, args.results_dir / "feature_contributions.csv"
    )

    logger.info("Saved %s", classifiers_path)
    logger.info("Saved %s", doc2vec_path)
    logger.info("Saved %s", args.results_dir / "metrics.csv")
    logger.info(
        "Saved %d confusion matrices and %d error-analysis rows", len(matrix_paths), len(errors)
    )
    logger.info("Saved %d inspectable linear-feature coefficients", len(contributions))
    return {
        "models": models, "metrics": metrics, "evaluation": evaluation,
        "train": train, "validation": validation, "test": test,
    }


# Run the workflow and print the final test metrics.
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    workflow = run_workflow(args)
    metrics = workflow["metrics"]
    print("\nFinal held-out test metrics:")
    print(
        metrics[
            ["classifier", "feature_set", "accuracy", "precision", "recall", "f1"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

