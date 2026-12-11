from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_preparation import create_sentiment_labels, split_data
from src.model_registry import (
    model_registry, ModelSpec, encode_model, fit_model, load_model, register_model,
    save_model,
)
from src.model_utils import ScoreThreshold, select_threshold
from src.evaluate_models import (
    evaluate_all_models, save_confusion_matrices, save_error_analysis,
    save_feature_contributions, save_metrics,
)
from src.feature_extraction import build_feature_matrices, extract_all_features
from src.gui import available_model_choices, predict_sentiment
from src.train_models import build_feature_sets, load_models, save_models, train_all_models


class ProjectSmokeTests(unittest.TestCase):
    # Prepare example reviews and sentiment labels for each test.
    def setUp(self) -> None:
        self.reviews = [
            "The room was filthy and the staff were rude.",
            "Awful hotel. I will never return!",
            "The bed was uncomfortable and the service was slow.",
            "A terrible stay with a dirty bathroom.",
            "The location was noisy and breakfast was bad.",
            "Our reservation was lost; this was disappointing.",
            "The staff were friendly and the room was very clean.",
            "Wonderful stay! We loved the comfortable bed.",
            "Excellent hotel with a beautiful view.",
            "Great service, clean rooms, and a perfect location.",
            "Amazing breakfast and helpful people.",
            "We had a fantastic and relaxing vacation.",
        ]
        self.labels = np.asarray([0] * 6 + [1] * 6, dtype=int)

    # Check sentiment labels and stratified splitting.
    def test_labeling_and_stratified_split(self) -> None:
        frame = pd.DataFrame(
            {
                "review": self.reviews[:10],
                "rating": [1, 2, 1, 2, 2, 3, 4, 5, 4, 5],
            }
        )
        labeled = create_sentiment_labels(frame)
        self.assertNotIn(3, labeled["rating"].tolist())
        train, validation, test = split_data(labeled, random_state=9)
        self.assertEqual(len(train) + len(validation) + len(test), len(labeled))
        self.assertEqual(set(train["sentiment"]), {0, 1})

    # Check threshold selection and loading a saved scorer.
    def test_distilbert_threshold_and_saved_prediction(self) -> None:
        estimator, selection = select_threshold(
            np.array([[-2.0], [-0.5], [1.0], [3.0]]), [0, 0, 1, 1]
        )
        self.assertEqual(selection["validation_metrics"]["accuracy"], 1.0)
        model_id = "pretrained_distilbert__hotel_reviews"
        bundle = {"models": {model_id: {
            "model_id": model_id, "classifier": "pretrained_distilbert",
            "feature_set": "distilbert_score", "estimator": estimator,
            "model_name": "example", "revision": "fixed", **selection,
        }}}
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "classifiers.joblib"
            save_models(bundle, path)
            loaded = load_models(path)
            self.assertIn(model_id, dict(available_model_choices(loaded)))
            feature_sets = {"distilbert_score": {
                "train": np.array([[-2.0], [1.0], [3.0], [-0.5]]),
                "validation": np.array([[-2.0], [-0.5], [1.0], [3.0]]),
                "test": np.array([[1.0], [-2.0]]),
            }}
            evaluation = evaluate_all_models(
                loaded, feature_sets, [0, 1],
                y_train=[0, 0, 1, 0], y_validation=[0, 0, 1, 1],
            )
            save_metrics(evaluation, Path(temporary_directory) / "metrics.csv")
            metrics = pd.read_csv(Path(temporary_directory) / "metrics.csv").iloc[0]
            self.assertEqual(metrics["train_accuracy"], 0.75)
            self.assertEqual(metrics["train_precision"], 0.5)
            self.assertEqual(metrics["train_recall"], 1.0)
            self.assertAlmostEqual(metrics["train_f1"], 2 / 3)
            for name in ("accuracy", "precision", "recall", "f1"):
                self.assertEqual(metrics[f"validation_{name}"], 1.0)
                self.assertEqual(metrics[name], 0.0)
            self.assertEqual(evaluation["predictions"][model_id].tolist(), [1, 0])
            with patch("src.gui.encode_model", return_value=np.array([[1.0]])):
                self.assertEqual(predict_sentiment("Lovely hotel", model_id, loaded), "Positive")

    # Check registry dispatch for a new representation.
    def test_registered_representation_works_without_a_model_module(self) -> None:
        spec = ModelSpec(
            name="example", feature_set="example_features", display_name="Example",
            encode=lambda reviews: np.ones((len(list(reviews)), 1)), feature_prefix="example",
        )
        register_model(spec)
        try:
            vectors = encode_model("example", ["A review"])
            self.assertEqual(vectors.shape, (1, 1))
            linguistic = {
                "basic": np.zeros((1, 10)), "additional": np.zeros((1, 5)),
                "all_linguistic": np.zeros((1, 15)),
            }
            features = build_feature_sets(
                linguistic, linguistic, linguistic,
                np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)),
                extra_feature_sets={"example_features": {
                    "train": vectors, "validation": vectors, "test": vectors,
                    "feature_names": ["example_000"],
                }},
            )
            self.assertEqual(features["example_features"]["test"].shape, (1, 1))
            model_id = "example__example_features"
            bundle = {"models": {model_id: {
                "model_id": model_id, "classifier": "example",
                "feature_set": "example_features", "estimator": ScoreThreshold(0),
            }}}
            self.assertEqual(predict_sentiment("A review", model_id, bundle), "Positive")
        finally:
            del model_registry[spec.name]

    # Exercise feature extraction, training, saving, and evaluation.
    def test_full_model_api(self) -> None:
        self.assertEqual(extract_all_features(self.reviews[0]).shape, (15,))
        train_reviews, validation_reviews, test_reviews = (
            self.reviews[:8], self.reviews[8:10], self.reviews[10:],
        )
        y_train, y_validation, y_test = self.labels[:8], self.labels[8:10], self.labels[10:]

        doc2vec = fit_model("doc2vec", train_reviews, vector_size=12, epochs=8, min_count=1)
        feature_sets = build_feature_sets(
            build_feature_matrices(train_reviews), build_feature_matrices(validation_reviews),
            build_feature_matrices(test_reviews),
            encode_model("doc2vec", train_reviews, model=doc2vec, training=True),
            encode_model("doc2vec", validation_reviews, model=doc2vec),
            encode_model("doc2vec", test_reviews, model=doc2vec),
            np.arange(8 * 4).reshape(8, 4),
            np.arange(2 * 4).reshape(2, 4),
            np.arange(2 * 4).reshape(2, 4),
        )
        self.assertEqual(feature_sets["vader_only"]["train"].shape, (8, 1))
        self.assertEqual(feature_sets["combined"]["train"].shape, (8, 27))
        self.assertEqual(
            set(feature_sets), {"basic_linguistic", "vader_only", "doc2vec", "bert", "combined"}
        )
        models = train_all_models(feature_sets, y_train, y_validation)
        self.assertEqual(len(models["models"]), 5)

        evaluation = evaluate_all_models(
            models, feature_sets, y_test, y_train=y_train, y_validation=y_validation,
        )
        self.assertEqual(len(evaluation["metrics"]), 5)
        self.assertIn(
            predict_sentiment(test_reviews[0], "logistic_regression__basic_linguistic", models),
            {"Positive", "Negative"},
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            save_model("doc2vec", doc2vec, output / "doc2vec.model")
            loaded_doc2vec = load_model("doc2vec", output / "doc2vec.model")
            self.assertEqual(loaded_doc2vec.vector_size, 12)
            self.assertEqual(
                encode_model("doc2vec", train_reviews, model=loaded_doc2vec, training=True).shape,
                (len(train_reviews), 12),
            )
            save_models(models, output / "classifiers.joblib")
            loaded_models = load_models(output / "classifiers.joblib")
            self.assertEqual(len(loaded_models["models"]), 5)
            self.assertIn(
                predict_sentiment(
                    test_reviews[0], "logistic_regression__basic_linguistic", loaded_models
                ),
                {"Positive", "Negative"},
            )
            save_metrics(evaluation, output / "metrics.csv")
            metrics = pd.read_csv(output / "metrics.csv")
            for split in ("train", "validation"):
                for name in ("accuracy", "precision", "recall", "f1"):
                    self.assertTrue(metrics[f"{split}_{name}"].between(0, 1).all())
            save_confusion_matrices(evaluation, output / "matrices")
            save_error_analysis(test_reviews, y_test, evaluation, output / "errors.csv")
            save_feature_contributions(models, output / "coefficients.csv")
            self.assertTrue((output / "metrics.csv").is_file())
            self.assertEqual(len(list((output / "matrices").glob("*.csv"))), 5)
            self.assertTrue((output / "errors.csv").is_file())
            self.assertTrue((output / "coefficients.csv").is_file())


if __name__ == "__main__":
    unittest.main()

