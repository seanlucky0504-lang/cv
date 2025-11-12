"""Train classical machine learning classifiers on handcrafted features."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")

CLASSIFIERS = {
    "svm": SVC,
    "logreg": LogisticRegression,
    "mlp": MLPClassifier,
}


PARAM_GRID = {
    "svm": {"C": [0.1, 1.0, 10.0], "kernel": ["linear", "rbf"]},
    "logreg": {"C": [0.1, 1.0, 10.0]},
    "mlp": {"hidden_layer_sizes": [(128,), (256,)], "alpha": [1e-4, 1e-3]},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="Path to joblib file containing feature vectors.")
    parser.add_argument("--metadata", type=Path, required=True, help="CSV file mapping image paths to labels.")
    parser.add_argument("--classifier", choices=CLASSIFIERS.keys(), default="svm", help="Classifier to train.")
    parser.add_argument("--output", type=Path, default=Path("reports/traditional"), help="Directory to save models and metrics.")
    parser.add_argument("--use-grid-search", action="store_true", help="Enable GridSearchCV for hyper-parameter tuning.")
    return parser.parse_args()


def load_features(features_path: Path) -> Dict[str, np.ndarray]:
    logging.info("Loading features from %s", features_path)
    return joblib.load(features_path)


def load_labels(metadata_path: Path) -> Dict[str, str]:
    df = pd.read_csv(metadata_path)
    return dict(zip(df["processed_path"], df["class"]))


def align_features_and_labels(features: Dict[str, np.ndarray], labels: Dict[str, str]) -> Tuple[np.ndarray, np.ndarray]:
    x_vectors = []
    y_labels = []
    for path, descriptor in features.items():
        label = labels.get(path)
        if label is None:
            logging.debug("No label found for %s; skipping.", path)
            continue
        x_vectors.append(descriptor)
        y_labels.append(label)
    if not x_vectors:
        raise ValueError("No features matched with labels. Check dataset paths and preprocessing outputs.")
    return np.vstack(x_vectors), np.array(y_labels)


def train_classifier(x_train: np.ndarray, y_train: np.ndarray, classifier: str, use_grid_search: bool):
    model_cls = CLASSIFIERS[classifier]
    if use_grid_search:
        param_grid = PARAM_GRID[classifier]
        estimator = model_cls()
        search = GridSearchCV(estimator, param_grid, cv=3, n_jobs=-1, scoring="accuracy")
        search.fit(x_train, y_train)
        logging.info("Best params: %s", search.best_params_)
        return search.best_estimator_
    model = model_cls()
    model.fit(x_train, y_train)
    return model


def evaluate(model, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    predictions = model.predict(x)
    accuracy = metrics.accuracy_score(y, predictions)
    f1_macro = metrics.f1_score(y, predictions, average="macro")
    report = metrics.classification_report(y, predictions, output_dict=True)
    confusion = metrics.confusion_matrix(y, predictions)
    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "classification_report": report,
        "confusion_matrix": confusion.tolist(),
    }


def main() -> None:
    args = parse_args()
    features = load_features(args.features)
    labels = load_labels(args.metadata)
    x, y = align_features_and_labels(features, labels)

    logging.info("Training %s classifier on %d samples", args.classifier, x.shape[0])
    model = train_classifier(x, y, args.classifier, args.use_grid_search)

    metrics_dict = evaluate(model, x, y)
    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / f"{args.classifier}_model.joblib"
    metrics_path = args.output / f"{args.classifier}_metrics.json"

    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics_dict, indent=2, ensure_ascii=False))
    logging.info("Saved model to %s", model_path)
    logging.info("Saved metrics to %s", metrics_path)


if __name__ == "__main__":
    main()
