"""
Six-model benchmark and visualization for the legal clause classifier.

Run from project root:
    python -m ml.compare_classifiers

Uses the same deterministic policy-level 70/15/15 split as ml.trainer.
Loads the trained calibrated SVM and trains five baselines on the same split.
Does not overwrite the production model.
"""

import csv
import json
import logging
import time
from typing import cast

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, hamming_loss,
    precision_score, recall_score
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import BASE_DIR, ML_MODEL_FILE
from ml.trainer import ModelTrainer


OUTPUT_DIR = BASE_DIR / "data" / "output" / "model_comparison"
RANDOM_STATE = 42


def build_baselines():
    return {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression (OvR)": LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="liblinear"
        ),
        "Linear SVM (OvR)": LinearSVC(
            C=1.0, class_weight="balanced",
            max_iter=5000, random_state=RANDOM_STATE
        ),
        "Random Forest (OvR)": RandomForestClassifier(
            n_estimators=250, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "SGD (hinge loss, OvR)": SGDClassifier(
            loss="hinge", class_weight="balanced",
            max_iter=2000, tol=1e-3, random_state=RANDOM_STATE
        ),
    }


def build_pipeline(estimator):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            sublinear_tf=True,
            max_features=50000,
        )),
        ("classifier", OneVsRestClassifier(estimator, n_jobs=1)),
    ])


def classification_metrics(y_true, predictions):
    return {
        "subset_accuracy": float(accuracy_score(y_true, predictions)),
        "macro_precision": float(precision_score(
            y_true, predictions, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_true, predictions, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true, predictions, average="macro", zero_division=0
        )),
        "micro_precision": float(precision_score(
            y_true, predictions, average="micro", zero_division=0
        )),
        "micro_recall": float(recall_score(
            y_true, predictions, average="micro", zero_division=0
        )),
        "micro_f1": float(f1_score(
            y_true, predictions, average="micro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_true, predictions, average="weighted", zero_division=0
        )),
        "hamming_loss": float(hamming_loss(y_true, predictions)),
    }


def evaluate_baseline(name, estimator, X_train, X_test, y_train, y_test):
    model = build_pipeline(estimator)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_test)
    predict_seconds = time.perf_counter() - start

    metrics = cast(dict[str, object], classification_metrics(y_test, predictions))

    metrics["model"] = name
    metrics["training_seconds"] = float(train_seconds)
    metrics["prediction_seconds"] = float(predict_seconds)
    metrics["accepted_precision"] = None
    metrics["local_coverage"] = None
    metrics["llm_fallback_rate"] = None
    category_f1 = np.asarray(
        f1_score(y_test, predictions, average=None, zero_division=0),
        dtype=float,
    )

    logging.info(
        "%s | Macro-F1 %.4f | Micro-F1 %.4f | Exact match %.4f",
        name, metrics["macro_f1"], metrics["micro_f1"],
        metrics["subset_accuracy"]
    )
    return metrics, [float(v) for v in category_f1]


def evaluate_production_svm(model, thresholds, X_test, y_test):
    start = time.perf_counter()
    predictions = model.predict(X_test)
    predict_seconds = time.perf_counter() - start

    metrics = cast(dict[str, object], classification_metrics(y_test, predictions))
    probabilities = model.predict_proba(X_test)
    ranked = np.argsort(probabilities, axis=1)[:, ::-1]
    top_indices = ranked[:, 0]
    top_scores = probabilities[np.arange(len(X_test)), top_indices]

    if probabilities.shape[1] > 1:
        second_scores = probabilities[np.arange(len(X_test)), ranked[:, 1]]
    else:
        second_scores = np.zeros(len(X_test))

    margins = top_scores - second_scores
    accepted = (
        (top_scores >= thresholds["confidence_threshold"])
        & (margins >= thresholds["margin_threshold"])
    )
    correct_top = y_test[np.arange(len(y_test)), top_indices].astype(bool)
    accepted_count = int(np.sum(accepted))
    accepted_precision = (
        float(np.mean(correct_top[accepted])) if accepted_count else 0.0
    )
    coverage = float(accepted_count / len(y_test))

    metrics.update({
        "model": "Calibrated Linear SVM (production)",
        "training_seconds": None,
        "prediction_seconds": float(predict_seconds),
        "accepted_precision": accepted_precision,
        "local_coverage": coverage,
        "llm_fallback_rate": float(1.0 - coverage),
    })

    operating = {
        "confidence_threshold": float(thresholds["confidence_threshold"]),
        "margin_threshold": float(thresholds["margin_threshold"]),
        "accepted_precision": accepted_precision,
        "local_coverage": coverage,
        "llm_fallback_rate": float(1.0 - coverage),
        "accepted_count": accepted_count,
        "test_count": len(y_test),
    }
    category_f1 = np.asarray(
        f1_score(y_test, predictions, average=None, zero_division=0),
        dtype=float,
    )

    logging.info(
        "Calibrated SVM | Macro-F1 %.4f | Micro-F1 %.4f | "
        "Accepted precision %.4f | Coverage %.2f%%",
        metrics["macro_f1"], metrics["micro_f1"],
        accepted_precision, coverage * 100
    )
    return metrics, [float(v) for v in category_f1], operating


def save_outputs(rows, categories, per_category, operating):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "benchmark_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = OUTPUT_DIR / "benchmark_metrics.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump({
            "dataset": "OPP-115",
            "split": "Policy-level 70/15/15",
            "random_state": RANDOM_STATE,
            "features": "TF-IDF unigrams and bigrams",
            "classification_strategy": "One-vs-Rest",
            "categories": categories,
            "metrics": rows,
            "per_category_f1": per_category,
            "calibrated_svm_operating_metrics": operating,
            "notes": [
                "All six models use the same policy-level split.",
                "Calibrated SVM is loaded from the production model file.",
                "Five baseline models are trained on the same training split.",
                "Production SVM training time is not measured in this comparison run.",
                "Accepted precision measures top-ranked-label correctness among accepted clauses."
            ],
        }, file, indent=4, ensure_ascii=False)

    return csv_path, json_path


def plot_classification(rows):
    names = [r["model"] for r in rows]
    metrics = [
        ("macro_f1", "Macro F1"),
        ("micro_f1", "Micro F1"),
        ("weighted_f1", "Weighted F1"),
        ("subset_accuracy", "Exact-match accuracy"),
    ]
    x = np.arange(len(names))
    width = 0.19
    fig, ax = plt.subplots(figsize=(14, 7))
    for i, (key, label) in enumerate(metrics):
        ax.bar(
            x + (i - 1.5) * width,
            [r[key] for r in rows],
            width,
            label=label
        )
    ax.set_title("Six-model performance on the same OPP-115 test set")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "classification_metrics.png", dpi=200)
    plt.close(fig)


def plot_per_category(categories, scores):
    names = list(scores.keys())
    x = np.arange(len(categories))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(max(12, len(categories) * 1.5), 7))
    for i, name in enumerate(names):
        ax.bar(
            x + (i - (len(names) - 1) / 2) * width,
            scores[name],
            width,
            label=name
        )
    ax.set_title("Per-category F1-score comparison")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=25, ha="right")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "per_category_f1.png", dpi=200)
    plt.close(fig)


def plot_runtime(rows):
    # Production SVM was trained previously; its training duration is unknown.
    measured = [r for r in rows if r["training_seconds"] is not None]
    names = [r["model"] for r in measured]
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        x - width / 2,
        [r["training_seconds"] for r in measured],
        width,
        label="Training"
    )
    ax.bar(
        x + width / 2,
        [r["prediction_seconds"] for r in measured],
        width,
        label="Test prediction"
    )
    ax.set_title("Training and prediction time (five baselines)")
    ax.set_ylabel("Seconds")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "runtime_comparison.png", dpi=200)
    plt.close(fig)


def plot_svm_operating_metrics(operating):
    labels = ["Accepted precision", "Local coverage", "LLM fallback rate"]
    values = [
        operating["accepted_precision"],
        operating["local_coverage"],
        operating["llm_fallback_rate"],
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(labels, values)
    ax.set_title("Calibrated SVM: test-set operating metrics")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{value:.1%}",
            ha="center",
            va="bottom"
        )
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "calibrated_svm_operating_metrics.png",
        dpi=200
    )
    plt.close(fig)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not ML_MODEL_FILE.exists() or ML_MODEL_FILE.stat().st_size == 0:
        raise FileNotFoundError(
            f"Trained SVM not found: {ML_MODEL_FILE}. "
            "Run python -m ml.trainer first."
        )

    trainer = ModelTrainer()
    texts, labels, groups = trainer._load_data()
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        label_binarizer
    ) = trainer._split_data(texts, labels, groups)

    saved = joblib.load(ML_MODEL_FILE)
    production_model = saved["model"]
    saved_binarizer = saved["label_binarizer"]
    thresholds = saved.get("thresholds")

    if thresholds is None:
        raise ValueError(
            "Saved model has no tuned thresholds. Retrain with ml.trainer."
        )

    if list(saved_binarizer.classes_) != list(label_binarizer.classes_):
        raise ValueError(
            "Saved model categories differ from current dataset split. "
            "Retrain before comparing."
        )

    rows = []
    category_scores = {}

    for name, estimator in build_baselines().items():
        logging.info("Training comparison model: %s", name)
        metrics, scores = evaluate_baseline(
            name, estimator, X_train, X_test, y_train, y_test
        )
        rows.append(metrics)
        category_scores[name] = scores

    svm_metrics, svm_scores, operating = evaluate_production_svm(
        production_model, thresholds, X_test, y_test
    )
    rows.append(svm_metrics)
    category_scores[svm_metrics["model"]] = svm_scores

    categories = list(label_binarizer.classes_)
    csv_path, json_path = save_outputs(
        rows, categories, category_scores, operating
    )

    plot_classification(rows)
    plot_per_category(categories, category_scores)
    plot_runtime(rows)
    plot_svm_operating_metrics(operating)

    best = max(rows, key=lambda row: row["macro_f1"])
    logging.info("Saved metrics: %s", csv_path)
    logging.info("Saved detailed results: %s", json_path)
    logging.info("Highest Macro F1: %s (%.4f)", best["model"], best["macro_f1"])
    logging.info("All plots and reports saved in %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
