
import json
import joblib
import numpy as np
from typing import Any
from numpy.typing import NDArray
from scipy.sparse import issparse

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

from config import ML_MODEL_FILE, ML_MODEL_DIR
from datasets.loader import DatasetLoader
from ml.category_mapper import map_opp115_categories
from logger import logger


RANDOM_STATE = 42
TARGET_PRECISION = 0.90

def to_dense_array(values: Any) -> NDArray[np.int32]:
        if issparse(values):
            values = values.toarray()

        return np.asarray(values, dtype=np.int32)

class ModelTrainer:
    def __init__(self):
        self.valid_categories = [
            "Acceptance",
            "Account",
            "User Obligations",
            "Payments",
            "Refunds",
            "Data Collection",
            "Data Processing",
            "Data Sharing",
            "Data Retention",
            "Data Security",
            "Privacy Rights",
            "Cookies and Tracking",
            "Intellectual Property",
            "User Content",
            "Termination",
            "Limitation of Liability",
            "Dispute Resolution",
            "Changes to Terms"
        ]
    
    def _load_data(self):
        logger.info(
            "Loading OPP-115 training data",
            extra={"event": "ml_training_data_start"}
        )

        examples = DatasetLoader().load_all()

        texts = []
        labels = []
        groups = []

        for item in examples:
            if item.get("dataset") != "OPP-115":
                continue

            text = item.get("text", "")
            source_file = item.get("source_file")

            if not isinstance(text, str) or not text.strip():
                continue

            if not source_file:
                continue

            categories = map_opp115_categories(
                item.get("dataset_categories", []),
                self.valid_categories
            )

            if not categories:
                continue

            texts.append(text.strip())
            labels.append(categories)
            groups.append(str(source_file))

        if len(texts) < 10:
            raise ValueError(
                "Insufficient mapped OPP-115 examples."
            )

        if len(set(groups)) < 5:
            raise ValueError(
                "Insufficient distinct policies for a "
                "policy-level train/validation/test split."
            )

        logger.info(
            "OPP-115 data loaded",
            extra={
                "event": "ml_training_data_loaded",
                "data": {
                    "examples": len(texts),
                    "policies": len(set(groups))
                }
            }
        )

        return texts, labels, groups

    def _split_data(self, texts, labels, groups):
        """
        Split by policy:
        70% training, 15% validation, 15% testing.
        """

        indices = np.arange(len(texts))
        groups = np.asarray(groups)

        # First separate 15% for final testing.
        test_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.15,
            random_state=RANDOM_STATE
        )

        train_val_indices, test_indices = next(
            test_splitter.split(indices, groups=groups)
        )

        # Split the remaining 85% into 70% train and 15% validation.
        validation_fraction = 0.15 / 0.85

        validation_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=validation_fraction,
            random_state=RANDOM_STATE
        )

        train_relative, val_relative = next(
            validation_splitter.split(
                train_val_indices,
                groups=groups[train_val_indices]
            )
        )

        train_indices = train_val_indices[train_relative]
        val_indices = train_val_indices[val_relative]

        train_groups = set(groups[train_indices])
        val_groups = set(groups[val_indices])
        test_groups = set(groups[test_indices])

        if (
            train_groups & val_groups
            or train_groups & test_groups
            or val_groups & test_groups
        ):
            raise RuntimeError(
                "Policy leakage detected in dataset split."
            )

        label_binarizer = MultiLabelBinarizer(
            sparse_output=False
        )

        y_train = to_dense_array(
            label_binarizer.fit_transform(
                [labels[i] for i in train_indices]
            )
        )

        y_val = to_dense_array(
            label_binarizer.transform(
                [labels[i] for i in val_indices]
            )
        )

        y_test = to_dense_array(
            label_binarizer.transform(
                [labels[i] for i in test_indices]
            )
        )

        # CalibratedClassifierCV with cv=3 needs at least three
        # positive and three negative examples for every category.
        positive_counts = np.sum(y_train, axis=0)
        negative_counts = len(y_train) - positive_counts

        invalid_categories = [
            label_binarizer.classes_[i]
            for i in range(len(label_binarizer.classes_))
            if positive_counts[i] < 3 or negative_counts[i] < 3
        ]

        if invalid_categories:
            raise ValueError(
                "Insufficient training examples for 3-fold "
                "SVM calibration in these categories: "
                + ", ".join(invalid_categories)
            )

        logger.info(
            "Dataset split completed",
            extra={
                "event": "ml_dataset_split",
                "data": {
                    "training_examples": len(train_indices),
                    "validation_examples": len(val_indices),
                    "testing_examples": len(test_indices),
                    "training_policies": len(train_groups),
                    "validation_policies": len(val_groups),
                    "testing_policies": len(test_groups),
                    "categories": list(label_binarizer.classes_)
                }
            }
        )

        return (
            [texts[i] for i in train_indices],
            [texts[i] for i in val_indices],
            [texts[i] for i in test_indices],
            y_train,
            y_val,
            y_test,
            label_binarizer
        )

    def _build_model(self):
        return Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.98,
                    sublinear_tf=True,
                    max_features=50000
                )
            ),
            (
                "classifier",
                OneVsRestClassifier(
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=1.0,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            max_iter=5000
                        ),
                        method="sigmoid",
                        cv=3,
                        ensemble=False
                    ),
                    n_jobs=1
                )
            )
        ])

    def _find_thresholds(
        self,
        model,
        X_val,
        y_val
    ):
        probabilities = model.predict_proba(X_val)

        ranked_indices = np.argsort(
            probabilities,
            axis=1
        )[:, ::-1]

        best_indices = ranked_indices[:, 0]

        best_scores = probabilities[
            np.arange(len(probabilities)),
            best_indices
        ]

        if probabilities.shape[1] > 1:
            second_scores = probabilities[
                np.arange(len(probabilities)),
                ranked_indices[:, 1]
            ]
        else:
            second_scores = np.zeros(len(probabilities))

        margins = best_scores - second_scores

        # Correct means the top prediction is one of the actual labels.
        correct = y_val[
            np.arange(len(y_val)),
            best_indices
        ].astype(bool)

        best_result = None

        confidence_values = np.arange(0.30, 0.96, 0.01)
        margin_values = np.arange(0.00, 0.51, 0.01)

        for confidence_threshold in confidence_values:
            for margin_threshold in margin_values:

                accepted = (
                    (best_scores >= confidence_threshold)
                    & (margins >= margin_threshold)
                )

                accepted_count = int(np.sum(accepted))

                if accepted_count == 0:
                    continue

                precision = float(
                    np.mean(correct[accepted])
                )

                coverage = accepted_count / len(y_val)

                if precision < TARGET_PRECISION:
                    continue

                if (
                    best_result is None
                    or coverage > best_result["coverage"]
                    or (
                        coverage == best_result["coverage"]
                        and precision > best_result["precision"]
                    )
                ):
                    best_result = {
                        "confidence_threshold": float(
                            confidence_threshold
                        ),
                        "margin_threshold": float(
                            margin_threshold
                        ),
                        "precision": precision,
                        "coverage": float(coverage),
                        "accepted_count": accepted_count,
                        "total_count": len(y_val)
                    }

        if best_result is None:
            raise ValueError(
                f"No threshold combination achieved "
                f"{TARGET_PRECISION:.0%} validation precision. "
                "Review model performance or lower TARGET_PRECISION."
            )

        logger.info(
            "Threshold tuning completed",
            extra={
                "event": "ml_threshold_tuning",
                "data": best_result
            }
        )

        return best_result

    def _evaluate(self, model, X_test, y_test, thresholds):
        probabilities = model.predict_proba(X_test)

        predictions = model.predict(X_test)

        ranked_indices = np.argsort(
            probabilities,
            axis=1
        )[:, ::-1]

        best_indices = ranked_indices[:, 0]

        best_scores = probabilities[
            np.arange(len(probabilities)),
            best_indices
        ]

        if probabilities.shape[1] > 1:
            second_scores = probabilities[
                np.arange(len(probabilities)),
                ranked_indices[:, 1]
            ]
        else:
            second_scores = np.zeros(len(probabilities))

        margins = best_scores - second_scores

        accepted = (
            (best_scores >= thresholds["confidence_threshold"])
            & (margins >= thresholds["margin_threshold"])
        )

        correct = y_test[
            np.arange(len(y_test)),
            best_indices
        ].astype(bool)

        accepted_count = int(np.sum(accepted))

        accepted_precision = (
            float(np.mean(correct[accepted]))
            if accepted_count > 0
            else 0.0
        )

        results = {
            "subset_accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "macro_precision": float(
                precision_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            ),
            "macro_recall": float(
                recall_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            ),
            "micro_f1": float(
                f1_score(
                    y_test,
                    predictions,
                    average="micro",
                    zero_division=0
                )
            ),
            "accepted_precision": accepted_precision,
            "local_coverage": float(
                accepted_count / len(X_test)
            ),
            "llm_fallback_rate": float(
                1 - accepted_count / len(X_test)
            ),
            "locally_accepted": accepted_count,
            "total_test_examples": len(X_test)
        }

        return results

    def train(self):
        texts, labels, groups = self._load_data()

        (
            X_train,
            X_val,
            X_test,
            y_train,
            y_val,
            y_test,
            label_binarizer
        ) = self._split_data(texts, labels, groups)

        model = self._build_model()

        logger.info(
            "Training calibrated Linear SVM",
            extra={
                "event": "ml_training_start",
                "data": {
                    "training_examples": len(X_train),
                    "categories": list(label_binarizer.classes_)
                }
            }
        )

        model.fit(X_train, y_train)

        # Select thresholds using validation data only.
        thresholds = self._find_thresholds(
            model,
            X_val,
            y_val
        )

        # Evaluate once using the untouched test data.
        test_metrics = self._evaluate(
            model,
            X_test,
            y_test,
            thresholds
        )

        logger.info(
            "Final SVM test evaluation",
            extra={
                "event": "ml_test_evaluation",
                "data": test_metrics
            }
        )

        ML_MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save the model and its tuned thresholds together.
        joblib.dump(
            {
                "model": model,
                "label_binarizer": label_binarizer,
                "thresholds": thresholds,
                "test_metrics": test_metrics
            },
            ML_MODEL_FILE
        )

        # Save a separate human-readable experiment report.
        report_path = ML_MODEL_DIR / "training_report.json"

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "algorithm": "Calibrated Linear SVM",
                    "feature_extraction": "TF-IDF",
                    "classification_strategy": "One-vs-Rest",
                    "dataset": "OPP-115",
                    "split": {
                        "training": len(X_train),
                        "validation": len(X_val),
                        "testing": len(X_test)
                    },
                    "thresholds": thresholds,
                    "test_metrics": test_metrics
                },
                file,
                indent=4,
                ensure_ascii=False
            )

        logger.info(
            "SVM training completed",
            extra={
                "event": "ml_training_complete",
                "data": {
                    "model_path": str(ML_MODEL_FILE),
                    "report_path": str(report_path),
                    "thresholds": thresholds
                }
            }
        )

        return model, label_binarizer, thresholds


if __name__ == "__main__":
    ModelTrainer().train()




    # python -m ml.trainer