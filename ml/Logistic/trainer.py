import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.pipeline import Pipeline
from config import ML_MODEL_FILE, ML_MODEL_DIR
from datasets.loader import DatasetLoader
from ml.category_mapper import map_opp115_categories
import numpy as np
from logger import logger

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

    def train(self):
        logger.info("Loading training data", extra={"event": "ml_training_data_start"})
        examples = DatasetLoader().load_all()

        texts = []
        labels = []

        for item in examples:
            if item.get("dataset") != "OPP-115":
                continue

            categories = map_opp115_categories(
                item.get("dataset_categories", []),
                self.valid_categories
            )

            if not categories or not item.get("text", "").strip():
                continue

            texts.append(item["text"])
            labels.append(categories)

        if len(texts) < 10:
            raise ValueError("Insufficient mapped OPP-115 examples for training.")

        label_binarizer = MultiLabelBinarizer(sparse_output=False)
        y = np.asarray(label_binarizer.fit_transform(labels), dtype=np.int32)

        if len(label_binarizer.classes_) < 2:
            raise ValueError("At least two mapped categories are required.")

        model = Pipeline([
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
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced"
                    )
                )
            )
        ])

        logger.info(
            "Training local classifier",
            extra={
                "event": "ml_training_start",
                "data": {
                    "examples": len(texts),
                    "categories": list(label_binarizer.classes_)
                }
            }
        )

        model.fit(texts, y)

        ML_MODEL_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump({
            "model": model,
            "label_binarizer": label_binarizer
        }, ML_MODEL_FILE)

        logger.info(
            "Local classifier trained",
            extra={
                "event": "ml_training_complete",
                "data": {
                    "examples": len(texts),
                    "categories": len(label_binarizer.classes_),
                    "model_path": str(ML_MODEL_FILE)
                }
            }
        )

        return model, label_binarizer