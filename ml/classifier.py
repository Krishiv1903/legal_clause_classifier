
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from config import (
    ML_MODEL_FILE,
    ML_CONFIDENCE_THRESHOLD,
    ML_MARGIN_THRESHOLD
)
from logger import logger


class LocalClassifier:
    def __init__(self):
        self.confidence_threshold = ML_CONFIDENCE_THRESHOLD
        self.margin_threshold = ML_MARGIN_THRESHOLD
        self.model: Pipeline | None = None
        self.label_binarizer: MultiLabelBinarizer | None = None
        self.load()

    def load(self):
        if not ML_MODEL_FILE.exists() or ML_MODEL_FILE.stat().st_size == 0:
            raise FileNotFoundError(
                f"ML model not found or empty: {ML_MODEL_FILE}"
            )

        saved = joblib.load(ML_MODEL_FILE)
        thresholds = saved.get("thresholds", {})

        self.confidence_threshold = ML_CONFIDENCE_THRESHOLD
        self.margin_threshold = ML_MARGIN_THRESHOLD

        model = saved.get("model")
        label_binarizer = saved.get("label_binarizer")

        if model is None or label_binarizer is None:
            raise ValueError(
                "Saved ML model or label binarizer is invalid."
            )

        self.model = model
        self.label_binarizer = label_binarizer

        logger.info(
            "Local SVM classifier loaded",
            extra={
                "event": "ml_model_loaded",
                "data": {
                    "algorithm": "Calibrated Linear SVM",
                    "categories": int(len(label_binarizer.classes_))
                }
            }
        )

    def predict(self, text: str) -> dict:
        if self.model is None or self.label_binarizer is None:
            raise RuntimeError(
                "Local classifier has not been initialized."
            )

        probabilities = self.model.predict_proba([text])[0]
        categories = self.label_binarizer.classes_

        ranked = sorted(
            zip(categories, probabilities),
            key=lambda item: item[1],
            reverse=True
        )

        best_category, confidence = ranked[0]

        second_confidence = (
            float(ranked[1][1])
            if len(ranked) > 1
            else 0.0
        )

        confidence = float(confidence)
        margin = float(confidence - second_confidence)

        accepted = bool(
            confidence >= self.confidence_threshold
            and margin >= self.margin_threshold
        )

        return {
            "category": str(best_category),
            "confidence": confidence,
            "margin": margin,
            "accepted": accepted,
            "reason": (
                "Classified by the local calibrated SVM model."
                if accepted
                else "Local SVM prediction is uncertain; LLM classification required."
            )
        }
