import numpy as np
from sklearn.metrics import precision_score

def find_best_thresholds(
    model,
    X_val,
    y_val,
    label_binarizer,
    target_precision=0.90
):
    """
    Find confidence and margin thresholds that maximize local
    classification coverage while meeting the target precision.

    y_val must contain the ground-truth multi-label validation targets.
    """

    probabilities = model.predict_proba(X_val)
    categories = label_binarizer.classes_

    if probabilities.shape[1] != len(categories):
        raise ValueError("Model and label-binarizer categories do not match.")

    ranked_indices = np.argsort(probabilities, axis=1)[:, ::-1]

    best_indices = ranked_indices[:, 0]
    best_scores = probabilities[
        np.arange(len(probabilities)),
        best_indices
    ]

    second_scores = (
        probabilities[
            np.arange(len(probabilities)),
            ranked_indices[:, 1]
        ]
        if probabilities.shape[1] > 1
        else np.zeros(len(probabilities))
    )

    margins = best_scores - second_scores

    # A top-ranked category is correct if it is among the ground-truth labels.
    correct = y_val[
        np.arange(len(y_val)),
        best_indices
    ].astype(bool)

    best_result = None

    for confidence_threshold in np.arange(0.30, 0.96, 0.01):
        for margin_threshold in np.arange(0.00, 0.51, 0.01):

            accepted = (
                (best_scores >= confidence_threshold)
                & (margins >= margin_threshold)
            )

            accepted_count = int(np.sum(accepted))

            if accepted_count == 0:
                continue

            precision = float(np.mean(correct[accepted]))
            coverage = float(accepted_count / len(y_val))

            if precision < target_precision:
                continue

            if (
                best_result is None
                or coverage > best_result["coverage"]
            ):
                best_result = {
                    "confidence_threshold": float(confidence_threshold),
                    "margin_threshold": float(margin_threshold),
                    "precision": precision,
                    "coverage": coverage,
                    "accepted_count": accepted_count,
                    "total_count": len(y_val)
                }

    if best_result is None:
        raise ValueError(
            f"No threshold combination achieved "
            f"{target_precision:.0%} precision. "
            "Try a lower target or improve the classifier."
        )

    print("\nBest threshold combination")
    print("--------------------------")
    print(
        f"Confidence threshold: "
        f"{best_result['confidence_threshold']:.2f}"
    )
    print(
        f"Margin threshold: "
        f"{best_result['margin_threshold']:.2f}"
    )
    print(f"Precision: {best_result['precision']:.4f}")
    print(f"Coverage: {best_result['coverage']:.2%}")
    print(
        f"Locally accepted: "
        f"{best_result['accepted_count']}/{best_result['total_count']}"
    )

    return best_result
