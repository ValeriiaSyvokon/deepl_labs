"""Quality metrics and paired comparison required by Lab 4."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    class_count: int,
    reference_predictions: np.ndarray | None = None,
) -> dict[str, Any]:
    predictions = np.argmax(logits, axis=1)
    result: dict[str, Any] = {
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=list(range(class_count)),
                average="macro",
                zero_division=0,
            )
        ),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "correct": int(np.sum(predictions == y_true)),
        "total": int(len(y_true)),
    }
    if reference_predictions is not None:
        result["prediction_agreement_with_fp32"] = float(
            np.mean(predictions == reference_predictions)
        )
    result["predictions"] = predictions
    return result


def paired_accuracy_comparison(
    y_true: np.ndarray,
    fp32_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
) -> dict[str, Any]:
    n = int(len(y_true))
    fp32_correct = fp32_predictions == y_true
    candidate_correct = candidate_predictions == y_true
    b = int(np.sum(candidate_correct & ~fp32_correct))
    c = int(np.sum(~candidate_correct & fp32_correct))
    delta = float((b - c) / n)
    paired_se = float(np.sqrt(b + c) / n)
    threshold = float(2.0 * np.sqrt(b + c))
    noise_verdict = (
        "у межах шуму" if abs(b - c) <= threshold else
        ("INT8 краща за FP32" if b > c else "INT8 гірша за FP32")
    )

    p = float(np.mean(fp32_correct))
    single_se = float(np.sqrt(p * (1.0 - p) / n))
    ratio = (single_se / paired_se) if paired_se > 0 else None

    return {
        "n": n,
        "b_int8_correct_fp32_wrong": b,
        "c_int8_wrong_fp32_correct": c,
        "delta_accuracy": delta,
        "paired_se_delta_accuracy": paired_se,
        "paired_interval_approx_95": [delta - 2.0 * paired_se, delta + 2.0 * paired_se],
        "noise_test_left": abs(b - c),
        "noise_test_right": threshold,
        "differs_from_noise": bool(abs(b - c) > threshold),
        "noise_verdict": noise_verdict,
        "fp32_single_model_se": single_se,
        "paired_se_vs_fp32_single_se_ratio": ratio,
    }
