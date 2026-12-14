"""Validation-calibrated failure risk classification and recommended actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_curve

RISK_ACTIONS: dict[str, str] = {
    "LOW": "Continue normal operation and standard telemetry monitoring.",
    "MEDIUM": (
        "Increase monitoring frequency and prepare maintenance inspection "
        "during the next scheduled window."
    ),
    "HIGH": "Inspect the machine and schedule preventive maintenance.",
}


@dataclass(frozen=True)
class RiskAssessment:
    """Structured risk classification output."""

    failure_probability_next_4h: float
    risk_level: str
    recommended_action: str


def derive_risk_thresholds(
    y_val: np.ndarray | list[int],
    y_val_prob: np.ndarray | list[float],
    target_medium_recall: float = 0.75,
) -> dict[str, Any]:
    """Derive LOW/MEDIUM/HIGH probability thresholds from validation data.

    Method:
    - `high_threshold` maximizes validation F1-score along the precision-recall
      curve (subject to recall >= 0.15 when feasible) to balance failure
      detection recall against false-alarm maintenance cost.
    - `low_threshold` is the highest probability threshold achieving at least
      `target_medium_recall` on the validation set, ensuring most pre-failure
      cases are flagged at least as MEDIUM while keeping LOW below base risk.
    """
    y_true = np.asarray(y_val, dtype=int)
    probs = np.asarray(y_val_prob, dtype=float)

    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    if len(thresholds) == 0:
        return {
            "low_threshold": 0.30,
            "high_threshold": 0.50,
            "method": "fallback_default_due_to_empty_thresholds",
            "val_high_precision": 0.0,
            "val_high_recall": 0.0,
            "val_high_f1": 0.0,
            "val_medium_recall_target": target_medium_recall,
        }

    p_t = precisions[:-1]
    r_t = recalls[:-1]
    denom = np.where((p_t + r_t) > 0, p_t + r_t, 1.0)
    f1_scores = np.where((p_t + r_t) > 0, 2.0 * p_t * r_t / denom, 0.0)

    feasible_high = np.where(r_t >= 0.15)[0]
    if len(feasible_high) > 0:
        best_idx = int(feasible_high[np.argmax(f1_scores[feasible_high])])
    else:
        best_idx = int(np.argmax(f1_scores))

    high_threshold = float(np.clip(thresholds[best_idx], 0.10, 0.95))

    medium_candidates = np.where((r_t >= target_medium_recall) & (thresholds < high_threshold))[0]
    if len(medium_candidates) > 0:
        med_idx = int(medium_candidates[-1])
        low_threshold = float(np.clip(thresholds[med_idx], 0.05, high_threshold - 0.05))
    else:
        low_threshold = float(max(0.05, round(high_threshold * 0.6, 4)))

    if low_threshold >= high_threshold:
        low_threshold = float(max(0.01, high_threshold - 0.05))

    return {
        "low_threshold": round(low_threshold, 4),
        "high_threshold": round(high_threshold, 4),
        "method": (
            f"Validation PR-curve calibration: high_threshold maximizes F1 "
            f"(with recall >= 0.15); low_threshold achieves >= {target_medium_recall:.0%} "
            "validation recall."
        ),
        "val_high_precision": round(float(p_t[best_idx]), 4),
        "val_high_recall": round(float(r_t[best_idx]), 4),
        "val_high_f1": round(float(f1_scores[best_idx]), 4),
        "val_medium_recall_target": target_medium_recall,
    }


def classify_risk(
    probability: float,
    low_threshold: float,
    high_threshold: float,
) -> RiskAssessment:
    """Map a model-predicted failure probability to a risk level and recommended action."""
    if not (0.0 <= probability <= 1.0) or np.isnan(probability):
        raise ValueError(f"Probability must be in [0.0, 1.0], got {probability!r}")
    if not (0.0 <= low_threshold < high_threshold <= 1.0):
        raise ValueError(
            f"Invalid thresholds: low={low_threshold}, high={high_threshold}"
        )

    if probability >= high_threshold:
        level = "HIGH"
    elif probability >= low_threshold:
        level = "MEDIUM"
    else:
        level = "LOW"

    return RiskAssessment(
        failure_probability_next_4h=round(float(probability), 4),
        risk_level=level,
        recommended_action=RISK_ACTIONS[level],
    )
