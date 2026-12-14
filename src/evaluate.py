"""Model evaluation metrics, diagnostic plots, and evaluation report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics focusing on failure-class performance."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    y_pred = (probs >= threshold).astype(int)

    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    roc_auc = float(roc_auc_score(y_t, probs)) if len(np.unique(y_t)) > 1 else None
    pr_auc = float(average_precision_score(y_t, probs)) if len(np.unique(y_t)) > 1 else None

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_t, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "positive_rate": round(float(y_t.mean()), 4),
        "confusion_matrix": cm.tolist(),
    }


def extract_feature_importance(
    model: Any,
    feature_names: list[str],
    X_val_transformed: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    """Extract sorted (feature_name, importance) pairs for linear or tree models."""
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    elif X_val_transformed is not None and y_val is not None:
        from sklearn.inspection import permutation_importance

        perm = permutation_importance(
            model,
            X_val_transformed,
            y_val,
            n_repeats=5,
            random_state=42,
            scoring="average_precision",
        )
        importances = np.maximum(perm.importances_mean, 0.0)
    else:
        return [(name, 0.0) for name in feature_names]

    pairs = sorted(
        zip(feature_names, [float(v) for v in importances]),
        key=lambda item: item[1],
        reverse=True,
    )
    return pairs


def plot_feature_importance(
    importance_pairs: list[tuple[str, float]],
    model_name: str,
    out_path: Path,
) -> Path:
    """Save horizontal bar chart of feature importances to `reports/feature_importance.png`."""
    names = [p[0] for p in reversed(importance_pairs)]
    values = [p[1] for p in reversed(importance_pairs)]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(names, values, color="#2563eb", alpha=0.88)
    ax.set_title(f"Feature Importance ({model_name})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance Score (Higher = Stronger Contribution)")
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_model_comparison_curves(
    val_curves: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> Path:
    """Plot Validation ROC and Precision-Recall curves for all compared models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for name, (y_true, y_prob) in val_curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_val = roc_auc_score(y_true, y_prob)
        axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC={roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_val = average_precision_score(y_true, y_prob)
        axes[1].plot(rec, prec, linewidth=1.8, label=f"{name} (AP={pr_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    axes[0].set_title("Validation ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=8)

    base_rate = float(np.mean(next(iter(val_curves.values()))[0]))
    axes[1].axhline(base_rate, color="gray", linestyle="--", linewidth=1, label=f"Baseline ({base_rate:.3f})")
    axes[1].set_title("Validation Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    fig.suptitle("Chronological Validation Model Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def write_evaluation_report(
    out_path: Path,
    dataset_audit_text: str,
    split_summary: dict[str, dict[str, object]],
    model_results: dict[str, dict[str, Any]],
    best_model_name: str,
    selection_reason: str,
    threshold_info: dict[str, Any],
    xgboost_note: str,
    importance_pairs: list[tuple[str, float]],
) -> Path:
    """Write comprehensive human-readable evaluation report."""
    lines = [
        "========================================================================",
        "MACHINE FAILURE PREDICTION MODULE - EVALUATION & DATA AUDIT REPORT",
        "========================================================================",
        "",
        dataset_audit_text,
        "",
        "=== CHRONOLOGICAL MACHINE-AWARE SPLIT SUMMARY ===",
    ]
    for split_name, info in split_summary.items():
        lines.append(
            f"- {split_name.upper():10s}: rows={info['n_rows']}, machines={info['n_machines']}, "
            f"positives={info['positive_count']} ({info['positive_rate']:.2%}), "
            f"window=[{info['start_timestamp']} .. {info['end_timestamp']}]"
        )

    lines.extend(
        [
            "",
            "=== MODEL COMPARISON (CHRONOLOGICAL VALIDATION & TEST) ===",
            f"XGBoost availability: {xgboost_note}",
            "",
        ]
    )

    for model_name, res in model_results.items():
        val_m = res["validation_default_threshold"]
        test_m = res["test_default_threshold"]
        lines.append(f"Model: {model_name}")
        lines.append(
            f"  Val  (@0.50): Precision={val_m['precision']:.4f}, Recall={val_m['recall']:.4f}, "
            f"F1={val_m['f1_score']:.4f}, ROC-AUC={val_m['roc_auc']}, PR-AUC={val_m['pr_auc']}, "
            f"CM={val_m['confusion_matrix']}"
        )
        lines.append(
            f"  Test (@0.50): Precision={test_m['precision']:.4f}, Recall={test_m['recall']:.4f}, "
            f"F1={test_m['f1_score']:.4f}, ROC-AUC={test_m['roc_auc']}, PR-AUC={test_m['pr_auc']}, "
            f"CM={test_m['confusion_matrix']}"
        )

    best_cal_val = model_results[best_model_name]["validation_calibrated_high"]
    best_cal_test = model_results[best_model_name]["test_calibrated_high"]
    lines.extend(
        [
            "",
            "=== SELECTED BEST MODEL ===",
            f"Selected Model: {best_model_name}",
            f"Selection Rationale: {selection_reason}",
            "",
            "=== VALIDATION-CALIBRATED RISK THRESHOLDS ===",
            f"Method: {threshold_info['method']}",
            f"LOW    : probability < {threshold_info['low_threshold']:.4f}",
            f"MEDIUM : {threshold_info['low_threshold']:.4f} <= probability < {threshold_info['high_threshold']:.4f}",
            f"HIGH   : probability >= {threshold_info['high_threshold']:.4f}",
            f"Best Model Val  @HIGH ({threshold_info['high_threshold']:.4f}): "
            f"Precision={best_cal_val['precision']:.4f}, Recall={best_cal_val['recall']:.4f}, "
            f"F1={best_cal_val['f1_score']:.4f}, CM={best_cal_val['confusion_matrix']}",
            f"Best Model Test @HIGH ({threshold_info['high_threshold']:.4f}): "
            f"Precision={best_cal_test['precision']:.4f}, Recall={best_cal_test['recall']:.4f}, "
            f"F1={best_cal_test['f1_score']:.4f}, CM={best_cal_test['confusion_matrix']}",
            "",
            f"=== TOP FEATURES ({best_model_name}) ===",
        ]
    )
    for feat, score in importance_pairs:
        lines.append(f"  {feat:30s}: {score:.6f}")

    lines.extend(
        [
            "",
            "=== LIMITATIONS & RECOMMENDED SYNTHETIC DATA IMPROVEMENTS ===",
            "1. `failure_next_4h` was generated by slicing static AI4I 2020 rows into 100-hour",
            "   machine blocks and marking 1..4 hours before each `Machine failure == 1`.",
            "2. Added synthetic sensors (`vibration`, `pressure`, `machine_load`) were generated",
            "   from current-row AI4I features + noise and contain NO pre-failure degradation ramp.",
            "3. `Torque` and `Rotational speed` are i.i.d. per row in AI4I 2020, so predictive",
            "   signal for `failure_next_4h` comes primarily from slow-drifting `Tool wear` and",
            "   `Air temperature` (and non-stationary heatwave clustering in MCH-041..MCH-048).",
            "4. Right-censoring occurs in the final 4 hours of each 100h block (`hour 99` rate = 0%).",
            "5. Recommended fix for realistic predictive maintenance simulation:",
            "   - Simulate continuous concurrent multi-machine physical state trajectories.",
            "   - Inject progressive sensor degradation ramps (e.g., rising vibration/temperature",
            "     drift) 4-12 hours prior to failure events.",
            "   - Reset `days_since_maintenance` and `Tool wear` after maintenance/repair events.",
            "   - Ensure failure lookahead extends smoothly beyond evaluation cutoffs without",
            "     artificial boundary truncation.",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
