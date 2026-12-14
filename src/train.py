"""Reproducible model training, comparison, selection, and artifact persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.data_loader import (
    CATEGORICAL_FEATURES,
    EXCLUDED_LEAKAGE_AND_METADATA_COLS,
    IDENTIFIER_AND_TIME_COLS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    TARGET_COL,
    format_inspection_summary,
    inspect_dataset,
    load_dataset,
)
from src.evaluate import (
    compute_classification_metrics,
    extract_feature_importance,
    plot_feature_importance,
    plot_model_comparison_curves,
    write_evaluation_report,
)
from src.preprocessing import (
    build_preprocessing_pipeline,
    get_transformed_feature_names,
    split_chronological_by_machine,
)
from src.risk import derive_risk_thresholds

RANDOM_SEED = 42
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


def _build_candidate_models(pos_weight: float) -> tuple[dict[str, Any], str]:
    """Instantiate candidate classifiers with imbalance handling and fixed seeds."""
    models: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=1,
        ),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=5,
            learning_rate=0.05,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
    }

    try:
        from xgboost import XGBClassifier  # type: ignore

        models["XGBClassifier"] = XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
        xgb_note = "XGBoost available and included in comparison."
    except ImportError:
        xgb_note = (
            "XGBoost is not installed/available in this environment; "
            "evaluated LogisticRegression, RandomForestClassifier, and scikit-learn "
            "HistGradientBoostingClassifier instead."
        )

    return models, xgb_note


def train_and_evaluate(
    data_path: str | Path | None = None,
    models_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run full training, chronological validation/test evaluation, and artifact saving."""
    m_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    r_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    audit = inspect_dataset(df)
    audit_text = format_inspection_summary(audit)

    split = split_chronological_by_machine(df, train_frac=0.70, val_frac=0.15)

    # Fit preprocessing strictly on training split
    preprocessor = build_preprocessing_pipeline()
    X_train_proc = preprocessor.fit_transform(split.X_train)
    X_val_proc = preprocessor.transform(split.X_val)
    X_test_proc = preprocessor.transform(split.X_test)
    transformed_names = get_transformed_feature_names(preprocessor)

    n_pos = int(split.y_train.sum())
    n_neg = int(len(split.y_train) - n_pos)
    pos_weight = float(n_neg / max(n_pos, 1))

    candidates, xgb_note = _build_candidate_models(pos_weight=pos_weight)

    trained_models: dict[str, Any] = {}
    model_results: dict[str, dict[str, Any]] = {}
    val_curves: dict[str, tuple[Any, Any]] = {}
    val_probs_by_model: dict[str, Any] = {}
    test_probs_by_model: dict[str, Any] = {}

    for name, clf in candidates.items():
        clf.fit(X_train_proc, split.y_train)
        trained_models[name] = clf

        val_prob = clf.predict_proba(X_val_proc)[:, 1]
        test_prob = clf.predict_proba(X_test_proc)[:, 1]
        val_probs_by_model[name] = val_prob
        test_probs_by_model[name] = test_prob
        val_curves[name] = (split.y_val.to_numpy(), val_prob)

        model_results[name] = {
            "validation_default_threshold": compute_classification_metrics(
                split.y_val, val_prob, threshold=0.50
            ),
            "test_default_threshold": compute_classification_metrics(
                split.y_test, test_prob, threshold=0.50
            ),
        }

    # Select best model on validation PR-AUC (primary for imbalanced failure detection),
    # breaking ties by validation ROC-AUC and F1-score (never accuracy alone).
    best_model_name = max(
        model_results.keys(),
        key=lambda m: (
            model_results[m]["validation_default_threshold"]["pr_auc"] or 0.0,
            model_results[m]["validation_default_threshold"]["roc_auc"] or 0.0,
            model_results[m]["validation_default_threshold"]["f1_score"],
        ),
    )
    best_model = trained_models[best_model_name]

    # Calibrate risk thresholds on validation predictions of the selected model
    threshold_info = derive_risk_thresholds(
        split.y_val.to_numpy(),
        val_probs_by_model[best_model_name],
        target_medium_recall=0.75,
    )
    high_t = float(threshold_info["high_threshold"])

    for name in model_results:
        model_results[name]["validation_calibrated_high"] = compute_classification_metrics(
            split.y_val, val_probs_by_model[name], threshold=high_t
        )
        model_results[name]["test_calibrated_high"] = compute_classification_metrics(
            split.y_test, test_probs_by_model[name], threshold=high_t
        )

    best_val_pr = model_results[best_model_name]["validation_default_threshold"]["pr_auc"]
    best_val_roc = model_results[best_model_name]["validation_default_threshold"]["roc_auc"]
    selection_reason = (
        f"{best_model_name} achieved the highest chronological validation PR-AUC "
        f"({best_val_pr:.4f}) and ROC-AUC ({best_val_roc:.4f}) across imbalanced "
        "failure-next-4h evaluation, offering the strongest precision-recall trade-off."
    )

    importance_pairs = extract_feature_importance(
        best_model,
        transformed_names,
        X_val_transformed=X_val_proc,
        y_val=split.y_val.to_numpy(),
    )

    # Save reports and plots
    fi_plot_path = plot_feature_importance(
        importance_pairs,
        model_name=best_model_name,
        out_path=r_dir / "feature_importance.png",
    )
    curves_plot_path = plot_model_comparison_curves(
        val_curves,
        out_path=r_dir / "model_comparison_curves.png",
    )
    eval_report_path = write_evaluation_report(
        out_path=r_dir / "evaluation_report.txt",
        dataset_audit_text=audit_text,
        split_summary=split.split_summary,
        model_results=model_results,
        best_model_name=best_model_name,
        selection_reason=selection_reason,
        threshold_info=threshold_info,
        xgboost_note=xgb_note,
        importance_pairs=importance_pairs,
    )

    # Persist artifacts using Joblib and JSON
    model_path = m_dir / "best_model.joblib"
    preprocessor_path = m_dir / "preprocessing_pipeline.joblib"
    features_path = m_dir / "selected_features.json"
    metrics_path = m_dir / "evaluation_metrics.json"
    metadata_path = m_dir / "model_metadata.json"

    joblib.dump(best_model, model_path, compress=3)
    joblib.dump(preprocessor, preprocessor_path, compress=3)

    features_payload = {
        "target_column": TARGET_COL,
        "selected_features": MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "transformed_features": transformed_names,
        "excluded_identifier_and_time_columns": IDENTIFIER_AND_TIME_COLS,
        "excluded_leakage_and_metadata_columns": EXCLUDED_LEAKAGE_AND_METADATA_COLS,
    }
    features_path.write_text(json.dumps(features_payload, indent=2), encoding="utf-8")

    metrics_payload = {
        "best_model": best_model_name,
        "selection_reason": selection_reason,
        "xgboost_note": xgb_note,
        "split_summary": split.split_summary,
        "models": model_results,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    metadata_payload = {
        "model_name": best_model_name,
        "training_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "random_seed": RANDOM_SEED,
        "target_column": TARGET_COL,
        "selected_features": MODEL_FEATURES,
        "split_strategy": "Chronological machine-disjoint split (70% train / 15% val / 15% test)",
        "risk_thresholds": threshold_info,
        "evaluation_metrics": {
            "validation": model_results[best_model_name]["validation_calibrated_high"],
            "test": model_results[best_model_name]["test_calibrated_high"],
            "validation_default_0_5": model_results[best_model_name]["validation_default_threshold"],
            "test_default_0_5": model_results[best_model_name]["test_default_threshold"],
        },
        "feature_importance": [
            {"feature": feat, "importance": round(score, 6)}
            for feat, score in importance_pairs
        ],
        "synthetic_data_disclaimer": (
            "Model trained on `ai4i2020_augmented_synthetic_timeline.csv`, which augments "
            "static AI4I 2020 rows with synthetic timelines and sensors. Results are experimental "
            "and do not prove real-world factory predictive performance."
        ),
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return {
        "best_model_name": best_model_name,
        "selection_reason": selection_reason,
        "xgboost_note": xgb_note,
        "threshold_info": threshold_info,
        "model_results": model_results,
        "artifacts": {
            "best_model": str(model_path),
            "preprocessing_pipeline": str(preprocessor_path),
            "selected_features": str(features_path),
            "evaluation_metrics": str(metrics_path),
            "model_metadata": str(metadata_path),
            "evaluation_report": str(eval_report_path),
            "feature_importance_plot": str(fi_plot_path),
            "model_comparison_plot": str(curves_plot_path),
        },
    }


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Best model selected: {summary['best_model_name']}")
    print(f"Selection reason: {summary['selection_reason']}")
    print(f"Risk thresholds: {summary['threshold_info']}")
    print("Artifacts saved:")
    for key, path in summary["artifacts"].items():
        print(f"  {key}: {path}")
