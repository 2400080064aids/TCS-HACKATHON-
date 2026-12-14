"""Leakage-free chronological machine-aware splitting and sklearn preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    CATEGORICAL_FEATURES,
    EXCLUDED_LEAKAGE_AND_METADATA_COLS,
    IDENTIFIER_AND_TIME_COLS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Container for strictly chronological, machine-disjoint train/val/test splits."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    train_machines: list[str]
    val_machines: list[str]
    test_machines: list[str]
    split_summary: dict[str, dict[str, object]]


def assert_no_leakage_columns(feature_cols: list[str]) -> None:
    """Raise ValueError if any excluded leakage, future, or identifier column is in features."""
    forbidden = set(IDENTIFIER_AND_TIME_COLS) | set(EXCLUDED_LEAKAGE_AND_METADATA_COLS) | {TARGET_COL}
    overlap = sorted(forbidden.intersection(feature_cols))
    if overlap:
        raise ValueError(f"Leakage/identifier columns detected in model features: {overlap}")


def extract_features_and_target(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate prediction-time features and target while guarding against leakage."""
    cols = list(feature_cols) if feature_cols is not None else list(MODEL_FEATURES)
    assert_no_leakage_columns(cols)

    missing = [c for c in cols + [target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing expected columns: {missing}")

    X = df[cols].copy()
    y = df[target_col].astype(int).copy()
    return X, y


def split_chronological_by_machine(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> ChronologicalSplit:
    """Split dataset chronologically across disjoint machine blocks.

    Machines are ordered by their earliest timestamp (`min(timestamp)`), which prevents
    both adjacent-hour temporal leakage and same-machine future leakage.
    """
    if train_frac <= 0 or val_frac <= 0 or (train_frac + val_frac) >= 1.0:
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0.")

    work = df.copy()
    work["_ts"] = pd.to_datetime(work["timestamp"])

    machine_order = (
        work.groupby("machine_id")["_ts"]
        .agg(["min", "max"])
        .sort_values("min")
    )
    machines = list(machine_order.index)
    n_machines = len(machines)
    if n_machines < 3:
        raise ValueError("Need at least 3 distinct machines for train/val/test split.")

    train_end = max(1, int(round(n_machines * train_frac)))
    val_end = max(train_end + 1, int(round(n_machines * (train_frac + val_frac))))
    if val_end >= n_machines:
        val_end = n_machines - 1

    train_machines = machines[:train_end]
    val_machines = machines[train_end:val_end]
    test_machines = machines[val_end:]

    train_df = work[work["machine_id"].isin(train_machines)].sort_values(["_ts", "machine_id"])
    val_df = work[work["machine_id"].isin(val_machines)].sort_values(["_ts", "machine_id"])
    test_df = work[work["machine_id"].isin(test_machines)].sort_values(["_ts", "machine_id"])

    # Verify zero machine overlap and strict temporal precedence
    assert set(train_machines).isdisjoint(val_machines)
    assert set(train_machines).isdisjoint(test_machines)
    assert set(val_machines).isdisjoint(test_machines)

    if not (train_df["_ts"].max() < val_df["_ts"].min() and val_df["_ts"].max() < test_df["_ts"].min()):
        raise AssertionError(
            "Chronological machine split violated temporal ordering across splits."
        )

    X_train, y_train = extract_features_and_target(train_df)
    X_val, y_val = extract_features_and_target(val_df)
    X_test, y_test = extract_features_and_target(test_df)

    def _summarize(sub_df: pd.DataFrame, y_sub: pd.Series) -> dict[str, object]:
        return {
            "n_rows": int(len(sub_df)),
            "n_machines": int(sub_df["machine_id"].nunique()),
            "positive_count": int(y_sub.sum()),
            "positive_rate": round(float(y_sub.mean()), 4),
            "start_timestamp": str(sub_df["_ts"].min()),
            "end_timestamp": str(sub_df["_ts"].max()),
        }

    return ChronologicalSplit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_machines=train_machines,
        val_machines=val_machines,
        test_machines=test_machines,
        split_summary={
            "train": _summarize(train_df, y_train),
            "validation": _summarize(val_df, y_val),
            "test": _summarize(test_df, y_test),
        },
    )


def build_preprocessing_pipeline(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build an unfitted scikit-learn ColumnTransformer for prediction-time features.

    Must be fitted strictly on training data to avoid preprocessing leakage.
    """
    num_cols = list(numeric_features) if numeric_features is not None else list(NUMERIC_FEATURES)
    cat_cols = list(categorical_features) if categorical_features is not None else list(CATEGORICAL_FEATURES)
    assert_no_leakage_columns(num_cols + cat_cols)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[["L", "M", "H"]],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return ordered feature names produced by a fitted ColumnTransformer."""
    return [str(name) for name in preprocessor.get_feature_names_out()]
