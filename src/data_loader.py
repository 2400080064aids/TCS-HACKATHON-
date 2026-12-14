"""Dataset loading, schema validation, and target-construction inspection utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020_augmented_synthetic_timeline.csv"

TARGET_COL = "failure_next_4h"

NUMERIC_FEATURES: list[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "vibration",
    "pressure",
    "machine_load",
    "operating_hours",
    "days_since_maintenance",
]

CATEGORICAL_FEATURES: list[str] = ["Type"]

MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

IDENTIFIER_AND_TIME_COLS: list[str] = [
    "UDI",
    "Product ID",
    "machine_id",
    "timestamp",
]

# Columns that contain failure labels at t, future timestamps, or dataset metadata.
# Strictly excluded from model inputs to prevent data leakage.
EXCLUDED_LEAKAGE_AND_METADATA_COLS: list[str] = [
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
    "failure_event_timestamp",
    "failure_timestamp",
    "synthetic_data_flag",
    "dataset_note",
]

REQUIRED_DATASET_COLS: list[str] = (
    IDENTIFIER_AND_TIME_COLS
    + MODEL_FEATURES
    + EXCLUDED_LEAKAGE_AND_METADATA_COLS
    + [TARGET_COL]
)


def load_dataset(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load the augmented AI4I 2020 synthetic timeline CSV in read-only mode.

    Args:
        data_path: Optional path to the CSV file. Defaults to the project dataset.

    Returns:
        DataFrame with parsed timestamp columns (`timestamp_dt` is NOT added in place
        to keep schema clean; callers can parse `timestamp` as needed).
    """
    path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in REQUIRED_DATASET_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect dataset dimensions, quality, target distribution, and target construction.

    Specifically checks how `failure_next_4h` relates to `Machine failure`,
    `failure_timestamp`, `UDI`, `machine_id`, and synthetic sensor residuals.
    """
    ts = pd.to_datetime(df["timestamp"])
    f_ts = pd.to_datetime(df["failure_timestamp"], errors="coerce")
    hours_to_failure = (f_ts - ts).dt.total_seconds() / 3600.0

    expected_mch = "MCH-" + ((df["UDI"] - 1) // 100 + 1).astype(str).str.zfill(3)
    udi_block_match = int((df["machine_id"] == expected_mch).sum())

    row_in_mch = (df["UDI"] - 1) % 100
    last_hour_pos_rate = float(df.loc[row_in_mch == 99, TARGET_COL].mean())
    earlier_pos_rate = float(df.loc[row_in_mch < 96, TARGET_COL].mean())

    mch_failure_counts = df.groupby("machine_id")["Machine failure"].sum()
    heatwave_mchs = [f"MCH-{i:03d}" for i in range(41, 49)]
    heatwave_failures = int(mch_failure_counts.reindex(heatwave_mchs, fill_value=0).sum())

    # Check if synthetic sensors carry pre-failure signal beyond current-row AI4I features
    orig_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
    ]
    X_orig = np.column_stack([np.ones(len(df)), df[orig_cols].to_numpy(dtype=float)])
    sensor_residual_diffs: dict[str, dict[str, float]] = {}
    for sensor in ["vibration", "pressure", "machine_load"]:
        y_s = df[sensor].to_numpy(dtype=float)
        coef, *_ = np.linalg.lstsq(X_orig, y_s, rcond=None)
        resid = y_s - X_orig @ coef
        ss_tot = float(np.sum((y_s - y_s.mean()) ** 2))
        ss_res = float(np.sum(resid ** 2))
        r2_orig = 1.0 - (ss_res / ss_tot if ss_tot > 0 else 0.0)
        mask_pos = df[TARGET_COL].to_numpy() == 1
        sensor_residual_diffs[sensor] = {
            "r2_from_current_row_ai4i": round(r2_orig, 4),
            "resid_mean_pos": round(float(resid[mask_pos].mean()), 6),
            "resid_mean_neg": round(float(resid[~mask_pos].mean()), 6),
        }

    fn4_counts = df[TARGET_COL].value_counts().to_dict()
    mf_counts = df["Machine failure"].value_counts().to_dict()

    return {
        "shape": tuple(df.shape),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": df.isna().sum().to_dict(),
        "duplicates": {
            "full_rows": int(df.duplicated().sum()),
            "udi": int(df["UDI"].duplicated().sum()),
            "product_id": int(df["Product ID"].duplicated().sum()),
            "machine_timestamp": int(df.duplicated(subset=["machine_id", "timestamp"]).sum()),
        },
        "target_distribution_failure_next_4h": {int(k): int(v) for k, v in fn4_counts.items()},
        "failure_next_4h_positive_rate": round(float(df[TARGET_COL].mean()), 4),
        "machine_failure_distribution": {int(k): int(v) for k, v in mf_counts.items()},
        "basic_statistics": df[NUMERIC_FEATURES].describe().round(4).to_dict(),
        "target_construction_audit": {
            "udi_to_machine_100row_block_matches": udi_block_match,
            "total_rows": int(len(df)),
            "n_machines": int(df["machine_id"].nunique()),
            "hours_to_failure_when_fn4_1_min": float(hours_to_failure[df[TARGET_COL] == 1].min()),
            "hours_to_failure_when_fn4_1_max": float(hours_to_failure[df[TARGET_COL] == 1].max()),
            "hours_to_failure_when_fn4_0_min": float(
                hours_to_failure[(df[TARGET_COL] == 0) & f_ts.notna()].min()
            ),
            "last_hour_fn4_rate": round(last_hour_pos_rate, 4),
            "hours_0_to_95_fn4_rate": round(earlier_pos_rate, 4),
            "heatwave_mch041_to_048_failures": heatwave_failures,
            "total_machine_failures": int(df["Machine failure"].sum()),
            "synthetic_sensor_residual_audit": sensor_residual_diffs,
        },
    }


def format_inspection_summary(audit: dict[str, Any]) -> str:
    """Format dataset inspection audit into a readable text report."""
    lines = [
        "=== DATASET INSPECTION SUMMARY ===",
        f"Shape: {audit['shape'][0]} rows x {audit['shape'][1]} columns",
        f"Duplicates: {audit['duplicates']}",
        f"Missing values (non-zero only): "
        f"{ {k: v for k, v in audit['missing_values'].items() if v > 0} }",
        f"Target (`{TARGET_COL}`) distribution: {audit['target_distribution_failure_next_4h']} "
        f"(positive rate = {audit['failure_next_4h_positive_rate']:.2%})",
        f"Original `Machine failure` distribution: {audit['machine_failure_distribution']}",
        "",
        "=== TARGET CONSTRUCTION & DATA QUALITY AUDIT ===",
    ]
    tc = audit["target_construction_audit"]
    lines.extend(
        [
            f"- UDI-to-machine_id 100-row sequential block match: "
            f"{tc['udi_to_machine_100row_block_matches']}/{tc['total_rows']} rows "
            f"across {tc['n_machines']} machines.",
            f"- When `{TARGET_COL} == 1`, `(failure_timestamp - timestamp)` is strictly "
            f"{tc['hours_to_failure_when_fn4_1_min']:.0f}h to "
            f"{tc['hours_to_failure_when_fn4_1_max']:.0f}h; when `0` (and non-null), "
            f"minimum is {tc['hours_to_failure_when_fn4_0_min']:.0f}h.",
            f"- Right-censoring artifact: positive rate is {tc['hours_0_to_95_fn4_rate']:.2%} "
            f"in machine hours 0..95, dropping to {tc['last_hour_fn4_rate']:.2%} at hour 99.",
            f"- Non-stationary failure cluster: MCH-041..MCH-048 contain "
            f"{tc['heatwave_mch041_to_048_failures']}/{tc['total_machine_failures']} "
            f"({tc['heatwave_mch041_to_048_failures'] / tc['total_machine_failures']:.1%}) "
            "of all failures (AI4I 2020 heatwave segment).",
            "- Synthetic sensors (`vibration`, `pressure`, `machine_load`) explained by current-row "
            "AI4I features (R2) with near-zero pre-failure residual shift:",
        ]
    )
    for sensor, stats in tc["synthetic_sensor_residual_audit"].items():
        lines.append(
            f"  * {sensor}: R2={stats['r2_from_current_row_ai4i']:.4f}, "
            f"resid_mean(pos)={stats['resid_mean_pos']:+.6f}, "
            f"resid_mean(neg)={stats['resid_mean_neg']:+.6f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    dataset = load_dataset()
    summary = inspect_dataset(dataset)
    print(format_inspection_summary(summary))
