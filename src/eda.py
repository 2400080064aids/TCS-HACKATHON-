"""Exploratory Data Analysis (EDA) and visualization generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns  # type: ignore

    HAS_SEABORN = True
except ImportError:
    sns = None
    HAS_SEABORN = False

from src.data_loader import (
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    TARGET_COL,
    format_inspection_summary,
    inspect_dataset,
    load_dataset,
)

DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


def _apply_plot_style() -> None:
    if HAS_SEABORN:
        sns.set_theme(style="whitegrid")
    else:
        plt.style.use("ggplot")


def plot_target_distribution(df: pd.DataFrame, reports_dir: Path) -> Path:
    """Plot class distribution and imbalance for `failure_next_4h` vs `Machine failure`."""
    _apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    counts_4h = df[TARGET_COL].value_counts().sort_index()
    bars0 = axes[0].bar(
        ["No Failure (0)", "Failure Next 4h (1)"],
        [counts_4h.get(0, 0), counts_4h.get(1, 0)],
        color=["#3b82f6", "#ef4444"],
    )
    axes[0].set_title(f"Target Class Distribution: {TARGET_COL}")
    axes[0].set_ylabel("Row Count")
    for bar in bars0:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 120,
            f"{int(h)} ({h / len(df):.1%})",
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylim(0, len(df) * 1.05)

    counts_mf = df["Machine failure"].value_counts().sort_index()
    bars1 = axes[1].bar(
        ["Normal (0)", "Machine Failure (1)"],
        [counts_mf.get(0, 0), counts_mf.get(1, 0)],
        color=["#10b981", "#f59e0b"],
    )
    axes[1].set_title("Original AI4I Target: Machine failure")
    axes[1].set_ylabel("Row Count")
    for bar in bars1:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 120,
            f"{int(h)} ({h / len(df):.1%})",
            ha="center",
            fontsize=9,
        )
    axes[1].set_ylim(0, len(df) * 1.05)

    fig.suptitle("Class Imbalance Analysis (n = 10,000)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = reports_dir / "target_distribution.png"
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_numerical_distributions(df: pd.DataFrame, reports_dir: Path) -> Path:
    """Plot histograms for all 10 prediction-time numerical features."""
    _apply_plot_style()
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5))
    axes_flat = axes.flatten()

    for idx, col in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        ax.hist(df[col].dropna(), bins=30, color="#2563eb", alpha=0.8, edgecolor="white")
        ax.set_title(col, fontsize=9.5)
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=8)

    fig.suptitle("Numerical Feature Distributions (Original + Synthetic)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = reports_dir / "numerical_distributions.png"
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, reports_dir: Path) -> Path:
    """Plot Pearson correlation heatmap of numerical features and failure targets."""
    _apply_plot_style()
    cols = NUMERIC_FEATURES + ["Machine failure", TARGET_COL]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    if HAS_SEABORN:
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            ax=ax,
            annot_kws={"size": 7.5},
        )
    else:
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(cols, fontsize=8)
        for i in range(len(cols)):
            for j in range(len(cols)):
                val = corr.values[i, j]
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color="black" if abs(val) < 0.6 else "white",
                    fontsize=7.5,
                )

    ax.set_title("Feature & Target Correlation Heatmap", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = reports_dir / "correlation_heatmap.png"
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_failure_vs_nonfailure(df: pd.DataFrame, reports_dir: Path) -> Path:
    """Compare key feature distributions by `failure_next_4h` and Product Type."""
    _apply_plot_style()
    compare_cols = [
        "Tool wear [min]",
        "Air temperature [K]",
        "vibration",
        "Torque [Nm]",
        "pressure",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    axes_flat = axes.flatten()

    for idx, col in enumerate(compare_cols):
        ax = axes_flat[idx]
        neg_vals = df.loc[df[TARGET_COL] == 0, col]
        pos_vals = df.loc[df[TARGET_COL] == 1, col]
        ax.boxplot([neg_vals, pos_vals], tick_labels=["No Failure (0)", "Next 4h (1)"])
        ax.set_title(f"{col} by {TARGET_COL}", fontsize=9.5)
        ax.set_ylabel(col, fontsize=8.5)

    # 6th subplot: failure rate by Product Type
    ax_type = axes_flat[5]
    type_rates = df.groupby("Type")[TARGET_COL].mean().reindex(["L", "M", "H"])
    bars = ax_type.bar(type_rates.index, type_rates.values * 100, color=["#64748b", "#0ea5e9", "#6366f1"])
    ax_type.set_title(f"{TARGET_COL} Rate by Product Type", fontsize=9.5)
    ax_type.set_ylabel("Positive Rate (%)")
    for bar in bars:
        h = bar.get_height()
        ax_type.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}%", ha="center", fontsize=8.5)
    ax_type.set_ylim(0, max(type_rates.values * 100) * 1.25)

    fig.suptitle("Failure Next 4h vs Non-Failure Feature Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = reports_dir / "failure_vs_nonfailure.png"
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_pre_failure_timeline_audit(df: pd.DataFrame, reports_dir: Path) -> Path:
    """Visualize target-construction audit: failure clustering across machines and flat pre-failure residuals."""
    _apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Left: failure rate across machines MCH-001..MCH-100
    tmp = df.copy()
    tmp["mch_num"] = tmp["machine_id"].str.replace("MCH-", "", regex=False).astype(int)
    mch_rates = tmp.groupby("mch_num")[TARGET_COL].mean()
    axes[0].plot(mch_rates.index, mch_rates.values * 100, color="#dc2626", linewidth=1.6)
    axes[0].axvspan(41, 48, color="#fecaca", alpha=0.5, label="MCH-041..048 (Heatwave cluster)")
    axes[0].axvline(70.5, color="#1d4ed8", linestyle="--", label="Train/Val split (MCH-070)")
    axes[0].axvline(85.5, color="#047857", linestyle="--", label="Val/Test split (MCH-085)")
    axes[0].set_title(f"Chronological Shift: {TARGET_COL} Rate by Machine Block")
    axes[0].set_xlabel("Machine Index (MCH-001 to MCH-100)")
    axes[0].set_ylabel("Positive Rate (%)")
    axes[0].legend(fontsize=8)

    # Right: pre-failure sensor trend (hours_to_failure 1..10)
    ts = pd.to_datetime(tmp["timestamp"])
    f_ts = pd.to_datetime(tmp["failure_timestamp"], errors="coerce")
    tmp["hours_to_failure"] = (f_ts - ts).dt.total_seconds() / 3600.0
    window = tmp[tmp["hours_to_failure"].between(1, 10)]
    grp = window.groupby("hours_to_failure")[["vibration", "machine_load"]].mean()
    axes[1].plot(grp.index, grp["vibration"], marker="o", label="Mean vibration", color="#7c3aed")
    axes[1].plot(grp.index, grp["machine_load"], marker="s", label="Mean machine_load", color="#0891b2")
    axes[1].axvline(4.5, color="#dc2626", linestyle=":", label="4h prediction boundary")
    axes[1].invert_xaxis()
    axes[1].set_title("Synthetic Sensor Mean 10h -> 1h Before Failure")
    axes[1].set_xlabel("Hours Before Failure Timestamp")
    axes[1].set_ylabel("Sensor Mean")
    axes[1].legend(fontsize=8)

    fig.suptitle("Target-Construction & Temporal Audit", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = reports_dir / "pre_failure_timeline_check.png"
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def run_eda(
    data_path: str | Path | None = None,
    reports_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute full EDA, save visualizations and summary text to `reports/`."""
    out_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    audit = inspect_dataset(df)
    summary_text = format_inspection_summary(audit)

    # Add class imbalance & failure-vs-nonfailure stats to EDA text
    pos_count = audit["target_distribution_failure_next_4h"].get(1, 0)
    neg_count = audit["target_distribution_failure_next_4h"].get(0, 0)
    imbalance_ratio = neg_count / max(pos_count, 1)
    means_by_target = df.groupby(TARGET_COL)[NUMERIC_FEATURES].mean().round(4)

    eda_text_lines = [
        summary_text,
        "",
        "=== CLASS IMBALANCE SUMMARY ===",
        f"Negative (0): {neg_count}, Positive (1): {pos_count}, Ratio (neg:pos) = {imbalance_ratio:.2f}:1",
        "",
        "=== MEAN FEATURE VALUES BY failure_next_4h ===",
        means_by_target.T.to_string(),
        "",
        "=== TOP CORRELATIONS WITH failure_next_4h ===",
        df[NUMERIC_FEATURES + [TARGET_COL]].corr()[TARGET_COL].sort_values(ascending=False).round(4).to_string(),
    ]
    eda_summary_path = out_dir / "eda_summary.txt"
    eda_summary_path.write_text("\n".join(eda_text_lines), encoding="utf-8")

    generated_files = {
        "eda_summary": str(eda_summary_path),
        "target_distribution": str(plot_target_distribution(df, out_dir)),
        "numerical_distributions": str(plot_numerical_distributions(df, out_dir)),
        "correlation_heatmap": str(plot_correlation_heatmap(df, out_dir)),
        "failure_vs_nonfailure": str(plot_failure_vs_nonfailure(df, out_dir)),
        "pre_failure_timeline_check": str(plot_pre_failure_timeline_audit(df, out_dir)),
    }

    return {"audit": audit, "generated_files": generated_files}


if __name__ == "__main__":
    result = run_eda()
    print("EDA completed. Generated files:")
    for key, path in result["generated_files"].items():
        print(f"  {key}: {path}")
