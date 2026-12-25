"""
Validate per-sample uncertainty signal tables before plotting or thesis export.

This script intentionally starts from small, inspectable truths:
- required result-table contract
- array shape / NaN / finite / constant checks
- deterministic fake metric sanity checks
- one-vs-rest AUROC diagnostics for clean, aleatoric-like, and epistemic-like

It is safe to run before notebooks or dashboards. The script exits non-zero only
for broken contracts that would make plots misleading or empty.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_GLOB = "results/fast_uncertainty_classification_*/per_sample_signals.csv"

IDENTIFIER_COLUMNS = ["group", "clean_label", "is_noisy"]
REQUIRED_SIGNAL_COLUMNS = [
    "msp_uncertainty",
    "predictive_entropy",
    "mutual_info",
    "inverse_mass",
    "inverse_coherence",
    "dominance",
]
OPTIONAL_SIGNAL_COLUMNS = [
    "label_disagreement",
    "noisy_support_ratio",
    "attribution_concentration",
    "cross_class_support",
    "inverse_logit_magnitude",
    "inverse_max_logit",
    "compound_uncertainty",
]
EXPECTED_GROUPS = ["clean", "aleatoric_like", "epistemic_like"]


def _latest_signal_table() -> Path:
    paths = sorted(PROJECT_ROOT.glob(DEFAULT_RESULTS_GLOB))
    if not paths:
        raise FileNotFoundError(
            f"No signal tables found under {PROJECT_ROOT / 'results'} using "
            f"pattern {DEFAULT_RESULTS_GLOB!r}."
        )
    return paths[-1]


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _binary_auroc(scores: np.ndarray, positives: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=float).reshape(-1)
    positives = np.asarray(positives, dtype=bool).reshape(-1)
    finite = np.isfinite(scores)
    scores = scores[finite]
    positives = positives[finite]
    pos_scores = scores[positives]
    neg_scores = scores[~positives]
    if pos_scores.size == 0 or neg_scores.size == 0:
        return float("nan")
    pairwise = (pos_scores[:, None] > neg_scores[None, :]).astype(float)
    ties = (pos_scores[:, None] == neg_scores[None, :]).astype(float) * 0.5
    return float((pairwise + ties).mean())


def _metric_stats(values: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(numeric)
    finite_values = numeric[finite]
    stats: dict[str, Any] = {
        "rows": int(numeric.size),
        "nan_count": int(np.isnan(numeric).sum()),
        "nonfinite_count": int((~finite).sum()),
        "finite_count": int(finite.sum()),
        "unique_finite_count": int(np.unique(finite_values).size) if finite_values.size else 0,
        "is_all_nan": bool(np.isnan(numeric).all()) if numeric.size else True,
        "is_constant": bool(np.unique(finite_values).size <= 1) if finite_values.size else True,
    }
    if finite_values.size:
        stats.update(
            {
                "min": float(np.min(finite_values)),
                "max": float(np.max(finite_values)),
                "mean": float(np.mean(finite_values)),
                "std": float(np.std(finite_values)),
            }
        )
    else:
        stats.update({"min": None, "max": None, "mean": None, "std": None})
    return stats


def _fake_metric_sanity() -> dict[str, float]:
    levels = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    accuracy = 1.0 - levels
    aleatoric = levels
    epistemic = np.ones_like(levels) * 0.2
    return {
        "corr_accuracy_vs_level": _safe_corr(accuracy, levels),
        "corr_aleatoric_vs_level": _safe_corr(aleatoric, levels),
        "corr_epistemic_vs_level": _safe_corr(epistemic, levels),
    }


def _validate_fake_sanity(report: dict[str, Any], errors: list[str]) -> None:
    sanity = report["fake_metric_sanity"]
    if not math.isclose(sanity["corr_accuracy_vs_level"], -1.0, abs_tol=1e-12):
        errors.append("Fake sanity failed: accuracy should correlate -1 with perturbation level.")
    if not math.isclose(sanity["corr_aleatoric_vs_level"], 1.0, abs_tol=1e-12):
        errors.append("Fake sanity failed: aleatoric score should correlate +1 with perturbation level.")
    if not math.isnan(sanity["corr_epistemic_vs_level"]):
        errors.append("Fake sanity failed: constant epistemic score should produce NaN correlation.")


def build_debug_report(csv_path: Path) -> tuple[dict[str, Any], list[str], list[str]]:
    df = pd.read_csv(csv_path)
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        errors.append("Signal table is empty.")

    required_columns = IDENTIFIER_COLUMNS + REQUIRED_SIGNAL_COLUMNS
    missing_required = [column for column in required_columns if column not in df.columns]
    missing_optional = [column for column in OPTIONAL_SIGNAL_COLUMNS if column not in df.columns]
    if missing_required:
        errors.append(f"Missing required columns: {missing_required}")
    if missing_optional:
        warnings.append(f"Missing optional diagnostic columns: {missing_optional}")

    group_counts = df["group"].value_counts(dropna=False).to_dict() if "group" in df.columns else {}
    missing_groups = [group for group in EXPECTED_GROUPS if group not in group_counts]
    if missing_groups:
        errors.append(f"Missing expected groups: {missing_groups}")

    available_signals = [
        column
        for column in REQUIRED_SIGNAL_COLUMNS + OPTIONAL_SIGNAL_COLUMNS
        if column in df.columns
    ]
    metric_stats = {column: _metric_stats(df[column]) for column in available_signals}
    for column in REQUIRED_SIGNAL_COLUMNS:
        if column not in metric_stats:
            continue
        stats = metric_stats[column]
        if stats["finite_count"] == 0:
            errors.append(f"Required metric {column!r} has no finite values.")
        if stats["is_constant"]:
            warnings.append(f"Required metric {column!r} is constant; AUROC/correlation may be uninformative.")
    for column in OPTIONAL_SIGNAL_COLUMNS:
        if column in metric_stats and metric_stats[column]["is_constant"]:
            warnings.append(f"Optional metric {column!r} is constant in this run.")

    auroc_rows: list[dict[str, Any]] = []
    if "group" in df.columns:
        groups = df["group"].astype(str)
        for column in available_signals:
            values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
            auroc_rows.append(
                {
                    "signal": column,
                    "aleatoric_like_auroc": _binary_auroc(values, groups.eq("aleatoric_like").to_numpy()),
                    "epistemic_like_auroc": _binary_auroc(values, groups.eq("epistemic_like").to_numpy()),
                    "clean_auroc": _binary_auroc(values, groups.eq("clean").to_numpy()),
                }
            )

    group_means: dict[str, dict[str, float]] = {}
    if "group" in df.columns and available_signals:
        means = df.groupby("group")[available_signals].mean(numeric_only=True)
        group_means = {
            str(group): {str(column): float(value) for column, value in row.items()}
            for group, row in means.iterrows()
        }

    report: dict[str, Any] = {
        "source_csv": str(csv_path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "group_counts": {str(key): int(value) for key, value in group_counts.items()},
        "available_signals": available_signals,
        "missing_optional_signals": missing_optional,
        "metric_stats": metric_stats,
        "group_means": group_means,
        "one_vs_rest_auroc": auroc_rows,
        "fake_metric_sanity": _fake_metric_sanity(),
    }
    _validate_fake_sanity(report, errors)
    return report, errors, warnings


def _print_report(report: dict[str, Any], errors: list[str], warnings: list[str]) -> None:
    print(f"Source: {report['source_csv']}")
    print(f"Rows: {report['rows']}")
    print(f"Groups: {report['group_counts']}")
    print(f"Signals: {', '.join(report['available_signals'])}")

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  - {warning}")
    if errors:
        print("\nErrors:")
        for error in errors:
            print(f"  - {error}")

    print("\nMetric Stats:")
    for signal, stats in report["metric_stats"].items():
        print(
            f"  {signal:<28} finite={stats['finite_count']:>5} "
            f"nan={stats['nan_count']:>4} unique={stats['unique_finite_count']:>4} "
            f"min={stats['min']} max={stats['max']}"
        )

    print("\nOne-vs-Rest AUROC:")
    for row in report["one_vs_rest_auroc"]:
        print(
            f"  {row['signal']:<28} "
            f"alea={row['aleatoric_like_auroc']:.4f} "
            f"epis={row['epistemic_like_auroc']:.4f} "
            f"clean={row['clean_auroc']:.4f}"
        )

    print("\nFake Metric Sanity:")
    for key, value in report["fake_metric_sanity"].items():
        print(f"  {key}: {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Debug UQ signal metric tables before plotting.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to per_sample_signals.csv. Defaults to the latest fast uncertainty run.",
    )
    parser.add_argument(
        "--write-json",
        action="store_true",
        help="Write metrics_debug_report.json next to the CSV.",
    )
    args = parser.parse_args()

    csv_path = args.csv if args.csv is not None else _latest_signal_table()
    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path
    report, errors, warnings = build_debug_report(csv_path)
    _print_report(report, errors, warnings)

    if args.write_json:
        output_path = csv_path.parent / "metrics_debug_report.json"
        output_path.write_text(json.dumps(report, indent=2, allow_nan=True))
        print(f"\nWrote: {output_path}")

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
