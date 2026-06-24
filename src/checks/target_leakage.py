"""
target_leakage.py
=================
TargetLeakageCheck — detects features that are suspiciously correlated
with the target variable, indicating potential data leakage.

A feature is flagged if its absolute Pearson correlation with the target
exceeds leakage_threshold (default 0.95).

Common leakage sources:
  - Features derived from the target after the fact
  - Future information included in training data
  - ID columns that proxy the target
"""

from __future__ import annotations

import math
from src.checks.missing_values import DataCheckResult


def _pearson(x: list[float], y: list[float]) -> float:
    """Pearson correlation coefficient between two numeric lists."""
    n = len(x)
    if n < 2:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(
        sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)
    )
    return num / den if den != 0 else 0.0


def _extract_pair(dataset: list[dict],
                  col_a: str, col_b: str) -> tuple[list[float], list[float]]:
    """Extract aligned non-null numeric pairs from a dataset."""
    xs, ys = [], []
    for row in dataset:
        a, b = row.get(col_a), row.get(col_b)
        if a is None or b is None:
            continue
        try:
            xs.append(float(a))
            ys.append(float(b))
        except (TypeError, ValueError):
            pass
    return xs, ys


class TargetLeakageCheck:
    """
    Flags features whose correlation with the target exceeds a threshold.

    Usage:
        check = TargetLeakageCheck(target_column="survived",
                                   leakage_threshold=0.95)
        result = check.run(dataset)
    """

    def __init__(self, target_column: str,
                 leakage_threshold: float = 0.95,
                 warning_threshold: float = 0.85):
        self.target_column     = target_column
        self.leakage_threshold = leakage_threshold
        self.warning_threshold = warning_threshold

    def run(self, dataset: list[dict]) -> DataCheckResult:
        """
        Compute Pearson correlation between every numeric feature and the
        target. Flag features above leakage_threshold as ERROR, above
        warning_threshold as WARNING.
        """
        if not dataset:
            return DataCheckResult(
                "target_leakage", False,
                "Dataset is empty", severity="ERROR"
            )
        if self.target_column not in dataset[0]:
            return DataCheckResult(
                "target_leakage", False,
                f"Target column '{self.target_column}' not found in dataset",
                severity="ERROR"
            )

        feature_cols = [
            c for c in dataset[0].keys()
            if c != self.target_column
        ]

        correlations = {}
        leaky        = []
        warnings     = []

        for col in feature_cols:
            xs, ys = _extract_pair(dataset, col, self.target_column)
            if len(xs) < 3:
                correlations[col] = None
                continue
            corr = abs(_pearson(xs, ys))
            correlations[col] = round(corr, 4)

            if corr >= self.leakage_threshold:
                leaky.append({"column": col, "correlation": round(corr, 4)})
            elif corr >= self.warning_threshold:
                warnings.append({"column": col, "correlation": round(corr, 4)})

        passed = len(leaky) == 0
        return DataCheckResult(
            check_name = "target_leakage",
            passed     = passed,
            message    = (
                f"No target leakage detected (threshold {self.leakage_threshold})"
                if passed else
                f"{len(leaky)} feature(s) have suspiciously high target correlation"
            ),
            details    = {
                "target_column":      self.target_column,
                "leakage_threshold":  self.leakage_threshold,
                "warning_threshold":  self.warning_threshold,
                "correlations":       correlations,
                "leaky_features":     leaky,
                "warning_features":   warnings,
            },
            severity   = "INFO" if passed else "ERROR",
        )
