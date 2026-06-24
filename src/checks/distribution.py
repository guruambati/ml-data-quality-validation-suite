"""
distribution.py
===============
DistributionCheck — validates numeric feature distributions.

Checks:
  run_skewness()   : flag columns with extreme skew (hard to model well)
  run_outliers()   : IQR-based outlier detection per column
  run_psi()        : Population Stability Index vs a reference distribution
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from src.checks.missing_values import DataCheckResult


def _extract_numeric(dataset: list[dict], column: str) -> list[float]:
    """Pull non-null numeric values for a column."""
    vals = []
    for row in dataset:
        v = row.get(column)
        if v is None:
            continue
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            pass
    return vals


class DistributionCheck:

    # ── Skewness ──────────────────────────────────────────────

    def run_skewness(self, dataset: list[dict],
                     columns: list[str],
                     max_skew: float = 3.0) -> DataCheckResult:
        """
        Flag columns with |skewness| > max_skew.
        Highly skewed features often benefit from log-transform before training.
        """
        results   = {}
        violators = []

        for col in columns:
            vals = _extract_numeric(dataset, col)
            if len(vals) < 3:
                results[col] = {"skewness": None, "note": "insufficient data"}
                continue
            skew = self._skewness(vals)
            results[col] = {"skewness": round(skew, 4)}
            if abs(skew) > max_skew:
                violators.append({"column": col, "skewness": round(skew, 4)})

        passed = len(violators) == 0
        return DataCheckResult(
            check_name = "distribution_skewness",
            passed     = passed,
            message    = (
                f"All columns within skewness threshold ±{max_skew}"
                if passed else
                f"{len(violators)} column(s) with |skew| > {max_skew}"
            ),
            details    = {
                "threshold":  max_skew,
                "per_column": results,
                "violators":  violators,
            },
            severity   = "INFO" if passed else "WARNING",
        )

    # ── Outliers (IQR) ────────────────────────────────────────

    def run_outliers(self, dataset: list[dict],
                     columns: list[str],
                     iqr_multiplier: float = 1.5,
                     max_outlier_rate: float = 0.05) -> DataCheckResult:
        """
        Detect outliers using the IQR fence method:
            lower = Q1 - iqr_multiplier * IQR
            upper = Q3 + iqr_multiplier * IQR

        Fails if any column's outlier rate exceeds max_outlier_rate.
        """
        col_stats  = {}
        violators  = []

        for col in columns:
            vals = _extract_numeric(dataset, col)
            if len(vals) < 4:
                col_stats[col] = {"note": "insufficient data"}
                continue

            sorted_vals = sorted(vals)
            n    = len(sorted_vals)
            q1   = sorted_vals[n // 4]
            q3   = sorted_vals[(3 * n) // 4]
            iqr  = q3 - q1
            lo   = q1 - iqr_multiplier * iqr
            hi   = q3 + iqr_multiplier * iqr

            out_count = sum(1 for v in vals if v < lo or v > hi)
            out_rate  = out_count / len(vals)

            col_stats[col] = {
                "q1":           round(q1, 4),
                "q3":           round(q3, 4),
                "iqr":          round(iqr, 4),
                "lower_fence":  round(lo, 4),
                "upper_fence":  round(hi, 4),
                "outlier_count": out_count,
                "outlier_rate": round(out_rate, 4),
            }

            if out_rate > max_outlier_rate:
                violators.append({
                    "column":       col,
                    "outlier_rate": round(out_rate, 4),
                    "threshold":    max_outlier_rate,
                })

        passed = len(violators) == 0
        return DataCheckResult(
            check_name = "distribution_outliers",
            passed     = passed,
            message    = (
                f"All columns within outlier rate threshold {max_outlier_rate:.0%}"
                if passed else
                f"{len(violators)} column(s) exceed outlier rate {max_outlier_rate:.0%}"
            ),
            details    = {
                "iqr_multiplier":   iqr_multiplier,
                "max_outlier_rate": max_outlier_rate,
                "per_column":       col_stats,
                "violators":        violators,
            },
            severity   = "INFO" if passed else "WARNING",
        )

    # ── PSI drift ─────────────────────────────────────────────

    def run_psi(self, reference: list[float],
                production: list[float],
                threshold: float = 0.10,
                buckets: int = 10) -> DataCheckResult:
        """
        Compare reference vs production distribution using PSI.
        PSI < 0.10 = no drift, 0.10-0.25 = moderate, > 0.25 = significant.
        """
        if len(reference) < 2 or len(production) < 2:
            return DataCheckResult(
                "distribution_psi", False,
                "Insufficient data for PSI calculation", severity="ERROR"
            )

        psi   = self._psi(reference, production, buckets)
        passed = psi < threshold

        return DataCheckResult(
            check_name = "distribution_psi",
            passed     = passed,
            message    = (
                f"PSI = {psi:.4f} — no significant drift"
                if passed else
                f"PSI = {psi:.4f} — distribution drift detected (threshold {threshold})"
            ),
            details    = {
                "psi":        round(psi, 6),
                "threshold":  threshold,
                "ref_mean":   round(sum(reference) / len(reference), 4),
                "prod_mean":  round(sum(production) / len(production), 4),
            },
            severity   = "INFO" if passed else ("WARNING" if psi < 0.25 else "ERROR"),
        )

    # ── Internal helpers ──────────────────────────────────────

    @staticmethod
    def _skewness(values: list[float]) -> float:
        n    = len(values)
        mean = sum(values) / n
        std  = math.sqrt(sum((v - mean) ** 2 for v in values) / n)
        if std == 0:
            return 0.0
        return sum(((v - mean) / std) ** 3 for v in values) / n

    @staticmethod
    def _psi(expected: list[float], actual: list[float],
             buckets: int = 10) -> float:
        all_vals = expected + actual
        mn, mx   = min(all_vals), max(all_vals)
        if mn == mx:
            return 0.0
        step = (mx - mn) / buckets
        eps  = 1e-8
        psi  = 0.0
        for i in range(buckets):
            lo  = mn + i * step
            hi  = lo + step if i < buckets - 1 else mx + 1e-10
            ep  = max(sum(1 for v in expected if lo <= v < hi) / len(expected), eps)
            ap  = max(sum(1 for v in actual   if lo <= v < hi) / len(actual),   eps)
            psi += (ap - ep) * math.log(ap / ep)
        return abs(psi)
