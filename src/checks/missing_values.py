"""
missing_values.py
=================
MissingValueCheck — detects null/None values in a dataset.

Checks:
  run()                : overall null rate + per-column breakdown
  run_column_threshold(): fail if any single column exceeds a null rate
  run_row_completeness(): fail if rows with any null exceed a percentage
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DataCheckResult:
    """Unified result type for all data quality checks."""
    check_name: str
    passed:     bool
    message:    str
    details:    dict = field(default_factory=dict)
    severity:   str  = "ERROR"   # ERROR | WARNING | INFO

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.check_name}: {self.message}"


class MissingValueCheck:
    """
    Validates null/None rates in a dataset.

    Dataset format: list of dicts, one dict per row.
    e.g. [{"age": 25, "income": None}, {"age": 30, "income": 60000}]
    """

    def __init__(self, max_null_rate: float = 0.05):
        """
        Args:
            max_null_rate: maximum acceptable fraction of null values overall
                           (0.05 = 5%). Also used as per-column threshold.
        """
        if not 0.0 <= max_null_rate <= 1.0:
            raise ValueError("max_null_rate must be in [0.0, 1.0]")
        self.max_null_rate = max_null_rate

    # ── Overall null rate ─────────────────────────────────────

    def run(self, dataset: list[dict]) -> DataCheckResult:
        """Check overall null rate across the entire dataset."""
        if not dataset:
            return DataCheckResult(
                "missing_values_overall", False,
                "Dataset is empty", severity="ERROR"
            )

        columns      = list(dataset[0].keys())
        total_cells  = len(dataset) * len(columns)
        null_count   = sum(
            1 for row in dataset for v in row.values()
            if v is None or (isinstance(v, float) and v != v)  # NaN check
        )
        null_rate    = null_count / total_cells if total_cells else 0.0
        passed       = null_rate <= self.max_null_rate

        # Per-column breakdown
        col_stats = {}
        for col in columns:
            col_nulls = sum(
                1 for row in dataset
                if row.get(col) is None or
                   (isinstance(row.get(col), float) and row.get(col) != row.get(col))
            )
            col_stats[col] = {
                "null_count": col_nulls,
                "null_rate":  round(col_nulls / len(dataset), 4),
            }

        return DataCheckResult(
            check_name = "missing_values_overall",
            passed     = passed,
            message    = (
                f"Overall null rate {null_rate:.2%} "
                f"{'≤' if passed else '>'} threshold {self.max_null_rate:.2%}"
            ),
            details    = {
                "total_cells":   total_cells,
                "null_count":    null_count,
                "null_rate":     round(null_rate, 4),
                "threshold":     self.max_null_rate,
                "per_column":    col_stats,
            },
            severity   = "INFO" if passed else "ERROR",
        )

    # ── Per-column threshold ──────────────────────────────────

    def run_column_threshold(self, dataset: list[dict],
                              thresholds: dict[str, float] | None = None
                              ) -> DataCheckResult:
        """
        Fail if any column's null rate exceeds its threshold.

        Args:
            thresholds: dict of {column_name: max_null_rate}.
                        Falls back to self.max_null_rate for unlisted columns.
        """
        if not dataset:
            return DataCheckResult(
                "missing_values_per_column", False,
                "Dataset is empty", severity="ERROR"
            )

        thresholds  = thresholds or {}
        columns     = list(dataset[0].keys())
        violations  = []

        for col in columns:
            limit      = thresholds.get(col, self.max_null_rate)
            col_nulls  = sum(1 for row in dataset if row.get(col) is None)
            col_rate   = col_nulls / len(dataset)
            if col_rate > limit:
                violations.append({
                    "column":    col,
                    "null_rate": round(col_rate, 4),
                    "threshold": limit,
                })

        passed = len(violations) == 0
        return DataCheckResult(
            check_name = "missing_values_per_column",
            passed     = passed,
            message    = (
                f"All {len(columns)} columns within null thresholds"
                if passed else
                f"{len(violations)} column(s) exceed null threshold"
            ),
            details    = {"violations": violations},
            severity   = "INFO" if passed else "ERROR",
        )

    # ── Row completeness ──────────────────────────────────────

    def run_row_completeness(self, dataset: list[dict],
                              max_incomplete_rate: float = 0.05
                              ) -> DataCheckResult:
        """
        Fail if the fraction of rows containing at least one null
        exceeds max_incomplete_rate.
        """
        if not dataset:
            return DataCheckResult(
                "missing_values_row_completeness", False,
                "Dataset is empty", severity="ERROR"
            )

        incomplete     = [
            i for i, row in enumerate(dataset)
            if any(v is None for v in row.values())
        ]
        incomplete_rate = len(incomplete) / len(dataset)
        passed          = incomplete_rate <= max_incomplete_rate

        return DataCheckResult(
            check_name = "missing_values_row_completeness",
            passed     = passed,
            message    = (
                f"Incomplete row rate {incomplete_rate:.2%} "
                f"{'≤' if passed else '>'} threshold {max_incomplete_rate:.2%}"
            ),
            details    = {
                "total_rows":       len(dataset),
                "incomplete_rows":  len(incomplete),
                "incomplete_rate":  round(incomplete_rate, 4),
                "threshold":        max_incomplete_rate,
                "sample_row_idxs":  incomplete[:10],
            },
            severity   = "INFO" if passed else "WARNING",
        )
