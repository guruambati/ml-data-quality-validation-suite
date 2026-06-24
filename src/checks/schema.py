"""
schema.py
=========
SchemaCheck — validates dataset structure against an expected schema.

Checks:
  run()               : required columns present + dtype consistency
  run_value_ranges()  : numeric values within [min, max] bounds
  run_cardinality()   : categorical columns have expected number of unique values
  run_allowed_values(): column values restricted to an allowed set
"""

from __future__ import annotations

from typing import Any
from src.checks.missing_values import DataCheckResult


class SchemaCheck:

    def __init__(self, required_columns: list[str] | None = None,
                 expected_dtypes: dict[str, type] | None = None):
        """
        Args:
            required_columns: columns that must be present in every row
            expected_dtypes:  dict of {column: expected_python_type}
                              e.g. {"age": int, "name": str}
        """
        self.required_columns = required_columns or []
        self.expected_dtypes  = expected_dtypes or {}

    # ── Column presence + dtype ───────────────────────────────

    def run(self, dataset: list[dict]) -> DataCheckResult:
        """Check required columns are present and values match expected dtypes."""
        if not dataset:
            return DataCheckResult(
                "schema_validation", False,
                "Dataset is empty", severity="ERROR"
            )

        failures = []

        # Required column presence
        actual_cols = set(dataset[0].keys())
        for col in self.required_columns:
            if col not in actual_cols:
                failures.append(f"Missing required column: '{col}'")

        # Dtype consistency
        for col, expected_type in self.expected_dtypes.items():
            if col not in actual_cols:
                continue
            for idx, row in enumerate(dataset):
                val = row.get(col)
                if val is not None and not isinstance(val, expected_type):
                    failures.append(
                        f"Column '{col}' row {idx}: "
                        f"expected {expected_type.__name__}, "
                        f"got {type(val).__name__} ({val!r})"
                    )
                    break  # one violation per column is enough

        passed = len(failures) == 0
        return DataCheckResult(
            check_name = "schema_validation",
            passed     = passed,
            message    = (
                "Schema valid: all columns present, dtypes correct"
                if passed else
                f"{len(failures)} schema violation(s)"
            ),
            details    = {
                "required_columns": self.required_columns,
                "actual_columns":   list(actual_cols),
                "failures":         failures,
            },
            severity   = "INFO" if passed else "ERROR",
        )

    # ── Value ranges ──────────────────────────────────────────

    def run_value_ranges(self, dataset: list[dict],
                          ranges: dict[str, tuple[float, float]]
                          ) -> DataCheckResult:
        """
        Fail if any numeric value falls outside its expected [min, max] range.

        Args:
            ranges: {column: (min_val, max_val)}
        """
        violations = []
        for col, (lo, hi) in ranges.items():
            for idx, row in enumerate(dataset):
                val = row.get(col)
                if val is None:
                    continue
                try:
                    v = float(val)
                    if not (lo <= v <= hi):
                        violations.append({
                            "column": col, "row": idx,
                            "value": val, "range": [lo, hi],
                        })
                except (TypeError, ValueError):
                    violations.append({
                        "column": col, "row": idx,
                        "value": val, "error": "not numeric",
                    })

        passed = len(violations) == 0
        return DataCheckResult(
            check_name = "schema_value_ranges",
            passed     = passed,
            message    = (
                "All values within expected ranges"
                if passed else
                f"{len(violations)} out-of-range value(s)"
            ),
            details    = {"violations": violations[:10]},
            severity   = "INFO" if passed else "ERROR",
        )

    # ── Cardinality ───────────────────────────────────────────

    def run_cardinality(self, dataset: list[dict],
                         cardinality: dict[str, tuple[int, int]]
                         ) -> DataCheckResult:
        """
        Fail if a column has fewer or more unique values than expected.

        Args:
            cardinality: {column: (min_unique, max_unique)}
        """
        violations = []
        for col, (min_u, max_u) in cardinality.items():
            unique_vals = set(
                row.get(col) for row in dataset if row.get(col) is not None
            )
            n = len(unique_vals)
            if not (min_u <= n <= max_u):
                violations.append({
                    "column":      col,
                    "unique_count": n,
                    "expected":    [min_u, max_u],
                })

        passed = len(violations) == 0
        return DataCheckResult(
            check_name = "schema_cardinality",
            passed     = passed,
            message    = (
                "All columns within expected cardinality bounds"
                if passed else
                f"{len(violations)} column(s) have unexpected cardinality"
            ),
            details    = {"violations": violations},
            severity   = "INFO" if passed else "WARNING",
        )

    # ── Allowed values ────────────────────────────────────────

    def run_allowed_values(self, dataset: list[dict],
                            allowed: dict[str, set]
                            ) -> DataCheckResult:
        """
        Fail if any column contains a value not in its allowed set.
        """
        violations = []
        for col, allowed_set in allowed.items():
            for idx, row in enumerate(dataset):
                val = row.get(col)
                if val is not None and val not in allowed_set:
                    violations.append({
                        "column": col, "row": idx,
                        "value": val, "allowed": list(allowed_set),
                    })

        passed = len(violations) == 0
        return DataCheckResult(
            check_name = "schema_allowed_values",
            passed     = passed,
            message    = (
                "All values within allowed sets"
                if passed else
                f"{len(violations)} unexpected value(s)"
            ),
            details    = {"violations": violations[:10]},
            severity   = "INFO" if passed else "ERROR",
        )
