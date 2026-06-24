"""
duplicates.py
=============
DuplicateCheck — detects exact and near-duplicate rows in a dataset.

Exact duplicates:  identical values across all columns
Near-duplicates:   Jaccard similarity above a configurable threshold
                   (compares string representations of rows)
"""

from __future__ import annotations

import hashlib
from typing import Any

from src.checks.missing_values import DataCheckResult


class DuplicateCheck:

    def __init__(self, max_duplicate_rate: float = 0.0):
        """
        Args:
            max_duplicate_rate: acceptable fraction of duplicate rows (default 0 = none)
        """
        self.max_duplicate_rate = max_duplicate_rate

    # ── Exact duplicates ──────────────────────────────────────

    def run(self, dataset: list[dict]) -> DataCheckResult:
        """Detect exact duplicate rows (all column values identical)."""
        if not dataset:
            return DataCheckResult(
                "duplicate_rows_exact", False,
                "Dataset is empty", severity="ERROR"
            )

        seen:   dict[str, int] = {}
        dupes:  list[dict]     = []

        for idx, row in enumerate(dataset):
            key = self._row_key(row)
            if key in seen:
                dupes.append({
                    "duplicate_row_idx":  idx,
                    "original_row_idx":   seen[key],
                    "row_preview":        str(row)[:80],
                })
            else:
                seen[key] = idx

        dup_rate = len(dupes) / len(dataset)
        passed   = dup_rate <= self.max_duplicate_rate

        return DataCheckResult(
            check_name = "duplicate_rows_exact",
            passed     = passed,
            message    = (
                f"No exact duplicates found"
                if passed else
                f"{len(dupes)} exact duplicate row(s) detected "
                f"({dup_rate:.2%} of dataset)"
            ),
            details    = {
                "total_rows":      len(dataset),
                "duplicate_count": len(dupes),
                "duplicate_rate":  round(dup_rate, 4),
                "threshold":       self.max_duplicate_rate,
                "samples":         dupes[:5],
            },
            severity   = "INFO" if passed else "ERROR",
        )

    # ── Near-duplicates ───────────────────────────────────────

    def run_near_duplicates(self, dataset: list[dict],
                             similarity_threshold: float = 0.90,
                             columns: list[str] | None = None
                             ) -> DataCheckResult:
        """
        Detect rows that are very similar but not identical.
        Uses Jaccard similarity on token sets of string-serialised rows.

        Args:
            similarity_threshold: rows with similarity ≥ this are flagged
            columns: restrict comparison to these columns (None = all)
        """
        if not dataset:
            return DataCheckResult(
                "duplicate_rows_near", False,
                "Dataset is empty", severity="ERROR"
            )

        def row_tokens(row: dict) -> set[str]:
            cols = columns or list(row.keys())
            text = " ".join(str(row.get(c, "")) for c in cols)
            return set(text.lower().split())

        near_dupes = []
        for i in range(len(dataset)):
            for j in range(i + 1, min(i + 50, len(dataset))):  # sliding window
                ta = row_tokens(dataset[i])
                tb = row_tokens(dataset[j])
                if not ta or not tb:
                    continue
                sim = len(ta & tb) / len(ta | tb)
                if sim >= similarity_threshold:
                    near_dupes.append({
                        "row_a": i, "row_b": j,
                        "similarity": round(sim, 4),
                    })

        passed = len(near_dupes) == 0
        return DataCheckResult(
            check_name = "duplicate_rows_near",
            passed     = passed,
            message    = (
                f"No near-duplicates found (threshold {similarity_threshold:.0%})"
                if passed else
                f"{len(near_dupes)} near-duplicate pair(s) found "
                f"(similarity ≥ {similarity_threshold:.0%})"
            ),
            details    = {
                "total_rows":          len(dataset),
                "near_duplicate_pairs": len(near_dupes),
                "similarity_threshold": similarity_threshold,
                "samples":             near_dupes[:5],
            },
            severity   = "INFO" if passed else "WARNING",
        )

    @staticmethod
    def _row_key(row: dict) -> str:
        """Stable hash of a row dict for exact-match comparison."""
        serialised = str(sorted(row.items()))
        return hashlib.md5(serialised.encode()).hexdigest()
