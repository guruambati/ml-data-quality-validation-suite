"""
split_validation.py
===================
SplitValidationCheck — validates a train/test dataset split.

Checks:
  run_ratio()         : split ratio within expected bounds
  run_overlap()       : no row appears in both train and test
  run_stratification(): target label distribution similar in both splits
"""

from __future__ import annotations

import hashlib
from src.checks.missing_values import DataCheckResult


class SplitValidationCheck:

    def __init__(self, expected_test_ratio: float = 0.20,
                 ratio_tolerance: float = 0.05):
        """
        Args:
            expected_test_ratio: e.g. 0.20 means 80/20 split
            ratio_tolerance:     acceptable deviation from expected ratio
        """
        self.expected_test_ratio = expected_test_ratio
        self.ratio_tolerance     = ratio_tolerance

    # ── Ratio ─────────────────────────────────────────────────

    def run_ratio(self, train: list[dict],
                  test: list[dict]) -> DataCheckResult:
        """
        Verify the test set is approximately expected_test_ratio of total.
        """
        total      = len(train) + len(test)
        if total == 0:
            return DataCheckResult(
                "split_ratio", False,
                "Both train and test are empty", severity="ERROR"
            )

        actual_ratio = len(test) / total
        lo           = self.expected_test_ratio - self.ratio_tolerance
        hi           = self.expected_test_ratio + self.ratio_tolerance
        passed       = lo <= actual_ratio <= hi

        return DataCheckResult(
            check_name = "split_ratio",
            passed     = passed,
            message    = (
                f"Test ratio {actual_ratio:.2%} within "
                f"[{lo:.2%}, {hi:.2%}]"
                if passed else
                f"Test ratio {actual_ratio:.2%} outside "
                f"expected [{lo:.2%}, {hi:.2%}]"
            ),
            details    = {
                "train_size":          len(train),
                "test_size":           len(test),
                "total":               total,
                "actual_test_ratio":   round(actual_ratio, 4),
                "expected_test_ratio": self.expected_test_ratio,
                "tolerance":           self.ratio_tolerance,
            },
            severity   = "INFO" if passed else "WARNING",
        )

    # ── Overlap ───────────────────────────────────────────────

    def run_overlap(self, train: list[dict],
                    test: list[dict]) -> DataCheckResult:
        """
        Ensure no row exists in both train and test (data leakage).
        Uses MD5 hash of each row for fast comparison.
        """
        def row_hash(row: dict) -> str:
            return hashlib.md5(str(sorted(row.items())).encode()).hexdigest()

        train_hashes = {row_hash(r) for r in train}
        overlap      = [r for r in test if row_hash(r) in train_hashes]
        passed       = len(overlap) == 0

        return DataCheckResult(
            check_name = "split_overlap",
            passed     = passed,
            message    = (
                "No overlap between train and test sets"
                if passed else
                f"{len(overlap)} row(s) appear in both train and test — data leakage!"
            ),
            details    = {
                "train_size":     len(train),
                "test_size":      len(test),
                "overlap_count":  len(overlap),
                "samples":        [str(r)[:60] for r in overlap[:3]],
            },
            severity   = "INFO" if passed else "ERROR",
        )

    # ── Stratification ────────────────────────────────────────

    def run_stratification(self, train: list[dict],
                            test: list[dict],
                            target_column: str,
                            max_distribution_diff: float = 0.05
                            ) -> DataCheckResult:
        """
        Verify that label distribution is similar in train and test.
        Fails if any label's relative frequency differs by more than
        max_distribution_diff between train and test.
        """
        def label_dist(dataset: list[dict]) -> dict[str, float]:
            counts: dict[str, int] = {}
            for row in dataset:
                label = str(row.get(target_column, "MISSING"))
                counts[label] = counts.get(label, 0) + 1
            total = sum(counts.values())
            return {k: v / total for k, v in counts.items()} if total else {}

        train_dist = label_dist(train)
        test_dist  = label_dist(test)
        all_labels = set(train_dist) | set(test_dist)

        violations = []
        for label in all_labels:
            tr = train_dist.get(label, 0.0)
            te = test_dist.get(label, 0.0)
            diff = abs(tr - te)
            if diff > max_distribution_diff:
                violations.append({
                    "label":       label,
                    "train_rate":  round(tr, 4),
                    "test_rate":   round(te, 4),
                    "difference":  round(diff, 4),
                })

        passed = len(violations) == 0
        return DataCheckResult(
            check_name = "split_stratification",
            passed     = passed,
            message    = (
                f"Label distributions similar (max diff {max_distribution_diff:.0%})"
                if passed else
                f"{len(violations)} label(s) have distribution skew > "
                f"{max_distribution_diff:.0%}"
            ),
            details    = {
                "target_column":        target_column,
                "max_diff":             max_distribution_diff,
                "train_distribution":   train_dist,
                "test_distribution":    test_dist,
                "violations":           violations,
            },
            severity   = "INFO" if passed else "WARNING",
        )
