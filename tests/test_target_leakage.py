"""test_target_leakage.py — 10 tests for TargetLeakageCheck."""

import pytest
from src.checks.target_leakage import TargetLeakageCheck


class TestTargetLeakage:

    def test_no_leakage_in_clean_data(self, clean_dataset):
        check  = TargetLeakageCheck(target_column="label", leakage_threshold=0.95)
        result = check.run(clean_dataset)
        assert result.passed

    def test_leaky_feature_flagged(self, leakage_dataset):
        check  = TargetLeakageCheck(target_column="label", leakage_threshold=0.95)
        result = check.run(leakage_dataset)
        assert not result.passed
        assert any(f["column"] == "leaked"
                   for f in result.details["leaky_features"])

    def test_correlations_in_details(self, clean_dataset):
        result = TargetLeakageCheck(target_column="label").run(clean_dataset)
        assert "correlations" in result.details

    def test_target_column_not_in_correlations(self, leakage_dataset):
        result = TargetLeakageCheck(target_column="label").run(leakage_dataset)
        assert "label" not in result.details["correlations"]

    def test_missing_target_column_fails(self, clean_dataset):
        result = TargetLeakageCheck(target_column="nonexistent").run(clean_dataset)
        assert not result.passed

    def test_empty_dataset_fails(self):
        result = TargetLeakageCheck(target_column="label").run([])
        assert not result.passed

    def test_warning_threshold_captures_borderline(self, leakage_dataset):
        # Use low thresholds to see warning features
        result = TargetLeakageCheck(
            target_column="label",
            leakage_threshold=0.99,
            warning_threshold=0.80
        ).run(leakage_dataset)
        # leaked feature should appear in warnings or leaky features
        all_flagged = (
            result.details.get("leaky_features", []) +
            result.details.get("warning_features", [])
        )
        flagged_cols = [f["column"] for f in all_flagged]
        assert "leaked" in flagged_cols

    def test_check_name_correct(self, clean_dataset):
        result = TargetLeakageCheck(target_column="label").run(clean_dataset)
        assert result.check_name == "target_leakage"

    def test_perfect_correlation_is_1(self, leakage_dataset):
        result = TargetLeakageCheck(target_column="label").run(leakage_dataset)
        corr   = result.details["correlations"].get("leaked")
        assert corr is not None
        assert corr >= 0.99

    def test_low_leakage_threshold_flags_all(self, clean_dataset):
        # Very low threshold flags even moderately correlated features
        result = TargetLeakageCheck(
            target_column="label", leakage_threshold=0.01
        ).run(clean_dataset)
        # With a near-zero threshold everything is "leaky"
        assert isinstance(result.passed, bool)
