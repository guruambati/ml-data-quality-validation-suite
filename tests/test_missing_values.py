"""test_missing_values.py — 10 tests for MissingValueCheck."""

import pytest
from src.checks.missing_values import MissingValueCheck


class TestMissingValues:

    def test_clean_dataset_passes(self, clean_dataset):
        result = MissingValueCheck(max_null_rate=0.05).run(clean_dataset)
        assert result.passed

    def test_high_null_rate_fails(self, null_dataset):
        result = MissingValueCheck(max_null_rate=0.05).run(null_dataset)
        assert not result.passed

    def test_null_rate_in_details(self, null_dataset):
        result = MissingValueCheck().run(null_dataset)
        assert "null_rate" in result.details
        assert result.details["null_rate"] > 0

    def test_per_column_breakdown_present(self, null_dataset):
        result = MissingValueCheck().run(null_dataset)
        assert "per_column" in result.details
        assert "income" in result.details["per_column"]

    def test_empty_dataset_fails(self):
        result = MissingValueCheck().run([])
        assert not result.passed

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError):
            MissingValueCheck(max_null_rate=1.5)

    def test_column_threshold_violation_detected(self, null_dataset):
        result = MissingValueCheck(max_null_rate=0.01).run_column_threshold(null_dataset)
        assert not result.passed
        assert len(result.details["violations"]) > 0

    def test_column_threshold_clean_passes(self, clean_dataset):
        result = MissingValueCheck().run_column_threshold(clean_dataset)
        assert result.passed

    def test_row_completeness_detects_incomplete(self, null_dataset):
        result = MissingValueCheck().run_row_completeness(
            null_dataset, max_incomplete_rate=0.0
        )
        assert not result.passed
        assert result.details["incomplete_rows"] > 0

    def test_row_completeness_clean_passes(self, clean_dataset):
        result = MissingValueCheck().run_row_completeness(clean_dataset)
        assert result.passed
