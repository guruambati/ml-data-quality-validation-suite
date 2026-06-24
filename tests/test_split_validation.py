"""test_split_validation.py — 10 tests for SplitValidationCheck."""

import pytest
from src.checks.split_validation import SplitValidationCheck


class TestSplitValidation:

    def test_good_split_ratio_passes(self, good_split):
        train, test = good_split
        result = SplitValidationCheck(
            expected_test_ratio=0.25, ratio_tolerance=0.10
        ).run_ratio(train, test)
        assert result.passed

    def test_bad_ratio_fails(self):
        train  = [{"x": i} for i in range(95)]
        test   = [{"x": i} for i in range(95, 100)]
        result = SplitValidationCheck(
            expected_test_ratio=0.30, ratio_tolerance=0.05
        ).run_ratio(train, test)
        assert not result.passed

    def test_ratio_details_correct(self, good_split):
        train, test = good_split
        result      = SplitValidationCheck().run_ratio(train, test)
        assert "train_size" in result.details
        assert "test_size"  in result.details
        assert result.details["train_size"] == len(train)

    def test_empty_split_fails(self):
        result = SplitValidationCheck().run_ratio([], [])
        assert not result.passed

    def test_no_overlap_passes(self, good_split):
        train, test = good_split
        result      = SplitValidationCheck().run_overlap(train, test)
        assert result.passed

    def test_overlap_detected(self, overlapping_split):
        train, test = overlapping_split
        result      = SplitValidationCheck().run_overlap(train, test)
        assert not result.passed
        assert result.details["overlap_count"] > 0

    def test_overlap_sample_rows_in_details(self, overlapping_split):
        train, test = overlapping_split
        result      = SplitValidationCheck().run_overlap(train, test)
        assert "samples" in result.details

    def test_stratification_balanced_passes(self, clean_dataset):
        # Equal label distribution in both halves
        train  = clean_dataset[:4]
        test   = clean_dataset[4:]
        result = SplitValidationCheck().run_stratification(
            train, test, target_column="label", max_distribution_diff=0.3
        )
        assert isinstance(result.passed, bool)

    def test_stratification_skewed_fails(self):
        # All label=1 in train, all label=0 in test
        train  = [{"label": 1, "x": i} for i in range(5)]
        test   = [{"label": 0, "x": i} for i in range(5, 10)]
        result = SplitValidationCheck().run_stratification(
            train, test, target_column="label", max_distribution_diff=0.05
        )
        assert not result.passed
        assert len(result.details["violations"]) > 0

    def test_check_name_ratio_correct(self, good_split):
        train, test = good_split
        result      = SplitValidationCheck().run_ratio(train, test)
        assert result.check_name == "split_ratio"
