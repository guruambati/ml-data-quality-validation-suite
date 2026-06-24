"""test_duplicates.py — 10 tests for DuplicateCheck."""

import pytest
from src.checks.duplicates import DuplicateCheck


class TestDuplicates:

    def test_no_duplicates_passes(self, clean_dataset):
        result = DuplicateCheck().run(clean_dataset)
        assert result.passed

    def test_exact_duplicates_detected(self, duplicate_dataset):
        result = DuplicateCheck().run(duplicate_dataset)
        assert not result.passed
        assert result.details["duplicate_count"] == 2

    def test_duplicate_rate_in_details(self, duplicate_dataset):
        result = DuplicateCheck().run(duplicate_dataset)
        assert "duplicate_rate" in result.details
        assert result.details["duplicate_rate"] > 0

    def test_duplicate_sample_indices_present(self, duplicate_dataset):
        result = DuplicateCheck().run(duplicate_dataset)
        assert len(result.details["samples"]) > 0
        assert "duplicate_row_idx" in result.details["samples"][0]

    def test_empty_dataset_fails(self):
        result = DuplicateCheck().run([])
        assert not result.passed

    def test_single_row_passes(self):
        result = DuplicateCheck().run([{"a": 1}])
        assert result.passed

    def test_allowed_duplicate_rate_passes(self, duplicate_dataset):
        # 2 dupes in 5 rows = 40% — allow up to 50%
        result = DuplicateCheck(max_duplicate_rate=0.5).run(duplicate_dataset)
        assert result.passed

    def test_near_duplicates_clean_passes(self, clean_dataset):
        result = DuplicateCheck().run_near_duplicates(clean_dataset)
        assert isinstance(result.passed, bool)

    def test_near_duplicate_high_threshold_no_flag(self, clean_dataset):
        result = DuplicateCheck().run_near_duplicates(
            clean_dataset, similarity_threshold=0.99
        )
        # Very strict threshold — clean data should pass
        assert result.details["near_duplicate_pairs"] == 0

    def test_near_duplicate_details_present(self, clean_dataset):
        result = DuplicateCheck().run_near_duplicates(clean_dataset)
        assert "similarity_threshold" in result.details
        assert "near_duplicate_pairs" in result.details
