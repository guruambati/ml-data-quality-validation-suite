"""test_distribution.py — 10 tests for DistributionCheck."""

import pytest
from src.checks.distribution import DistributionCheck


class TestDistribution:

    def test_low_skew_passes(self, clean_dataset):
        check  = DistributionCheck()
        result = check.run_skewness(clean_dataset, columns=["age"], max_skew=5.0)
        assert result.passed

    def test_high_skew_fails(self):
        # Extremely skewed dataset
        dataset = [{"val": 1}] * 90 + [{"val": 1000}] * 10
        result  = DistributionCheck().run_skewness(dataset, columns=["val"], max_skew=1.0)
        assert not result.passed

    def test_skewness_per_column_in_details(self, clean_dataset):
        result = DistributionCheck().run_skewness(
            clean_dataset, columns=["age", "income"]
        )
        assert "per_column" in result.details
        assert "age" in result.details["per_column"]

    def test_no_outliers_in_clean_data(self, clean_dataset):
        result = DistributionCheck().run_outliers(
            clean_dataset, columns=["age"], max_outlier_rate=0.5
        )
        assert result.passed

    def test_outliers_detected(self):
        # Add extreme outlier
        dataset = [{"val": float(i)} for i in range(20)] + [{"val": 99999.0}]
        result  = DistributionCheck().run_outliers(
            dataset, columns=["val"], max_outlier_rate=0.01
        )
        assert not result.passed

    def test_outlier_details_present(self, clean_dataset):
        result = DistributionCheck().run_outliers(clean_dataset, columns=["age"])
        assert "per_column" in result.details
        assert "age" in result.details["per_column"]

    def test_identical_distributions_no_psi_drift(self, numeric_series):
        result = DistributionCheck().run_psi(numeric_series, numeric_series)
        assert result.passed
        assert result.details["psi"] < 0.10

    def test_shifted_distribution_psi_drift(self):
        ref  = [float(i) for i in range(100)]
        prod = [float(i) + 200 for i in range(100)]
        result = DistributionCheck().run_psi(ref, prod, threshold=0.10)
        assert not result.passed

    def test_psi_value_non_negative(self, numeric_series):
        prod   = [v * 1.1 for v in numeric_series]
        result = DistributionCheck().run_psi(numeric_series, prod)
        assert result.details["psi"] >= 0.0

    def test_insufficient_psi_data_fails(self):
        result = DistributionCheck().run_psi([1.0], [2.0])
        assert not result.passed
