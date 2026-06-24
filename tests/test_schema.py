"""test_schema.py — 10 tests for SchemaCheck."""

import pytest
from src.checks.schema import SchemaCheck


class TestSchema:

    def test_valid_schema_passes(self, clean_dataset):
        check  = SchemaCheck(required_columns=["age", "income", "label"])
        result = check.run(clean_dataset)
        assert result.passed

    def test_missing_column_fails(self, clean_dataset):
        check  = SchemaCheck(required_columns=["age", "income", "missing_col"])
        result = check.run(clean_dataset)
        assert not result.passed
        assert any("missing_col" in f for f in result.details["failures"])

    def test_dtype_mismatch_detected(self, schema_dataset):
        check  = SchemaCheck(expected_dtypes={"age": int})
        result = check.run(schema_dataset)
        assert not result.passed

    def test_correct_dtypes_pass(self, clean_dataset):
        check  = SchemaCheck(expected_dtypes={"age": int, "score": float})
        result = check.run(clean_dataset)
        assert result.passed

    def test_empty_dataset_fails(self):
        result = SchemaCheck().run([])
        assert not result.passed

    def test_value_range_violation_detected(self, clean_dataset):
        # score is in [0.6, 0.9] — require [0, 0.5] to force failure
        result = SchemaCheck().run_value_ranges(
            clean_dataset, ranges={"score": (0.0, 0.5)}
        )
        assert not result.passed

    def test_value_range_valid_passes(self, clean_dataset):
        result = SchemaCheck().run_value_ranges(
            clean_dataset, ranges={"age": (18, 100), "score": (0.0, 1.0)}
        )
        assert result.passed

    def test_cardinality_violation(self, clean_dataset):
        # label has 2 unique values — require exactly 1
        result = SchemaCheck().run_cardinality(
            clean_dataset, cardinality={"label": (1, 1)}
        )
        assert not result.passed

    def test_cardinality_valid_passes(self, clean_dataset):
        result = SchemaCheck().run_cardinality(
            clean_dataset, cardinality={"label": (1, 5)}
        )
        assert result.passed

    def test_allowed_values_violation(self, clean_dataset):
        # label is 0 or 1, require only {2, 3}
        result = SchemaCheck().run_allowed_values(
            clean_dataset, allowed={"label": {2, 3}}
        )
        assert not result.passed
