"""test_reporter.py — 10 tests for DataReporter."""

import json
import pytest
from src.checks.missing_values import MissingValueCheck, DataCheckResult
from src.reporter.data_reporter import DataReporter


@pytest.fixture
def sample_results(clean_dataset):
    return [
        MissingValueCheck().run(clean_dataset),
        MissingValueCheck().run_row_completeness(clean_dataset),
    ]

@pytest.fixture
def reporter(sample_results):
    return DataReporter(sample_results, dataset_name="TestDataset")


class TestDataReporter:

    def test_to_dict_has_required_keys(self, reporter):
        d = reporter.to_dict()
        for k in ("timestamp", "dataset_name", "summary", "results"):
            assert k in d

    def test_summary_total_correct(self, reporter, sample_results):
        assert reporter.to_dict()["summary"]["total"] == len(sample_results)

    def test_all_pass_gives_rate_1(self, reporter):
        assert reporter.to_dict()["summary"]["pass_rate"] == 1.0

    def test_dataset_name_in_output(self, reporter):
        assert reporter.to_dict()["dataset_name"] == "TestDataset"

    def test_save_json_creates_file(self, reporter, tmp_path):
        path = tmp_path / "report.json"
        reporter.save_json(str(path))
        assert path.exists()

    def test_saved_json_parseable(self, reporter, tmp_path):
        path = tmp_path / "report.json"
        reporter.save_json(str(path))
        data = json.loads(path.read_text())
        assert "summary" in data

    def test_creates_parent_directory(self, reporter, tmp_path):
        path = tmp_path / "nested" / "report.json"
        reporter.save_json(str(path))
        assert path.exists()

    def test_assert_all_pass_no_raise(self, reporter):
        reporter.assert_all_pass()   # should not raise

    def test_assert_all_pass_raises_on_error(self):
        bad = DataCheckResult(
            check_name="bad_check", passed=False,
            message="Intentional failure", severity="ERROR"
        )
        r = DataReporter([bad])
        with pytest.raises(AssertionError, match="bad_check"):
            r.assert_all_pass()

    def test_warning_severity_does_not_block_assert(self):
        warn = DataCheckResult(
            check_name="warn_check", passed=False,
            message="Warning only", severity="WARNING"
        )
        r = DataReporter([warn])
        r.assert_all_pass()   # WARNING should not raise
