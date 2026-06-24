# ML Data Quality Validation Suite

![CI](https://github.com/guruambati/ml-data-quality-validation-suite/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Type](https://img.shields.io/badge/type-AI%20QA%20Portfolio-purple)

A **data quality validation framework** for ML pipelines. Catches data problems
before they reach model training — bad data is the leading cause of silent model
degradation in production AI systems.

Built as a portfolio project to demonstrate how QA engineering discipline applies
to the data layer of AI systems, not just the model layer.

---

## Problem This Solves

| Data Problem | Impact on Model | Check |
|---|---|---|
| High null rate in a feature | Model trains on imputed garbage | `MissingValueCheck` |
| Duplicate rows | Model memorises duplicates, inflates accuracy | `DuplicateCheck` |
| Wrong column dtype | Silent cast errors, feature mismatch at inference | `SchemaCheck` |
| Distribution shift | Model trained on stale data, performs poorly live | `DistributionCheck` |
| Target leakage | Model looks perfect in training, fails in production | `TargetLeakageCheck` |
| Bad train/test split | Overlap causes data leakage, unreliable metrics | `SplitValidationCheck` |

---

## Architecture

```mermaid
flowchart TD
    A[Raw Dataset\nlist of dicts] --> B[DataQualityRunner]
    B --> C[MissingValueCheck\nnull rate per column]
    B --> D[DuplicateCheck\nexact + near-duplicate]
    B --> E[SchemaCheck\ncolumns, dtypes, ranges]
    B --> F[DistributionCheck\nskewness + outliers + PSI]
    B --> G[TargetLeakageCheck\ncorrelation-based]
    B --> H[SplitValidationCheck\nratio + overlap + stratification]
    C & D & E & F & G & H --> I[DataCheckResult list]
    I --> J[DataReporter]
    J --> K[Console summary]
    J --> L[JSON report]
```

---

## Folder Structure

```
ml-data-quality-validation-suite/
├── .github/workflows/ci.yml
├── docs/
│   ├── interview-notes.md
│   └── resume-bullets.md
├── src/checks/
│   ├── missing_values.py     # Null rate, column threshold, row completeness
│   ├── duplicates.py         # Exact duplicate + near-duplicate (Jaccard)
│   ├── schema.py             # Column names, dtypes, value ranges, cardinality
│   ├── distribution.py       # Skewness, outliers (IQR), PSI drift
│   ├── target_leakage.py     # Correlation of features with target
│   └── split_validation.py   # Train/test ratio, row overlap, label distribution
├── src/reporter/
│   └── data_reporter.py
├── tests/                    # 7 test files, 70 tests total
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/guruambati/ml-data-quality-validation-suite.git
cd ml-data-quality-validation-suite
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Run Tests

```bash
pytest
pytest --cov=src --cov-report=term-missing
pytest tests/test_target_leakage.py -v
```

---

## Quick Example

```python
from src.checks.missing_values  import MissingValueCheck
from src.checks.duplicates       import DuplicateCheck
from src.checks.schema           import SchemaCheck
from src.checks.target_leakage   import TargetLeakageCheck
from src.reporter.data_reporter  import DataReporter

dataset = [
    {"age": 25, "income": 50000, "bought": 1},
    {"age": 30, "income": None,  "bought": 0},
    {"age": 25, "income": 50000, "bought": 1},  # duplicate
]

results = [
    MissingValueCheck(max_null_rate=0.10).run(dataset),
    DuplicateCheck().run(dataset),
    SchemaCheck(required_columns=["age", "income", "bought"]).run(dataset),
    TargetLeakageCheck(target_column="bought",
                       leakage_threshold=0.95).run(dataset),
]

reporter = DataReporter(results, dataset_name="CustomerPurchase")
reporter.print_summary()
```

---

## Sample Test Output

```
tests/test_missing_values.py::TestMissingValues::test_clean_dataset_passes     PASSED
tests/test_missing_values.py::TestMissingValues::test_high_null_rate_fails     PASSED
tests/test_duplicates.py::TestDuplicates::test_exact_duplicates_detected       PASSED
tests/test_schema.py::TestSchema::test_missing_column_fails                    PASSED
tests/test_distribution.py::TestDistribution::test_outliers_detected           PASSED
tests/test_target_leakage.py::TestTargetLeakage::test_leaky_feature_flagged   PASSED
tests/test_split_validation.py::TestSplit::test_overlap_detected               PASSED

========== 70 passed in 0.73s ==========
```

---

## Tech Stack

Python 3.11 · pytest · dataclasses · statistics · math · collections · GitHub Actions CI

Zero ML-framework dependencies — works with plain Python dicts representing rows.
