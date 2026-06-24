# Resume Bullets — ML Data Quality Validation Suite

## Option A — AI QA Engineer / MLOps QA focus

- Built a data quality validation framework for ML pipelines (Python, pytest) with
  six check categories — null rates, duplicate detection, schema enforcement, PSI
  distribution drift, target leakage via Pearson correlation, and train/test split
  overlap — with 70 tests and GitHub Actions CI integration

## Option B — AI SDET / Data Engineering QA focus

- Implemented target leakage detection using Pearson correlation and train/test
  split overlap detection using MD5 row hashing; framework uses a unified
  DataCheckResult type with ERROR/WARNING severity levels to allow configurable
  CI gates that block on data quality regressions

## Option C — GenAI QA / LLM Evaluation Engineer focus

- Designed a reusable data quality library that validates ML training datasets
  against structural, statistical, and correctness contracts; framework is pandas-free
  and works with any list-of-dicts dataset, making it portable across cloud functions,
  CI pipelines, and local validation scripts

## Notes on Usage

- Strongest talking point: "Target leakage is the most insidious ML bug — the model
  looks perfect in evaluation and fails completely in production because a feature
  is derived from the target after the fact. Catching it with a correlation check
  before training saves weeks of debugging."
- For interviews that ask about data validation tools: "This implements the core
  concepts from Great Expectations and Evidently AI from scratch. The next step is
  to add a GE adapter layer that maps these checks to Expectations for teams already
  using that stack."
