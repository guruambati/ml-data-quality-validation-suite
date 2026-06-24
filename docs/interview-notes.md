# Interview Notes — ML Data Quality Validation Suite

## What I Built

A data quality validation framework for ML pipelines. Six check categories:
missing values (overall rate, per-column threshold, row completeness), duplicate
detection (exact hash-based + near-duplicate Jaccard similarity), schema validation
(required columns, dtype enforcement, value ranges, cardinality, allowed values),
distribution checks (skewness, IQR outliers, PSI drift), target leakage detection
(Pearson correlation), and train/test split validation (ratio, overlap, stratification).

All checks return a unified `DataCheckResult` and aggregate into a reporter that
outputs JSON and a CLI summary.

## How I Would Explain It in an Interview

> "In ML systems, model quality is downstream of data quality. You can have a
> perfect training loop and a great model architecture, but if the data going in
> has 30% nulls, duplicates inflating accuracy, or target leakage making the model
> look perfect in training and terrible in production — none of that matters.
>
> I built a framework that validates data quality as a CI gate, the same way you'd
> gate code quality. Six check types catch the most common data problems:
>
> Missing values with per-column thresholds — because some columns can tolerate
> nulls and others absolutely cannot.
>
> Target leakage using Pearson correlation — the most insidious ML bug. If a
> feature has 0.99 correlation with the target, it's almost certainly derived
> from the target after the fact. The model will look perfect in evaluation and
> fail completely in production.
>
> Train/test split overlap — if any row appears in both sets, your test accuracy
> is measuring memorisation, not generalisation. I detect this with MD5 hashing
> every row for an O(n) check."

## Key Design Decisions

**Why plain Python dicts instead of pandas DataFrames?**
No pandas dependency means the framework runs in any environment — cloud functions,
CI containers, edge devices. Teams can adopt it without adding pandas to their
dependency tree. A pandas adapter layer is straightforward to add.

**Why IQR for outlier detection instead of Z-score?**
IQR is robust to outliers in the outlier detection itself — a Z-score calculation
is skewed by the very outliers you're trying to detect. IQR uses quartiles which
are median-based and therefore resistant.

**Why MD5 hashing for duplicate detection?**
String comparison of full rows is O(n²) in memory. Hashing each row to a fixed
string is O(n) time and O(n) space, with negligible collision risk for dataset sizes
encountered in practice.

**Why WARNING vs ERROR severity distinction?**
Some issues (high skewness, near-duplicates) are worth noting but not blocking.
Others (target leakage, train/test overlap) should stop the pipeline. The severity
field lets teams configure their CI gate to block only on ERROR.

## What I Would Add Next

1. **Great Expectations integration** — map check results to Expectations so
   teams with existing GE setups can run this framework alongside it
2. **Pandas and Polars adapters** — accept DataFrames directly and convert
   to the internal list-of-dicts format transparently
3. **Time-series specific checks** — temporal ordering validation, future leakage
   through timestamp alignment, seasonality distribution checks
4. **Feature correlation matrix** — flag pairs of features with very high mutual
   correlation (multicollinearity) that reduce model interpretability
5. **Data version tracking** — hash the full dataset on each CI run and store
   the hash, alerting when data changes unexpectedly between pipeline runs
