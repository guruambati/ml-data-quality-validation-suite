"""conftest.py — shared fixtures for data quality tests."""

import pytest


# ── Clean dataset (no issues) ─────────────────────────────────

@pytest.fixture
def clean_dataset():
    return [
        {"age": 25, "income": 50000, "score": 0.8, "label": 1},
        {"age": 30, "income": 60000, "score": 0.7, "label": 0},
        {"age": 35, "income": 70000, "score": 0.9, "label": 1},
        {"age": 40, "income": 80000, "score": 0.6, "label": 0},
        {"age": 45, "income": 90000, "score": 0.85, "label": 1},
        {"age": 28, "income": 55000, "score": 0.75, "label": 0},
        {"age": 33, "income": 65000, "score": 0.88, "label": 1},
        {"age": 38, "income": 75000, "score": 0.65, "label": 0},
    ]


# ── Dataset with nulls ────────────────────────────────────────

@pytest.fixture
def null_dataset():
    return [
        {"age": 25, "income": None,  "label": 1},
        {"age": None, "income": 60000, "label": 0},
        {"age": 35, "income": None,  "label": 1},
        {"age": 40, "income": 80000, "label": 0},
        {"age": None, "income": None, "label": 1},
    ]


# ── Dataset with duplicates ───────────────────────────────────

@pytest.fixture
def duplicate_dataset():
    return [
        {"age": 25, "income": 50000, "label": 1},
        {"age": 30, "income": 60000, "label": 0},
        {"age": 25, "income": 50000, "label": 1},   # exact duplicate of row 0
        {"age": 35, "income": 70000, "label": 1},
        {"age": 30, "income": 60000, "label": 0},   # exact duplicate of row 1
    ]


# ── Dataset with schema issues ────────────────────────────────

@pytest.fixture
def schema_dataset():
    return [
        {"age": 25,    "name": "Alice", "score": 0.8},
        {"age": "30",  "name": "Bob",   "score": 0.7},   # age is string
        {"age": 35,    "name": "Carol", "score": 0.9},
        {"age": 40,    "name": "Dave",  "score": 1.5},   # score out of range
    ]


# ── Dataset with target leakage ───────────────────────────────

@pytest.fixture
def leakage_dataset():
    """'leaked' column is identical to label — perfect correlation."""
    rows = []
    for i in range(20):
        label = i % 2
        rows.append({
            "age":     20 + i,
            "income":  40000 + i * 1000,
            "leaked":  label,           # perfect leakage
            "label":   label,
        })
    return rows


# ── Train / test splits ───────────────────────────────────────

@pytest.fixture
def good_split(clean_dataset):
    n_train = 6
    return clean_dataset[:n_train], clean_dataset[n_train:]

@pytest.fixture
def overlapping_split(clean_dataset):
    """Test set shares rows with training set."""
    train = clean_dataset[:6]
    test  = clean_dataset[4:]   # rows 4, 5, 6, 7 — first 2 overlap with train
    return train, test

@pytest.fixture
def numeric_series():
    return [float(i) for i in range(1, 101)]
