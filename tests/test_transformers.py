"""Regression tests for the data cleaning used in training and serving."""

import pandas as pd
import pytest

from api.transformers import DataCleaner
from scripts.evaluate import evaluate


def clean_one(**fields) -> pd.Series:
    """Clean a single raw lead and return it as a row."""
    return DataCleaner().transform(pd.DataFrame([fields])).iloc[0]


def test_missing_visits_sets_flag():
    row = clean_one(TotalVisits=None)
    assert row["total_visits_was_missing"] == 1
    assert pd.isna(row["total_visits"])


def test_zero_visits_is_not_missing():
    row = clean_one(TotalVisits=0)
    assert row["total_visits_was_missing"] == 0
    assert row["total_visits"] == 0


def test_missing_asymmetrique_index_sets_block_flag():
    row = clean_one(**{
        "Asymmetrique Activity Index": None,
        "Asymmetrique Activity Score": 14.0,
    })
    assert row["asym_data_missing"] == 1
    assert pd.isna(row["asym_activity_index"])


@pytest.mark.parametrize("raw, expected", [("01.High", 3), ("02.Medium", 2), ("03.Low", 1)])
def test_asymmetrique_index_is_reordered(raw, expected):
    assert clean_one(**{"Asymmetrique Activity Index": raw})["asym_activity_index"] == expected


def test_select_placeholder_counts_as_missing():
    assert clean_one(City="Select")["city_was_missing"] == 1


def test_shipped_model_matches_recorded_metrics():
    metrics = evaluate()
    assert metrics["roc_auc"] == pytest.approx(0.8857, abs=5e-4)
    assert metrics["f1"] == pytest.approx(0.7666, abs=5e-4)
