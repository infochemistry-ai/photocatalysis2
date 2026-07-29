"""Tests for data loading, cleaning and the CSV round-trip."""

import numpy as np
import pandas as pd
import pytest

from photocatalysis.config import FEATURES, STUDY_COLUMN, TARGET
from photocatalysis.data import (
    _split_precursor,
    _to_numeric,
    build_dataset,
    load_processed,
)


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return build_dataset(save=False)


def test_dataset_shape(dataset):
    assert len(dataset) == 158
    assert list(dataset.columns) == FEATURES + [STUDY_COLUMN, TARGET]


def test_source_composition(dataset):
    counts = dataset["Data source"].value_counts()
    assert counts["Experimental"] == 11
    assert counts["Literature"] == 147


def test_target_complete_and_bounded(dataset):
    assert dataset[TARGET].notna().all()
    assert dataset[TARGET].between(0, 100).all()


def test_no_additive_means_zero_content(dataset):
    none_rows = dataset[dataset["Additive"] == "None"]
    assert (none_rows["Additive content [wt%]"].fillna(0) == 0).all()


def test_additive_type_mapped(dataset):
    assert dataset["Additive type"].notna().all()


def test_study_groups(dataset):
    assert dataset[STUDY_COLUMN].notna().all()
    experimental = dataset[dataset["Data source"] == "Experimental"]
    assert (experimental[STUDY_COLUMN] == "own-experiments").all()
    assert dataset[STUDY_COLUMN].nunique() == 36


def test_to_numeric_handles_junk():
    series = pd.Series(["1.5", "-", "39:59", "", None, 7])
    result = _to_numeric(series)
    assert result.iloc[0] == 1.5
    assert result.iloc[5] == 7.0
    assert result.iloc[1:5].isna().all()


@pytest.mark.parametrize(
    ("raw", "base", "modifier"),
    [
        ("Melamine", "Melamine", "None"),
        ("Melamine in air atmosphere", "Melamine", "Atmosphere"),
        ("Urea in ethanol", "Urea", "Solvent"),
        ("Melamine (nanosheets)", "Melamine", "Morphology"),
        ("Melaminne", "Melamine", "None"),
    ],
)
def test_split_precursor(raw, base, modifier):
    assert _split_precursor(raw) == (base, modifier)


def test_csv_roundtrip_preserves_none_category(tmp_path, dataset, monkeypatch):
    """The literal string "None" must survive a save/load cycle."""
    from photocatalysis import data as data_module

    path = tmp_path / "combined.csv"
    monkeypatch.setattr(data_module, "PROCESSED_FILE", path)
    dataset.to_csv(path, index=False)
    loaded = load_processed()
    assert (loaded["Additive"] == "None").sum() == (dataset["Additive"] == "None").sum()
    assert loaded["Additive"].notna().all()
    # Real numeric missing values are still NaN after the round trip.
    assert (
        loaded["Band gap [eV]"].isna().sum() == dataset["Band gap [eV]"].isna().sum()
    )
    assert np.isclose(loaded[TARGET], dataset[TARGET]).all()
