"""Tests for feature enrichment and the final ensemble."""

import numpy as np
import pytest

from photocatalysis.config import TARGET
from photocatalysis.data import build_dataset
from photocatalysis.enrich import FULL_FEATURES, PHYS_NUMERIC, enrich_full
from photocatalysis.final import FinalBlend, to_native_catboost


@pytest.fixture(scope="module")
def enriched():
    return enrich_full(build_dataset(save=False))


def test_enriched_columns_present(enriched):
    for column in FULL_FEATURES:
        assert column in enriched.columns
    assert len(enriched) == 158


def test_physchem_coverage(enriched):
    assert enriched["Dye adsorption [%]"].notna().sum() >= 50
    assert enriched["Porosity volume [cm^3/g]"].notna().sum() >= 50
    assert list(PHYS_NUMERIC) == ["Dye adsorption [%]", "Porosity volume [cm^3/g]"]


def test_derived_formulas(enriched):
    row = enriched.dropna(subset=["Band gap [eV]", "XRD2 2theta"]).iloc[0]
    assert row["Absorption edge [nm]"] == pytest.approx(1240.0 / row["Band gap [eV]"])
    assert row["XRD2 shift [deg]"] == pytest.approx(row["XRD2 2theta"] - 27.4)
    assert set(enriched["Has additive"].unique()) <= {0.0, 1.0}


def test_reaction_conditions_coverage(enriched):
    assert (enriched["Dye"] != "unknown").sum() >= 50
    assert enriched["Dye"].notna().all()
    assert enriched["Light type"].notna().all()


def test_enrichment_preserves_row_order(enriched):
    base = build_dataset(save=False)
    assert np.allclose(enriched[TARGET].to_numpy(), base[TARGET].to_numpy())


def test_native_frames(enriched):
    import pandas as pd

    from photocatalysis.enrich import FULL_CATEGORICAL

    native_cb = to_native_catboost(enriched[FULL_FEATURES])
    for column in FULL_CATEGORICAL:
        assert native_cb[column].notna().all()
        assert pd.api.types.is_string_dtype(native_cb[column])


def test_final_blend_structure(enriched):
    from photocatalysis.final import BLEND_WEIGHTS, build_members

    members = build_members()
    assert [name for name, _ in members] == list(BLEND_WEIGHTS)
    assert BLEND_WEIGHTS == {"cbn": 1.0, "et": 1.0, "xgb": 2.0, "ref_xgb": 2.0}


def test_final_blend_predicts_in_range(enriched):
    """Smoke-fit of the real blend on a subsample."""
    blend = FinalBlend()
    small = enriched.sample(n=60, random_state=0)
    blend.fit(small[FULL_FEATURES], small[TARGET])
    preds = blend.predict(small[FULL_FEATURES].head(5))
    assert np.isfinite(preds).all()
    assert (preds >= 0).all() and (preds <= 100).all()
