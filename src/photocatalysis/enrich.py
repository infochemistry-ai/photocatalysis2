"""Feature enrichment for the final model.

Two additions on top of the base feature set:

- **Derived physics features** computed from the base characteristics:
  optical absorption edge (1240/Eg), the shift of the (002) XRD reflection
  from the reference 27.4 deg (interlayer distance proxy), an additive
  presence flag and the temperature x time interaction.
- **Reaction conditions** (dye, light source, dye concentration, catalyst
  dosage, irradiation time) merged per source article from
  ``data/reaction_conditions.csv``. Coverage is partial (~60 literature
  samples); missing values stay NaN / "unknown" so models can treat
  coverage itself as information.
"""

import numpy as np
import pandas as pd

from photocatalysis.config import (
    CATEGORICAL_FEATURES,
    DATA_DIR,
    DATA_SHEET,
    EXPERIMENTAL_FILE,
    LITERATURE_FILE,
    NUMERIC_FEATURES,
    STUDY_COLUMN,
    TARGET,
)

RC_FILE = DATA_DIR / "reaction_conditions.csv"

RC_CATEGORICAL = ["Dye", "Light type"]
RC_NUMERIC = [
    "Dye concentration [mg/L]",
    "Catalyst dosage [g/L]",
    "Irradiation time [min]",
]
DERIVED_NUMERIC = [
    "Absorption edge [nm]",
    "XRD2 shift [deg]",
    "Has additive",
    "Temp x time",
]

ENRICHED_CATEGORICAL = CATEGORICAL_FEATURES + RC_CATEGORICAL
ENRICHED_NUMERIC = NUMERIC_FEATURES + DERIVED_NUMERIC + RC_NUMERIC
ENRICHED_FEATURES = ENRICHED_CATEGORICAL + ENRICHED_NUMERIC

RC_RENAME = {
    "dye": "Dye",
    "light_type": "Light type",
    "dye_concentration_mg_L": "Dye concentration [mg/L]",
    "catalyst_dosage_g_L": "Catalyst dosage [g/L]",
    "irradiation_time_min": "Irradiation time [min]",
}


def _normalize_doi(value: str) -> str:
    return str(value).strip().lower().removeprefix("https://doi.org/")


def add_derived_features(dataset: pd.DataFrame) -> pd.DataFrame:
    out = dataset.copy()
    out["Absorption edge [nm]"] = 1240.0 / out["Band gap [eV]"]
    out["XRD2 shift [deg]"] = out["XRD2 2theta"] - 27.4
    out["Has additive"] = (out["Additive"] != "None").astype(float)
    out["Temp x time"] = out["Synthesis temperature [°C]"] * out["Synthesis time [h]"]
    return out


def add_reaction_conditions(dataset: pd.DataFrame) -> pd.DataFrame:
    rc = pd.read_csv(RC_FILE, sep=";")
    rc["study_key"] = rc["study"].map(_normalize_doi)
    rc = rc.drop_duplicates("study_key").rename(columns=RC_RENAME)
    rc = rc[["study_key"] + RC_CATEGORICAL + RC_NUMERIC]

    out = dataset.copy()
    out["study_key"] = out[STUDY_COLUMN].map(_normalize_doi)
    out = out.merge(rc, on="study_key", how="left").drop(columns="study_key")
    for column in RC_CATEGORICAL:
        out[column] = out[column].fillna("unknown")
    return out


def enrich(dataset: pd.DataFrame) -> pd.DataFrame:
    """Enrichment with derived features + reaction conditions."""
    return add_reaction_conditions(add_derived_features(dataset))


PHYS_NUMERIC = ["Dye adsorption [%]", "Porosity volume [cm^3/g]"]

# Raw spreadsheet columns backing the physicochemical extras.
PHYS_SOURCE_COLUMNS = {
    "Dye adsorption [%]": "Adsorbtion of dye, %",
    "Porosity volume [cm^3/g]": "Porosity volume [cm^3/g] ",
}

FULL_CATEGORICAL = ENRICHED_CATEGORICAL
FULL_NUMERIC = ENRICHED_NUMERIC + PHYS_NUMERIC
FULL_FEATURES = FULL_CATEGORICAL + FULL_NUMERIC

PHYS_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES + PHYS_NUMERIC


def add_physchem(dataset: pd.DataFrame) -> pd.DataFrame:
    """Attach measured-but-unused spreadsheet columns (dark dye adsorption,
    pore volume). Rows are aligned by replicating the cleaning filter and
    verified against the target values."""
    from photocatalysis.data import MISSING_TOKENS

    extras = []
    for path in [EXPERIMENTAL_FILE, LITERATURE_FILE]:
        raw = pd.read_excel(path, sheet_name=DATA_SHEET)
        target = pd.to_numeric(
            raw["Photodegradation of dye, %"]
            .astype(str)
            .str.strip()
            .replace(list(MISSING_TOKENS), np.nan),
            errors="coerce",
        )
        block = pd.DataFrame(index=raw.index)
        block["__target_check"] = target
        for canonical, source in PHYS_SOURCE_COLUMNS.items():
            if source in raw.columns:
                block[canonical] = pd.to_numeric(
                    raw[source]
                    .astype(str)
                    .str.strip()
                    .replace(list(MISSING_TOKENS), np.nan),
                    errors="coerce",
                )
            else:
                block[canonical] = np.nan
        extras.append(block[target.notna()].reset_index(drop=True))

    extra = pd.concat(extras, ignore_index=True)
    if len(extra) != len(dataset) or not np.allclose(
        extra["__target_check"], dataset[TARGET]
    ):
        raise AssertionError("physchem extras misaligned with the combined dataset")
    out = dataset.copy()
    for column in PHYS_NUMERIC:
        out[column] = extra[column].values
    return out


def enrich_full(dataset: pd.DataFrame) -> pd.DataFrame:
    """Everything: derived features + reaction conditions + physchem extras."""
    return add_physchem(enrich(dataset))
