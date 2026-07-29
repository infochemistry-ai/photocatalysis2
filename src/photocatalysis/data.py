"""Loading, cleaning and merging of the experimental and literature datasets."""

import re

import numpy as np
import pandas as pd

from photocatalysis.config import (
    ADDITIVE_TYPE_MAP,
    DATA_SHEET,
    EXPERIMENTAL_FILE,
    FEATURES,
    LITERATURE_FILE,
    PROCESSED_FILE,
    STUDY_COLUMN,
    TARGET,
)

# Original spreadsheet headers -> canonical column names used across the project.
COLUMN_RENAME = {
    "Additive content [ wt%]": "Additive content [wt%]",
    "Synthesis temperature g-C3N4 (°С)": "Synthesis temperature [°C]",
    "Heating rate °C/min": "Heating rate [°C/min]",
    "Band Gap": "Band gap [eV]",
    "Photodegradation time, min": "Photodegradation time [min]",
}

MORPHOLOGY_WORDS = ("nano", "tubular", "bulk", "sheet", "rod")


def _split_precursor(name: str) -> tuple[str, str]:
    """Split a raw precursor string into the base composition and a coarse
    modifier class (synthesis medium, atmosphere, morphology, template or
    component ratio) so that rare one-off variants can still generalize."""
    s = re.sub(r"\s+", " ", str(name).strip()).replace("Melaminne", "Melamine")

    modifier = "None"
    match = re.search(r"\s+in\s+(\w+)\s+atmosphere$", s, flags=re.I)
    if match:
        modifier = "Atmosphere"
        s = s[: match.start()]
    else:
        match = re.search(r"\s+in\s+\S+$", s, flags=re.I)
        if match:
            modifier = "Solvent"
            s = s[: match.start()]

    def strip_parens(text: str) -> tuple[str, list[str]]:
        found = re.findall(r"\(([^)]*)\)", text)
        return re.sub(r"\s*\([^)]*\)", "", text).strip(), found

    s, parens = strip_parens(s)
    if modifier == "None":
        for token in parens:
            token = token.strip().lower()
            if any(w in token for w in MORPHOLOGY_WORDS):
                modifier = "Morphology"
            elif re.fullmatch(r"\d+\s*:\s*\d+", token):
                modifier = "Ratio"
    if "silica" in s.lower():
        modifier = "Template"
        s = re.sub(r"\+\s*silica.*$", "", s, flags=re.I).strip()
    s = re.sub(r"\+\s*DMSO$", "", s).strip()
    return s, modifier

MISSING_TOKENS = {"-", "—", "", "nan", "NaN", "None"}


def _to_numeric(series: pd.Series) -> pd.Series:
    """Convert a column with mixed content (numbers, dashes, ratios) to floats.

    Non-numeric entries such as "-" placeholders or composition ratios like
    "39:59" cannot be interpreted as a single weight fraction and become NaN.
    """
    cleaned = series.astype(str).str.strip().replace(list(MISSING_TOKENS), np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def _clean(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.rename(columns=lambda c: str(c).strip()).rename(columns=COLUMN_RENAME)

    split = df["Precursor"].map(_split_precursor)
    df["Precursor"] = split.str[0]
    df["Precursor modifier"] = split.str[1]

    if "Photodegradation time [min]" not in df.columns:
        df["Photodegradation time [min]"] = np.nan
    df["Additive"] = (
        df["Additive"]
        .fillna("None")
        .astype(str)
        .str.strip()
        .replace(list(MISSING_TOKENS), "None")
    )
    df["Additive type"] = df["Additive"].map(ADDITIVE_TYPE_MAP)

    numeric_columns = [
        "Additive content [wt%]",
        "Synthesis temperature [°C]",
        "Heating rate [°C/min]",
        "Synthesis time [h]",
        "XRD1 2theta",
        "XRD2 2theta",
        "SBET [m^2/g]",
        "Band gap [eV]",
        "Photodegradation time [min]",
        TARGET,
    ]
    for column in numeric_columns:
        df[column] = _to_numeric(df[column])

    # Samples without an additive have no meaningful additive content.
    df.loc[df["Additive"] == "None", "Additive content [wt%]"] = df.loc[
        df["Additive"] == "None", "Additive content [wt%]"
    ].fillna(0.0)

    df["Data source"] = source

    # Samples reported in one article share a study identifier: the DOI is
    # written on the first row of each block in the spreadsheet.
    if "DOI" in df.columns:
        doi = df["DOI"].astype(str).str.strip().replace(list(MISSING_TOKENS), np.nan)
        df[STUDY_COLUMN] = doi.ffill().fillna("unknown")
    else:
        df[STUDY_COLUMN] = "own-experiments"

    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    return df[FEATURES + [STUDY_COLUMN, TARGET]]


def load_experimental() -> pd.DataFrame:
    raw = pd.read_excel(EXPERIMENTAL_FILE, sheet_name=DATA_SHEET)
    return _clean(raw, source="Experimental")


def load_literature() -> pd.DataFrame:
    raw = pd.read_excel(LITERATURE_FILE, sheet_name=DATA_SHEET)
    return _clean(raw, source="Literature")


def load_processed() -> pd.DataFrame:
    """Read the combined CSV without mangling the literal "None" category.

    pandas' default NA filter turns the string "None" (a legitimate level of
    Additive / Precursor modifier) into NaN; only empty cells are missing.
    """
    return pd.read_csv(PROCESSED_FILE, keep_default_na=False, na_values=[""])


def build_dataset(save: bool = True) -> pd.DataFrame:
    """Merge both sources into a single modelling table."""
    dataset = pd.concat(
        [load_experimental(), load_literature()], ignore_index=True
    )
    if save:
        PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(PROCESSED_FILE, index=False)
    return dataset
