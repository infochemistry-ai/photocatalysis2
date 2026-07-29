"""Project-wide configuration: paths, feature definitions and constants.

Tunable experiment parameters (seeds, ensemble hyperparameters, figure
settings) live in ``config.yaml`` at the project root; this module loads
them and exposes the structural constants (paths, feature lists) that the
code depends on.
"""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_FILE = PROJECT_ROOT / "config.yaml"
CONFIG: dict = yaml.safe_load(CONFIG_FILE.read_text())

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

EXPERIMENTAL_FILE = DATA_DIR / "experimental_data.xlsx"
LITERATURE_FILE = DATA_DIR / "literature_data.xlsx"
DATA_SHEET = "Сводная таблица"
PROCESSED_FILE = DATA_DIR / "combined_dataset.csv"

TARGET = "Photodegradation of dye, %"

CATEGORICAL_FEATURES = [
    "Precursor",
    "Precursor modifier",
    "Additive",
    "Additive type",
    "Data source",
]

NUMERIC_FEATURES = [
    "Additive content [wt%]",
    "Synthesis temperature [°C]",
    "Heating rate [°C/min]",
    "Synthesis time [h]",
    "XRD1 2theta",
    "XRD2 2theta",
    "SBET [m^2/g]",
    "Band gap [eV]",
    "Photodegradation time [min]",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Identifier of the originating study (source article DOI or the in-house
# experimental series). Used for group-aware cross-validation, never as a
# model input.
STUDY_COLUMN = "Study"

# Chemical class of the additive, used as an aggregated categorical feature so
# that models can generalize across rare individual additives.
ADDITIVE_TYPE_MAP = {
    "None": "None",
    "P": "Non-metal dopant",
    "S": "Non-metal dopant",
    "O": "Non-metal dopant",
    "Cl": "Non-metal dopant",
    "Fe (III)": "Metal dopant",
    "Ag": "Metal dopant",
    "Sn": "Metal dopant",
    "W": "Metal dopant",
    "Fe2O3": "Metal oxide",
    "Fe2O3 (mechaniclly mixed sample)": "Metal oxide",
    "Bi2O3": "Metal oxide",
    "SnO2": "Metal oxide",
    "CeO2": "Metal oxide",
    "Bi2MoO6": "Metal oxide",
    "SmVO4": "Metal oxide",
    "NiFe2O4": "Metal oxide",
    "ZnFe2O4": "Metal oxide",
    "SrFe2O4": "Metal oxide",
    "N/Bi2O3": "Composite",
    "Fe3O4 + (TiO2*2SiO2)": "Composite",
    "CeO2/Bi2MoO6": "Composite",
    "C": "Non-metal dopant",
    "Ce": "Metal dopant",
    "Er": "Metal dopant",
    "Graphene oxide": "Carbon material",
    "LiCl/KCl (59:41)": "Salt",
    "KCl": "Salt",
    "KCl:NH4Cl": "Salt",
    "NH4Cl": "Salt",
    "Urea": "Organic",
    "Pyridazin-3-ylamine": "Organic",
}

RANDOM_STATE = int(CONFIG["random_state"])
TEST_SIZE = float(CONFIG["test_size"])
