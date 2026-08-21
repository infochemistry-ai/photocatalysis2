# Photocatalytic dye degradation prediction for g-C₃N₄-based materials

![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.13%2B-blue)
![uv](https://img.shields.io/badge/packaging-uv-purple)

## Introduction

This repository contains a machine learning pipeline that predicts the **photocatalytic dye degradation efficiency (%)** of graphitic carbon nitride (g-C₃N₄) based photocatalysts from their synthesis parameters, physicochemical characteristics and dye test conditions. The work extends our previous study on ML-guided optimization of g-C₃N₄ synthesis for photocatalytic hydrogen production ([10.1016/j.ijhydene.2024.07.245](https://doi.org/10.1016/j.ijhydene.2024.07.245)) to the dye degradation task, combining in-house experimental measurements with data mined from the literature.

The final model is a **weighted voting ensemble of four tree models** — CatBoost with native categorical handling (weight 1), Extra Trees (weight 1), XGBoost with default parameters (weight 2) and XGBoost with frozen Optuna-tuned parameters (weight 2) — selected from an extensive search over ~150 configurations spanning gradient boostings, forests, Gaussian processes, kernel and linear models, neural networks, stacking and voting ensembles. Predictions are clipped to the physical range 0–100 %.

| Metric | Value |
|---|---|
| R² (5×5 repeated CV, seed 42) | **0.845** |
| MAE (5×5 repeated CV) | **6.84 %** |
| R² (hold-out test, 20 %) | **0.875** |
| MAE (hold-out test) | **5.65 %** |
| R² across ten alternative fold seeds | 0.826 ± 0.014 |

![Test-set predictions](reports/figures/regression_plot.png)

## Project structure

```
├── app.py                        # Streamlit web interface
├── config.yaml                   # all tunable experiment parameters
├── Dockerfile                    # container serving the web app
├── requirements.txt              # pinned deps for Streamlit Community Cloud
├── data/
│   ├── experimental_data.xlsx    # 11 in-house samples
│   ├── literature_data.xlsx      # 147 samples from 36 articles
│   ├── reaction_conditions.csv   # per-article dye test conditions
│   └── combined_dataset.csv      # merged modelling table (built by the pipeline)
├── models/                       # trained model + training metadata
├── reports/figures/              # publication figures
├── src/
│   ├── photocatalysis/
│   │   ├── config.py             # paths, feature lists, RANDOM_STATE
│   │   ├── data.py               # loading, cleaning, merging of both sources
│   │   ├── enrich.py             # derived physics features + condition merge
│   │   ├── preprocessing.py      # one-hot / imputation / log1p pipelines
│   │   ├── models.py             # sklearn-compatible CatBoost wrapper
│   │   ├── evaluation.py         # repeated K-fold + GroupKFold protocol
│   │   ├── plots.py              # regression figure
│   │   ├── figures.py            # correlation / SHAP / LIME / combined panel
│   │   └── final.py              # final ensemble + CLI entry points
│   ├── KMR_iiwa_14/
│   │   ├── KMR_Server/           # KMR platform software
│   │   └── LBR_Client/           # LBR iiwa 14 manipulator software
│   └── raspberry_pi/             # ArUco detection and coordinate transformation
│       └── requirements.txt      # pinned deps for the Raspberry Pi node
└── tests/                        # pytest suite
```

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python ≥ 3.13:

```bash
git clone <repository-url>
cd photocatalysis
uv sync
```

## Usage

### Train the model

```bash
uv run photocatalysis-train              # full run: train + evaluate + all figures
uv run photocatalysis-train --no-figures # train and store the model only
uv run photocatalysis-figures            # regenerate figures from the stored model
```

The full run rebuilds `data/combined_dataset.csv` from the source spreadsheets, trains the ensemble, evaluates it with the full protocol (5×5 repeated K-fold, group-aware K-fold over source articles, 20 % hold-out), stores `models/best_model.joblib` + `models/metadata.json` and writes the publication figures to `reports/figures/`: the correlation matrix, the test-set regression plot, the SHAP beeswarm summary and the LIME feature importance, plus the two composite panels used in the article (`figure_data_model.png`, `figure_interpretation.png`) and the web interface panel. Deleting `models/` and `reports/figures/` and rerunning the command reproduces all of them.

### Experiment configuration

All tunable parameters live in [`config.yaml`](config.yaml): the random seed, test-split size, ensemble weights and member hyperparameters, the CV protocol and the SHAP/LIME sampling settings. Edit the file and rerun `photocatalysis-train` — no source changes required.

### Web application

```bash
uv run streamlit run app.py
```

Three pages: dataset overview, model performance and an interactive prediction form (synthesis parameters, material characteristics and optional dye test conditions).

### Docker

```bash
docker build -t photocatalysis .
docker run -p 8501:8501 photocatalysis
```

The container serves the web application at `http://localhost:8501` using the trained model shipped in `models/`.

### Development

```bash
uv run ruff check .
uv run pytest
```

## Robot code

The self-driving laboratory that produced the in-house measurements is included for reference.

- `src/KMR_iiwa_14/` — KUKA Sunrise Java sources for the KMR mobile platform (`KMR_Server/`, package `ItmoInfochemLab`) and the LBR iiwa 14 manipulator (`LBR_Client/`, package `photocatalysis`).
- `src/raspberry_pi/` — ArUco marker detection and camera-to-robot coordinate transformation running on a Raspberry Pi 4, publishing marker poses to the same broker.

Broker URL and credentials are placeholders in the sources and must be set for your own installation. The Raspberry Pi node targets the pre-4.7 OpenCV ArUco API and paho-mqtt 1.x, so install its pinned dependencies separately:

```bash
python -m pip install -r src/raspberry_pi/requirements.txt
python src/raspberry_pi/main_raspberry.py
```

## Data

The modelling table merges two sources (`data.build_dataset()`):

- **In-house experiments** — 11 g-C₃N₄ samples synthesized from melamine + barbituric acid with salt/urea/Fe(III) additives.
- **Literature** — 147 samples mined from 36 peer-reviewed articles; the source DOI of every sample is kept in the `Study` column and used for group-aware cross-validation (never as a model input).

Each sample carries 25 features: synthesis parameters (precursor and its modifier class, additive and its chemical class, additive content, calcination temperature, heating rate, synthesis time), physicochemical characteristics (XRD reflection positions, specific surface area S_BET, band gap, dark dye adsorption, pore volume), dye test conditions where reported (dye, light source, dye concentration, catalyst dosage, irradiation and photodegradation time), the data source flag and derived physics features (absorption edge 1240/E_g, shift of the (002) reflection, additive flag, temperature × time). Missing values are imputed inside the model pipelines (median for sklearn members, natively by CatBoost), so cross-validation folds never leak statistics.

## Reproducibility

Every source of randomness is pinned to `RANDOM_STATE = 42` (`src/photocatalysis/config.py`): the train/test split, all cross-validation folds and every ensemble member. Dependency versions are locked in `uv.lock`. Running `uv run photocatalysis-train` on this repository reproduces the reported metrics exactly; `models/metadata.json` records the ensemble weights, member hyperparameters, evaluation protocol and the resulting metrics of the shipped model. The robustness of the headline figure to the choice of CV partitions was verified over ten fold seeds (R² 0.826 ± 0.014).

The honest limit of the model is also documented: group-aware cross-validation, in which entire unseen source articles are held out, yields R² near zero — photodegradation efficiencies reported by different laboratories are measured under partially unrecorded test conditions, which motivates standardized measurement protocols.

## 3D models

In the `3D CAD models` directory you can find assemblies' models of the main auxiliary devices (gripper, clamping device, volume changing device, lightproof chamber) and various stands in .STEP format.

## License

The code is distributed under the [MIT license](LICENSE).
