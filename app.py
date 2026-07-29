"""Streamlit web interface for the photodegradation prediction model."""

import json

import joblib
import pandas as pd
import streamlit as st

from photocatalysis.config import (
    ADDITIVE_TYPE_MAP,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET,
)
from photocatalysis.data import load_processed
from photocatalysis.enrich import (
    FULL_FEATURES,
    FULL_NUMERIC,
    RC_FILE,
    add_derived_features,
)

st.set_page_config(page_title="Photocatalysis ML", page_icon="🧪", layout="wide")


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return load_processed()


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    return model, metadata


def dataset_page(dataset: pd.DataFrame) -> None:
    st.header("Dataset overview")
    st.write(
        f"Combined dataset: **{len(dataset)}** samples "
        f"({(dataset['Data source'] == 'Experimental').sum()} experimental, "
        f"{(dataset['Data source'] == 'Literature').sum()} literature)."
    )
    st.dataframe(dataset, use_container_width=True)
    st.subheader("Feature distributions")
    column = st.selectbox("Feature", [c for c in dataset.columns if c != TARGET])
    st.bar_chart(dataset[column].value_counts().sort_index())


def performance_page() -> None:
    st.header("Model performance")
    _, metadata = load_artifacts()
    robust = metadata["robust_cv"]
    metrics = metadata["metrics"]
    left, right = st.columns(2)
    with left:
        st.metric("R² (5×5 repeated CV)", f"{robust['R2 (5x5 CV)']:.3f}")
        st.metric("MAE (5×5 CV)", f"{robust['MAE (5x5 CV)']:.2f} %")
        st.metric("R² (hold-out test)", f"{metrics['R2']:.3f}")
        st.metric("MAE (hold-out test)", f"{metrics['MAE']:.2f} %")
        st.caption(
            f"Model: {metadata['model']}. "
            f"Seed stability: {metadata['cv_seed_stability']}."
        )
    right.image(str(REPORTS_DIR / "figures" / "regression_plot.png"))


def predict_page(dataset: pd.DataFrame) -> None:
    st.header("Predict photodegradation efficiency")
    model, metadata = load_artifacts()
    st.caption(
        f"Best model: {metadata['model']} ({metadata['preprocessing']}), "
        f"test R² = {metadata['metrics']['R2']:.3f}, "
        f"test MAE = {metadata['metrics']['MAE']:.2f}%"
    )

    rc = pd.read_csv(RC_FILE, sep=";")
    dyes = ["unknown"] + sorted(rc["dye"].dropna().unique())
    light_types = ["unknown"] + sorted(rc["light_type"].dropna().unique())

    left, right = st.columns(2)
    with left:
        precursor = st.selectbox("Precursor", sorted(dataset["Precursor"].unique()))
        modifier = st.selectbox(
            "Precursor modifier", sorted(dataset["Precursor modifier"].unique())
        )
        additive = st.selectbox("Additive", sorted(dataset["Additive"].unique()))
        additive_content = st.number_input(
            "Additive content [wt%]", min_value=0.0, max_value=500.0, value=0.0
        )
        source = st.selectbox("Data source", ["Experimental", "Literature"])
        temperature = st.number_input(
            "Synthesis temperature [°C]", min_value=25.0, max_value=700.0, value=550.0
        )
        heating_rate = st.number_input(
            "Heating rate [°C/min]", min_value=0.5, max_value=20.0, value=5.0
        )
        synthesis_time = st.number_input(
            "Synthesis time [h]", min_value=0.5, max_value=12.0, value=2.0
        )
    with right:
        xrd1 = st.number_input("XRD1 2theta [°]", min_value=8.0, max_value=18.0, value=13.0)
        xrd2 = st.number_input("XRD2 2theta [°]", min_value=24.0, max_value=32.0, value=27.4)
        sbet = st.number_input("SBET [m²/g]", min_value=1.0, max_value=550.0, value=50.0)
        band_gap = st.number_input(
            "Band gap [eV]", min_value=1.5, max_value=3.2, value=2.7
        )
        degradation_time = st.number_input(
            "Photodegradation time [min]", min_value=5.0, max_value=300.0, value=60.0
        )

    st.subheader("Dye test conditions (optional)")
    c1, c2, c3, c4, c5 = st.columns(5)
    dye = c1.selectbox("Dye", dyes)
    light = c2.selectbox("Light source", light_types)
    dye_conc = c3.number_input(
        "Dye conc. [mg/L]", min_value=0.0, max_value=100.0, value=None
    )
    dosage = c4.number_input(
        "Catalyst dosage [g/L]", min_value=0.0, max_value=10.0, value=None
    )
    irradiation = c5.number_input(
        "Irradiation time [min]", min_value=0.0, max_value=600.0, value=None
    )

    st.subheader("Extra characterization (optional)")
    p1, p2 = st.columns(2)
    adsorption = p1.number_input(
        "Dye adsorption in the dark [%]", min_value=0.0, max_value=100.0, value=None
    )
    porosity = p2.number_input(
        "Porosity volume [cm³/g]", min_value=0.0, max_value=2.0, value=None
    )

    sample = pd.DataFrame(
        [
            {
                "Precursor": precursor,
                "Precursor modifier": modifier,
                "Additive": additive,
                "Additive type": ADDITIVE_TYPE_MAP.get(additive, "None"),
                "Data source": source,
                "Additive content [wt%]": additive_content,
                "Synthesis temperature [°C]": temperature,
                "Heating rate [°C/min]": heating_rate,
                "Synthesis time [h]": synthesis_time,
                "XRD1 2theta": xrd1,
                "XRD2 2theta": xrd2,
                "SBET [m^2/g]": sbet,
                "Band gap [eV]": band_gap,
                "Photodegradation time [min]": degradation_time,
                "Dye": dye,
                "Light type": light,
                "Dye concentration [mg/L]": dye_conc,
                "Catalyst dosage [g/L]": dosage,
                "Irradiation time [min]": irradiation,
                "Dye adsorption [%]": adsorption,
                "Porosity volume [cm^3/g]": porosity,
            }
        ]
    )
    sample = add_derived_features(sample)[FULL_FEATURES]
    # Unfilled optional inputs arrive as None (object dtype); the members
    # need real float NaN columns.
    sample[FULL_NUMERIC] = sample[FULL_NUMERIC].astype(float)

    if st.button("Predict", type="primary"):
        prediction = float(model.predict(sample)[0])
        st.metric(TARGET, f"{min(max(prediction, 0.0), 100.0):.1f} %")


def main() -> None:
    st.title("Photocatalytic dye degradation — ML prediction")
    dataset = load_dataset()
    page = st.sidebar.radio("Page", ["Dataset", "Model performance", "Predict"])
    if page == "Dataset":
        dataset_page(dataset)
    elif page == "Model performance":
        performance_page()
    else:
        predict_page(dataset)


if __name__ == "__main__":
    main()
