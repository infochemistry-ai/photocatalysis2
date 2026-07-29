"""Publication figures: correlation matrix, regression plot, SHAP, LIME
and the combined 2x2 panel.

All figures are written to ``reports/figures/`` and are fully determined
by ``config.yaml`` (seeds included), so deleting the folder and rerunning
the pipeline reproduces them exactly.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

from photocatalysis import plots
from photocatalysis.config import (
    CONFIG,
    FIGURES_DIR,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from photocatalysis.enrich import FULL_CATEGORICAL, FULL_FEATURES, FULL_NUMERIC
from photocatalysis.evaluation import regression_metrics

FIG_CFG = CONFIG["figures"]


def prettify(label: str) -> str:
    """Display form of a feature name: powers as superscripts."""
    return label.replace("m^2", "m\u00b2").replace("cm^3", "cm\u00b3")


def _pretty_labels(labels: list[str]) -> list[str]:
    return [prettify(x) for x in labels]


# Every panel of the article figures is rendered on this canvas: identical
# pixel dimensions mean identical text scaling once they are stacked.
PANEL_SIZE = (9.0, 6.2)


def _save(fig: plt.Figure, name: str, panel: bool = False) -> None:
    """Write a figure; ``panel`` keeps the canvas fixed (no tight crop)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if panel:
        fig.set_size_inches(*PANEL_SIZE)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / name)
    else:
        fig.savefig(FIGURES_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved reports/figures/{name}")


def _encoded_frame(dataset: pd.DataFrame) -> pd.DataFrame:
    """Ordinal-encoded feature matrix (numeric throughout) plus target."""
    X = dataset[FULL_FEATURES].copy()
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1,
        encoded_missing_value=-2,
    )
    X[FULL_CATEGORICAL] = encoder.fit_transform(X[FULL_CATEGORICAL].astype(str))
    X[TARGET] = dataset[TARGET].to_numpy()
    return X


def correlation_matrix(dataset: pd.DataFrame) -> None:
    """Lower-triangle Pearson correlation heatmap of the target and the
    top-N features most correlated with it.

    Features measured on less than ``corr_min_coverage`` of the samples are
    excluded first (their pairwise correlations rest on a handful of
    points); the remaining features are ranked by absolute correlation
    with the target and the top ``corr_features`` are shown.
    """
    from photocatalysis.enrich import DERIVED_NUMERIC

    frame = _encoded_frame(dataset)
    coverage = dataset[FULL_FEATURES].notna().mean()
    covered = [f for f in FULL_FEATURES
               if coverage[f] >= FIG_CFG["corr_min_coverage"]]
    full_corr = frame[covered + [TARGET]].corr()
    target_corr = full_corr[TARGET].abs()
    # Measured features first (by |corr| with the target), then derived ones;
    # a candidate nearly identical to an already selected feature is skipped.
    candidates = sorted(
        covered,
        key=lambda f: (f in DERIVED_NUMERIC, -target_corr[f]),
    )
    threshold = FIG_CFG["corr_dedupe_threshold"]
    # corr_features counts the rows of the matrix, the target included
    n_features = FIG_CFG["corr_features"] - 1
    top: list[str] = []
    for feature in candidates:
        if len(top) == n_features:
            break
        if all(abs(full_corr.loc[feature, kept]) < threshold for kept in top):
            top.append(feature)
    labels = [f for f in FULL_FEATURES if f in top] + [TARGET]
    corr = frame[labels].corr(method="pearson").to_numpy()
    n = len(labels)
    masked = np.ma.masked_where(np.triu(np.ones((n, n), dtype=bool), k=1), corr)

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    ax.grid(False)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")  # masked triangle and pairs with no overlapping data
    # rectangular cells let the matrix fill the wide panel canvas
    mesh = ax.imshow(masked, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")
    for i in range(n):
        for j in range(i + 1):
            if np.isnan(corr[i, j]):
                continue
            ax.text(
                j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                fontsize=12,
                color="white" if abs(corr[i, j]) > 0.6 else "black",
            )
    pretty = _pretty_labels(labels)
    ax.set_xticks(range(n), pretty, rotation=45, ha="right", fontsize=13)
    ax.set_yticks(range(n), pretty, fontsize=13)
    ax.spines[:].set_visible(False)
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.75)
    cbar.ax.tick_params(labelsize=14)
    ax.set_title("Correlation matrix", fontsize=19)
    _save(fig, "correlation_matrix.png", panel=True)


def _numeric_matrix(X: pd.DataFrame, encoder: OrdinalEncoder) -> np.ndarray:
    out = X.copy()
    out[FULL_CATEGORICAL] = encoder.transform(out[FULL_CATEGORICAL].astype(str))
    return out[FULL_FEATURES].astype(float).to_numpy()


def _decode_predict_fn(model, encoder: OrdinalEncoder):
    """Model predict over the ordinal-encoded numeric matrix."""
    categories = encoder.categories_

    def predict(matrix: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(matrix, columns=FULL_FEATURES)
        for k, column in enumerate(FULL_CATEGORICAL):
            codes = frame[column].round().astype(int).clip(0, len(categories[k]) - 1)
            frame[column] = categories[k][codes]
        for column in FULL_NUMERIC:
            frame[column] = frame[column].replace(-2.0, np.nan)
        return model.predict(frame)

    return predict


def shap_summary(model, dataset: pd.DataFrame) -> None:
    """Beeswarm summary of KernelSHAP values over the whole dataset."""
    import shap

    warnings.filterwarnings("ignore")
    # KernelExplainer samples feature coalitions through the global numpy
    # RNG; seed it so the figure is bit-for-bit reproducible.
    np.random.seed(RANDOM_STATE)
    X = dataset[FULL_FEATURES]
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1,
        encoded_missing_value=-2,
    ).fit(X[FULL_CATEGORICAL].astype(str))
    matrix = _numeric_matrix(X, encoder)
    predict = _decode_predict_fn(model, encoder)

    rng = np.random.RandomState(RANDOM_STATE)
    background = matrix[
        rng.choice(len(matrix), FIG_CFG["shap_background_size"], replace=False)
    ]
    explainer = shap.KernelExplainer(predict, background)
    values = explainer.shap_values(matrix, nsamples=FIG_CFG["shap_nsamples"], silent=True)

    shap.summary_plot(
        values,
        features=matrix,
        feature_names=_pretty_labels(FULL_FEATURES),
        max_display=FIG_CFG["top_features"],
        show=False,
    )
    fig = plt.gcf()
    fig.set_size_inches(*PANEL_SIZE)
    ax = fig.axes[0]
    ax.set_title("SHAP Analysis", fontsize=19)
    ax.tick_params(labelsize=15)
    # shap draws tick labels in gray; match the solid black of other panels
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_color("black")
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=16, color="black")
    if len(fig.axes) > 1:  # colorbar
        cbar_ax = fig.axes[-1]
        cbar_ax.tick_params(labelsize=14)
        cbar_ax.set_ylabel("Feature value", fontsize=15)
    _save(fig, "shap_summary.png", panel=True)


def lime_summary(model, dataset: pd.DataFrame) -> None:
    """Global LIME importance: mean |weight| over all test-split samples."""
    from lime.lime_tabular import LimeTabularExplainer

    warnings.filterwarnings("ignore")
    X = dataset[FULL_FEATURES]
    train_idx, test_idx = train_test_split(
        dataset.index, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1,
        encoded_missing_value=-2,
    ).fit(X[FULL_CATEGORICAL].astype(str))
    train_matrix = _numeric_matrix(X.loc[train_idx], encoder)
    test_matrix = _numeric_matrix(X.loc[test_idx], encoder)
    predict = _decode_predict_fn(model, encoder)

    cat_indices = [FULL_FEATURES.index(c) for c in FULL_CATEGORICAL]
    explainer = LimeTabularExplainer(
        np.nan_to_num(train_matrix, nan=-2.0),
        feature_names=FULL_FEATURES,
        categorical_features=cat_indices,
        mode="regression",
        random_state=RANDOM_STATE,
    )

    weights = np.zeros(len(FULL_FEATURES))
    for row in np.nan_to_num(test_matrix, nan=-2.0):
        explanation = explainer.explain_instance(
            row,
            predict,
            num_features=len(FULL_FEATURES),
            num_samples=FIG_CFG["lime_num_samples"],
        )
        for feature_idx, weight in explanation.as_map()[0]:
            weights[feature_idx] += abs(weight)
    weights /= len(test_matrix)

    order = np.argsort(weights)[-FIG_CFG["top_features"]:]
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    ax.barh(
        [prettify(FULL_FEATURES[i]) for i in order],
        weights[order],
        color=plots.PALETTE[0],
    )
    ax.set_xlabel("Mean |LIME weight| over test samples", fontsize=16)
    ax.set_title("LIME Analysis", fontsize=19)
    ax.tick_params(labelsize=15)
    ax.grid(axis="x")
    ax.grid(visible=False, axis="y")
    _save(fig, "lime_summary.png", panel=True)


def _stacked_figure(panels: list[tuple[str, str]], out_name: str) -> None:
    """Stack two panels vertically (a on top, b below) into one article figure."""
    from PIL import Image, ImageDraw, ImageFont

    images = [Image.open(FIGURES_DIR / name).convert("RGB") for name, _ in panels]
    width = max(im.width for im in images)
    label_h, gap = 95, 40
    height = sum(im.height for im in images) + label_h * len(images) + gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 82)
    except OSError:  # pragma: no cover - font availability differs per host
        font = ImageFont.load_default()

    y = 0
    for image, (_, letter) in zip(images, panels):
        draw.text((30, y), letter, fill="black", font=font,
                  stroke_width=2, stroke_fill="black")
        y += label_h
        canvas.paste(image, ((width - image.width) // 2, y))
        y += image.height + gap
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    canvas.save(FIGURES_DIR / out_name)
    print(f"  saved reports/figures/{out_name}")


def combined_figures() -> None:
    """Two article figures, each stacking two panels vertically:
    data overview (correlation + regression) and model interpretation
    (SHAP + LIME)."""
    _stacked_figure(
        [("correlation_matrix.png", "a"), ("regression_plot.png", "b")],
        "figure_data_model.png",
    )
    _stacked_figure(
        [("shap_summary.png", "a"), ("lime_summary.png", "b")],
        "figure_interpretation.png",
    )


SCREENSHOTS_DIR = FIGURES_DIR.parent / "screenshots"
SCREENSHOT_PANELS = [
    ("app_dataset.png", "a"),
    ("app_performance.png", "b"),
    ("app_predict.png", "c"),
]


def web_interface_figure() -> None:
    """Stack the three web-app screenshots into a lettered article figure.

    Skipped silently when reports/screenshots/ is absent (screenshots are
    static inputs, not produced by the pipeline).
    """
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    if not all((SCREENSHOTS_DIR / n).exists() for n, _ in SCREENSHOT_PANELS):
        return
    width, border, gap, label_h = 3400, 4, 90, 130
    panels = []
    for name, _ in SCREENSHOT_PANELS:
        im = Image.open(SCREENSHOTS_DIR / name).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        panels.append(ImageOps.expand(im, border=border, fill=(190, 195, 205)))
    total_h = (sum(p.height for p in panels) + label_h * len(panels)
               + gap * (len(panels) - 1))
    canvas = Image.new("RGB", (panels[0].width, total_h), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 110)
    except OSError:
        font = ImageFont.load_default()
    y = 0
    for (name, letter), panel in zip(SCREENSHOT_PANELS, panels):
        draw.text((6, y - 6), letter, fill="black", font=font,
                  stroke_width=3, stroke_fill="black")
        y += label_h
        canvas.paste(panel, (0, y))
        y += panel.height + gap
    canvas.save(FIGURES_DIR / "web_interface.png")
    print("  saved reports/figures/web_interface.png")


def generate_all(model, dataset: pd.DataFrame) -> None:
    """Regenerate every publication figure from a fitted model."""
    X, y = dataset[FULL_FEATURES], dataset[TARGET]
    train_idx, test_idx = train_test_split(
        dataset.index, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    predictions = model.predict(X.loc[test_idx])
    metrics = regression_metrics(y.loc[test_idx], predictions)

    print("Generating figures:")
    correlation_matrix(dataset)
    plots.regression_plot(y.loc[test_idx], predictions, metrics, "Weighted voting")
    print("  saved reports/figures/regression_plot.png")
    shap_summary(model, dataset)
    lime_summary(model, dataset)
    combined_figures()
    web_interface_figure()
