"""Publication figures."""

import matplotlib.pyplot as plt
import numpy as np

from photocatalysis.config import FIGURES_DIR

# Fixed colorblind-safe categorical palette.
PALETTE = ["#4269d0", "#efb118", "#ff725c", "#6cc5b0"]

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
    }
)


def regression_plot(y_true, y_pred, metrics: dict[str, float], model_label: str) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    limits = [
        min(np.min(y_true), np.min(y_pred)) - 5,
        max(np.max(y_true), np.max(y_pred)) + 5,
    ]
    ax.plot(limits, limits, color="#d62728", linestyle="--", linewidth=2.0, zorder=1, label="y = x")
    ax.scatter(
        y_true,
        y_pred,
        s=70,
        color=PALETTE[0],
        edgecolor="white",
        linewidth=0.8,
        zorder=2,
        label="Test samples",
    )
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_xlabel("True values", fontsize=16)
    ax.set_ylabel("Predicted values", fontsize=16)
    ax.set_title("Regression plot for test data", fontsize=19)
    ax.tick_params(labelsize=15)
    annotation = (
        f"MAE = {metrics['MAE']:.2f}\n"
        f"RMSE = {metrics['RMSE']:.2f}\n"
        f"$R^2$ = {metrics['R2']:.3f}"
    )
    ax.text(
        0.03,
        0.97,
        annotation,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=14,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fff9c4", "edgecolor": "#999999"},
    )
    ax.legend(frameon=True, edgecolor="#999999", fancybox=False, loc="lower right", fontsize=14)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "regression_plot.png")
    plt.close(fig)
