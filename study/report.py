"""Build the study figure and tables from dimensionless group-level summaries."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
INK, TEAL, COPPER, SLATE = "#142e43", "#00776e", "#b8441e", "#536b83"


def load():
    return json.loads((HERE / "results.json").read_text(encoding="utf-8"))


def average_errors(records):
    """Include a group once per metric, skipping missing maneuver coverage."""
    frame = pd.DataFrame.from_dict(records, orient="index")
    return {
        "Record RMSE": frame.rmse.mean(),
        "Maneuver RMSE": frame.maneuver_rmse.mean(),
        "MAE at peak": frame.at_peak.abs().mean(),
        "MAE of maxima": frame.max_gap.abs().mean(),
    }


def holdout_table(data):
    """Original-unit fits. Normalize peak errors within groups before averaging."""
    return pd.DataFrame({
        model: average_errors(records)
        for model, records in data["paired"]["original_units"].items()
    }).T


def refit_table(data, model="CatBoost"):
    """Each column uses the same denominator convention across training runs."""
    return pd.DataFrame({
        "Original units": average_errors(data["paired"]["original_units"][model]),
        "Scaled before fitting": average_errors(data["paired"]["dimensionless"][model]),
        "Portable implementation": average_errors(data["portable_refit"][model]),
    }).T


def development_table(data):
    return pd.DataFrame({
        model: {variant: scores["rmse"] for variant, scores in variants.items()}
        for model, variants in data["development"]["logo"].items()
    }).T.sort_values("engineered")


def holdout_plot(data):
    """Separate the family-level development comparison from the fixed model check."""
    scores = development_table(data)
    cat = pd.DataFrame.from_dict(data["paired"]["original_units"]["CatBoost"], orient="index")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.35), facecolor="white")
    fig.subplots_adjust(left=.117, right=.95, top=.69, bottom=.158, wspace=.28)
    fig.text(.028, .925, "Wing bending moment from real flight-test data",
             fontsize=18, color=INK, weight="bold")
    for ax in axes:
        ax.set(ylim=(3.47, -.55), yticks=np.arange(4))
        ax.tick_params(length=0, pad=9, labelsize=10.5)
        ax.tick_params(axis="x", colors=SLATE)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%".replace("-", "−")))
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e1e9ee", linewidth=.85, zorder=0)
        ax.axvline(0, color="#93a5b1", linewidth=1.1)

    left, right = axes
    left.text(0, 1.285, "Mean group RMSE", size=14, weight="bold", color=INK, transform=left.transAxes)
    left.text(0, 1.16, "As a percentage of the development reference", size=10.5,
              color=SLATE, transform=left.transAxes)
    left.text(0, 1.038, "24 development groups  ·  47 predictors", size=10.5,
              color=SLATE, transform=left.transAxes)
    left.set(xlim=(0, 5.3), xticks=range(6))
    left.set_yticklabels(scores.index, color=INK, weight="bold")
    for i, (name, value) in enumerate(scores.engineered.items()):
        color = SLATE if name == "Ridge" else TEAL
        left.barh(i, value, height=.42, color=color, zorder=2)
        left.text(value+.09, i, f"{value:.2f}", va="center", color=color, size=11, weight="bold")

    right.text(0, 1.285, "CatBoost on four held-out groups", size=14, weight="bold",
               color=INK, transform=right.transAxes)
    right.text(0, 1.16, "As a percentage of each group's measured maximum", size=10.5,
               color=SLATE, transform=right.transAxes)
    right.set(xlim=(-6.15, 1.0), xticks=np.arange(-6, 2))
    right.set_yticklabels(cat.index, color=INK, weight="bold")
    for i, (a, b) in enumerate(zip(cat.at_peak, cat.max_gap)):
        right.plot([a, b], [i, i], color="#b4c6cf", linewidth=2.2, zorder=2)
        right.scatter(b, i, edgecolors=INK, facecolors="white",
                      s=170 if abs(a - b) < .02 else 70, linewidths=1.9, zorder=3)
        right.scatter(a, i, color=COPPER, s=56, marker="D", linewidths=0, zorder=4)
        for x, color, dy in [(a, COPPER, 12), (b, INK, -13)]:
            right.annotate(f"{x:+.2f}".replace("-", "−"), (x, i), xytext=(0, dy),
                           textcoords="offset points", ha="center", va="center",
                           fontsize=10, color=color, weight="bold",
                           bbox=dict(facecolor="white", edgecolor="none", pad=.5))
    keys = [
        Line2D([], [], marker="D", color=COPPER, markersize=6.5, linestyle="", label="At measured peak"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgewidth=1.7,
               color=INK, markersize=7, linestyle="", label="Between maxima"),
    ]
    right.legend(handles=keys, loc="lower left", bbox_to_anchor=(-.01, 1.015), ncol=2,
                 frameon=False, handlelength=1, columnspacing=1.4, handletextpad=.45,
                 borderaxespad=0, labelcolor=INK, fontsize=10.5)
    fig.text(.029, .032, "RMSE uses the 95th percentile of absolute moment in the development set. "
             "Negative peak errors indicate underestimation.", size=10, color=SLATE)
    return fig


if __name__ == "__main__":
    data = load()
    print("RMSE in", data["units"]["rmse"])
    print("Peak errors in", data["units"]["peak"])
    print(development_table(data).round(3).to_string())
    print(holdout_table(data).round(2).to_string())
    print(refit_table(data).round(2).to_string())
    holdout_plot(data).savefig(HERE / "holdout.png", dpi=180, metadata={"Software": "Matplotlib"})
