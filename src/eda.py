"""Exploratory data analysis figure for the report (STAT 6655 wildfire project).

    from src.eda import plot_eda, data_summary
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def data_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Range, median and type of each predictor and target, for the data table."""
    cols = ["X", "Y", "month", "day", "DMC", "DC", "ISI", "temp", "RH", "wind", "area_ha", "log_area"]
    out = pd.DataFrame({"min": df[cols].min(), "median": df[cols].median(), "max": df[cols].max()})
    return out.round(2)


def plot_eda(df: pd.DataFrame, assoc: pd.DataFrame):
    """(a) Burned area distribution, (b) fires by month, (c) correlation of each
    predictor with both targets. ``assoc`` comes from
    src.logistic_ridge.univariate_associations(df)."""
    fig = plt.figure(figsize=(15, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 1.3])
    ax = [fig.add_subplot(gs[i]) for i in range(3)]

    # (a) target distribution
    pos = df.loc[df["fire"] == 1, "log_area"]
    n0 = int((df["fire"] == 0).sum())
    ax[0].hist(pos, bins=np.arange(0, 7.25, 0.25), color="tab:orange",
               label=f"Burned ≥ 100 m² (n = {len(pos)})")
    ax[0].bar(0, n0, width=0.25, align="edge", color="tab:blue",
              label=f"Burned < 100 m², recorded as 0 (n = {n0})")
    ax[0].set(xlabel="ln(area + 1), area in hectares", ylabel="Number of fires",
              title="(a) Burned area is zero-heavy and right-skewed\nafter the log transform")
    ax[0].legend(fontsize=8)

    # (b) fires per month, split by Phase 1 class
    m = df.groupby(["month", "fire"]).size().unstack(fill_value=0).reindex(range(1, 13), fill_value=0)
    ax[1].bar(range(1, 13), m[0], color="tab:blue", label="Burned < 100 m²")
    ax[1].bar(range(1, 13), m[1], bottom=m[0], color="tab:orange", label="Burned ≥ 100 m²")
    ax[1].set_xticks(range(1, 13), MONTHS, rotation=45)
    ax[1].set(ylabel="Number of fires", title="(b) Fires by month: most occur in August\nand September")
    ax[1].legend(fontsize=8)

    # (c) correlations with both targets
    feats = list(dict.fromkeys(assoc["feature"]))
    y = np.arange(len(feats))
    for off, target, col, lab in [(-0.15, "fire", "tab:orange", "Phase 1: burned ≥ 100 m² (n = 517)"),
                                  (0.15, "ln(area + 1)", "tab:green", "Phase 2: ln(area + 1) (n = 270)")]:
        a = assoc[assoc["target"] == target].set_index("feature").loc[feats]
        ax[2].errorbar(a["r"], y + off, xerr=[a["r"] - a["ci_low"], a["ci_high"] - a["r"]],
                       fmt="o", capsize=3, color=col, label=lab)
    ax[2].axvline(0, c="grey", lw=1)
    ax[2].set_yticks(y, feats)
    ax[2].set(xlabel="Pearson correlation r with 95% confidence interval\n(month and day as calendar codes)",
              xlim=(-0.3, 0.3), ylim=(-0.6, len(feats) + 0.9),
              title="(c) Each predictor is at most weakly\ncorrelated with either target")
    ax[2].legend(fontsize=8, loc="upper center", ncol=1, frameon=True)
    fig.tight_layout()
    return fig
