"""Draw every figure from saved predictions.   python -m windcast.plots"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from windcast import features
from windcast.config import CACHE_DIR, HORIZONS, RATED_KW, RESULTS
from windcast.data import load, load_splits

INK, MUTED, GRID, GREY = "#191919", "#666666", "#e7e7e7", "#a0a0a0"
BLUE, ORANGE, AQUA, LIGHT_BLUE = "#257de0", "#f47230", "#00b894", "#b6d5f8"
FIGS = RESULTS / "figures"
H1, H6 = HORIZONS.index(6), HORIZONS.index(36)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 13, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


def bars(ax, table, column, title, highlight=(), bad=()):
    table = table.sort_values(column, ascending=False)
    colors = [BLUE if m in highlight else ORANGE if m in bad else GREY for m in table["model"]]
    ax.barh(table["model"], table[column], color=colors, height=0.66)
    for i, v in enumerate(table[column]):
        ax.text(v, i, f" {v:.2f}", va="center", color=INK, fontsize=12)
    ax.set(title=title, xlabel="Error, % of rated power (lower is better)")
    ax.set_xlim(0, table[column].max() * 1.15)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)


def typical_week(times, y, p):
    """The week whose error is closest to the median week, so the example isn't cherry-picked."""
    week = pd.Series(np.abs(y - p)).groupby((times - times[0]).days // 7).agg(["mean", "size"])
    week = week[week["size"] >= 160]["mean"]
    chosen = (week - week.median()).abs().idxmin()
    return (times - times[0]).days // 7 == chosen


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    saved = pickle.loads((CACHE_DIR / "final.pkl").read_bytes())
    test = load_splits()["test"]
    models = pd.read_csv(RESULTS / "models_test.csv")
    ablation = pd.read_csv(RESULTS / "ablation_test.csv")
    gains = json.loads((RESULTS / "summary.json").read_text())["rmse_reduction_pct_with_95ci"]
    final = saved["everything"]["Ensemble"]["test"]

    # 1. Forecast against reality, one panel per headline horizon
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
    pick = typical_week(test.times, test.y[:, H1], final[:, H1])
    for ax, j, label in zip(axes, (H1, H6), ("1 hour ahead", "6 hours ahead")):
        when = test.times[pick] + pd.Timedelta(minutes=10 * HORIZONS[j])
        low, high = (b[pick, j] for b in saved["interval"]["test"])
        ax.fill_between(when, low, high, color=LIGHT_BLUE, lw=0, alpha=0.7, label="80% prediction interval")
        ax.plot(when, test.y[pick, j], color=INK, lw=1.6, label="Actual power")
        ax.plot(when, final[pick, j], color=BLUE, label="Ensemble forecast")
        ax.set(title=label, ylabel="Power (kW)", ylim=(0, RATED_KW * 1.03))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    axes[0].legend(ncols=3, loc="lower right", bbox_to_anchor=(1, 1.0))
    save(fig, "1_forecast_vs_actual")

    # 2. All models
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, h in zip(axes, (1, 6)):
        bars(ax, models[models.horizon_h == h], "NRMSE_%", f"NRMSE, {h} h ahead", highlight=("Ensemble",))
    save(fig, "2_model_comparison")

    # 3. Error growth with horizon
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for name, color, marker in (("Persistence", GREY, "s"), ("Linear AR", ORANGE, "^"), ("Ensemble", BLUE, "o")):
        d = models[models.model == name]
        ax.plot(d.horizon_h, d["NRMSE_%"], color=color, marker=marker, ms=8, label=name)
    ax.set(xlabel="Hours ahead", ylabel="NRMSE (% of rated power)", ylim=(0, None), xticks=range(7))
    ax.legend(loc="upper left")
    save(fig, "3_error_vs_horizon")

    # 4. Ablation: gain over raw multivariate with uncertainty
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    for ax, h in zip(axes, ("1.00h", "6.00h")):
        rows = {k.split(" vs ")[0]: v for k, v in gains[h].items() if k.endswith("Raw multivariate")}
        for i, (name, (mid, low, high)) in enumerate(reversed(rows.items())):
            color = BLUE if low > 0 else ORANGE if high < 0 else GREY
            ax.plot([low, high], [i, i], color=color, lw=3, solid_capstyle="round")
            ax.plot(mid, i, "o", ms=10, color=color)
            ax.annotate(f"{mid:+.2f}%", (mid, i), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=12)
        ax.axvline(0, color=INK, lw=1)
        ax.set(title=f"{h[0]} h ahead", yticks=range(len(rows)), yticklabels=list(reversed(rows)),
               ylim=(-0.5, len(rows) - 0.4), xlabel="RMSE reduction vs raw multivariate (%), 95% interval")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
    save(fig, "4_ablation")

    # 5. What leakage does to the score
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6))
    names = {"Raw multivariate": "Raw features", "+ Wavelet": "Wavelet, past only (valid)",
             "LEAKY wavelet (invalid)": "Wavelet, whole series (leaks future)"}
    sub = ablation[ablation.model.isin(names)].assign(model=lambda d: d.model.map(names))
    for ax, h in zip(axes, (1, 6)):
        bars(ax, sub[sub.horizon_h == h], "NRMSE_%", f"NRMSE, {h} h ahead",
             highlight=(names["+ Wavelet"],), bad=(names["LEAKY wavelet (invalid)"],))
    save(fig, "5_leakage")

    # 6. Power curve
    df = load().dropna()
    curve = df.groupby((df.wind * 2).round() / 2).power.agg(["median", "size"])
    curve = curve[curve["size"] >= 30]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    s = df.sample(15000, random_state=0)
    ax.scatter(s.wind, s.power, s=4, color=BLUE, alpha=0.2, lw=0, rasterized=True)
    ax.plot(curve.index, curve["median"], color=ORANGE, lw=3, label="Median power")
    ax.set(xlabel="Wind speed (m/s)", ylabel="Power (kW)", xlim=(0, 20), ylim=(0, RATED_KW * 1.05))
    ax.legend(loc="lower right")
    save(fig, "6_power_curve")

    # 7. Wavelet components of one input window
    i = int(np.flatnonzero(pick)[pick.sum() // 2])     # middle of the same week
    window = test.x[i, 0]
    parts = features.wavelet_components(window[None])[0]
    hours = np.arange(-len(window) + 1, 1) / 6
    rows = [("Power", window), ("Slow trend", parts[0]), ("5-11 h", parts[1]), ("1.3-2.7 h", parts[3]),
            ("20-40 min", parts[5])]
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 6.6), sharex=True)
    for ax, (name, p) in zip(axes, rows):
        ax.plot(hours, p, color=INK if name == "Power" else BLUE, lw=1.6)
        ax.set_ylabel(name, rotation=0, ha="right", va="center", color=INK)
        ax.locator_params(axis="y", nbins=3)
    axes[-1].set_xlabel("Hours before the forecast is made (kW on each vertical axis)")
    save(fig, "7_wavelet_components")


if __name__ == "__main__":
    main()
