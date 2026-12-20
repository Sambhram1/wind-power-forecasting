"""Forecast against real power over the whole 2021 test year.   python -m windcast.compare

Writes results/forecast_vs_actual_2021.csv (every forecast beside the real value),
results/comparison_summary.csv and figures 8-10.
"""
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from windcast.config import CACHE_DIR, HORIZONS, RATED_KW, RESULTS
from windcast.data import load_splits
from windcast.plots import BLUE, FIGS, GREY, INK, ORANGE, save

SHOW = {6: "1 hour ahead", 36: "6 hours ahead"}
BANDS = [(0, 200, "Calm (0-200 kW)"), (200, 1000, "Moderate (200-1000 kW)"),
         (1000, 1900, "Strong (1000-1900 kW)"), (1900, RATED_KW + 1, "Full power (1900+ kW)")]


def table():
    """One row per forecast: when it was made, for when, forecast and real power."""
    test = load_splits()["test"]
    saved = pickle.loads((CACHE_DIR / "final.pkl").read_bytes())["everything"]
    rows = []
    for j, h in enumerate(HORIZONS):
        rows.append(pd.DataFrame({
            "made_at": test.times, "for_time": test.times + pd.Timedelta(minutes=10 * h),
            "minutes_ahead": 10 * h, "actual_kW": test.y[:, j],
            "forecast_kW": saved["Ensemble"]["test"][:, j], "simple_guess_kW": test.persistence[:, j]}))
    df = pd.concat(rows, ignore_index=True)
    df["error_kW"] = df.forecast_kW - df.actual_kW
    return df


def summary(df):
    out = []
    for h, g in df.groupby("minutes_ahead"):
        e, ref = g.error_kW, g.simple_guess_kW - g.actual_kW
        out.append({
            "hours_ahead": round(h / 60, 2), "forecasts": len(g),
            "average_real_kW": g.actual_kW.mean(), "average_forecast_kW": g.forecast_kW.mean(),
            "bias_kW": e.mean(), "typical_error_kW (MAE)": e.abs().mean(), "RMSE_kW": np.sqrt((e ** 2).mean()),
            "correlation": np.corrcoef(g.forecast_kW, g.actual_kW)[0, 1],
            "within_10pct_of_rated_%": 100 * (e.abs() <= 0.1 * RATED_KW).mean(),
            "within_20pct_of_rated_%": 100 * (e.abs() <= 0.2 * RATED_KW).mean(),
            "simple_guess_within_10pct_%": 100 * (ref.abs() <= 0.1 * RATED_KW).mean(),
            "simple_guess_within_20pct_%": 100 * (ref.abs() <= 0.2 * RATED_KW).mean(),
            "simple_guess_off_by_over_40pct_%": 100 * (ref.abs() > 0.4 * RATED_KW).mean(),
            "forecast_off_by_over_40pct_%": 100 * (e.abs() > 0.4 * RATED_KW).mean(),
        })
    return pd.DataFrame(out).round(3)


def by_band(df):
    rows = []
    for h in SHOW:
        g = df[df.minutes_ahead == 10 * h]
        for low, high, name in BANDS:
            b = g[(g.actual_kW >= low) & (g.actual_kW < high)]
            rows.append({"hours_ahead": h / 6, "real_power": name, "share_of_time_%": 100 * len(b) / len(g),
                         "bias_kW": b.error_kW.mean(), "typical_error_kW": b.error_kW.abs().mean()})
    return pd.DataFrame(rows).round(1)


def figures(df):
    # 8. Forecast against real, every forecast of 2021
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"wspace": 0.35})
    for ax, (h, label) in zip(axes, SHOW.items()):
        g = df[df.minutes_ahead == 10 * h]
        hb = ax.hexbin(g.actual_kW, g.forecast_kW, gridsize=40, cmap="Blues", mincnt=1, bins="log",
                       extent=(0, RATED_KW, 0, RATED_KW))
        ax.plot([0, RATED_KW], [0, RATED_KW], color=ORANGE, lw=2, label="Perfect forecast")
        r = np.corrcoef(g.forecast_kW, g.actual_kW)[0, 1]
        ax.set(title=f"{label}   (correlation {r:.2f})", xlabel="Real power (kW)", ylabel="Forecast power (kW)",
               xlim=(0, RATED_KW), ylim=(0, RATED_KW), aspect="equal")
        ax.legend(loc="upper left")
        ax.grid(False)
    fig.colorbar(hb, ax=axes, shrink=0.8, label="Number of forecasts (log scale)")
    fig.savefig(FIGS / "8_forecast_vs_real_scatter.png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # 9. How big are the misses?
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    edges = np.arange(-1400, 1401, 50)
    for ax, (h, label) in zip(axes, SHOW.items()):
        g = df[df.minutes_ahead == 10 * h]
        ax.hist(g.error_kW, bins=edges, color=BLUE, rwidth=0.9, weights=np.full(len(g), 100 / len(g)))
        ax.axvspan(-0.1 * RATED_KW, 0.1 * RATED_KW, color=GREY, alpha=0.18, lw=0)
        within = 100 * (g.error_kW.abs() <= 0.1 * RATED_KW).mean()
        ax.text(0.02, 0.95, f"{within:.0f}% of forecasts\nwithin ±205 kW (shaded)", transform=ax.transAxes, va="top", fontsize=12)
        ax.set(title=label, xlabel="Forecast minus real (kW): left = too low, right = too high")
    axes[0].set_ylabel("% of forecasts")
    save(fig, "9_error_distribution")

    # 10. Month by month, against the simple guess
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, (h, label) in zip(axes, SHOW.items()):
        g = df[df.minutes_ahead == 10 * h]
        month = g.for_time.dt.month
        rmse = lambda e: 100 * np.sqrt((e ** 2).groupby(month).mean()) / RATED_KW
        ours, simple = rmse(g.error_kW), rmse(g.simple_guess_kW - g.actual_kW)
        x = np.arange(len(ours))
        ax.bar(x - 0.2, simple, 0.38, color=GREY, label="Simple guess")
        ax.bar(x + 0.2, ours, 0.38, color=BLUE, label="Our forecast")
        ax.set_xticks(x, pd.to_datetime(ours.index, format="%m").strftime("%b"))
        ax.set(title=label, ylabel="Error, % of rated power" if ax is axes[0] else None)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", ncols=2)
    save(fig, "10_monthly_error")


def main():
    df = table()
    df.round(1).to_csv(RESULTS / "forecast_vs_actual_2021.csv", index=False)
    s = summary(df)
    s.to_csv(RESULTS / "comparison_summary.csv", index=False)
    b = by_band(df)
    b.to_csv(RESULTS / "comparison_by_power_level.csv", index=False)
    figures(df)
    print(s.T.to_string(), "\n", b.to_string())


if __name__ == "__main__":
    main()
