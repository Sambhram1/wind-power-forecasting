"""Energy outlook for 2027: how much the turbine should produce, month by month, with a range.

Hour-by-hour forecasts a year ahead are impossible: weather is unpredictable beyond about two weeks.
What can be predicted is the likely total, as wind energy developers do it:
  1. learn how ERA5 reanalysis wind at the site turns into this turbine's real power (2017 onward),
  2. replay every complete past weather year (2000 onward) through that link,
  3. the spread across weather years gives the range for any future year.

python -m windcast.outlook     needs windcast.weather and windcast.download --all first
"""
import calendar

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from windcast import weather
from windcast.config import RATED_KW, RESULTS, SEED
from windcast.data import clean, read_year
from windcast.plots import BLUE, FIGS, GREY, INK, LIGHT_BLUE, ORANGE, save

TURBINE_YEARS = range(2017, 2025)      # 2016 left out: commissioned in April 2016
TARGET = 2027
FEATURES = ["wind100", "dir_sin", "dir_cos", "temp", "month", "hour"]
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
              monotone_constraints=[1, 0, 0, 0, 0, 0], random_state=SEED, verbose=-1)


def weather_features():
    w = weather.load()
    angle = np.deg2rad(w.dir100)
    return w.assign(dir_sin=np.sin(angle), dir_cos=np.cos(angle), month=w.index.month, hour=w.index.hour)


def hourly_power():
    """Turbine power averaged over each hour centred on the ERA5 time stamp. Hours with gaps are dropped."""
    p = pd.concat([clean(read_year(y)).power for y in TURBINE_YEARS])
    shifted = p.shift(-3)          # 10-min readings from t-30 min to t+20 min
    hourly = shifted.resample("1h").agg(["mean", "count"])
    return hourly.loc[hourly["count"] == 6, "mean"].rename("power")


def fit(table, years):
    rows = table[table.index.year.isin(years)]
    return lgb.LGBMRegressor(**PARAMS).fit(rows[FEATURES], rows.power)


def weather_year_energy(model, w, years):
    """MWh per calendar month of the target year, if it had each past year's weather."""
    pred = pd.Series(np.clip(model.predict(w[FEATURES]), 0, RATED_KW), index=w.index)
    monthly_mean = pred.groupby([pred.index.year, pred.index.month]).mean().unstack()
    monthly_mean = monthly_mean.loc[[y for y in years if y in monthly_mean.index]]
    hours = np.array([calendar.monthrange(TARGET, m)[1] * 24 for m in range(1, 13)])
    return monthly_mean * hours / 1000


def summarise(energy):
    annual = energy.sum(1)
    q = lambda s, p: float(np.percentile(s, p))
    monthly = pd.DataFrame({"P90_low_MWh": energy.quantile(0.1), "expected_MWh": energy.median(),
                            "P10_high_MWh": energy.quantile(0.9)})
    monthly.index = [calendar.month_abbr[m] for m in monthly.index]
    return annual, monthly, {"P90": q(annual, 10), "P50": q(annual, 50), "P10": q(annual, 90)}


def backtest(table, w):
    """For each year: link learned without that year, weather years only from before it."""
    rows = []
    for year in range(2018, 2025):
        model = fit(table, [y for y in TURBINE_YEARS if y != year])
        annual, _, band = summarise(weather_year_energy(model, w, range(2000, year)))
        real = table.power[table.index.year == year]
        real_mwh = real.mean() * (366 if calendar.isleap(year) else 365) * 24 / 1000
        hindcast = np.clip(model.predict(w.loc[str(year), FEATURES]), 0, RATED_KW).mean() * len(w.loc[str(year)]) / 1000
        rows.append({"year": year, "real_MWh": real_mwh, "predicted_P50_MWh": band["P50"], "P90_low_MWh": band["P90"],
                     "P10_high_MWh": band["P10"], "inside_range": band["P90"] <= real_mwh <= band["P10"],
                     "with_that_years_weather_MWh": hindcast, "hours_of_data": len(real)})
    return pd.DataFrame(rows).round(0)


def main():
    w = weather_features()
    table = w.join(hourly_power(), how="inner")
    print(f"{len(table)} matched hours, {table.index.year.min()}-{table.index.year.max()}")

    check = fit(table, range(2017, 2024))
    held = table[table.index.year == 2024]
    err = np.clip(check.predict(held[FEATURES]), 0, RATED_KW) - held.power
    print(f"Weather-to-power link on unseen 2024 hours: R2 {1 - (err ** 2).mean() / held.power.var():.3f}, "
          f"bias {err.mean():+.0f} kW")

    bt = backtest(table, w)
    complete = [y for y in range(2000, TARGET) if (w.index.year == y).sum() >= 8760]
    model = fit(table, TURBINE_YEARS)
    energy = weather_year_energy(model, w, complete)
    annual, monthly, band = summarise(energy)

    RESULTS.mkdir(exist_ok=True)
    monthly.round(0).to_csv(RESULTS / f"outlook_{TARGET}_monthly.csv")
    energy.round(1).set_axis([calendar.month_abbr[m] for m in energy.columns], axis=1).to_csv(
        RESULTS / f"outlook_{TARGET}_monthly_by_weather_year.csv", index_label="weather_year")
    annual.round(0).rename("MWh").to_csv(RESULTS / f"outlook_{TARGET}_by_weather_year.csv", index_label="weather_year")
    bt.to_csv(RESULTS / "outlook_backtest.csv", index=False)
    cf = band["P50"] * 1000 / (RATED_KW * 8760)
    print(f"\n{TARGET}: expected {band['P50']:.0f} MWh (capacity factor {100 * cf:.1f}%), "
          f"80% range {band['P90']:.0f} to {band['P10']:.0f} MWh, from {len(complete)} weather years")
    print(monthly.round(0).to_string(), "\n", bt.to_string())

    # Figure 11: 2027 by month
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(12)
    ax.bar(x, monthly.expected_MWh, 0.62, color=BLUE, label="Expected (middle of all weather years)")
    ax.errorbar(x, monthly.expected_MWh, yerr=[monthly.expected_MWh - monthly.P90_low_MWh,
                monthly.P10_high_MWh - monthly.expected_MWh], fmt="none", ecolor=INK, capsize=5, lw=1.5,
                label="80% likely range")
    ax.set_xticks(x, monthly.index)
    ax.set(ylabel="Energy (MWh)", title=f"{TARGET}: expected {band['P50']:,.0f} MWh "
           f"(likely {band['P90']:,.0f} to {band['P10']:,.0f} MWh)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncols=2)
    save(fig, f"11_outlook_{TARGET}")

    # Figure 12: would this method have worked in the past?
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.fill_between(bt.year, bt.P90_low_MWh, bt.P10_high_MWh, color=LIGHT_BLUE, step="mid", label="Predicted 80% range")
    ax.plot(bt.year, bt.predicted_P50_MWh, "s", color=BLUE, ms=9, label="Predicted (made before the year)")
    ax.plot(bt.year, bt.real_MWh, "o", color=ORANGE, ms=10, label="Real output")
    hits = int(bt.inside_range.sum())
    ax.set(ylabel="Energy in the year (MWh)", xticks=bt.year,
           title=f"Back-test: real output was inside the range in {hits} of {len(bt)} years")
    low = min(bt.real_MWh.min(), bt.P90_low_MWh.min())
    ax.set_ylim(low - 600, max(bt.real_MWh.max(), bt.P10_high_MWh.max()) + 150)
    ax.legend(loc="lower center", ncols=3)
    save(fig, "12_outlook_backtest")


if __name__ == "__main__":
    main()
