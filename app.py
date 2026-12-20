"""Interactive wind power forecasting demo.   streamlit run app.py"""
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from windcast.app_models import PATH, forecast, load_models
from windcast.config import HORIZONS, RATED_KW, RESULTS, WINDOW
from windcast.data import load

INK, BLUE, GREY, ORANGE = "#191919", "#257de0", "#a0a0a0", "#f47230"
COLUMNS = ["time", "power_kW", "wind_mps", "direction_deg", "temp_C"]

st.set_page_config(page_title="Wind Power Forecasting", page_icon="🌬️", layout="wide")


@st.cache_resource
def setup():
    if not PATH.exists():
        st.error("Models not trained yet. Run:  python -m windcast.app_models")
        st.stop()
    df = load()
    test = df[df.index.year == 2021].ffill(limit=3)
    return load_models(), test, df[df.index.year == 2021]


bundle, past_data, truth = setup()


def curve(v):
    return np.interp(v, bundle["curve_wind"], bundle["curve"])


def to_frame(window, end):
    """(5, WINDOW) model channels -> readable table."""
    times = pd.date_range(end=end, periods=WINDOW, freq="10min")
    direction = np.rad2deg(np.arctan2(window[2], window[3])) % 360
    return pd.DataFrame({"time": times, "power_kW": window[0], "wind_mps": window[1],
                         "direction_deg": direction, "temp_C": window[4]})


def from_frame(df):
    rad = np.deg2rad(df.direction_deg)
    return np.stack([df.power_kW.clip(0, RATED_KW), df.wind_mps.clip(lower=0), np.sin(rad), np.cos(rad), df.temp_C])


def window_at(origin):
    rows = past_data.loc[:origin].tail(WINDOW)
    if len(rows) < WINDOW or rows.index[-1] != origin or rows.isna().any().any():
        return None
    return rows.to_numpy(dtype=np.float32).T


def what_if(window, wind_change, hours, stopped):
    w = window.copy()
    n = int(hours * 6)
    old_wind = w[1, -n:].copy()
    w[1, -n:] = old_wind * (1 + wind_change / 100)
    w[0, -n:] = np.clip(w[0, -n:] + curve(w[1, -n:]) - curve(old_wind), 0, RATED_KW)
    if stopped:
        w[0, -n:] = 0
    return w


def chart(frame, origin, results, actual=None):
    hist = frame.tail(6 * 24).assign(series="Measured power (input)")
    layers = [alt.Chart(hist).mark_line(color=INK, strokeWidth=1.6).encode(
        x=alt.X("time:T", title=None), y=alt.Y("power_kW:Q", title="Power (kW)", scale=alt.Scale(domain=[0, RATED_KW * 1.05])),
        tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"), alt.Tooltip("power_kW:Q", format=".0f", title="kW")])]
    times = [origin + pd.Timedelta(minutes=10 * h) for h in HORIZONS]
    last = frame.power_kW.iloc[-1]
    for name, (res, color, dash) in results.items():
        f = pd.DataFrame({"time": [origin, *times], "power_kW": [last, *res["point"]],
                          "low": [last, *res["low"]], "high": [last, *res["high"]], "series": name})
        if dash is None:
            layers.insert(0, alt.Chart(f).mark_area(color=BLUE, opacity=0.18).encode(x="time:T", y="low:Q", y2="high:Q"))
        layers.append(alt.Chart(f).mark_line(color=color, strokeWidth=2.5, strokeDash=dash or [1, 0], point=True).encode(
            x="time:T", y="power_kW:Q",
            tooltip=[alt.Tooltip("series:N", title="Line"), alt.Tooltip("time:T", format="%d %b %H:%M"),
                     alt.Tooltip("power_kW:Q", format=".0f", title="Forecast kW"),
                     alt.Tooltip("low:Q", format=".0f", title="Likely low"), alt.Tooltip("high:Q", format=".0f", title="Likely high")]))
    if actual is not None:
        layers.append(alt.Chart(actual).mark_line(color=INK, strokeDash=[2, 3], strokeWidth=1.6).encode(
            x="time:T", y="power_kW:Q", tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"),
                                                alt.Tooltip("power_kW:Q", format=".0f", title="What really happened, kW")]))
    now = alt.Chart(pd.DataFrame({"time": [origin]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(x="time:T")
    return alt.layer(*layers, now).properties(height=380)


def legend(items):
    st.caption("   ".join(f"<span style='color:{c}'>{s}</span> {t}" for s, c, t in items), unsafe_allow_html=True)


def numbers(res, base=None):
    cols = st.columns(4)
    for col, (label, h) in zip(cols, (("In 1 hour", 6), ("In 3 hours", 18), ("In 6 hours", 36))):
        j = HORIZONS.index(h)
        delta = None if base is None else f"{res['point'][j] - base['point'][j]:+.0f} kW vs original"
        col.metric(label, f"{res['point'][j]:.0f} kW", delta,
                   help=f"80% likely between {res['low'][j]:.0f} and {res['high'][j]:.0f} kW")
    cols[3].metric("Turbine size", f"{RATED_KW:.0f} kW")


st.title("🌬️ Wind Power Forecasting")
st.write("Kelmarsh wind farm, UK, Turbine 1 (2050 kW). Real data from 2017 to 2024 and weather from 2000 onward.")

live, compare, outlook, own, physics, results = st.tabs(["Live forecast", "Forecast vs real", "2027 outlook", "Try your own data", "Power curve", "Project results"])

with live:
    st.write("Pick a moment in 2021, which the model never saw in training. It forecasts the next 6 hours "
             "from the last 43 hours of turbine readings. Change the inputs and the forecast updates.")
    left, right = st.columns([1, 2.6])
    with left:
        st.subheader("1. Choose a moment")
        day = st.date_input("Date (2021)", pd.Timestamp("2021-02-23"), min_value=pd.Timestamp("2021-01-03"),
                            max_value=pd.Timestamp("2021-12-31"))
        hour = st.slider("Time of day", 0.0, 23.5, 12.0, 0.5, format="%.1f h")
        origin = pd.Timestamp(day) + pd.Timedelta(hours=hour)
        st.subheader("2. Change the data")
        wind_change = st.slider("Make the recent wind stronger or weaker (%)", -60, 60, 0, 5)
        hours = st.slider("…over the last how many hours", 1, 24, 3)
        stopped = st.checkbox("Turbine was switched off for those hours")
        reveal = st.toggle("Show what really happened", value=False)
    window = window_at(origin)
    with right:
        if window is None:
            st.warning("The turbine has missing readings around this time. Pick another moment.")
        else:
            changed = wind_change != 0 or stopped
            base = forecast(bundle, [origin], window)
            new_window = what_if(window, wind_change, hours, stopped) if changed else window
            new = forecast(bundle, [origin], new_window) if changed else base
            lines = {"Original forecast": (base, GREY, [6, 4])} if changed else {}
            lines["Forecast"] = (new, BLUE, None)
            actual = None
            if reveal:
                after = truth.loc[origin:origin + pd.Timedelta(hours=6), ["power"]].rename(columns={"power": "power_kW"})
                actual = after.reset_index(names="time")
            st.subheader(f"Forecast from {origin:%d %b %Y, %H:%M}")
            numbers(new, base if changed else None)
            st.altair_chart(chart(to_frame(new_window, origin), origin, lines, actual), width="stretch")
            legend([("━", INK, "Measured power"), ("━", BLUE, "Forecast, shaded band = 80% likely range")]
                   + ([("╍", GREY, "Original forecast before your change")] if changed else [])
                   + ([("┈", INK, "What really happened")] if reveal else []))
            wind = to_frame(new_window, origin).tail(6 * 24)
            wind["Wind"] = "With your change" if changed else "Measured"
            original_wind = to_frame(window, origin).tail(6 * 24).assign(Wind="Measured")
            wind_df = pd.concat([original_wind, wind]) if changed else wind
            st.altair_chart(alt.Chart(wind_df).mark_line(strokeWidth=1.8).encode(
                x=alt.X("time:T", title=None), y=alt.Y("wind_mps:Q", title="Wind speed (m/s)"),
                color=alt.Color("Wind:N", scale=alt.Scale(domain=["Measured", "With your change"], range=[GREY, ORANGE]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"), alt.Tooltip("wind_mps:Q", format=".1f", title="m/s")]
            ).properties(height=170), width="stretch")
            st.caption("When you change the wind, the past power is adjusted with the turbine's power curve too.")

with compare:
    @st.cache_data
    def comparison(modified):
        """`modified` keys the cache, so a regenerated file is picked up without a restart."""
        return pd.read_csv(RESULTS / "forecast_vs_actual_2021.csv", parse_dates=["made_at", "for_time"])

    allc = comparison((RESULTS / "forecast_vs_actual_2021.csv").stat().st_mtime)
    st.write("Every forecast of 2021 beside what the turbine really produced. Pick how far ahead and which days.")
    c1, c2 = st.columns([1, 2])
    ahead = c1.radio("Forecast made how far ahead?", sorted(allc.minutes_ahead.unique()), index=2,
                     format_func=lambda m: f"{m} minutes" if m < 60 else f"{m // 60} hour{'s' if m > 60 else ''}",
                     horizontal=True)
    span = c2.date_input("Days to compare", (pd.Timestamp("2021-02-20"), pd.Timestamp("2021-02-28")),
                         min_value=pd.Timestamp("2021-01-03"), max_value=pd.Timestamp("2021-12-31"))
    if len(span) == 2:
        start, end = pd.Timestamp(span[0]), pd.Timestamp(span[1]) + pd.Timedelta(days=1)
        g = allc[(allc.minutes_ahead == ahead) & (allc.for_time >= start) & (allc.for_time < end)]
        if g.empty:
            st.warning("No forecasts in that range. The turbine may have been offline.")
        else:
            e, ref = g.error_kW, g.simple_guess_kW - g.actual_kW
            m = st.columns(4)
            m[0].metric("Typical miss", f"{e.abs().mean():.0f} kW", f"{e.abs().mean() - ref.abs().mean():+.0f} kW vs simple guess",
                        delta_color="inverse", help="Average size of the difference between forecast and real power")
            m[1].metric("Within ±205 kW", f"{100 * (e.abs() <= 0.1 * RATED_KW).mean():.0f}%", help="±10% of full power")
            m[2].metric("Big misses (over 820 kW)", f"{100 * (e.abs() > 0.4 * RATED_KW).mean():.1f}%",
                        f"{100 * ((e.abs() > 0.4 * RATED_KW).mean() - (ref.abs() > 0.4 * RATED_KW).mean()):+.1f} pts vs simple guess",
                        delta_color="inverse")
            m[3].metric("Correlation", f"{np.corrcoef(g.forecast_kW, g.actual_kW)[0, 1]:.2f}" if len(g) > 2 else "-",
                        help="1.00 would mean forecast and real power always move together")
            long = g.melt("for_time", ["actual_kW", "forecast_kW"], var_name="line", value_name="kW")
            long["line"] = long.line.map({"actual_kW": "Real power", "forecast_kW": "Forecast"})
            st.altair_chart(alt.Chart(long).mark_line(strokeWidth=1.8).encode(
                x=alt.X("for_time:T", title=None, axis=alt.Axis(format="%d %b")), y=alt.Y("kW:Q", title="Power (kW)", scale=alt.Scale(domain=[0, RATED_KW * 1.05])),
                color=alt.Color("line:N", scale=alt.Scale(domain=["Real power", "Forecast"], range=[INK, BLUE]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("for_time:T", format="%d %b %H:%M", title="Time"), "line:N", alt.Tooltip("kW:Q", format=".0f")]
            ).properties(height=330), width="stretch")
            diag = pd.DataFrame({"x": [0, RATED_KW], "y": [0, RATED_KW]})
            st.altair_chart(alt.layer(
                alt.Chart(g).mark_circle(size=22, opacity=0.45, color=BLUE).encode(
                    x=alt.X("actual_kW:Q", title="Real power (kW)", scale=alt.Scale(domain=[0, RATED_KW])),
                    y=alt.Y("forecast_kW:Q", title="Forecast power (kW)", scale=alt.Scale(domain=[0, RATED_KW])),
                    tooltip=[alt.Tooltip("for_time:T", format="%d %b %H:%M", title="Time"),
                             alt.Tooltip("actual_kW:Q", format=".0f", title="Real kW"),
                             alt.Tooltip("forecast_kW:Q", format=".0f", title="Forecast kW")]),
                alt.Chart(diag).mark_line(color=ORANGE, strokeWidth=2).encode(x="x:Q", y="y:Q"),
            ).properties(height=380, width=420, title="Each dot is one forecast. On the orange line = perfect."))
            st.download_button("Download these forecasts (CSV)", g.to_csv(index=False), "forecast_vs_real.csv", "text/csv")
    st.caption("Forecasts here come from the combined (ensemble) model. The Live forecast tab uses LightGBM, the main single model.")

with outlook:
    by_year = pd.read_csv(RESULTS / "outlook_2027_monthly_by_weather_year.csv", index_col="weather_year")
    backtest = pd.read_csv(RESULTS / "outlook_backtest.csv")
    annual = by_year.sum(axis=1)
    p90, p50, p10 = np.percentile(annual, [10, 50, 90])
    st.write("No one can forecast the weather a year ahead, hour by hour. What we can predict is how much energy "
             f"the turbine is likely to make in 2027, by replaying {len(annual)} past years of real weather "
             "(2000 onward, ERA5 data) through a model of this turbine.")
    c = st.columns(4)
    c[0].metric("Expected in 2027", f"{p50:,.0f} MWh", help="Middle of all weather years (P50)")
    c[1].metric("Likely range", f"{p90:,.0f} to {p10:,.0f} MWh", help="80% of weather years fall inside")
    c[2].metric("Capacity factor", f"{100 * p50 * 1000 / (RATED_KW * 8760):.1f}%", help="Share of the energy it would make at full power all year")
    c[3].metric("Back-test", f"{int(backtest.inside_range.sum())} of {len(backtest)} years in range",
                help="Each past year predicted using only earlier weather")
    pick = st.select_slider("Replay 2027 with the weather of year…", options=["Expected", *map(str, by_year.index)])
    expected = by_year.median()
    lo, hi = by_year.quantile(0.1), by_year.quantile(0.9)
    months = list(by_year.columns)
    frame = pd.DataFrame({"month": months, "expected": expected.values, "low": lo.values, "high": hi.values})
    order = alt.Sort(months)
    layers = [alt.Chart(frame).mark_bar(color=BLUE, opacity=0.85 if pick == "Expected" else 0.35, size=34).encode(
                  x=alt.X("month:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("expected:Q", title="Energy (MWh)"),
                  tooltip=["month", alt.Tooltip("expected:Q", format=".0f", title="Expected MWh"),
                           alt.Tooltip("low:Q", format=".0f", title="Likely low"), alt.Tooltip("high:Q", format=".0f", title="Likely high")]),
              alt.Chart(frame).mark_rule(color=INK, strokeWidth=1.5).encode(x=alt.X("month:N", sort=order), y="low:Q", y2="high:Q")]
    if pick != "Expected":
        chosen = by_year.loc[int(pick)]
        layers.append(alt.Chart(pd.DataFrame({"month": months, "mwh": chosen.values})).mark_line(
            color=ORANGE, strokeWidth=3, point=alt.OverlayMarkDef(size=70, color=ORANGE)).encode(
            x=alt.X("month:N", sort=order), y="mwh:Q",
            tooltip=["month", alt.Tooltip("mwh:Q", format=".0f", title=f"MWh with {pick} weather")]))
        st.write(f"With {pick}'s weather, 2027 would give **{chosen.sum():,.0f} MWh** "
                 f"({100 * (chosen.sum() / p50 - 1):+.1f}% against expected).")
    st.altair_chart(alt.layer(*layers).properties(height=360), width="stretch")
    legend([("█", BLUE, "Expected"), ("│", INK, "80% likely range")] + ([("━", ORANGE, f"{pick} weather")] if pick != "Expected" else []))
    st.image(str(RESULTS / "figures" / "12_outlook_backtest.png"),
             caption="Would this have worked before? Each year was predicted using only weather from earlier years.")
    st.caption("Monthly expected values are medians month by month, so they need not add up exactly to the yearly figure. "
               "The model assumes the turbine is maintained as in 2017-24 and that the climate does not shift.")

with own:
    st.write("Download the last 43 hours as a spreadsheet, edit any numbers, then upload it to get a new forecast.")
    sample_origin = pd.Timestamp("2021-02-23 12:00")
    sample = to_frame(window_at(sample_origin), sample_origin)
    st.download_button("Download sample data (CSV)", sample.round({"power_kW": 1, "wind_mps": 2, "direction_deg": 1, "temp_C": 2}).to_csv(index=False), "turbine_window.csv", "text/csv")
    upload = st.file_uploader("Upload your edited CSV", type="csv")
    if upload is not None:
        try:
            df = pd.read_csv(io.BytesIO(upload.getvalue()))
            missing = set(COLUMNS) - set(df.columns)
            if missing:
                raise ValueError(f"Missing columns: {', '.join(sorted(missing))}. Keep the header from the sample file.")
            df["time"] = pd.to_datetime(df["time"])
            if len(df) < WINDOW:
                raise ValueError(f"Need at least {WINDOW} rows (43 hours of 10-minute readings); the file has {len(df)}.")
            df = df.sort_values("time").tail(WINDOW)
            if (df["time"].diff().dropna() != pd.Timedelta("10min")).any():
                raise ValueError("Times must be exactly 10 minutes apart with no gaps.")
            values = df[COLUMNS[1:]].apply(pd.to_numeric, errors="coerce")
            if values.isna().any().any():
                raise ValueError("Some cells are empty or not numbers.")
            df[COLUMNS[1:]] = values
            origin_u = df["time"].iloc[-1]
            res = forecast(bundle, [origin_u], from_frame(df))
            numbers(res)
            st.altair_chart(chart(df, origin_u, {"Forecast": (res, BLUE, None)}), width="stretch")
        except ValueError as e:
            st.error(str(e))

with physics:
    v = st.slider("Wind speed (m/s)", 0.0, 25.0, 8.0, 0.5)
    p = float(curve(v))
    st.metric("Typical power at this wind speed", f"{p:.0f} kW", f"{100 * p / RATED_KW:.0f}% of full power")
    c = pd.DataFrame({"wind": bundle["curve_wind"], "power": bundle["curve"]})
    st.altair_chart(alt.layer(
        alt.Chart(c).mark_line(color=BLUE, strokeWidth=2.5).encode(
            x=alt.X("wind:Q", title="Wind speed (m/s)"), y=alt.Y("power:Q", title="Power (kW)"),
            tooltip=[alt.Tooltip("wind:Q", title="m/s"), alt.Tooltip("power:Q", format=".0f", title="kW")]),
        alt.Chart(pd.DataFrame({"wind": [v], "power": [p]})).mark_point(size=180, filled=True, color=ORANGE).encode(x="wind:Q", y="power:Q"),
    ).properties(height=380), width="stretch")
    st.caption("Below about 3 m/s the turbine does not turn. Power rises steeply until about 11 m/s, then is capped at full power. "
               "This is the median of four years of real readings.")

with results:
    st.write("Scores on the whole of 2021. Error is NRMSE as a % of full power: lower is better.")
    m = pd.read_csv(RESULTS / "models_test.csv")
    table = m[m.horizon_h.isin([1, 6])].pivot(index="model", columns="horizon_h", values="NRMSE_%")
    table.columns = ["Error, 1 h ahead (%)", "Error, 6 h ahead (%)"]
    st.dataframe(table.sort_values("Error, 1 h ahead (%)").style.format("{:.2f}"), width="stretch")
    for f, caption in (("2_model_comparison", "Every model against the simple 'no change' forecast"),
                       ("4_ablation", "Adding wavelet, filter and VMD features gave no clear gain"),
                       ("5_leakage", "Using future data by mistake makes results look far better than they are")):
        st.image(str(RESULTS / "figures" / f"{f}.png"), caption=caption)
    st.caption("This app uses LightGBM, the main model. The full results also include the ensemble.")
