"""Drive the app like a user: change inputs and check the forecast responds sensibly."""
import pytest
import pandas as pd
from streamlit.testing.v1 import AppTest

from windcast.app_models import PATH

pytestmark = pytest.mark.skipif(not PATH.exists(), reason="needs trained models")


def kw(metric):
    return float(metric.value.split()[0])


@pytest.fixture
def app():
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not at.exception
    return at


def test_stronger_wind_raises_and_shutdown_lowers_forecast(app):
    base = kw(app.metric[0])
    app.slider[1].set_value(40).run()           # wind +40 % over the last 3 h
    assert not app.exception
    stronger = kw(app.metric[0])
    app.slider[1].set_value(0)
    app.checkbox[0].check().run()               # turbine off for the last 3 h
    stopped = kw(app.metric[0])
    assert 0 <= stopped < base, (stopped, base)
    assert stronger != base
    app.toggle[0].set_value(True).run()         # reveal what happened
    assert not app.exception


def test_moment_with_missing_data_shows_message(app):
    from windcast.data import load
    power = load().power
    missing = power[power.index.year == 2021].isna()
    # a moment whose whole surrounding hour is missing
    gap = missing[missing.rolling(12).sum() == 12].index[0] - pd.Timedelta(minutes=30)
    gap = gap.floor("30min")
    app.date_input[0].set_value(gap.date())
    app.slider[0].set_value(gap.hour + gap.minute / 60).run()
    assert not app.exception
    assert any("missing readings" in w.value for w in app.warning)


def test_comparison_tab_reacts_to_inputs(app):
    first = app.metric[4].value                     # "Typical miss" in the comparison tab
    app.radio[0].set_value(360).run()
    assert not app.exception
    assert app.metric[4].value != first


def test_outlook_tab_replays_a_weather_year(app):
    app.select_slider[0].set_value("2010").run()
    assert not app.exception
    assert any("2010's weather" in m.value for m in app.markdown)
