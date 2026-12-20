"""The 2027 outlook must only use weather from before each back-tested year."""
import numpy as np
import pandas as pd

from windcast import outlook


class Flat:
    def predict(self, X):
        return np.full(len(X), 1000.0)


def test_weather_year_energy_uses_only_listed_years_and_month_lengths():
    idx = pd.date_range("2000-01-01", "2002-12-31 23:00", freq="1h")
    w = pd.DataFrame({c: 0.0 for c in outlook.FEATURES}, index=idx)
    energy = outlook.weather_year_energy(Flat(), w, range(2000, 2002))
    assert list(energy.index) == [2000, 2001]
    assert energy.loc[2000, 1] == 31 * 24 * 1000 / 1000          # January: 744 MWh at 1000 kW
    assert energy.loc[2001, 2] == 28 * 24 * 1000 / 1000          # February of 2027 has 28 days
