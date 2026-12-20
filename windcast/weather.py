"""Hourly ERA5 reanalysis wind at the turbine, from the free Open-Meteo archive.

python -m windcast.weather       downloads 2000 to the latest available day
"""
import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from windcast.config import CACHE_DIR, SITE

PATH = CACHE_DIR / "era5_kelmarsh.parquet"
API = "https://archive-api.open-meteo.com/v1/archive"


def fetch(start="2000-01-01", end=None):
    end = end or (pd.Timestamp.today().normalize() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    frames = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        query = SITE | dict(start_date=max(start, f"{year}-01-01"), end_date=min(end, f"{year}-12-31"),
                            hourly="wind_speed_100m,wind_direction_100m,temperature_2m",
                            wind_speed_unit="ms", timezone="GMT", models="era5")
        with urlopen(Request(f"{API}?{urlencode(query)}", headers={"User-Agent": "python"}), timeout=120) as r:
            hourly = json.load(r)["hourly"]
        frames.append(pd.DataFrame(hourly).assign(time=lambda d: pd.to_datetime(d.time)).set_index("time"))
        print(year, len(frames[-1]), flush=True)
    df = pd.concat(frames).rename(columns={"wind_speed_100m": "wind100", "wind_direction_100m": "dir100",
                                           "temperature_2m": "temp"})
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PATH)
    return df


def load():
    return pd.read_parquet(PATH)


if __name__ == "__main__":
    df = fetch()
    print(df.describe().round(2).to_string())
    print("missing per year:", df.isna().groupby(df.index.year).sum().sum(1).loc[lambda s: s > 0].to_dict())
