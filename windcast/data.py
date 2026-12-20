"""Load SCADA data onto a regular time grid and cut it into forecasting samples."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from windcast.config import (CACHE_DIR, EVAL_STRIDE, HORIZONS, MAX_FILL, RATED_KW, RAW_DIR,
                             SPLIT_YEARS, TRAIN_STRIDE, TURBINE, WINDOW, ZIP_NAMES)

COLUMNS = {
    "Power (kW)": "power",
    "Wind speed (m/s)": "wind",
    "Wind direction (°)": "direction",
    "Nacelle ambient temperature (°C)": "temp",
}
CHANNELS = ("power", "wind", "dir_sin", "dir_cos", "temp")


def read_year(year):
    path = RAW_DIR / f"turbine{TURBINE}_{year}.csv"
    with open(path, encoding="utf-8") as f:
        header = next(i for i, line in enumerate(f) if line.startswith("# Date and time"))
    df = pd.read_csv(path, skiprows=header, usecols=["# Date and time", *COLUMNS])
    df["time"] = pd.to_datetime(df.pop("# Date and time"))
    return df.set_index("time").rename(columns=COLUMNS)


def clean(df):
    """Regular 10-minute grid. Impossible readings become missing; nothing is interpolated."""
    df = df[~df.index.duplicated()].sort_index()
    df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq="10min"))
    limits = {"power": (-100, RATED_KW * 1.1), "wind": (0, 50),
              "direction": (0, 360), "temp": (-30, 50)}
    for col, (low, high) in limits.items():
        df[col] = df[col].where(df[col].between(low, high))
    df["power"] = df["power"].clip(0, RATED_KW)     # ignore the small standby consumption
    angle = np.deg2rad(df.pop("direction"))
    return df.assign(dir_sin=np.sin(angle), dir_cos=np.cos(angle))[list(CHANNELS)]


def load():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / "clean.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = clean(pd.concat([read_year(y) for y in ZIP_NAMES]))
    df.to_parquet(cache)
    return df


@dataclass
class Split:
    times: pd.DatetimeIndex   # forecast origin: the last observed timestamp
    x: np.ndarray             # (n, channels, WINDOW), past only, ends at the origin
    y: np.ndarray             # (n, horizons), power in kW

    @property
    def persistence(self):
        return np.repeat(self.x[:, 0, -1:], self.y.shape[1], axis=1)


def make_split(df, years, stride):
    """Window and targets stay inside `years`, so no sample straddles two splits."""
    df = df[df.index.year.isin(years)]
    observed = df["power"].to_numpy()
    # Forward fill uses only the past. Targets are never filled.
    past = df.ffill(limit=MAX_FILL).to_numpy(dtype=np.float32)
    origins = np.arange(WINDOW - 1, len(df) - max(HORIZONS), stride)
    y = np.stack([observed[origins + h] for h in HORIZONS], axis=1)
    windows = sliding_window_view(past, WINDOW, axis=0)[origins - WINDOW + 1]
    ok = np.isfinite(windows).all(axis=(1, 2)) & np.isfinite(y).all(axis=1)
    return Split(df.index[origins[ok]], windows[ok].copy(), y[ok].astype(np.float32))


def load_splits():
    df = load()
    return {name: make_split(df, years, TRAIN_STRIDE if name == "train" else EVAL_STRIDE)
            for name, years in SPLIT_YEARS.items()}
