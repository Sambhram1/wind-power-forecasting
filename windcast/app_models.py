"""Models behind the interactive app: LightGBM with the features chosen on validation.

python -m windcast.app_models     trains once and saves to the cache folder
"""
import pickle

import numpy as np
import pandas as pd

from windcast import features
from windcast.config import CACHE_DIR, HORIZONS, RATED_KW
from windcast.data import Split, load, load_splits

GROUPS = features.LADDER["+ Wavelet"]
PATH = CACHE_DIR / "app_models.pkl"
QUANTILES = (0.1, 0.9)


def matrix(split):
    return np.column_stack([np.asarray(col, dtype=np.float32)
                            for g in GROUPS for col in features.GROUPS[g](split).values()])


def train():
    from windcast import models   # training-only dependencies
    splits = load_splits()
    X = {s: matrix(v) for s, v in splits.items()}
    bundle = {"point": [], "low": [], "high": []}
    for j, h in enumerate(HORIZONS):
        args = (X["train"], splits["train"].y[:, j], X["val"], splits["val"].y[:, j])
        bundle["point"].append(models.fit_lightgbm(*args))
        for key, q in zip(("low", "high"), QUANTILES):
            bundle[key].append(models.fit_lightgbm(*args, objective="quantile", alpha=q))
        print(f"{h / 6:.2f} h trained", flush=True)
    df = load().dropna()
    bins = np.arange(0, 25.5, 0.5)
    bundle["curve"] = df.groupby(pd.cut(df.wind, bins), observed=False).power.median().fillna(RATED_KW).to_numpy().copy()
    bundle["curve"][:4] = 0
    bundle["curve_wind"] = (bins[:-1] + bins[1:]) / 2
    PATH.write_bytes(pickle.dumps(bundle))


def load_models():
    return pickle.loads(PATH.read_bytes())


def forecast(bundle, times, window):
    """window: (5 channels, WINDOW) of past data ending at `times[0]`. Returns kW per horizon."""
    split = Split(pd.DatetimeIndex(times), window[None].astype(np.float32), np.zeros((1, len(HORIZONS))))
    X = matrix(split)
    out = {k: np.array([m.predict(X)[0] for m in bundle[k]]) for k in ("point", "low", "high")}
    out = {k: np.clip(v, 0, RATED_KW) for k, v in out.items()}
    out["low"], out["high"] = np.minimum(out["low"], out["high"]), np.maximum(out["low"], out["high"])
    return out


if __name__ == "__main__":
    train()
