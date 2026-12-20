"""Run every experiment and save predictions and metrics.   python -m windcast.run"""
import json
import pickle
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from windcast import features, models
from windcast.config import CACHE_DIR, HORIZONS, RATED_KW, RESULTS, WINDOW
from windcast.data import load, load_splits

FULL = features.LADDER["+ All"]


def cached(name, compute):
    path = CACHE_DIR / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    start = time.time()
    value = compute()
    path.write_bytes(pickle.dumps(value))
    print(f"{name}: {time.time() - start:.0f}s", flush=True)
    return value


def metrics(y, p, persistence):
    """Per-horizon scores. Percentages are of rated capacity."""
    err, ref = p - y, persistence - y
    rmse, ref_rmse = np.sqrt((err ** 2).mean(0)), np.sqrt((ref ** 2).mean(0))
    return pd.DataFrame({
        "horizon_h": np.array(HORIZONS) / 6,
        "NMAE_%": 100 * np.abs(err).mean(0) / RATED_KW,
        "NRMSE_%": 100 * rmse / RATED_KW,
        "R2": 1 - (err ** 2).mean(0) / y.var(0),
        "skill_vs_persistence_%": 100 * (1 - rmse / ref_rmse),
    })


def blend(preds, splits):
    """Non-negative weights per horizon, fitted on validation data only."""
    names = list(preds)
    out = {s: np.empty_like(splits[s].y, dtype=float) for s in models.EVAL}
    weights = {}
    for j, h in enumerate(HORIZONS):
        w, _ = nnls(np.stack([preds[n]["val"][:, j] for n in names], 1).astype(float),
                    splits["val"].y[:, j].astype(float))
        w /= w.sum()
        weights[h] = dict(zip(names, w.round(3).tolist()))
        for s in models.EVAL:
            out[s][:, j] = np.stack([preds[n][s][:, j] for n in names], 1) @ w
    return out, weights


def bootstrap_gain(y, base, new, times, draws=2000):
    """95% interval for the RMSE reduction (%), resampling whole weeks."""
    week = (times - times[0]).days // 7
    sums = pd.DataFrame({"b": (base - y) ** 2, "n": (new - y) ** 2}).groupby(week).sum().to_numpy()
    pick = np.random.default_rng(0).integers(0, len(sums), (draws, len(sums)))
    total = sums[pick].sum(1)
    gain = 100 * (1 - np.sqrt(total[:, 1] / total[:, 0]))
    point = 100 * (1 - np.sqrt(sums[:, 1].sum() / sums[:, 0].sum()))
    return [round(float(v), 2) for v in (point, *np.percentile(gain, [2.5, 97.5]))]


def leaky_wavelets(splits):
    """DELIBERATELY WRONG: decomposes the entire series at once, as many papers do."""
    series = load()[["power", "wind"]].interpolate(limit_direction="both")
    out = {s: {} for s in splits}
    for col in series:
        x = series[col].to_numpy()[None]
        parts = features.wavelet_components(x)[0]
        for s, split in splits.items():
            rows = series.index.get_indexer(split.times)
            windows = parts[:, rows[:, None] + np.arange(1 - WINDOW, 1)].transpose(1, 0, 2)
            out[s] |= features._summarise(windows, f"{col}_dwt")
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    splits = load_splits()
    for s, v in splits.items():
        print(f"{s}: {len(v.y)} forecasts, {v.times[0]} to {v.times[-1]}", flush=True)

    feats = {g: {s: cached(f"feat_{g}_{s}", lambda: fn(v)) for s, v in splits.items()}
             for g, fn in features.GROUPS.items()}

    def matrix(groups, s):
        return np.column_stack([np.asarray(col, dtype=np.float32) for g in groups
                                for col in feats[g][s].values()])

    ladder = {}
    for name, groups in features.LADDER.items():
        X = {s: matrix(groups, s) for s in splits}
        ladder[name] = cached(f"pred_lgb_{name.strip('+ ').replace('/', '-')}",
                              lambda: models.lightgbm(X, splits))
    X_uni = {s: matrix(features.LADDER["Raw univariate"], s) for s in splits}
    X_raw = {s: matrix(features.LADDER["Raw multivariate"], s) for s in splits}
    X_all = {s: matrix(FULL, s) for s in splits}

    mean_val = [float(np.sqrt(((ladder[n]["val"] - splits["val"].y) ** 2).mean(0)).mean()) for n in ladder]
    best_rung = list(ladder)[int(np.argmin(mean_val))]      # chosen on validation, not test
    learners = {
        "Linear AR": cached("pred_ar", lambda: models.ridge(X_uni, splits)),
        "Ridge": cached("pred_ridge", lambda: models.ridge(X_all, splits)),
        "Random Forest": cached("pred_rf", lambda: models.random_forest(X_all, splits)),
        "XGBoost": cached("pred_xgb", lambda: models.xgboost(X_all, splits)),
        "LightGBM": ladder[best_rung],
        "LSTM": cached("pred_lstm", lambda: models.lstm(splits)),
        "Chronos-2 (zero-shot)": cached("pred_chronos2", lambda: models.chronos2(splits)),
    }
    ensemble, weights = blend(learners, splits)
    everything = {"Persistence": {s: splits[s].persistence for s in models.EVAL}} | learners | {"Ensemble": ensemble}

    def leaky():
        bad = leaky_wavelets(splits)
        X = {s: np.column_stack([X_raw[s], *bad[s].values()]).astype(np.float32) for s in splits}
        return models.lightgbm(X, splits)
    leaked = cached("pred_leaky", leaky)
    interval = cached("pred_interval", lambda: models.lightgbm_interval(X_all, splits))

    def table(preds, s):
        return pd.concat({n: metrics(splits[s].y, p[s], splits[s].persistence) for n, p in preds.items()},
                         names=["model"]).reset_index(level=0).round(3)
    for s in models.EVAL:
        table(everything, s).to_csv(RESULTS / f"models_{s}.csv", index=False)
        table(ladder | {"LEAKY wavelet (invalid)": leaked}, s).to_csv(RESULTS / f"ablation_{s}.csv", index=False)

    t, raw = splits["test"], ladder["Raw multivariate"]["test"]
    gains = {}
    for j, h in enumerate(HORIZONS):
        pairs = {f"{n} vs Raw multivariate": (raw, ladder[n]["test"]) for n in ladder if n.startswith("+")}
        pairs["Ensemble vs Persistence"] = (t.persistence, ensemble["test"])
        pairs["Ensemble vs LightGBM"] = (ladder[best_rung]["test"], ensemble["test"])
        gains[f"{h / 6:.2f}h"] = {n: bootstrap_gain(t.y[:, j], a[:, j], b[:, j], t.times)
                                  for n, (a, b) in pairs.items()}
    low, high = interval["test"]
    summary = {
        "samples": {s: len(v.y) for s, v in splits.items()},
        "lightgbm_features_chosen_on_validation": best_rung,
        "ensemble_weights": weights,
        "interval_80pct_coverage": dict(zip(map(str, HORIZONS),
                                            ((t.y >= low) & (t.y <= high)).mean(0).round(3).tolist())),
        "rmse_reduction_pct_with_95ci": gains,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    (CACHE_DIR / "final.pkl").write_bytes(pickle.dumps(
        dict(everything=everything, ladder=ladder, leaked=leaked, interval=interval)))
    print(table(everything, "test").to_string(), "\n", table(ladder | {"LEAKY": leaked}, "test").to_string())


if __name__ == "__main__":
    main()
