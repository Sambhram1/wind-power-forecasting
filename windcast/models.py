"""Forecasters. Each returns {split: (n, horizons) array in kW} for validation and test."""
import copy

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from windcast.config import HORIZONS, RATED_KW, SEED

EVAL = ("val", "test")
LGB_PARAMS = dict(learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, random_state=SEED,
                  verbose=-1, n_jobs=-1)


def _clip(p):
    return np.clip(p, 0, RATED_KW)


def _per_horizon(X, splits, fit):
    """One direct model per horizon. `fit` gets train and validation data only."""
    out = {s: np.empty_like(splits[s].y, dtype=float) for s in EVAL}
    for j in range(len(HORIZONS)):
        model = fit(X["train"], splits["train"].y[:, j], X["val"], splits["val"].y[:, j])
        for s in EVAL:
            out[s][:, j] = _clip(model.predict(X[s]))
    return out


def ridge(X, splits):
    return _per_horizon(X, splits, lambda a, b, *_: make_pipeline(
        StandardScaler(), RidgeCV(np.logspace(-1, 4, 11))).fit(a, b))


def random_forest(X, splits):
    return _per_horizon(X, splits, lambda a, b, *_: RandomForestRegressor(
        200, min_samples_leaf=10, max_features=0.33, n_jobs=-1, random_state=SEED).fit(a, b))


def xgboost(X, splits):
    return _per_horizon(X, splits, lambda a, b, c, d: xgb.XGBRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=6, min_child_weight=50, subsample=0.8,
        colsample_bytree=0.6, reg_lambda=5.0, early_stopping_rounds=60, random_state=SEED,
        n_jobs=-1).fit(a, b, eval_set=[(c, d)], verbose=False))


def fit_lightgbm(a, b, c, d, **extra):
    return lgb.LGBMRegressor(n_estimators=2000, **(LGB_PARAMS | extra)).fit(
        a, b, eval_set=[(c, d)], callbacks=[lgb.early_stopping(60, verbose=False)])


def lightgbm(X, splits):
    return _per_horizon(X, splits, fit_lightgbm)


def lightgbm_interval(X, splits, low=0.1, high=0.9):
    bounds = [_per_horizon(X, splits, lambda a, b, c, d, q=q: fit_lightgbm(
        a, b, c, d, objective="quantile", alpha=q)) for q in (low, high)]
    return {s: np.sort(np.stack([b[s] for b in bounds]), axis=0) for s in EVAL}


class LSTMNet(torch.nn.Module):
    def __init__(self, channels, hidden=64):
        super().__init__()
        self.rnn = torch.nn.LSTM(channels, hidden, batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(hidden, len(HORIZONS)))

    def forward(self, x):
        # Predict the change from the latest power reading.
        return x[:, -1, :1] + self.head(self.rnn(x)[0][:, -1])


def lstm(splits, steps=144, epochs=40, patience=6):
    torch.manual_seed(SEED)
    train = splits["train"].x
    mean, std = train.mean((0, 2)), train.std((0, 2))
    x = {s: torch.tensor((v.x[:, :, -steps:] - mean[:, None]) / std[:, None]).float().transpose(1, 2)
         for s, v in splits.items()}
    y = {s: torch.tensor((v.y - mean[0]) / std[0]).float() for s, v in splits.items()}
    net = LSTMNet(train.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)

    def predict(s):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(b) for b in x[s].split(2048)])

    best, best_state, waited = np.inf, None, 0
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(x["train"])).split(256):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(x["train"][idx]), y["train"][idx]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        loss = torch.nn.functional.mse_loss(predict("val"), y["val"]).item()
        print(f"  LSTM epoch {epoch + 1}: val MSE {loss:.4f}", flush=True)
        if loss < best:
            best, best_state, waited = loss, copy.deepcopy(net.state_dict()), 0
        else:
            waited += 1
            if waited == patience:
                break
    net.load_state_dict(best_state)
    return {s: _clip(predict(s).numpy() * std[0] + mean[0]) for s in EVAL}


def chronos2(splits, batch=64):
    """Zero-shot: the pretrained model sees the same past window and is never trained here."""
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    names = ("wind", "dir_sin", "dir_cos", "temp")
    steps = np.array(HORIZONS) - 1
    out = {}
    for s in EVAL:
        x, chunks = splits[s].x, []
        for i in range(0, len(x), batch):
            inputs = [{"target": w[0], "past_covariates": dict(zip(names, w[1:]))} for w in x[i:i + batch]]
            _, mean = pipe.predict_quantiles(inputs, prediction_length=max(HORIZONS),
                                             quantile_levels=[0.5], batch_size=batch * 5)
            chunks += [m[0].numpy()[steps] for m in mean]
            if i // batch % 20 == 0:
                print(f"  Chronos-2 {s}: {i + len(inputs)}/{len(x)}", flush=True)
        out[s] = _clip(np.stack(chunks))
    return out
