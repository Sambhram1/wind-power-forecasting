"""The app must forecast exactly like the model scored in the results."""
import pickle

import numpy as np
import pytest

from windcast.app_models import PATH, forecast, load_models
from windcast.config import CACHE_DIR
from windcast.data import load_splits

SCORED = CACHE_DIR / "pred_lgb_Wavelet.pkl"


@pytest.mark.skipif(not (PATH.exists() and SCORED.exists()), reason="needs trained models")
def test_app_matches_scored_model():
    test = load_splits()["test"]
    scored = pickle.loads(SCORED.read_bytes())["test"]
    bundle = load_models()
    for i in (0, 1234, 5000):
        np.testing.assert_allclose(forecast(bundle, test.times[i:i + 1], test.x[i])["point"], scored[i], atol=0.5)
