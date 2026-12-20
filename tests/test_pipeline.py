"""Guards for the two things that would invalidate the results: leakage and wrong maths."""
import numpy as np
import pandas as pd
import pytest
from vmdpy import VMD

from windcast import features
from windcast.config import HORIZONS, WINDOW
from windcast.data import CHANNELS, make_split


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    index = pd.date_range("2018-12-20", "2019-01-12", freq="10min")
    walk = np.cumsum(rng.normal(size=(len(index), len(CHANNELS))), axis=0)
    return pd.DataFrame(np.abs(walk) * 20, index=index, columns=list(CHANNELS))


@pytest.mark.parametrize("group", features.GROUPS)
def test_features_ignore_the_future(frame, group):
    cut = frame.index[frame.index.year == 2019][WINDOW + 400]
    changed = frame.copy()
    changed.loc[changed.index > cut] = 777.0
    a, b = (make_split(f, (2019,), 1) for f in (frame, changed))
    keep = a.times <= cut
    assert 0 < keep.sum() < len(keep)
    fa, fb = (features.GROUPS[group](s) for s in (a, b))
    for name in fa:
        np.testing.assert_allclose(np.asarray(fa[name])[keep], np.asarray(fb[name])[keep],
                                   rtol=1e-5, atol=1e-5, err_msg=name)


def test_windows_and_targets_line_up(frame):
    s = make_split(frame, (2019,), 7)
    row = frame.index.get_loc(s.times[5])
    np.testing.assert_allclose(s.x[5, 0], frame["power"].iloc[row - WINDOW + 1:row + 1], rtol=1e-5)
    np.testing.assert_allclose(s.y[5], [frame["power"].iloc[row + h] for h in HORIZONS], rtol=1e-5)


def test_splits_do_not_cross_years(frame):
    s = make_split(frame, (2019,), 1)
    assert s.times[0] - pd.Timedelta(minutes=10 * (WINDOW - 1)) >= pd.Timestamp("2019-01-01")


def test_missing_targets_are_dropped_not_filled(frame):
    gap = frame.index[frame.index.year == 2019][WINDOW + 100]
    frame.loc[gap, "power"] = np.nan
    s = make_split(frame, (2019,), 1)
    for h in HORIZONS:
        assert gap - pd.Timedelta(minutes=10 * h) not in s.times


def test_wavelet_components_add_back_to_signal():
    x = np.random.default_rng(1).normal(size=(4, WINDOW))
    np.testing.assert_allclose(features.wavelet_components(x).sum(1), x, atol=1e-8)


def test_vmd_matches_reference_library():
    t = np.arange(WINDOW)
    x = np.sin(2 * np.pi * t / 100) + 0.5 * np.sin(2 * np.pi * t / 12) + 0.2 * np.sin(2 * np.pi * t / 4)
    ours, freqs = features.vmd_components(x[None], modes=3, iters=499)
    reference, _, omega = VMD(x, 2000, 0, 3, 0, 1, 1e-30)
    order = np.argsort(omega[-1])
    np.testing.assert_allclose(freqs[0], omega[-1][order], atol=1e-3)
    np.testing.assert_allclose(ours[0], reference[order], atol=0.05)
