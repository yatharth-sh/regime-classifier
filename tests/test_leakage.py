"""Leakage checks on synthetic data (no internet needed).
Run from the project folder:  python -m pytest tests   (or  python tests/test_leakage.py)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.features import build_features
from src.improve import fit_class_weights, smooth_proba
from src.labels import make_labels
from src.model import chrono_split
from tests.synthetic_data import make_synthetic


def test_features_use_only_past():
    close, vol = make_synthetic(end="2015-12-31")
    full = build_features(close, vol)
    cut = full.index[-300]
    trunc = build_features(close.loc[:cut], vol.loc[:cut])
    # features at `cut` must be identical whether or not future rows exist
    np.testing.assert_allclose(full.loc[cut].values, trunc.loc[cut].values)


def test_extra_features_use_only_past():
    close, vol = make_synthetic(end="2015-12-31")
    full = build_features(close, vol, extra=True)
    assert full.shape[1] == build_features(close, vol, extra=False).shape[1] + 10
    cut = full.index[-300]
    trunc = build_features(close.loc[:cut], vol.loc[:cut], extra=True)
    np.testing.assert_allclose(full.loc[cut].values, trunc.loc[cut].values)


def test_smoothing_uses_only_past():
    rng = np.random.default_rng(0)
    p = pd.DataFrame(rng.random((200, 3)), columns=[0, 1, 2])
    q = p.copy(); q.iloc[120:] += 5                       # change the future
    np.testing.assert_allclose(smooth_proba(p, 5).iloc[:120].values, smooth_proba(q, 5).iloc[:120].values)


def test_class_weights_shape():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.integers(0, 3, 300))
    p = pd.DataFrame(np.eye(3)[y.values] * 0.6 + 0.2, columns=[0, 1, 2])    # near-perfect probabilities
    w = fit_class_weights(p, y)
    assert len(w) == 3 and w[0] == 1.0 and np.allclose(w, 1.0)


def test_label_threshold_ignores_test_period():
    close, _ = make_synthetic()
    a = make_labels(close["SPY"], "2019-12-31")
    shocked = close["SPY"].copy()
    shocked.loc["2021":] *= np.exp(np.cumsum(np.random.default_rng(1).normal(0, .1, len(shocked.loc["2021":]))))
    b = make_labels(shocked, "2019-12-31")
    pre = a.loc[:"2019-01-01"].index
    assert (a.loc[pre] == b.loc[pre]).all()


def test_purge_and_order():
    close, vol = make_synthetic()
    X = build_features(close, vol); y = make_labels(close["SPY"], "2019-12-31")
    X, y = X.align(y, join="inner", axis=0)
    Xtr, ytr, Xte, yte = chrono_split(X, y, "2019-12-31", "2020-01-01")
    assert Xtr.index.max() < Xte.index.min()
    assert (X.loc[:"2019-12-31"].index.get_loc(Xtr.index.max())) == len(X.loc[:"2019-12-31"]) - 22


if __name__ == "__main__":
    for f in [test_features_use_only_past, test_extra_features_use_only_past, test_smoothing_uses_only_past,
              test_class_weights_shape, test_label_threshold_ignores_test_period, test_purge_and_order]:
        f(); print("PASS", f.__name__)
