"""Optional accuracy improvements that work on the model's class probabilities.
Both are switched on in config.py (SMOOTH_DAYS, TUNE_CLASS_WEIGHTS) and are OFF by default."""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit

from . import config as C
from .model import build_pipeline


def smooth_proba(proba: pd.DataFrame, k: int) -> pd.DataFrame:
    """Average each day's class probabilities with the previous k-1 days (past only, so no leakage).
    Regimes last weeks, so single-day flips are mostly noise."""
    if k <= 1:
        return proba
    return proba.rolling(k, min_periods=1).mean()


def oof_probabilities(X, y, params, n_components=C.N_COMPONENTS, n_splits=5):
    """Out-of-fold probabilities on TRAINING data (time-series folds with the label-horizon gap).
    Used to fit class weights without touching validation or test data."""
    parts = []
    for tr, te in TimeSeriesSplit(n_splits=n_splits, gap=C.H).split(X):
        m = build_pipeline(n_components).set_params(
            svm__C=params["C"], svm__gamma=params["gamma"], svm__probability=True)
        m.fit(X.iloc[tr], y.iloc[tr])
        parts.append(pd.DataFrame(m.predict_proba(X.iloc[te]), index=X.index[te], columns=m.classes_))
    p = pd.concat(parts)
    return p, y.loc[p.index]


def fit_class_weights(proba: pd.DataFrame, y, grid=np.arange(0.5, 3.01, 0.25)):
    """Multipliers [1, w_bear, w_stress] for the class probabilities that maximise macro F1.
    Two free numbers only, so there is little room to overfit. Ties go to the weights closest to 1."""
    best, best_f1 = np.ones(3), -1.0
    for w1, w2 in itertools.product(grid, grid):
        w = np.array([1.0, w1, w2])
        f1 = f1_score(y, (proba.values * w).argmax(axis=1), average="macro")
        closer = np.abs(np.log(w)).sum() < np.abs(np.log(best)).sum()
        if f1 > best_f1 + 1e-9 or (abs(f1 - best_f1) <= 1e-9 and closer):
            best, best_f1 = w, f1
    return best


class PostModel:
    """A fitted pipeline plus optional probability smoothing and class re-weighting.
    Has the same predict / predict_proba / classes_ interface, so the rest of the code does not change.
    Rows passed in must be in date order (they are, everywhere in this project)."""

    def __init__(self, base, smooth_days=1, class_w=None):
        self.base, self.smooth_days = base, smooth_days
        self.class_w = np.ones(3) if class_w is None else np.asarray(class_w, dtype=float)
        self.classes_ = base.classes_

    def predict_proba(self, X):
        p = pd.DataFrame(self.base.predict_proba(X), index=getattr(X, "index", None))
        p = smooth_proba(p, self.smooth_days).values * self.class_w
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def __getattr__(self, name):                       # anything else comes from the wrapped pipeline
        if name == "base" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.base, name)


def finalize_model(best, X_tr, y_tr, params, log=print):
    """Apply the optional improvements to the tuned model. Returns (model, class_weights or None)."""
    k, tune_w = C.SMOOTH_DAYS, C.TUNE_CLASS_WEIGHTS
    if k <= 1 and not tune_w:
        return best, None
    w = None
    if tune_w:
        log("Fitting class weights on out-of-fold training predictions...")
        p, yy = oof_probabilities(X_tr, y_tr, params)
        w = fit_class_weights(smooth_proba(p, k), yy)
        log(f"Class weights (Bull, Bear, Stress): {[round(float(x), 2) for x in w]}")
    if k > 1:
        log(f"Smoothing probabilities over {k} days.")
    return PostModel(best, k, w), (None if w is None else [float(x) for x in w])
