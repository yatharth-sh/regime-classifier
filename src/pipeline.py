"""High-level pipeline used by the website (app.py), run_pipeline.py and make_figures.py.
All heavy logic lives here, so it can also be run from the command line without the website."""
import json
from datetime import datetime

import joblib
import pandas as pd

from . import config as C
from .evaluate import ablation_components, baseline_table, confusion, score
from .features import build_features
from .improve import finalize_model
from .labels import make_labels
from .model import GRID, build_pipeline, chrono_split, fit_pca, grid_heatmap_frame, tune

MODEL_PATH = C.MODELS / "svm_pipeline.joblib"
META_PATH = C.MODELS / "svm_meta.json"

QUICK_GRID = {"svm__C": [1, 10], "svm__gamma": ["scale", 0.1]}      # 2 x 2 = 4 settings
FULL_GRID = GRID                                                     # 4 x 4 = 16 settings


def load_data(refresh=False):
    """Prices and volumes from the Parquet cache (downloads them if the cache is missing)."""
    from .data_loader import download
    return download(force=refresh)


def prepare(close, volume):
    """Return feats (all dates, incl. last 21 unlabelled), y (labelled), X, yy (aligned)."""
    feats = build_features(close, volume)
    y = make_labels(close["SPY"], C.TRAIN_END, C.VOL_Q)
    X, yy = feats.align(y, join="inner", axis=0)
    return feats, y, X, yy


def clean_json(o):
    """Make numpy / pandas values JSON-safe (NaN and infinity become null)."""
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (str, bool)) or o is None:
        return o
    try:
        x = float(o)
    except (TypeError, ValueError):
        return str(o)
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return int(x) if isinstance(o, int) else x


def train_all(quick=False, refresh=False, log=print):
    """Download -> features -> labels -> tune -> evaluate. Saves the model and meta.json."""
    log("Loading market data" + (" (re-downloading)..." if refresh else "..."))
    close, volume = load_data(refresh)
    log(f"Data loaded: {close.index[0].date()} to {close.index[-1].date()}, {close.shape[1]} tickers.")

    log("Building indicators and regime labels...")
    feats, y, X, yy = prepare(close, volume)
    X_tr, y_tr, X_te, y_te = chrono_split(X, yy, C.TRAIN_END, C.TEST_START)
    log(f"Train rows: {len(X_tr)}, test rows: {len(X_te)}.")

    n_settings = 4 if quick else 16
    log(f"Tuning the RBF SVM with time-series cross-validation ({n_settings} settings x 5 folds)...")
    C.MODELS.mkdir(exist_ok=True)
    best, search = tune(X_tr, y_tr, grid=QUICK_GRID if quick else FULL_GRID, path=MODEL_PATH)
    bp = {"C": search.best_params_["svm__C"], "gamma": search.best_params_["svm__gamma"]}
    log(f"Best setting: C={bp['C']}, gamma={bp['gamma']} (CV macro F1 = {search.best_score_:.3f}).")
    model, class_w = finalize_model(best, X_tr, y_tr, bp, log)
    if model is not best:
        joblib.dump(model, MODEL_PATH)               # save the wrapper (smoothing / class weights)

    g = grid_heatmap_frame(search)
    rows = sorted(g.index, key=float)
    cols = sorted(g.columns, key=lambda c: (0, 0.0) if c == "scale" else (1, float(c)))
    cv_grid = {"rows": rows, "cols": cols, "values": g.loc[rows, cols].values.tolist()}

    log("Evaluating on the test set (2020 onward)...")
    pred = model.predict(X_te)
    _, pca, _ = fit_pca(X_tr)
    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"), "quick": quick,
        "extra_features": C.EXTRA_FEATURES, "smooth_days": C.SMOOTH_DAYS, "class_weights": class_w,
        "n_components": C.N_COMPONENTS,
        "data_start": str(close.index[0].date()), "data_end": str(close.index[-1].date()),
        "n_rows": len(X), "n_features": X.shape[1], "n_train": len(X_tr), "n_test": len(X_te),
        "best_params": bp, "cv_macro_f1": search.best_score_, "cv_grid": cv_grid,
        "pca_var": list(pca.explained_variance_ratio_),
        "test_metrics": score(y_te, pred),
        "confusion": confusion(y_te, pred).to_dict(),
    }
    log("Comparing with baseline models and PCA component counts...")
    bt = baseline_table(X_tr, y_tr, X_te, y_te, bp)
    bt.loc[bt.index[-1]] = pd.Series(score(y_te, pred))[bt.columns]   # "ours" row = the final model
    meta["baselines"] = bt.to_dict(orient="index")
    meta["ablation"] = ablation_components(X_tr, y_tr, X_te, y_te, bp).to_dict(orient="index")
    log("Checking sensitivity to the label horizon and Stress cut-off...")
    try:
        meta["sensitivity"] = sensitivity(close, feats, bp)
    except Exception as e:                      # never block training on the extra analysis
        log(f"Sensitivity check skipped: {e}")

    META_PATH.write_text(json.dumps(clean_json(meta), indent=1))
    log("Done. Model saved.")
    return meta


def sensitivity(close, feats, bp):
    """Re-label with other horizons / Stress cut-offs and refit with the tuned C, gamma (no re-tuning).
    Macro F1 across different label definitions is indicative, not strictly comparable."""
    def run(h, q):
        y = make_labels(close["SPY"], C.TRAIN_END, q, h)
        X, yy = feats.align(y, join="inner", axis=0)
        Xtr, ytr, Xte, yte = chrono_split(X, yy, C.TRAIN_END, C.TEST_START, h)
        m = build_pipeline().set_params(svm__C=bp["C"], svm__gamma=bp["gamma"]).fit(Xtr, ytr)
        s = score(yte, m.predict(Xte))
        return {k: s[k] for k in ["Macro F1", "Balanced accuracy", "Stress recall"]}
    out = {"horizon": {}, "cutoff": {}}
    for h in (10, 21, 63):
        out["horizon"][f"{h} days"] = run(h, C.VOL_Q)
    for q in (0.7, 0.8, 0.9):
        out["cutoff"][f"{int(q * 100)}th percentile"] = run(C.H, q)
    return out


def read_meta():
    """The saved training summary (a dict), or None if no model has been trained yet."""
    if not META_PATH.exists():
        return None
    return json.loads(META_PATH.read_text())


def load_artifacts():
    """(model, meta) or (None, None) if nothing has been trained yet."""
    if not (MODEL_PATH.exists() and META_PATH.exists()):
        return None, None
    return joblib.load(MODEL_PATH), read_meta()
