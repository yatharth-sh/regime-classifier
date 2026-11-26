"""Builds the data shown on the Results page (predictions, accuracy, backtest) as plain dicts."""
import pandas as pd

from . import config as C
from .backtest import (WEIGHTS, buy_and_hold, compare_portfolios, oracle_strategy,
                       regime_strategy, static_60_40)
from .pipeline import (MODEL_PATH, clean_json, load_artifacts, load_data, prepare, read_meta)

NAMES = C.LABEL_NAMES                      # ["Bull", "Bear", "Stress"]


def settings():
    """Fixed project settings, shown on the Train page."""
    return {"train_end": C.TRAIN_END, "test_start": C.TEST_START, "horizon_days": C.H,
            "stress_percentile": int(C.VOL_Q * 100), "pca_components": C.N_COMPONENTS,
            "n_tickers": len(C.TICKERS), "data_start": C.START,
            "extra_features": C.EXTRA_FEATURES, "smooth_days": C.SMOOTH_DAYS,
            "class_weight_tuning": C.TUNE_CLASS_WEIGHTS}


def model_info():
    """Short summary of the saved model for the Train page (reads only meta.json, so it is fast)."""
    meta = read_meta()
    info = {"trained": meta is not None, "settings": settings()}
    if meta:
        for k in ("trained_at", "quick", "data_start", "data_end", "n_train", "n_test",
                  "best_params", "cv_macro_f1", "test_metrics"):
            info[k] = meta.get(k)
    return clean_json(info)


def accuracy_summary(meta):
    """Confusion matrix (rows = true, columns = predicted) and plain accuracy from meta."""
    conf = meta["confusion"]
    m = [[conf[f"pred_{p}"][f"true_{t}"] for p in NAMES] for t in NAMES]
    total = sum(map(sum, m))
    correct = sum(m[i][i] for i in range(len(NAMES)))
    biggest = max(sum(row) for row in m)
    return {"labels": NAMES, "matrix": m, "total": total, "correct": correct,
            "accuracy": correct / total, "largest_class_share": biggest / total}


def _backtest(model, feats, y, close, defensive):
    X_live, y_live = feats.loc[C.TEST_START:], y.loc[C.TEST_START:]
    table = compare_portfolios(model, X_live, y_live, close, defensive)
    strat = regime_strategy(model, X_live, close, defensive)
    oracle = oracle_strategy(y_live, close, defensive)
    idx = strat.index.intersection(oracle.index)
    curves = {
        "Regime strategy": strat.loc[idx], "Buy & hold SPY": buy_and_hold(close, idx),
        f"Static 60/40 (SPY/{defensive})": static_60_40(close, idx, defensive),
        "Oracle (true labels)": oracle.loc[idx],
    }
    return {
        "table": [{"name": n, **row.to_dict()} for n, row in table.iterrows()],
        "dates": idx.strftime("%Y-%m-%d").tolist(),
        "curves": {n: ((1 + r).cumprod()).round(4).tolist() for n, r in curves.items()},
    }


def build_results():
    """Everything the Results page needs, or None if no model has been trained yet."""
    model, meta = load_artifacts()
    if model is None:
        return None
    close, volume = load_data()
    feats, y, X, yy = prepare(close, volume)

    pred = pd.Series(model.predict(feats), index=feats.index)
    proba = pd.DataFrame(model.predict_proba(feats), index=feats.index, columns=list(model.classes_))
    proba = proba.rename(columns=dict(enumerate(NAMES)))[NAMES]

    last = feats.index[-1]
    code = int(pred.iloc[-1])
    recent = [{"date": str(d.date()), "predicted": NAMES[int(pred.loc[d])], **proba.loc[d].to_dict()}
              for d in feats.index[-10:][::-1]]

    live = feats.loc[C.TEST_START:].index
    actual = y.reindex(live)
    history = {
        "dates": live.strftime("%Y-%m-%d").tolist(),
        "spy": close["SPY"].reindex(live).round(2).tolist(),
        "predicted": pred.loc[live].astype(int).tolist(),
        "actual": actual.fillna(-1).astype(int).tolist(),       # -1 = last 21 days, no label yet
    }

    info = {k: meta.get(k) for k in ("trained_at", "quick", "data_start", "data_end", "n_train",
                                     "n_test", "best_params", "cv_macro_f1")}
    out = {
        "info": info,
        "current": {"date": str(last.date()), "regime": NAMES[code], "spy_weight": WEIGHTS[code],
                    "probabilities": proba.iloc[-1].to_dict()},
        "weights": {NAMES[k]: v for k, v in WEIGHTS.items()},
        "recent": recent,
        "history": history,
        "test_metrics": meta["test_metrics"],
        "accuracy": accuracy_summary(meta),
        "baselines": meta["baselines"],
        "ablation": meta["ablation"],
        "sensitivity": meta.get("sensitivity"),
        "backtest": {d: _backtest(model, feats, y, close, d) for d in ("SHY", "TLT")},
    }
    return clean_json(out)


_cache = {"stamp": None, "data": None}


def get_results():
    """build_results() with a small cache that refreshes whenever the model is retrained."""
    stamp = (MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else None,
             (C.RAW / "close.parquet").stat().st_mtime if (C.RAW / "close.parquet").exists() else None)
    if _cache["stamp"] != stamp or _cache["data"] is None:
        _cache["data"] = build_results()
        _cache["stamp"] = stamp
    return _cache["data"]
