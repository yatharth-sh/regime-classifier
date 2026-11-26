"""Try the accuracy ideas on a VALIDATION window, never on the 2020+ test set.

    python experiments.py

Needs the saved market data (train once from the website first). Takes a few minutes.
It fits on 2008-2016 and scores on 2017-2019 (which includes the Feb 2018 volatility spike and the
Dec 2018 sell-off), prints one table, and ends with the config.py flags to use. Then retrain on the
Train page: the website reports the 2020+ test numbers for whatever you chose.

Fairness rules: nothing here sees 2020 or later; class weights are fitted on out-of-fold TRAINING
predictions; the validation window is ~3 years of overlapping labels, so differences smaller than
about 0.02 macro F1 are noise. Do not tune further against the test set.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src import config as C
from src.evaluate import score
from src.features import build_features
from src.improve import fit_class_weights, oof_probabilities, smooth_proba
from src.labels import make_labels
from src.model import build_pipeline, tune
from src.pipeline import load_data

FIT_END, VAL_START = "2016-12-31", "2017-01-01"
COLS = ["Macro F1", "Balanced accuracy", "Stress recall", "Bull recall", "Bear recall"]


def split(close, volume, y_all, extra):
    feats = build_features(close, volume, extra=extra)
    X, y = feats.align(y_all, join="inner", axis=0)
    dev = X.loc[:C.TRAIN_END].iloc[:-C.H]            # labels of the last 21 days reach into the test period
    fit = dev.loc[:FIT_END].iloc[:-C.H]              # purge before the validation window
    val = dev.loc[VAL_START:]
    return fit, y.loc[fit.index], val, y.loc[val.index]


def fit_svm(close, volume, y_all, extra, n_comp):
    Xf, yf, Xv, yv = split(close, volume, y_all, extra)
    best, search = tune(Xf, yf, n_components=n_comp, save=False)
    params = {"C": search.best_params_["svm__C"], "gamma": search.best_params_["svm__gamma"]}
    proba = pd.DataFrame(best.predict_proba(Xv), index=Xv.index, columns=best.classes_)
    return dict(Xf=Xf, yf=yf, Xv=Xv, yv=yv, best=best, params=params, proba=proba, n_comp=n_comp)


def by_proba(d, k=1, w=None):
    p = smooth_proba(d["proba"], k).values * (np.ones(3) if w is None else w)
    return score(d["yv"], p.argmax(axis=1))


def main(data=None):
    close, volume = data if data is not None else load_data()
    y_all = make_labels(close["SPY"], FIT_END, C.VOL_Q)
    rows = {}

    print("Fitting: baseline (3 PCs)...")
    base = fit_svm(close, volume, y_all, False, 3)
    rows["1. Baseline: SVM predict(), 3 PCs"] = score(base["yv"], base["best"].predict(base["Xv"]))
    rows["   same, class chosen by max probability"] = by_proba(base)

    print("Fitting: extra indicators (3 PCs and 5 PCs)...")
    ext3 = fit_svm(close, volume, y_all, True, 3)
    ext5 = fit_svm(close, volume, y_all, True, 5)
    rows["2. + extra indicators, 3 PCs"] = score(ext3["yv"], ext3["best"].predict(ext3["Xv"]))
    rows["   + extra indicators, 5 PCs"] = score(ext5["yv"], ext5["best"].predict(ext5["Xv"]))

    # which feature set is best on validation? (decided before looking at smoothing / weights)
    sets = {("baseline", False, 3): base, ("extra", True, 3): ext3, ("extra", True, 5): ext5}
    plain = {k: score(d["yv"], d["best"].predict(d["Xv"]))["Macro F1"] for k, d in sets.items()}
    key = max(plain, key=plain.get)
    chosen = sets[key]
    print(f"Best indicator set on validation: {key[0]}, {key[2]} PCs. Testing smoothing and class weights on it...")

    for k in (3, 5, 10):
        rows[f"3. Smoothing over {k} days (best set)"] = by_proba(chosen, k)
    p_oof, y_oof = oof_probabilities(chosen["Xf"], chosen["yf"], chosen["params"], chosen["n_comp"])
    combos = {}
    for k in (1, 3, 5, 10):
        w = fit_class_weights(smooth_proba(p_oof, k), y_oof)
        combos[(k, True)] = (by_proba(chosen, k, w), w)
        if k > 1:
            combos[(k, False)] = (by_proba(chosen, k), None)
    rows["4. Class weights only (best set)"] = combos[(1, True)][0]
    best_combo = max(combos, key=lambda c: combos[c][0]["Macro F1"])
    rows[f"   Best combination: smoothing {best_combo[0]}d, weights {'on' if best_combo[1] else 'off'}"] = combos[best_combo][0]

    print("Fitting: gradient boosting and ensemble...")
    for name, ex in (("baseline", False), ("extra", True)):
        d = base if not ex else ext3
        hgb = HistGradientBoostingClassifier(class_weight="balanced", max_depth=3, learning_rate=0.05,
                                             max_iter=200, random_state=C.SEED).fit(d["Xf"], d["yf"])
        ph = pd.DataFrame(hgb.predict_proba(d["Xv"]), index=d["Xv"].index, columns=hgb.classes_)
        rows[f"5. Gradient boosting ({name} indicators)"] = score(d["yv"], ph.values.argmax(axis=1))
        rows[f"   SVM + boosting average ({name} indicators)"] = score(d["yv"], ((d["proba"] + ph) / 2).values.argmax(axis=1))

    print("Fitting: yearly retraining (walk-forward)...")
    X_all = pd.concat([chosen["Xf"], chosen["Xv"]]); y_all_dev = pd.concat([chosen["yf"], chosen["yv"]])
    preds = []
    for yr in (2017, 2018, 2019):
        tr = X_all.loc[:f"{yr - 1}-12-31"].iloc[:-C.H]
        te = X_all.loc[f"{yr}-01-01":f"{yr}-12-31"]
        m = build_pipeline(chosen["n_comp"]).set_params(svm__C=chosen["params"]["C"], svm__gamma=chosen["params"]["gamma"])
        m.fit(tr, y_all_dev.loc[tr.index])
        preds.append(pd.Series(m.predict(te), index=te.index))
    pred = pd.concat(preds)
    rows["6. Yearly retraining (best set, no re-tuning)"] = score(y_all_dev.loc[pred.index], pred)

    table = pd.DataFrame(rows).T[COLS]
    print("\nValidation window 2017-2019 (fit on 2008-2016). Differences under ~0.02 are noise.\n")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    C.ROOT.joinpath("reports").mkdir(exist_ok=True)
    table.to_csv(C.ROOT / "reports" / "experiments_validation.csv")

    best_plain, best_post = plain[key], combos[best_combo][0]["Macro F1"]
    k, use_w = best_combo if best_post > best_plain else (1, False)     # plain predict() wins -> no post-processing
    base_f1 = table.iloc[0]["Macro F1"]
    print("\nSuggested settings for src/config.py (only if the gain over row 1 is bigger than ~0.02):")
    print(f"  EXTRA_FEATURES = {key[1]}\n  N_COMPONENTS = {key[2]}\n  SMOOTH_DAYS = {k}\n  TUNE_CLASS_WEIGHTS = {use_w}")
    print(f"  (validation macro F1: baseline {base_f1:.3f} -> suggested {max(best_plain, best_post):.3f})")
    print("Then retrain on the Train page (Full grid). Gradient boosting / yearly retraining are shown for")
    print("comparison only and are not wired into the website.")


if __name__ == "__main__":
    main()
