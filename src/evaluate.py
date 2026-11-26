"""Phase 6: metrics, baselines, ablations."""
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import N_COMPONENTS, SEED
from .labels import make_labels
from .model import build_pipeline, chrono_split

STRESS = 2


def score(y_true, y_pred) -> dict:
    rec = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"Macro F1": f1_score(y_true, y_pred, average="macro"),
            "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
            "Stress recall": rec[STRESS],
            "Bull recall": rec[0], "Bear recall": rec[1]}


def confusion(y_true, y_pred):
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]),
                        index=["true_Bull", "true_Bear", "true_Stress"],
                        columns=["pred_Bull", "pred_Bear", "pred_Stress"])


def baseline_table(X_train, y_train, X_test, y_test, best_params: dict, n_components=N_COMPONENTS) -> pd.DataFrame:
    """Comparison table. best_params: {'C':..,'gamma':..} from tuning the main model."""
    C, g = best_params["C"], best_params["gamma"]
    pca3 = lambda: [("scaler", StandardScaler()), ("pca", PCA(n_components, random_state=SEED))]
    svm = lambda **kw: SVC(class_weight="balanced", random_state=SEED, **kw)
    models = {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        f"Logistic regression ({n_components} PCs)": Pipeline(pca3() + [("m", LogisticRegression(
            class_weight="balanced", max_iter=1000))]),
        f"Linear SVM ({n_components} PCs)": Pipeline(pca3() + [("m", svm(kernel="linear", C=C))]),
        "RBF SVM (all features, no PCA)": Pipeline([("scaler", StandardScaler()),
                                                    ("m", svm(kernel="rbf", C=C, gamma=g))]),
        "Random Forest (all features)": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1),
        f"RBF SVM ({n_components} PCs) - ours": Pipeline(pca3() + [("m", svm(kernel="rbf", C=C, gamma=g))]),
    }
    rows = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        rows[name] = score(y_test, m.predict(X_test))
    return pd.DataFrame(rows).T


def ablation_components(X_train, y_train, X_test, y_test, best_params, ks=(2, 3, 5, 10, None)):
    rows = {}
    for k in ks:
        p = build_pipeline(k).set_params(svm__C=best_params["C"], svm__gamma=best_params["gamma"])
        p.fit(X_train, y_train)
        rows[f"{k if k else X_train.shape[1]} comps"] = score(y_test, p.predict(X_test))
    return pd.DataFrame(rows).T


def ablation_labels(X_all, spy, train_end, test_start, best_params,
                    horizons=(10, 21, 63), quantiles=(0.70, 0.80, 0.90)):
    """Sensitivity of results to label design. Re-labels, re-splits (purge = horizon) and refits
    with FIXED C/gamma from the main tuning (cheap; state this when reporting results).
    Caveat: label definitions differ per row, so compare trends, not absolute scores."""
    rows = {}
    for h in horizons:                                  # vary horizon, default cut-off 0.80
        rows[f"horizon={h}d, q=0.80"] = _fit_eval(X_all, spy, train_end, test_start, best_params, h, 0.80)
    for q in quantiles:                                 # vary cut-off, default horizon 21
        rows[f"horizon=21d, q={q:.2f}"] = _fit_eval(X_all, spy, train_end, test_start, best_params, 21, q)
    return pd.DataFrame(rows).T.drop_duplicates()


def _fit_eval(X_all, spy, train_end, test_start, bp, h, q):
    y = make_labels(spy, train_end, q, h)
    X, y = X_all.align(y, join="inner", axis=0)
    X_tr, y_tr, X_te, y_te = chrono_split(X, y, train_end, test_start, h=h)
    p = build_pipeline().set_params(svm__C=bp["C"], svm__gamma=bp["gamma"]).fit(X_tr, y_tr)
    out = score(y_te, p.predict(X_te))
    out["Stress share (test)"] = float((y_te == STRESS).mean())
    return out
