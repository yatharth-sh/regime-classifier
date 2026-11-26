"""Phase 4-5: PCA helpers, SVM pipeline, time-series tuning."""
import joblib
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import H, MODELS, N_COMPONENTS, SEED

GRID = {"svm__C": [0.1, 1, 10, 100], "svm__gamma": ["scale", 0.01, 0.1, 1]}


def chrono_split(X, y, train_end, test_start, h=H):
    """Chronological split; purge the last h training rows (labels peek into test)."""
    X_train = X.loc[:train_end].iloc[:-h]
    y_train = y.loc[X_train.index]
    X_test, y_test = X.loc[test_start:], y.loc[test_start:]
    return X_train, y_train, X_test, y_test


def build_pipeline(n_components=N_COMPONENTS, kernel="rbf"):
    steps = [("scaler", StandardScaler())]
    if n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, random_state=SEED)))
    steps.append(("svm", SVC(kernel=kernel, class_weight="balanced", random_state=SEED)))
    return Pipeline(steps)


def fit_pca(X_train, n_components=N_COMPONENTS):
    """Standalone scaler+PCA for interpretation (scree, loadings). Train data only."""
    scaler = StandardScaler().fit(X_train)
    pca = PCA(n_components=n_components, random_state=SEED).fit(scaler.transform(X_train))
    cols = [f"PC{i+1}" for i in range(n_components)]
    loadings = pd.DataFrame(pca.components_.T, index=X_train.columns, columns=cols)
    return scaler, pca, loadings


def top_loadings(loadings: pd.DataFrame, k=3):
    out = {}
    for pc in loadings:
        s = loadings[pc].sort_values()
        out[pc] = {"negative": s.head(k).round(2).to_dict(),
                   "positive": s.tail(k).round(2).to_dict()}
    return out


def tune(X_train, y_train, n_components=N_COMPONENTS, grid=GRID, n_splits=5, save=True, path=None):
    cv = TimeSeriesSplit(n_splits=n_splits, gap=H)       # gap = label horizon
    search = GridSearchCV(build_pipeline(n_components), grid, cv=cv,
                          scoring="f1_macro", n_jobs=-1)
    search.fit(X_train, y_train)
    print("Best:", search.best_params_, "CV macro F1 =", round(search.best_score_, 3))

    best = search.best_estimator_
    best.set_params(svm__probability=True).fit(X_train, y_train)   # class probabilities for the website
    if save:
        MODELS.mkdir(exist_ok=True)
        joblib.dump(best, path or MODELS / "svm_pipeline.joblib")
    return best, search


def grid_heatmap_frame(search):
    """Mean CV macro F1 over the C x gamma grid, for a heatmap."""
    res = pd.DataFrame(search.cv_results_)
    res["C"] = res["param_svm__C"].astype(str)
    res["gamma"] = res["param_svm__gamma"].astype(str)
    return res.pivot(index="C", columns="gamma", values="mean_test_score")
