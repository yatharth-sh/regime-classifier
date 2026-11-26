"""Generate figures into reports/figures/.
    python make_figures.py      (train a model first so the PC1 and equity-curve figures can be drawn)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.backtest import regime_strategy
from src.model import chrono_split, fit_pca
from src.pipeline import load_artifacts, load_data, prepare

C.FIGURES.mkdir(parents=True, exist_ok=True)
close, volume = load_data()
feats, y, X, yy = prepare(close, volume)
X_tr, y_tr, X_te, y_te = chrono_split(X, yy, C.TRAIN_END, C.TEST_START)
save = lambda n: (plt.tight_layout(), plt.savefig(C.FIGURES / n, dpi=150), plt.close())

fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
close["SPY"].plot(ax=ax[0], title="SPY"); close["^VIX"].plot(ax=ax[1], title="VIX", color="r"); save("spy_vix.png")

plt.figure(figsize=(11, 9)); c = X.corr()
plt.imshow(c, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(len(c)), c.columns, rotation=90, fontsize=6); plt.yticks(range(len(c)), c.columns, fontsize=6)
plt.title("Feature correlation"); save("corr_heatmap.png")

fig, ax = plt.subplots(figsize=(13, 5)); spy = close["SPY"].loc[yy.index]
ax.semilogy(spy, color="k", lw=.8)
for r, col in {0: "green", 1: "orange", 2: "red"}.items():
    ax.fill_between(spy.index, spy.min(), spy.max(), where=(yy == r).values, color=col, alpha=.25, step="mid")
ax.set_title("SPY shaded by regime (green=Bull, orange=Bear, red=Stress)"); save("regime_shaded_spy.png")

ev = PCA().fit(StandardScaler().fit_transform(X_tr)).explained_variance_ratio_
plt.figure(figsize=(8, 4)); plt.bar(range(1, len(ev) + 1), ev); plt.plot(range(1, len(ev) + 1), ev.cumsum(), "r-o", ms=3)
plt.axvline(3.5, ls="--"); plt.xlabel("Component"); plt.ylabel("Variance explained"); plt.title("Scree plot"); save("scree.png")

_, _, L = fit_pca(X_tr)
plt.figure(figsize=(5, 10)); plt.imshow(L, cmap="coolwarm", aspect="auto", vmin=-.5, vmax=.5); plt.colorbar()
plt.yticks(range(len(L)), L.index, fontsize=7); plt.xticks(range(3), L.columns); plt.title("PCA loadings"); save("loadings.png")

model, meta = load_artifacts()
if model is not None:
    pc1 = pd.Series(model[:-1].transform(feats)[:, 0], index=feats.index)
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    close["SPY"].loc[pc1.index].plot(ax=ax[0], title="SPY"); pc1.plot(ax=ax[1], title="PC1 over time"); save("pc1_time.png")
    plt.figure(figsize=(11, 5))
    for d, ls in [("TLT", "-"), ("SHY", "--")]:
        s = regime_strategy(model, feats.loc[C.TEST_START:], close, d); (1 + s).cumprod().plot(ls=ls, label=f"Regime ({d})")
    (1 + close["SPY"].pct_change().loc[s.index]).cumprod().plot(label="Buy & hold SPY", color="k")
    plt.legend(); plt.title("Equity curves"); save("equity_curves.png")
print("Saved to", C.FIGURES)
