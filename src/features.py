"""Phase 2: 33 leakage-free indicators. Every value at row t uses data up to close of t."""
import numpy as np
import pandas as pd

from .config import EXTRA_FEATURES, SECTORS

ANN = np.sqrt(252)


def build_features(close: pd.DataFrame, volume: pd.DataFrame, extra=None) -> pd.DataFrame:
    f = pd.DataFrame(index=close.index)
    spy = close["SPY"]
    r = spy.pct_change()

    for n in [1, 5, 21, 63, 252]:                                   # momentum (5)
        f[f"spy_ret_{n}d"] = spy.pct_change(n)

    sma50, sma200 = spy.rolling(50).mean(), spy.rolling(200).mean()  # trend (3)
    f["spy_vs_sma50"] = spy / sma50 - 1
    f["spy_vs_sma200"] = spy / sma200 - 1
    f["sma50_vs_sma200"] = sma50 / sma200 - 1

    f["vol_21d"] = r.rolling(21).std() * ANN                         # volatility (4)
    f["vol_63d"] = r.rolling(63).std() * ANN
    f["vol_ratio"] = f["vol_21d"] / f["vol_63d"]
    f["downside_vol_21d"] = r.clip(upper=0).rolling(21).std() * ANN

    f["drawdown_252d"] = spy / spy.rolling(252).max() - 1            # drawdown (1)

    vix = close["^VIX"]                                              # VIX (4)
    f["vix"] = vix
    f["vix_chg_5d"] = vix.pct_change(5)
    f["vix_z_63d"] = (vix - vix.rolling(63).mean()) / vix.rolling(63).std()
    f["vix_minus_rv"] = vix / 100 - f["vol_21d"]

    f["y10"] = close["^TNX"]                                         # rates (3)
    f["y10_chg_21d"] = close["^TNX"].diff(21)
    f["curve_10y_3m"] = close["^TNX"] - close["^IRX"]

    f["hy_ig_chg_21d"] = (close["HYG"] / close["LQD"]).pct_change(21)  # credit (2)
    f["hyg_ret_21d"] = close["HYG"].pct_change(21)

    for t in ["TLT", "GLD", "USO", "UUP"]:                           # cross-asset (4)
        f[f"{t.lower()}_ret_21d"] = close[t].pct_change(21)

    f["iwm_vs_spy_21d"] = close["IWM"].pct_change(21) - spy.pct_change(21)   # size (1)
    f["qqq_vs_spy_21d"] = close["QQQ"].pct_change(21) - spy.pct_change(21)   # growth (1)

    sec = close[SECTORS]                                             # breadth (3)
    f["pct_above_sma50"] = (sec > sec.rolling(50).mean()).mean(axis=1)
    f["sector_disp_21d"] = sec.pct_change(21).std(axis=1)
    f["cyc_vs_def_21d"] = (close["XLY"] / close["XLP"]).pct_change(21)
    f["avg_corr_63d"] = sec.pct_change().rolling(63).corr(r).mean(axis=1)  # correlation (1)

    v = volume["SPY"]                                                # volume (1)
    f["spy_vol_z_21d"] = (v - v.rolling(21).mean()) / v.rolling(21).std()

    if extra is None:
        extra = EXTRA_FEATURES
    if extra:
        f = pd.concat([f, extra_features(close)], axis=1)
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def extra_features(close: pd.DataFrame) -> pd.DataFrame:
    """10 optional indicators aimed at volatility regimes (the part of the problem that is predictable).
    Like the others, each value at row t uses only data up to the close of t."""
    spy, vix = close["SPY"], close["^VIX"]
    r = spy.pct_change()
    e = pd.DataFrame(index=close.index)
    e["vol_126d"] = r.rolling(126).std() * ANN                                   # long-run volatility
    e["vol_of_vix_63d"] = vix.pct_change().rolling(63).std()                      # volatility of the VIX
    e["vix_chg_21d"] = vix.pct_change(21)
    e["vix_range_252d"] = (vix - vix.rolling(252).min()) / (vix.rolling(252).max() - vix.rolling(252).min())
    e["vix_minus_rv63"] = vix / 100 - r.rolling(63).std() * ANN
    e["worst_day_21d"] = r.rolling(21).min()
    e["ret_skew_63d"] = r.rolling(63).skew()
    e["drawdown_63d"] = spy / spy.rolling(63).max() - 1
    e["tlt_vol_21d"] = close["TLT"].pct_change().rolling(21).std() * ANN         # bond-market volatility
    e["hyg_ret_5d"] = close["HYG"].pct_change(5)                                  # short-term credit stress
    return e
