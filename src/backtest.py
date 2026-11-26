"""Phase 6: regime-aware portfolio backtest and risk metrics."""
import numpy as np
import pandas as pd

from .config import COST

WEIGHTS = {0: 1.0, 1: 0.5, 2: 0.2}      # equity weight by regime: Bull, Bear, Stress


def _run(pred: pd.Series, close, defensive="TLT", cost=COST, weights=WEIGHTS) -> pd.Series:
    w_spy = pred.map(weights)
    w = pd.DataFrame({"SPY": w_spy, defensive: 1 - w_spy})
    w = w.shift(1).dropna()                                  # signal at close t, trade t+1
    rets = close[["SPY", defensive]].pct_change().loc[w.index]
    turnover = w.diff().abs().sum(axis=1).fillna(0)
    return (w * rets).sum(axis=1) - turnover * cost


def regime_strategy(model, X_live, close, defensive="TLT", **kw):
    pred = pd.Series(model.predict(X_live), index=X_live.index)
    return _run(pred, close, defensive, **kw)


def oracle_strategy(y_true: pd.Series, close, defensive="TLT", **kw):
    """Best case: uses the true labels."""
    return _run(y_true, close, defensive, **kw)


def buy_and_hold(close, idx):
    return close["SPY"].pct_change().loc[idx]


def static_60_40(close, idx, defensive="TLT"):
    """Daily-rebalanced 60/40 (simple benchmark; ignores rebalancing costs)."""
    r = close[["SPY", defensive]].pct_change().loc[idx]
    return 0.6 * r["SPY"] + 0.4 * r[defensive]


def risk_report(r: pd.Series, name: str) -> pd.Series:
    r = r.dropna()
    eq = (1 + r).cumprod()
    var95 = r.quantile(0.05)
    return pd.Series({
        "CAGR": eq.iloc[-1] ** (252 / len(r)) - 1,
        "Ann. volatility": r.std() * np.sqrt(252),
        "Sharpe (rf=0)": r.mean() / r.std() * np.sqrt(252),
        "Max drawdown": (eq / eq.cummax() - 1).min(),
        "VaR 95% (1-day)": var95,
        "CVaR 95% (1-day)": r[r <= var95].mean(),
    }, name=name)


def compare_portfolios(model, X_live, y_live, close, defensive="TLT") -> pd.DataFrame:
    strat = regime_strategy(model, X_live, close, defensive)
    oracle = oracle_strategy(y_live, close, defensive)
    idx = strat.index.intersection(oracle.index)       # compare on labelled days only
    strat, oracle = strat.loc[idx], oracle.loc[idx]
    rows = [risk_report(buy_and_hold(close, idx), "Buy & hold SPY"),
            risk_report(static_60_40(close, idx, defensive), f"Static 60/40 (SPY/{defensive})"),
            risk_report(strat, f"Regime strategy ({defensive})"),
            risk_report(oracle, f"Oracle ({defensive})")]
    return pd.DataFrame(rows)
