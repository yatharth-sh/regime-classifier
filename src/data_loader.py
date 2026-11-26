"""Phase 1: download and cache raw prices/volume."""
import time

import pandas as pd
import yfinance as yf

from .config import RAW, START, TICKERS


def _fetch(tickers, start, end, threads):
    df = yf.download(tickers, start=start, end=end, auto_adjust=True,
                     progress=False, threads=threads)
    return df["Close"], df["Volume"]


def download(start=START, end=None, force=False, retries=3):
    """Return (close, volume). Cached to Parquet because yfinance is unofficial.

    threads=False avoids yfinance's SQLite 'database is locked' error, failed tickers are
    retried one by one, and incomplete data is never cached.
    """
    RAW.mkdir(parents=True, exist_ok=True)
    cp, vp = RAW / "close.parquet", RAW / "volume.parquet"
    if cp.exists() and vp.exists() and not force:
        close, volume = pd.read_parquet(cp), pd.read_parquet(vp)
        missing = [t for t in TICKERS if t not in close.columns or close[t].isna().all()]
        if not missing:
            return close, volume
        print(f"Cache incomplete (missing {missing}); re-downloading.")

    close, volume = _fetch(TICKERS, start, end, threads=False)

    def bad(c):
        return [t for t in TICKERS if t not in c.columns or c[t].dropna().empty]

    for attempt in range(retries):
        missing = bad(close)
        if not missing:
            break
        print(f"Retry {attempt + 1}: missing {missing}")
        time.sleep(2)
        for t in missing:
            try:
                c1, v1 = _fetch(t, start, end, threads=False)
                close[t], volume[t] = c1.squeeze(), v1.squeeze()
            except Exception as e:
                print(f"  {t} failed: {e}")
    missing = bad(close)
    if missing:
        raise RuntimeError(f"Could not download {missing}. Re-run (usually a temporary "
                           "yfinance/network error). Nothing was cached.")

    close = close.ffill().dropna(how="all")      # fill holiday gaps
    volume = volume.reindex(close.index)
    close.to_parquet(cp)
    volume.to_parquet(vp)
    (RAW / "DOWNLOAD_DATE.txt").write_text(str(pd.Timestamp.today().date()))
    return close, volume


def first_valid_dates(close: pd.DataFrame) -> pd.Series:
    """Sanity check: when does each ticker start?"""
    return close.apply(pd.Series.first_valid_index)
