"""Central configuration: tickers, dates, thresholds. Change values here only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

# SHY is the short-term Treasury ETF used as the second "defensive asset" in the backtest.
TICKERS = ["SPY", "QQQ", "IWM", "^VIX", "^TNX", "^IRX", "TLT", "HYG", "LQD",
           "GLD", "USO", "UUP", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP",
           "XLI", "XLU", "XLB", "SHY"]
SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB"]

START = "2007-06-01"
TRAIN_END = "2019-12-31"
TEST_START = "2020-01-01"

H = 21            # label horizon (trading days); also CV gap and train purge
VOL_Q = 0.80      # Stress cut-off percentile (computed on train only)
N_COMPONENTS = 3
SEED = 42

REGIMES = {"Bull": 0, "Bear": 1, "Stress": 2}
LABEL_NAMES = ["Bull", "Bear", "Stress"]

COST = 0.001      # 10 bps per unit of turnover

# ---- optional accuracy improvements (all OFF by default) ----------------------------------------------
# Turn on only what `python experiments.py` shows helps on the validation window, then retrain.
EXTRA_FEATURES = False        # add 10 more volatility / credit / bond-volatility indicators (33 -> 43)
SMOOTH_DAYS = 1               # average class probabilities over the last k days (1 = off)
TUNE_CLASS_WEIGHTS = False    # rescale class probabilities to maximise macro F1 (fitted on training data only)
