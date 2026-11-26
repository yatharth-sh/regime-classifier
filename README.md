# Market Regime Classifier

Latent factor feature extraction and non-linear regime classification for portfolio risk.

33 daily market indicators (from 22 ETFs and indices) are compressed into 3 principal components (PCA).
An RBF-kernel SVM then predicts whether the next 21 trading days will be **Bull**, **Bear** or
**High-Volatility Stress**. The prediction is also tested in a simple regime-aware portfolio backtest.

## The website

| Page | File | What it shows |
|---|---|---|
| **Results** (`index.html`) | `web/index.html` | Current predicted regime and probabilities, last 10 days, regime history chart, **model accuracy** (macro F1, balanced accuracy, plain accuracy, confusion matrix, comparison with baseline models), portfolio backtest |
| **Train model** (`train.html`) | `web/train.html` | Current model summary, a Train button (quick or full grid search, optional data re-download), live training log, fixed settings |

The website is plain HTML/CSS/JavaScript served by a small FastAPI app. There is nothing to build and
Node.js is **not** needed.

## How to run (Windows)

You need Python 3.10 or newer and Git (or GitHub Desktop).

**0. Get the code (first time only)**

```
git clone https://github.com/yatharth-sh/regime-classifier.git
cd regime-classifier
```

(or use **File > Clone repository** in GitHub Desktop, then open a terminal in that folder.)

Open a terminal in the project folder (the one containing `app.py`).

**1. Create a virtual environment (first time only)**

```
python -m venv venv
```

**2. Activate it (every new terminal)**

- Command Prompt: `venv\Scripts\activate`
- PowerShell: `venv\Scripts\Activate.ps1`
  (if PowerShell blocks scripts, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or just use Command Prompt)

**3. Install the packages (first time only)**

```
pip install -r requirements.txt
```

**4. Start the website**

```
python app.py
```

Your browser opens at <http://127.0.0.1:8000>. If it does not, open that address yourself.
Press `Ctrl+C` in the terminal to stop the server.

**5. First time only: train a model**

The project does not ship with saved data or a trained model. Click **Train model** in the top bar, keep
"Quick" selected and press **Train model**. The first run downloads about 19 years of prices with
yfinance (needs internet), then trains. When the log says "Done", open the **Results** page.

Later runs start straight from the saved model and the saved data. Use the full grid and tick
"Download fresh market data" on the Train page when you want a final, fully tuned model.

## Where is the model accuracy?

On the **Results** page, under **How accurate is the model?**. It is measured on the test set (2020 onward),
which is never used for training or tuning. Because Bull days are the majority, plain accuracy can be
misleading, so the main scores are **macro F1** and **balanced accuracy** (all three regimes count equally).
Plain accuracy and the share of the most common regime are shown next to them.

## Project structure

```
app.py               website server (run this)
run_pipeline.py      train from the command line instead of the website
make_figures.py      saves the figures into reports/figures/
experiments.py       compares accuracy ideas on a validation window (no test-set peeking)
requirements.txt
web/                 the two pages
  index.html + results.js    Results page
  train.html + train.js      Train page
  style.css, charts.js       shared styling and chart helpers
src/                 all model code
  config.py          tickers, dates, thresholds (change settings here)
  data_loader.py     yfinance download + Parquet cache
  features.py        33 indicators (+10 optional extra ones)
  labels.py          Bull / Bear / Stress labels
  model.py           scaler + PCA + SVM pipeline, tuning
  evaluate.py        metrics, baselines, ablation
  backtest.py        regime-aware portfolio backtest
  improve.py         optional probability smoothing + class weights
  pipeline.py        train_all(): runs everything and saves the model
  results.py         builds the data for the Results page
  jobs.py            runs training in the background for the Train page
notebooks/           01_eda ... 05_backtest (step-by-step analysis)
tests/               leakage tests (run offline on synthetic data)
data/raw/            saved prices (created on first training)
models/              saved model + summary (created by training)
```

## Other things you can run

```
python run_pipeline.py --quick    # train from the terminal, small grid
python run_pipeline.py            # full grid
python make_figures.py            # figures (train a model first)
python tests/test_leakage.py      # leakage tests
jupyter notebook                  # open the notebooks in notebooks/
```

## Improving the accuracy

Stress is fairly predictable (volatility clusters). Bull vs Bear, whether next month's return is above zero,
is close to a coin flip for any model, so expect modest gains (a few hundredths of macro F1), not a jump.
The optional improvements are all OFF by default in `src/config.py`:

| Setting | What it does |
|---|---|
| `EXTRA_FEATURES = True` | adds 10 volatility / credit / bond-volatility indicators (33 becomes 43) |
| `N_COMPONENTS` | number of principal components (3 by default, 5 is worth trying with the extra indicators) |
| `SMOOTH_DAYS = k` | averages each day's class probabilities over the last k days, since regimes last weeks |
| `TUNE_CLASS_WEIGHTS = True` | rescales class probabilities to maximise macro F1 (fitted on training data only) |

How to use them without fooling yourself:

1. Train once from the website (use the **Full** grid) so the market data is saved.
2. Run `python experiments.py`. It fits on 2008-2016, scores on 2017-2019, prints a comparison table and
   suggests the flags to use. It never touches 2020 or later. Gradient boosting and yearly retraining are
   shown for comparison only.
3. Only if the gain is bigger than about 0.02 macro F1, put those flags in `src/config.py` and retrain on the Train page.
4. The Results page now shows the 2020+ test numbers for the new model. Do not tune further against them.
5. If extra indicators are on, "33 indicators" becomes 43 in the description above, and all results change.

## Leakage controls

- Each indicator at day *t* uses only data up to the close of day *t*.
- Labels look forward 21 trading days, and the Stress threshold (80th percentile of forward volatility) is computed on training data only.
- Chronological split (train to 2019-12-31, test from 2020-01-01) with the last 21 training days purged.
- Scaler, PCA and SVM sit in one scikit-learn Pipeline, so they are refitted inside every cross-validation fold (`TimeSeriesSplit`, 5 folds, 21-day gap).
- The test set is used once, after tuning.
- Backtest signals are made at the close of day *t* and traded on day *t+1*, with 10 bps cost per unit of turnover.

## Troubleshooting

- **"No trained model found yet"** on the Results page: train one on the Train page.
- **Training fails with a download error**: check your internet and try again; incomplete downloads are never saved.
- **Port 8000 already in use**: close the other server (or the old terminal that is still running `app.py`).
- **`ModuleNotFoundError`**: the virtual environment is not active (step 2) or step 3 was skipped.
- **Numbers differ from run to run**: the data download date and the grid size change the results slightly. Retrain with the full grid before quoting final numbers.

## Data

Market prices are downloaded from Yahoo Finance through the `yfinance` library when you train. No price data or trained models are stored in this repository, so you download your own copy.

## Limitations

Fixed 21-day horizon and percentile cut-off, regime persistence, transaction costs, the changing stock-bond
correlation seen in 2022, and possible failure on new kinds of shocks. Not investment advice.
