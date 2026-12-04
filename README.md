## Repository layout

```
src/
  main.py               full pipeline: build features -> train -> backtest -> write results/
  PolynomialMethods.py  polynomial fit, bands, features
  Gauss_Jordan.py       linear solver used by the fit
  BreakoutModel.py      labels, feature capping/standardization, logistic regression, training plot
  BackTest.py           trade simulator
  Screener.py           picks the 100-ticker samples (data prep, already done)
  TickerData.py         downloads price history from the Schwab API (data prep, already done)
data/
  raw/<period>/<TICKER>.csv   daily OHLCV per ticker (committed, so no API access is needed)
  ScreenedTickersTrain.csv    100 tickers used for training
  ScreenedTickersTest.csv     100 tickers used for out-of-sample testing
results/                       backtest output (see below)
```

| Data period | Used for |
|---|---|
| `2007_2009`, `2012-2014` | Training |
| `2020-2022`, `2024-2026` | Out-of-sample testing (each period backtested on its own) |

## Environment setup

Tested on Windows 11 with **Python 3.11.3**.

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` pins exact versions. The core packages are numpy, pandas and matplotlib. `schwabdev`, `python-dotenv` and `openpyxl` are needed only by the data-download script.

## Reproducing the results

All the data needed is already in `data/`, so a single run is enough:

```bash
python src/main.py
```

You can run it from any directory, because paths are resolved relative to the repository.

Note: Main will Open a training-history plot showing loss, gradient norm, weights and accuracy. **The script waits until you close this window.** `results/TrainingResults_50%.png` is a saved copy of this plot.

Output written to `results/`:

| File | Contents |
|---|---|
| `Summary.csv` | Threshold, finished trades and unfinished (excluded) trades for each period/threshold |
| `Trades_<period>_<label>.csv` | One row per finished trade: entry/exit dates and prices, return, days held |
| `BuyAndHold_<period>.csv` | Per-ticker buy at the first tradable open, sell at the last close |

The `.xlsx` files in `results/` are the same CSVs converted by hand into Excel for the analysis in the report. The script itself only writes CSV.

A run is correct if its `Summary.csv` matches the committed one (for example, 598 Baseline trades in 2020-2022 and a Top25 threshold of about 0.535).

## Rebuilding the data from scratch (optional)

This step is not needed to reproduce the results. It is documented to show where the data came from.

1. **Download prices:** `src/TickerData.py` pulls daily candles from the Schwab Trader API for every symbol in `data/nasdaq_screener_*.xlsx`.

   > **To download new ticker data, you need a Schwab developer account** ([developer.schwab.com](https://developer.schwab.com)) with an approved app. Put the app's `app_key`, `app_secret` and `callback` URL in a `.env` file. Then change the `load_dotenv(...)` path near the top of `TickerData.py`, which is hard-coded to the author's machine, so it points at your `.env`.

   The download date range and output folder are also hard-coded. The script was edited and re-run once per period. Tickers with no data were logged to `data/raw/failed*.csv`.
2. **Screen tickers:** `src/Screener.py` keeps tickers whose median dollar volume over their first 52 trading days is at least $10M in **both** periods of a pair. From those, it draws 100 at random with `random_state=38`.
   - As committed, it uses `2020-2022` and `2024-2026` and writes `ScreenedTickersTest.csv`.
   - The training list came from the same script with the folders set to `2007_2009` and `2012-2014`.
