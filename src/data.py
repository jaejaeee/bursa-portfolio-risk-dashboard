"""Download and cache daily prices for Bursa Malaysia blue chips from Yahoo Finance.

Prices are cached to data/prices.csv so the dashboard also works offline.
Run `python -m src.data --refresh` to download fresh data.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "prices.csv"

# Yahoo Finance tickers for Bursa Malaysia end in ".KL"
STOCKS = {
    "1155.KL": "Maybank",
    "1295.KL": "Public Bank",
    "1023.KL": "CIMB",
    "5347.KL": "Tenaga Nasional",
    "6888.KL": "Axiata",
    "5183.KL": "Petronas Chemicals",
    "1961.KL": "IOI Corp",
    "6012.KL": "Maxis",
    "5225.KL": "IHH Healthcare",
    "4707.KL": "Nestle Malaysia",
}
BENCHMARK = "^KLSE"   # FTSE Bursa Malaysia KLCI index
YEARS = 5


def download(years: int = YEARS) -> pd.DataFrame:
    import yfinance as yf

    tickers = list(STOCKS) + [BENCHMARK]
    raw = yf.download(tickers, period=f"{years}y", interval="1d", auto_adjust=True, progress=False)
    prices = raw["Close"][tickers].dropna(how="all")
    # Forward-fill single missing days (e.g. a stock suspended for a day), then drop gaps at the start
    prices = prices.ffill().dropna()
    return prices


def load_prices(refresh: bool = False) -> pd.DataFrame:
    if refresh or not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        download().to_csv(CACHE)
    return pd.read_csv(CACHE, index_col=0, parse_dates=True)


if __name__ == "__main__":
    p = load_prices(refresh="--refresh" in sys.argv)
    print(p.shape, p.index.min().date(), "to", p.index.max().date())
