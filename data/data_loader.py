"""OHLCV bars for the 32-instrument universe, via the QuantX Dataloader REST API.

Market data: QuantX Dataloader — https://quantx.limex.pro/

Price history in this project is loaded through the QuantX Dataloader, a
research-ready market-data service available through a REST API and as an
MCP server for AI agents. It is built on market data from Massive
(https://massive.com/) and prepares every stock history for backtesting:
  - prices adjusted for dividends, ready for total-return research;
  - one continuous history when a company changes its ticker;
  - clean separation when a ticker has belonged to different companies;
  - careful corporate-action handling and fine-grained data polishing.

Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
MASSIVE_API_KEY at https://massive.com/.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
RETRY_STATUSES = {429, 503, 504}
CACHE_DIR = Path("/tmp/maxvar_data_cache")  # never committed; outside the repository

# Mapping from the paper's Table 2 instrument names (retained subset, see
# src/config.py for the full exclusion rationale) to the ticker and Dataloader
# source that provides a usable history. Futures/index symbols are not
# entitled on the "massive" source in this environment (live NOT_AUTHORIZED
# responses for I:* and the futures asset class), so continuation futures,
# index and FX series are loaded via "yahoo"; USD/CAD and USD/CHF spot rates
# and the two US Treasury-note futures that are entitled on Massive are
# loaded from "massive".
TICKER_MAP: dict[str, tuple[str, str]] = {
    # Stock indices (20)
    "AEX": ("^AEX", "yahoo"),
    "S&P Midcap 400": ("^MID", "yahoo"),
    "Russell 2000": ("^RUT", "yahoo"),
    "CAC 40": ("^FCHI", "yahoo"),
    "DAX": ("^GDAXI", "yahoo"),
    "FTSE 100": ("^FTSE", "yahoo"),
    "Hang Seng": ("^HSI", "yahoo"),
    "FTSE MIB": ("FTSEMIB.MI", "yahoo"),
    "Nikkei 225": ("^N225", "yahoo"),
    "Kospi Composite": ("^KS11", "yahoo"),
    "MSCI EAFE": ("EFA", "yahoo"),
    "IBEX 35": ("^IBEX", "yahoo"),
    "MSCI Emerging Markets": ("EEM", "yahoo"),
    "Nasdaq 100": ("^NDX", "yahoo"),
    "MSCI Singapore": ("EWS", "yahoo"),
    "S&P 500": ("^GSPC", "yahoo"),
    "MSCI Taiwan": ("EWT", "yahoo"),
    "S&P/TSX Composite": ("^GSPTSE", "yahoo"),
    "SPI 200": ("^AXJO", "yahoo"),
    "Dow Jones": ("^DJI", "yahoo"),
    # Government bond futures (4)
    "US T-note 5Y": ("ZF=F", "yahoo"),
    "US T-note 10Y": ("ZN=F", "yahoo"),
    "US T-note 2Y": ("ZT=F", "yahoo"),
    "US T-bond 30Y": ("ZB=F", "yahoo"),
    # Currencies (8), all quoted against the US dollar
    "GBP": ("GBPUSD=X", "yahoo"),
    "CAD": ("CAD=X", "yahoo"),
    "EUR": ("EURUSD=X", "yahoo"),
    "US dollar index": ("DX-Y.NYB", "yahoo"),
    "JPY": ("JPY=X", "yahoo"),
    "MXN": ("MXN=X", "yahoo"),
    "NZD": ("NZDUSD=X", "yahoo"),
    "CHF": ("CHF=X", "yahoo"),
}

# Yahoo quotes CAD=X, JPY=X, MXN=X and CHF=X as USD per 1 unit of the foreign
# currency's counter-convention (i.e. foreign-currency units per 1 USD: an
# indirect quote), whereas the paper's currency futures, like GBPUSD=X,
# EURUSD=X and NZDUSD=X, are all "quoted against the US dollar" (Table 2
# caption, Section 4.1), i.e. the USD value of one unit of foreign currency
# (a direct quote). These four series are inverted so every currency in the
# universe uses the same direct-quote convention; without this, their
# returns and hence their correlations with the rest of the universe would
# carry the opposite sign.
RECIPROCAL_QUOTES = {"CAD", "JPY", "MXN", "CHF"}


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _headers() -> dict[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    if not dataloader_key:
        raise DataloaderError("DATALOADER_API_KEY must be set")
    return {"Authorization": f"Bearer {dataloader_key}", "Content-Type": "application/json"}


def _request(body: dict) -> dict:
    headers = _headers()
    response = None
    for attempt in range(3):
        response = requests.post(f"{API_ROOT}/fetch-ohlcvs", json=body, headers=headers, timeout=120)
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:300]}
        raise DataloaderError(f"fetch-ohlcvs: HTTP {response.status_code}: {error}")
    return response.json()


def _fetch_one(name: str, ticker: str, source: str, start_date: str, end_date: str) -> pd.Series:
    """Fetch the close-price series for a single instrument."""
    body = {
        "tickers": [ticker],
        "timeframe": "1d",
        "start_date": start_date,
        "end_date": end_date,
        "source": source,
    }
    answer = _request(body)
    result = answer.get("result", {})
    details = result.get("ticker_details") or []
    if details and details[0].get("error"):
        raise DataloaderError(f"{name} ({ticker}): {details[0]['error']}")
    rows = result.get("ohlcv_df", {}).get("rows", [])
    if not rows:
        raise DataloaderError(f"{name} ({ticker}): empty result from source={source}")
    frame = pd.DataFrame(rows)
    date_col = "Date" if "Date" in frame.columns else "timestamp"
    frame[date_col] = pd.to_datetime(frame[date_col], utc=True).dt.tz_localize(None).dt.normalize()
    close_col = "close" if "close" in frame.columns else f"{ticker}_close"
    series = frame.set_index(date_col)[close_col].rename(name)
    series = series.dropna()
    series = series[~series.index.duplicated(keep="last")]
    return series


def load_close_prices(
    start_date: str,
    end_date: str,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load daily close prices for the full retained 32-instrument universe.

    Returns a (dates x instruments) DataFrame, in the order given by
    ``src.config.ASSET_NAMES``, aligned on the union of trading days and
    forward-filled only across each instrument's own non-trading days inside
    its own history (never across a gap where the instrument has not started
    trading yet, which remains NaN), plus a metadata dict with the realized
    per-instrument start/end dates and data source.
    """
    from src.config import ASSET_NAMES  # local import avoids a module cycle

    cache_key = f"prices_{start_date}_{end_date}".replace("-", "")
    cache_path = CACHE_DIR / f"{cache_key}.parquet"
    if use_cache and cache_path.exists():
        prices = pd.read_parquet(cache_path)
        meta = {"cache": str(cache_path)}
        return prices, meta

    series_list = []
    meta: dict = {"sources": {}, "realized_start": {}, "realized_end": {}, "rows": {}}
    for name in ASSET_NAMES:
        ticker, source = TICKER_MAP[name]
        series = _fetch_one(name, ticker, source, start_date, end_date)
        if name in RECIPROCAL_QUOTES:
            series = 1.0 / series
        series_list.append(series)
        meta["sources"][name] = source
        meta["realized_start"][name] = str(series.index.min().date())
        meta["realized_end"][name] = str(series.index.max().date())
        meta["rows"][name] = int(len(series))

    prices = pd.concat(series_list, axis=1)
    prices = prices.sort_index()
    prices = prices.ffill()  # fill non-trading-day gaps within an instrument's own history
    prices = prices[ASSET_NAMES]

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        prices.to_parquet(cache_path)
    return prices, meta
