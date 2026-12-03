"""Shared pytest fixtures: marker registration and a cached reduced market-data slice."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "market_data: tests that load a slice of real market data via the Dataloader"
    )


@pytest.fixture(scope="session")
def synthetic_correlation() -> np.ndarray:
    """A small synthetic correlation matrix with a known block (group) structure,
    used to validate src.maxvar and src.rie on data with a known answer.
    """
    rng = np.random.default_rng(0)
    n = 9
    groups = [np.arange(0, 4), np.arange(4, 7), np.arange(7, 9)]
    loadings = np.zeros((n, len(groups)))
    for k, g in enumerate(groups):
        loadings[g, k] = rng.uniform(0.5, 1.0, size=len(g))
    cov = loadings @ loadings.T + np.eye(n) * 0.3
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


@pytest.fixture(scope="session")
def reduced_price_slice(request: pytest.FixtureRequest) -> pd.DataFrame:
    """A small, cached slice of real daily close prices for a few instruments
    of the paper's universe, loaded once per session through data/data_loader.py.
    """
    if not os.environ.get("DATALOADER_API_KEY"):
        pytest.skip("DATALOADER_API_KEY not set: market-data tests are skipped")

    cache = request.config.cache
    cache_dir = cache.mkdir("maxvar_reduced_slice")
    cache_file = cache_dir / "prices.json"
    if cache_file.exists():
        return pd.read_json(cache_file).set_index("index").rename_axis(None)

    from data.data_loader import TICKER_MAP, _fetch_one

    names = ["S&P 500", "Dow Jones", "US T-note 10Y", "EUR"]
    series = []
    for name in names:
        ticker, source = TICKER_MAP[name]
        series.append(_fetch_one(name, ticker, source, "2016-01-01", "2017-12-31"))
    prices = pd.concat(series, axis=1).sort_index().ffill().dropna()
    prices.reset_index().to_json(cache_file, date_format="iso")
    return prices
