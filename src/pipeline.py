"""Shared data-preparation pipeline for exp_1 and exp_2 (Section 4.1).

Both experiments start from the same daily close prices, daily log returns,
EMA daily volatility (Eq. (12)) and weekly, volatility-rescaled returns fed
into the EMA correlation estimator (Eq. (13)). Keeping this in one module
guarantees the reference matrix C0 of exp_1 and the rolling correlation path
of exp_2 are built by the exact same procedure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.correlation import ema_volatility, rescale_returns
from src.config import WEEKLY_RESAMPLE_RULE


def daily_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily returns r_t^j (Section 4.1, step 1), as log price changes."""
    returns = np.log(prices).diff()
    return returns.iloc[1:]


def weekly_pipeline(prices: pd.DataFrame, eta_vol: float) -> dict[str, pd.DataFrame]:
    """Build the weekly, volatility-rescaled return series shared by both
    experiments (Section 4.1, steps 1-3; Eq. (12)).

    Returns a dict with:
      - ``daily_returns``: r_t^j, daily log returns.
      - ``daily_volatility``: v_t^j, EMA of squared daily returns (Eq. (12)).
      - ``weekly_rescaled_returns``: weekly-aggregated r_t^j / v_{t-1}^j,
        the input to the EMA correlation estimator (Eq. (13)).
      - ``weekly_volatility``: v_t^j sampled at the last daily volatility
        estimate on or before each week-ending date, used to build Sigma_t
        in the risk parity portfolio (Eq. (14)).
      - ``weekly_raw_returns``: weekly simple returns of the raw price
        series, used to compute the out-of-sample portfolio return and the
        Sharpe ratio (Section 4.3).
    """
    daily_returns = daily_log_returns(prices)
    daily_volatility = ema_volatility(daily_returns, eta_vol)
    daily_rescaled = rescale_returns(daily_returns, daily_volatility)

    # Weekly returns are built by summing daily log returns within each
    # calendar week ending on Friday (not specified by the paper beyond
    # "weekly returns ... to offset different trading hours", Section 4.1;
    # see results/RESULTS.md "Deviations from the paper").
    weekly_rescaled_returns = daily_rescaled.resample(WEEKLY_RESAMPLE_RULE).sum(min_count=1)
    weekly_volatility = daily_volatility.resample(WEEKLY_RESAMPLE_RULE).last()
    weekly_prices = prices.resample(WEEKLY_RESAMPLE_RULE).last()
    weekly_raw_returns = weekly_prices.pct_change().iloc[1:]

    common_index = weekly_rescaled_returns.index.intersection(weekly_volatility.index)
    common_index = common_index.intersection(weekly_raw_returns.index)
    return {
        "daily_returns": daily_returns,
        "daily_volatility": daily_volatility,
        "weekly_rescaled_returns": weekly_rescaled_returns.loc[common_index],
        "weekly_volatility": weekly_volatility.loc[common_index],
        "weekly_raw_returns": weekly_raw_returns.loc[common_index],
    }
