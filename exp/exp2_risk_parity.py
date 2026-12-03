"""Experiment 2: risk parity portfolio performance comparison using MaxVar,
RIE and the empirical correlation matrix on the futures universe (Section
4.1, Eq. (14); Section 4.3, Table 3).

1. Build the EMA correlation path C_t (Eq. (13)) at every weekly date, using
   only data available up to and including t (no look-ahead).
2. At each date, clean C_t with the RIE and with MaxVar (K=3 groups); also
   keep the raw empirical C_t.
3. Build the risk parity portfolio Pi_t propto Sigma_t^{-1} C_t^{-1} e
   (Eq. (14)) from each of the three correlation estimates, applied to the
   following week's realised return.
4. Compute the out-of-sample Sharpe ratio of each portfolio over the
   statistics period (Section 4.1).
5. Repeat with the shorter correlation window eta' = 1/100 (Section 4.3).

Run: python -m exp.exp2_risk_parity
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from data.data_loader import load_close_prices
from src import config
from src.maxvar import disjoint_groups_from_slices, maxvar_correlation
from src.metrics import sharpe_ratio
from src.pipeline import weekly_pipeline
from src.portfolio import risk_parity_portfolio_returns
from src.rie import rie_from_correlation


def build_corr_paths(
    weekly_rescaled: pd.DataFrame, eta_prime: float, groups: list[np.ndarray]
) -> dict[str, dict[pd.Timestamp, np.ndarray]]:
    """Empirical, RIE- and MaxVar-cleaned correlation matrices at every date
    (Eq. (13) for the empirical path; cleaning is estimator-specific and
    recomputed independently at every t, using only data up to t).
    """
    from src.correlation import ema_correlation_path

    empirical_path = ema_correlation_path(weekly_rescaled, eta_prime)
    n = weekly_rescaled.shape[1]
    # Effective number of independent observations behind the EMA estimate at
    # parameter eta': the recursion forgets the past with weight (1-eta')^k,
    # so 1/eta' is the standard effective window used as RIE's aspect ratio
    # denominator (Section 3: the empirical correlation matrix estimated
    # with T independent observations has q = n/T).
    t_eff = 1.0 / eta_prime
    q = n / t_eff

    rie_path: dict[pd.Timestamp, np.ndarray] = {}
    maxvar_path: dict[pd.Timestamp, np.ndarray] = {}
    for date, corr in empirical_path.items():
        rie_path[date] = rie_from_correlation(corr, q)
        maxvar_path[date] = maxvar_correlation(corr, groups)
    return {"empirical": empirical_path, "rie": rie_path, "maxvar": maxvar_path}


def run_variant(
    prices: pd.DataFrame, eta_prime: float, estimators: list[str]
) -> dict[str, float]:
    """Sharpe ratio of the risk parity portfolio for each requested estimator,
    using correlation estimated with EMA parameter ``eta_prime`` (Eq. (13))."""
    pipeline = weekly_pipeline(prices, config.ETA_VOL)
    weekly_rescaled = pipeline["weekly_rescaled_returns"].dropna()
    weekly_vol = pipeline["weekly_volatility"]
    weekly_raw_returns = pipeline["weekly_raw_returns"]

    groups = disjoint_groups_from_slices(config.GROUP_SLICES)
    paths = build_corr_paths(weekly_rescaled, eta_prime, groups)

    stats_start = pd.Timestamp(config.STATS_START_DATE)
    stats_end = pd.Timestamp(config.STATS_END_DATE)
    # Exposure vector e: 1 for stock indices and bonds, 0 for currencies
    # (Eq. (14)); built directly from the group slices for the retained
    # universe rather than from a hard-coded count.
    exposure = np.zeros(config.N_ASSETS)
    exposure[config.GROUP_SLICES["stock_indices"]] = config.RISK_PARITY_EXPOSURE_STOCK_BOND
    exposure[config.GROUP_SLICES["bonds"]] = config.RISK_PARITY_EXPOSURE_STOCK_BOND
    exposure[config.GROUP_SLICES["currencies"]] = config.RISK_PARITY_EXPOSURE_CURRENCY

    results: dict[str, float] = {}
    for estimator in estimators:
        corr_by_date = {
            d: c for d, c in paths[estimator].items() if stats_start <= d <= stats_end
        }
        port_returns = risk_parity_portfolio_returns(
            corr_by_date,
            weekly_vol,
            weekly_raw_returns,
            exposure,
            config.PORTFOLIO_TARGET_VOL_ANNUAL,
            config.WEEKS_PER_YEAR,
        )
        assert len(port_returns) > 10, (
            f"too few out-of-sample portfolio returns ({len(port_returns)}) for {estimator}"
        )
        results[estimator] = sharpe_ratio(port_returns, config.WEEKS_PER_YEAR)
        results[f"{estimator}_n_returns"] = len(port_returns)
    return results


def main() -> None:
    t0 = time.time()
    print(f"Loading close prices for {config.N_ASSETS} instruments, "
          f"{config.DATA_START_DATE} to {config.DATA_END_DATE_PAPER} ...")
    prices, meta = load_close_prices(config.DATA_START_DATE, config.DATA_END_DATE_PAPER)
    print(f"  loaded {prices.shape[0]} daily rows x {prices.shape[1]} instruments")

    print(f"\nVariant 1: eta' = 1/{int(1/config.ETA_CORR_BASELINE)} (baseline window, Table 3) ...")
    baseline = run_variant(prices, config.ETA_CORR_BASELINE, ["empirical", "rie", "maxvar"])

    print(f"Variant 2: eta' = 1/{int(1/config.ETA_CORR_SHORT)} (short window, Section 4.3) ...")
    short = run_variant(prices, config.ETA_CORR_SHORT, ["rie", "maxvar"])

    result = {
        "experiment": "exp_2",
        "n_assets": config.N_ASSETS,
        "universe_size_paper": config.UNIVERSE_SIZE_PAPER,
        "universe_size_run": config.UNIVERSE_SIZE_RUN,
        "stats_period": [config.STATS_START_DATE, config.STATS_END_DATE],
        "data_period_used": [config.DATA_START_DATE, config.DATA_END_DATE_PAPER],
        "eta_corr_baseline": config.ETA_CORR_BASELINE,
        "eta_corr_short": config.ETA_CORR_SHORT,
        "sharpe_baseline": {
            k: v for k, v in baseline.items() if not k.endswith("_n_returns")
        },
        "sharpe_baseline_n_returns": {
            k[: -len("_n_returns")]: v for k, v in baseline.items() if k.endswith("_n_returns")
        },
        "sharpe_short": {k: v for k, v in short.items() if not k.endswith("_n_returns")},
        "sharpe_short_n_returns": {
            k[: -len("_n_returns")]: v for k, v in short.items() if k.endswith("_n_returns")
        },
        "expected_sharpe_baseline": config.EXPECTED_SHARPE_750,
        "expected_sharpe_short": config.EXPECTED_SHARPE_100,
        "runtime_seconds": time.time() - t0,
    }
    with open("results/exp2_risk_parity_results.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\nSharpe ratio, eta' = 1/750 baseline window:")
    for estimator in ("empirical", "rie", "maxvar"):
        print(f"  {estimator:10s}: {baseline[estimator]:.3f} "
              f"(paper: {config.EXPECTED_SHARPE_750[estimator]:.2f})")
    print("Sharpe ratio, eta' = 1/100 short window:")
    for estimator in ("rie", "maxvar"):
        print(f"  {estimator:10s}: {short[estimator]:.3f} "
              f"(paper: {config.EXPECTED_SHARPE_100[estimator]:.2f})")
    print(f"\nSaved results/exp2_risk_parity_results.json in {result['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
