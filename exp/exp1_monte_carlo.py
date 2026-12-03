"""Experiment 1: Monte Carlo comparison of MaxVar, RIE and the empirical
correlation matrix as noise-reduction estimators (Section 3, Table 1).

1. Build the reference matrix C0: the MaxVar-cleaned (K=3 groups) EMA
   correlation matrix estimated on 28 December 2018 (Section 4.1, Eqs.
   (12)-(13)).
2. Draw 100 independent samples of T=150 i.i.d. Gaussian vectors with
   covariance C0 (Section 3).
3. For each sample, compute the empirical correlation matrix and clean it
   with MaxVar and with the RIE.
4. Report the average Frobenius distance of each estimator to C0 (Table 1).

Run: python -m exp.exp1_monte_carlo
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from data.data_loader import load_close_prices
from src import config
from src.correlation import final_correlation
from src.maxvar import disjoint_groups_from_slices, maxvar_correlation
from src.metrics import frobenius_distance
from src.pipeline import weekly_pipeline
from src.rie import rie_correlation


def build_reference_matrix(use_cache: bool = True) -> tuple[np.ndarray, dict]:
    """Build C0: the MaxVar-cleaned EMA correlation matrix as of
    ``config.REFERENCE_DATE`` (Section 3, Section 4.1).
    """
    prices, meta = load_close_prices(config.DATA_START_DATE, config.DATA_END_DATE_PAPER, use_cache=use_cache)
    pipeline = weekly_pipeline(prices, config.ETA_VOL)
    weekly_rescaled = pipeline["weekly_rescaled_returns"]

    reference_date = weekly_rescaled.index.asof(pd.Timestamp(config.REFERENCE_DATE))
    assert reference_date is not pd.NaT, f"no weekly observation on or before {config.REFERENCE_DATE}"
    history = weekly_rescaled.loc[:reference_date].dropna()
    empirical_corr_ref = final_correlation(history, config.ETA_CORR_BASELINE)

    groups = disjoint_groups_from_slices(config.GROUP_SLICES)
    c0 = maxvar_correlation(empirical_corr_ref, groups)
    info = {
        "reference_date": str(reference_date.date()),
        "n_weekly_obs_used": int(len(history)),
        "n_assets": config.N_ASSETS,
        "data_meta": meta,
    }
    return c0, info


def run_monte_carlo(c0: np.ndarray, groups: list[np.ndarray], seed: int = 0) -> dict[str, list[float]]:
    """Steps 5-9 of Section 3: draw samples, clean, compute Frobenius
    distances to C0 for each estimator."""
    n = c0.shape[0]
    rng = np.random.default_rng(seed)
    distances: dict[str, list[float]] = {"empirical": [], "rie": [], "maxvar": []}
    for _ in range(config.MC_N_SAMPLES):
        sample = rng.multivariate_normal(mean=np.zeros(n), cov=c0, size=config.MC_T_OBS)
        empirical = np.corrcoef(sample, rowvar=False)
        rie_cleaned = rie_correlation(sample)
        maxvar_cleaned = maxvar_correlation(empirical, groups)

        distances["empirical"].append(frobenius_distance(empirical, c0))
        distances["rie"].append(frobenius_distance(rie_cleaned, c0))
        distances["maxvar"].append(frobenius_distance(maxvar_cleaned, c0))
    return distances


def main() -> None:
    t0 = time.time()
    print(f"Building reference matrix C0 (MaxVar, K={config.N_GROUPS} groups, "
          f"as of {config.REFERENCE_DATE}) ...")
    c0, info = build_reference_matrix()
    print(f"  reference date used: {info['reference_date']}, "
          f"weekly observations used: {info['n_weekly_obs_used']}, "
          f"n_assets: {info['n_assets']}")

    groups = disjoint_groups_from_slices(config.GROUP_SLICES)
    print(f"Running Monte Carlo: {config.MC_N_SAMPLES} samples of T={config.MC_T_OBS} "
          f"i.i.d. Gaussian vectors with covariance C0 ...")
    distances = run_monte_carlo(c0, groups)

    summary = {
        estimator: {
            "mean_frobenius_distance": float(np.mean(d)),
            "std_frobenius_distance": float(np.std(d, ddof=1)),
        }
        for estimator, d in distances.items()
    }
    expected = {
        "maxvar": config.EXPECTED_FROBENIUS_MAXVAR,
        "rie": config.EXPECTED_FROBENIUS_RIE,
        "empirical": config.EXPECTED_FROBENIUS_EMPIRICAL,
    }
    for estimator in ("empirical", "rie", "maxvar"):
        summary[estimator]["expected_paper_value"] = expected[estimator]

    result = {
        "experiment": "exp_1",
        "n_assets": config.N_ASSETS,
        "n_mc_samples": config.MC_N_SAMPLES,
        "mc_t_obs": config.MC_T_OBS,
        "reference_date_used": info["reference_date"],
        "n_weekly_obs_for_reference": info["n_weekly_obs_used"],
        "universe_size_paper": config.UNIVERSE_SIZE_PAPER,
        "universe_size_run": config.UNIVERSE_SIZE_RUN,
        "results": summary,
        "runtime_seconds": time.time() - t0,
    }
    with open("results/exp1_monte_carlo_results.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\nAverage Frobenius distance to C0 (100 samples, T=150):")
    for estimator in ("empirical", "rie", "maxvar"):
        s = summary[estimator]
        print(f"  {estimator:10s}: {s['mean_frobenius_distance']:.3f} "
              f"(paper: {s['expected_paper_value']:.2f})")
    print(f"\nSaved results/exp1_monte_carlo_results.json in {result['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
