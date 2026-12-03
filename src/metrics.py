"""Evaluation metrics shared by the two experiments: Frobenius distance
(Section 3) and the Sharpe ratio of the risk parity portfolio (Section 4.3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def frobenius_distance(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Frobenius distance d(Chat, C0) = sqrt(Tr[(Chat - C0)^T (Chat - C0)])
    between an estimated correlation matrix and the reference matrix C0
    (Section 3, paragraph preceding Table 1).
    """
    diff = estimate - reference
    return float(np.sqrt(np.trace(diff.T @ diff)))


def sharpe_ratio(returns: pd.Series, periods_per_year: int) -> float:
    """Annualised Sharpe ratio: mean(returns) / std(returns) * sqrt(periods_per_year).

    The paper reports Sharpe ratios of the risk parity portfolio "before
    costs" (Section 4.1) without stating the annualisation factor explicitly
    (implementation_notes); the standard convention of scaling the per-period
    Sharpe ratio by the square root of the number of periods per year is used.
    """
    assert periods_per_year > 0
    mu = returns.mean()
    sigma = returns.std(ddof=1)
    assert sigma > 0, "zero-variance return series: Sharpe ratio undefined"
    return float(mu / sigma * np.sqrt(periods_per_year))
