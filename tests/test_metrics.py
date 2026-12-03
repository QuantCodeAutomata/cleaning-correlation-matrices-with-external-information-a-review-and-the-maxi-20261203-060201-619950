"""Unit tests for src.metrics: Frobenius distance and Sharpe ratio."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import frobenius_distance, sharpe_ratio


def test_frobenius_distance_zero_for_identical_matrices() -> None:
    m = np.eye(5) + 0.1
    assert frobenius_distance(m, m) == pytest.approx(0.0, abs=1e-12)


def test_frobenius_distance_known_value() -> None:
    a = np.zeros((2, 2))
    b = np.array([[1.0, 0.0], [0.0, 1.0]])
    # diff = -b, Tr(diff^T diff) = Tr(b^T b) = 2 -> distance = sqrt(2)
    assert frobenius_distance(a, b) == pytest.approx(np.sqrt(2.0), abs=1e-12)


def test_frobenius_distance_symmetric() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4, 4))
    b = rng.standard_normal((4, 4))
    assert frobenius_distance(a, b) == pytest.approx(frobenius_distance(b, a), abs=1e-12)


def test_sharpe_ratio_known_value() -> None:
    returns = pd.Series([0.01, 0.02, 0.03, 0.0, -0.01])
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(52)
    assert sharpe_ratio(returns, 52) == pytest.approx(expected, abs=1e-12)


def test_sharpe_ratio_sign_matches_mean_return() -> None:
    positive = pd.Series([0.01, 0.015, 0.008, 0.012])
    negative = -positive
    assert sharpe_ratio(positive, 52) > 0
    assert sharpe_ratio(negative, 52) < 0


def test_sharpe_ratio_rejects_zero_variance() -> None:
    constant = pd.Series([0.01, 0.01, 0.01])
    with pytest.raises(AssertionError):
        sharpe_ratio(constant, 52)
