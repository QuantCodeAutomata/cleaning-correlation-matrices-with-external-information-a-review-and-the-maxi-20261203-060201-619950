"""Unit tests for src.rie: the Rotationally Invariant Estimator."""

from __future__ import annotations

import numpy as np

from src.rie import rie_correlation, rie_from_correlation


def test_rie_output_is_valid_correlation_matrix() -> None:
    rng = np.random.default_rng(2)
    n, T = 10, 200
    returns = rng.standard_normal((T, n))
    cleaned = rie_correlation(returns)
    assert cleaned.shape == (n, n)
    assert np.allclose(cleaned, cleaned.T, atol=1e-10)
    assert np.allclose(np.diag(cleaned), 1.0, atol=1e-6)
    eigvals = np.linalg.eigvalsh(cleaned)
    assert np.all(eigvals > -1e-8)


def test_rie_shrinks_towards_identity_for_pure_noise() -> None:
    """For i.i.d. (uncorrelated) data, the true correlation matrix is the
    identity. The empirical matrix has spurious off-diagonal structure; RIE
    nonlinear shrinkage should bring the eigenvalue spread closer to 1 than
    the raw empirical eigenvalues (Bun, Bouchaud & Potters 2017, Sec. 2-3)."""
    rng = np.random.default_rng(3)
    n, T = 40, 120
    returns = rng.standard_normal((T, n))
    empirical = np.corrcoef(returns, rowvar=False)
    cleaned = rie_correlation(returns)

    emp_eigvals = np.linalg.eigvalsh(empirical)
    rie_eigvals = np.linalg.eigvalsh(cleaned)
    emp_spread = emp_eigvals.std()
    rie_spread = rie_eigvals.std()
    assert rie_spread < emp_spread, "RIE must reduce the eigenvalue spread vs the noisy empirical matrix"


def test_rie_from_correlation_matches_rie_correlation() -> None:
    rng = np.random.default_rng(4)
    n, T = 8, 300
    returns = rng.standard_normal((T, n))
    corr = np.corrcoef(returns, rowvar=False)
    direct = rie_correlation(returns)
    via_corr = rie_from_correlation(corr, q=n / T)
    assert np.allclose(direct, via_corr, atol=1e-10)
