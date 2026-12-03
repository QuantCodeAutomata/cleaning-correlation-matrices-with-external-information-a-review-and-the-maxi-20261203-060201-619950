"""Unit tests for src.maxvar: the MaxVar correlation-cleaning estimator."""

from __future__ import annotations

import numpy as np
import pytest

from src.maxvar import disjoint_groups_from_slices, maxvar_correlation


def _groups_9() -> list[np.ndarray]:
    return [np.arange(0, 4), np.arange(4, 7), np.arange(7, 9)]


def test_maxvar_output_is_valid_correlation_matrix(synthetic_correlation: np.ndarray) -> None:
    groups = _groups_9()
    cleaned = maxvar_correlation(synthetic_correlation, groups)
    assert cleaned.shape == synthetic_correlation.shape
    assert np.allclose(cleaned, cleaned.T, atol=1e-10), "must be symmetric"
    assert np.allclose(np.diag(cleaned), 1.0, atol=1e-8), "unit diagonal (Eq. 7)"
    assert np.all(np.abs(cleaned) <= 1.0 + 1e-8)


def test_maxvar_output_is_positive_definite(synthetic_correlation: np.ndarray) -> None:
    """Proposition 1: the MaxVar estimator is positive definite whenever
    delta > 0, which holds generically for a non-degenerate empirical input."""
    cleaned = maxvar_correlation(synthetic_correlation, _groups_9())
    eigvals = np.linalg.eigvalsh(cleaned)
    assert np.all(eigvals > -1e-8), "cleaned matrix must be PSD"
    assert np.all(eigvals > 1e-6), "cleaned matrix must be invertible (Prop. 1)"


def test_maxvar_exact_on_group_structured_population() -> None:
    """If C is exactly Z M Z^T + delta (I - Z Z^T) for the given groups, where
    each z_k is a unit vector with constant-magnitude entries (random signs)
    and mu_k is chosen so the diagonal is already 1 for every asset in group
    k (mu_k = n_k - delta*(n_k - 1), with n_k = |group k|), C is exactly the
    population class MaxVar represents without error (Section 2): step 1 of
    the algorithm recovers z_k, up to sign, as the leading eigenvector of the
    group block, and the trace identity delta = (n - sum mu_k)/(n-K) used in
    step 3 holds automatically by construction. MaxVar must then return C
    unchanged. Building F from unequal-magnitude z_k and renormalizing it to
    unit diagonal afterwards does not fall in this class: the renormalization
    rescales each group block by a different constant, which generally breaks
    the single global delta required by step 3, so it is not a valid test of
    exact recovery."""
    rng = np.random.default_rng(1)
    n = 12
    groups = [np.arange(0, 5), np.arange(5, 9), np.arange(9, 12)]
    sizes = np.array([len(g) for g in groups])
    delta = 0.5
    mu = sizes - delta * (sizes - 1)
    assert np.all(mu > delta)
    Z = np.zeros((n, 3))
    for k, g in enumerate(groups):
        signs = rng.choice([-1.0, 1.0], size=len(g))
        Z[g, k] = signs / np.linalg.norm(signs)
    C = Z @ np.diag(mu) @ Z.T + delta * (np.eye(n) - Z @ Z.T)
    assert np.allclose(np.diag(C), 1.0, atol=1e-10), "population must already be a correlation matrix"

    cleaned = maxvar_correlation(C, groups)
    assert np.allclose(cleaned, C, atol=1e-6), "MaxVar must be exact on its own model class"


def test_disjoint_groups_from_slices() -> None:
    slices = {"a": slice(0, 3), "b": slice(3, 5)}
    groups = disjoint_groups_from_slices(slices)
    assert len(groups) == 2
    assert np.array_equal(groups[0], np.array([0, 1, 2]))
    assert np.array_equal(groups[1], np.array([3, 4]))


def test_maxvar_requires_more_assets_than_groups() -> None:
    corr = np.eye(2)
    with pytest.raises(AssertionError):
        maxvar_correlation(corr, [np.array([0]), np.array([1])])
