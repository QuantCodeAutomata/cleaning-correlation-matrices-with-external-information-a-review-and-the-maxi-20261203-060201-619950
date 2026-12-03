"""Rotationally Invariant Estimator (RIE) of a correlation matrix.

Custom implementation of the nonlinear-shrinkage estimator of
Bun, Bouchaud and Potters (2016, 2017), as referenced (but not restated in
full) by Section 3 and Section 4.1 of "Cleaning correlation matrices with
external information: a review and the Maximum Variance estimator".
Context7 found no maintained Python package implementing this estimator
("nlinshrink"/"pyriest" are not available in this environment), so the
finite-N numerical recipe of Bun, Bouchaud & Potters, "Cleaning large
correlation matrices: tools from random matrix theory", Physics Reports 666
(2017), Section 4.3 ("numerical implementation of the RIE"), is implemented
directly: empirical eigenvectors are kept, and each eigenvalue is replaced by
the Ledoit-Peche oracle eigenvalue estimated from the other empirical
eigenvalues (the finite-N estimator of the Hilbert transform of the spectral
density), without needing a closed-form Marchenko-Pastur density.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def _finite_n_xi(eigvals: np.ndarray, q: float) -> np.ndarray:
    """Finite-N oracle eigenvalues xi_i (Bun, Bouchaud & Potters 2017, Sec. 4.3,
    "numerical implementation of the RIE").

    The Stieltjes transform of the empirical spectral measure,

        g_N(z) = (1/N) * sum_j 1 / (z - lambda_j),

    is evaluated just below the real axis at z = lambda_i - i*eta, with a
    regularising width eta = N^{-1/2} shared by every eigenvalue (Bun,
    Bouchaud & Potters 2017, Eq. (4.9) and surrounding discussion: a single
    vanishing imaginary part of order 1/sqrt(N) smooths the discrete
    empirical spectrum into a continuous density without biasing the
    separated top ("spike") eigenvalues, which an eigenvalue-dependent width
    over-smooths). The cleaned eigenvalue is then the Ledoit-Peche oracle

        xi_i = lambda_i / | 1 - q + q * lambda_i * g_N(lambda_i - i*eta) |^2 ,

    where q = n / T is the ratio of the number of assets to the effective
    number of observations used to estimate the empirical correlation matrix.
    """
    n = len(eigvals)
    eta = 1.0 / np.sqrt(n)
    z = eigvals - 1j * eta
    # g_N(z_i) = (1/n) * sum_j 1 / (z_i - lambda_j), vectorised over i, j.
    g = np.mean(1.0 / (z[:, None] - eigvals[None, :]), axis=1)
    denom = 1.0 - q + q * eigvals * g
    xi = eigvals / np.abs(denom) ** 2
    return xi


def rie_correlation(returns: np.ndarray) -> np.ndarray:
    """Clean the empirical correlation matrix of ``returns`` with the RIE.

    Parameters
    ----------
    returns:
        T x n matrix of (already standardised, i.e. unit-variance) return
        observations used to build the empirical correlation matrix.

    Returns
    -------
    n x n RIE-cleaned correlation matrix.
    """
    T, n = returns.shape
    q = n / T
    corr = np.corrcoef(returns, rowvar=False)
    return rie_from_correlation(corr, q)


def rie_from_correlation(corr: np.ndarray, q: float) -> np.ndarray:
    """Apply the RIE nonlinear shrinkage directly to an empirical correlation
    matrix ``corr`` estimated with aspect ratio ``q = n / T_eff``.

    Keeping this entry point separate from :func:`rie_correlation` lets
    exp_2 apply the RIE to an EMA-estimated correlation matrix, whose
    effective number of observations is 1/eta' rather than a literal sample
    count.
    """
    n = corr.shape[0]
    eigvals, eigvecs = eigh(corr)  # ascending order, real symmetric
    eigvals = np.clip(eigvals, 1e-10, None)  # guard against round-off negatives
    xi = _finite_n_xi(eigvals, q)
    xi = np.clip(xi, 1e-8, None)
    # Trace-preserving renormalisation (Bun, Bouchaud & Potters 2017, Sec. 4.3):
    # the raw oracle eigenvalues do not exactly sum to n at finite N.
    xi *= n / xi.sum()
    cleaned = (eigvecs * xi) @ eigvecs.T
    cleaned = (cleaned + cleaned.T) / 2.0
    diag_sqrt = np.sqrt(np.diag(cleaned))
    cleaned = cleaned / np.outer(diag_sqrt, diag_sqrt)
    np.fill_diagonal(cleaned, 1.0)
    return cleaned
