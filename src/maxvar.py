"""Maximum Variance (MaxVar) correlation-cleaning estimator.

Custom implementation of Section 2 of "Cleaning correlation matrices with
external information: a review and the Maximum Variance estimator". No
existing Python library implements this estimator (Context7 search found no
equivalent), so it is coded from the paper's four steps and Proposition 1.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def _group_leading_eigenvector(corr: np.ndarray, group_index: np.ndarray) -> np.ndarray:
    """Step 1 (Eq. (1)): leading eigenvector of C restricted to one group,
    completed by zeros outside the group, with unit norm."""
    n = corr.shape[0]
    sub = corr[np.ix_(group_index, group_index)]
    eigvals, eigvecs = eigh(sub)
    leading = eigvecs[:, np.argmax(eigvals)]
    # Fix the sign so the portfolio has a non-negative average weight; the
    # sign is otherwise arbitrary since only p_k p_k^T enters F.
    if leading.sum() < 0:
        leading = -leading
    p_k = np.zeros(n)
    p_k[group_index] = leading / np.linalg.norm(leading)
    return p_k


def maxvar_correlation(
    corr: np.ndarray,
    groups: list[np.ndarray],
) -> np.ndarray:
    """Clean an empirical correlation matrix with the MaxVar estimator.

    Parameters
    ----------
    corr:
        n x n empirical correlation matrix (symmetric, unit diagonal).
    groups:
        List of K arrays of integer asset indices (0-based), one per group
        G_k. Groups are assumed linearly independent (Section 2.1); for
        disjoint groups this always holds.

    Returns
    -------
    F_hat:
        n x n MaxVar-cleaned correlation matrix (Eq. (7)).
    """
    n = corr.shape[0]
    k = len(groups)
    assert n > k, "need more assets than groups (Eq. (5): delta divides by n-K)"

    # Step 1: maximum-variance portfolio of each group (Eq. (1)).
    P = np.column_stack([_group_leading_eigenvector(corr, g) for g in groups])  # n x K

    # Step 2: constrained eigenvectors via the generalised eigenvalue problem
    # H a = mu G a, solved by diagonalising G^{-1/2} H G^{-1/2} (Eq. (2)-(4)).
    G = P.T @ P
    H = P.T @ corr @ P
    g_eigvals, g_eigvecs = eigh(G)
    assert np.all(g_eigvals > 1e-10), "groups must be linearly independent (G singular)"
    G_inv_sqrt = g_eigvecs @ np.diag(1.0 / np.sqrt(g_eigvals)) @ g_eigvecs.T
    M_matrix = G_inv_sqrt @ H @ G_inv_sqrt
    mu, omega = eigh(M_matrix)  # ascending order
    mu = mu[::-1]
    omega = omega[:, ::-1]
    Z = P @ G_inv_sqrt @ omega  # Eq. (4): constrained eigenvectors, Z^T Z = I_K

    # Step 3: completion with a trace-preserving residual variance (Eq. (5)).
    delta = (n - mu.sum()) / (n - k)
    assert delta >= -1e-10, "Proposition 1(ii): delta = Tr(QCQ)/(n-K) >= 0"
    delta = max(delta, 0.0)
    ZMZt = Z @ np.diag(mu) @ Z.T
    ZZt = Z @ Z.T
    F = ZMZt + delta * (np.eye(n) - ZZt)

    # Step 4: normalisation to a correlation matrix (Eq. (7)).
    diag_sqrt = np.sqrt(np.diag(F))
    F_hat = F / np.outer(diag_sqrt, diag_sqrt)
    F_hat = (F_hat + F_hat.T) / 2.0  # enforce exact symmetry against round-off
    np.fill_diagonal(F_hat, 1.0)
    return F_hat


def disjoint_groups_from_slices(slices: dict) -> list[np.ndarray]:
    """Build disjoint group index arrays from a dict of Python slices."""
    groups = []
    for sl in slices.values():
        groups.append(np.arange(sl.start, sl.stop))
    return groups
