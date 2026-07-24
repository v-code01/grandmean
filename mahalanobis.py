"""The metric as shipped versus the Mahalanobis distance it documents.

The Mahalanobis distance of a point x from a distribution with per-feature mean vector mu and
covariance C is

    D^2(x) = (x - mu)^T C^-1 (x - mu).

The shipped metric inverts the per-feature covariance `np.cov(reference_distribution.T)` but centers
with `np.mean(reference_distribution)`, which has no axis argument and so returns the scalar mean of
every element. Subtracting a single scalar from every feature is not the per-feature centering the
quadratic form needs, and the two terms end up on incompatible bases. This module implements both
the shipped centering and the correct one so the outputs can be compared.
"""
from __future__ import annotations

import numpy as np


def _mahalanobis(X, center, inv_cov):
    diff = X - center
    return (np.dot(diff, inv_cov) * diff).sum(axis=1)


def shipped(X, reference_distribution):
    """The shipped metric: scalar grand-mean centering, per-feature covariance."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    ref = np.asarray(reference_distribution, dtype=float)
    x_minus_mu = X - np.mean(ref)                    # scalar grand mean, as shipped
    inv_cov = np.linalg.inv(np.cov(ref.T))
    return (np.dot(x_minus_mu, inv_cov) * x_minus_mu).sum(axis=1)


def correct(X, reference_distribution):
    """The Mahalanobis distance: per-feature mean centering, per-feature covariance."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    ref = np.asarray(reference_distribution, dtype=float)
    mu = np.mean(ref, axis=0)                         # per-feature mean vector
    inv_cov = np.linalg.inv(np.cov(ref.T))
    return _mahalanobis(X, mu, inv_cov)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    ref = np.column_stack([rng.normal(0, 1, 500), rng.normal(10, 1, 500)])
    center = np.mean(ref, axis=0)[None, :]           # a point at the distribution center
    print(f"per-feature mean = {np.mean(ref, axis=0).round(3)}, scalar grand mean = {np.mean(ref):.3f}")
    print(f"query at the distribution center:")
    print(f"  correct Mahalanobis D^2 = {correct(center, ref)[0]:.4f}  (0 at the center)")
    print(f"  shipped metric      D^2 = {shipped(center, ref)[0]:.4f}  (should be 0)")
