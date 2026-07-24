"""What the scalar centering does, and why the shipped doctest never catches it.

Because the covariance is per-feature but the centering is a single scalar, the shipped metric
returns a nonzero distance for a point that sits exactly at the distribution center, where the true
Mahalanobis distance is zero. The error vanishes only when every feature has the same mean, so the
scalar grand mean happens to equal the per-feature mean vector. The metric's shipped doctest uses a
symmetric input whose feature means are all equal, which is exactly the case that hides the bug.
"""
from __future__ import annotations

import numpy as np

from mahalanobis import correct, shipped


def center_distance(seed: int = 0) -> dict:
    """Distance the two versions assign to a point at the distribution center."""
    rng = np.random.default_rng(seed)
    ref = np.column_stack([rng.normal(0, 1, 500), rng.normal(10, 1, 500)])
    center = np.mean(ref, axis=0)[None, :]
    return {"correct": correct(center, ref)[0], "shipped": shipped(center, ref)[0]}


def divergence_vs_mean_spread(seed: int = 0) -> list:
    """As the per-feature means spread apart, the shipped metric drifts from the correct one."""
    rng = np.random.default_rng(seed)
    rows = []
    for gap in (0.0, 1.0, 5.0, 10.0):
        ref = np.column_stack([rng.normal(0, 1, 500), rng.normal(gap, 1, 500)])
        center = np.mean(ref, axis=0)[None, :]
        rows.append({"feature_mean_gap": gap,
                     "correct": correct(center, ref)[0],
                     "shipped": shipped(center, ref)[0]})
    return rows


def equal_means_hide_it(seed: int = 1) -> dict:
    """When all feature means are equal, the scalar grand mean matches, so both agree."""
    rng = np.random.default_rng(seed)
    ref = np.column_stack([rng.normal(3, 1, 500), rng.normal(3, 1, 500)])  # equal means
    center = np.mean(ref, axis=0)[None, :]
    return {"correct": correct(center, ref)[0], "shipped": shipped(center, ref)[0]}


if __name__ == "__main__":
    c = center_distance()
    print(f"point at the distribution center: correct D^2 = {c['correct']:.4f}, "
          f"shipped D^2 = {c['shipped']:.4f}")
    print("\ndistance at the center as the two feature means spread apart:")
    for r in divergence_vs_mean_spread():
        print(f"  feature-mean gap {r['feature_mean_gap']:>4}: correct {r['correct']:.4f}, "
              f"shipped {r['shipped']:.4f}")
    e = equal_means_hide_it()
    print(f"\nequal feature means (the doctest's case): correct {e['correct']:.4f}, "
          f"shipped {e['shipped']:.4f}  (agree, so the bug stays hidden)")
