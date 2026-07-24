"""Tests: the shipped mahalanobis metric centers with a scalar grand mean, giving wrong distances."""
import numpy as np

from mahalanobis import correct, shipped
from consequence import center_distance, divergence_vs_mean_spread, equal_means_hide_it


def _ref(seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.normal(0, 1, 500), rng.normal(10, 1, 500)])


def test_correct_is_zero_at_center():
    ref = _ref()
    center = np.mean(ref, axis=0)[None, :]
    assert abs(correct(center, ref)[0]) < 1e-8


def test_shipped_is_nonzero_at_center():
    ref = _ref()
    center = np.mean(ref, axis=0)[None, :]
    assert shipped(center, ref)[0] > 1.0   # should be 0, is tens


def test_center_distance_diverges():
    c = center_distance()
    assert abs(c["correct"]) < 1e-8
    assert c["shipped"] > 10.0


def test_equal_feature_means_hide_the_bug():
    # when all feature means are equal, scalar grand mean == per-feature mean, so both agree
    e = equal_means_hide_it()
    assert abs(e["correct"] - e["shipped"]) < 1e-2
    assert abs(e["correct"]) < 1e-8


def test_error_grows_with_mean_spread():
    rows = divergence_vs_mean_spread()
    # gap 0 agrees; larger gaps diverge, monotonically in this sweep
    assert abs(rows[0]["shipped"] - rows[0]["correct"]) < 1e-2
    gaps = [abs(r["shipped"] - r["correct"]) for r in rows]
    assert gaps[-1] > gaps[0]
    assert gaps == sorted(gaps)


def test_correct_matches_definition():
    # cross-check correct() against an explicit quadratic form on a small example
    ref = _ref(3)
    mu = np.mean(ref, axis=0)
    inv = np.linalg.inv(np.cov(ref.T))
    x = np.array([1.5, 8.0])
    expected = float((x - mu) @ inv @ (x - mu))
    assert abs(correct(x[None, :], ref)[0] - expected) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
