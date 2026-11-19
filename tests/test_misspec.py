import numpy as np

from exosbi.diagnostics import misspec as M


def test_mmd_is_zero_for_normal_and_positive_otherwise():
    rng = np.random.default_rng(0)
    null = np.asarray(M.mmd2_to_normal(rng.normal(size=(2000, 40))))
    assert abs(null.mean()) < 4 * null.std() / np.sqrt(len(null))
    wide = np.asarray(M.mmd2_to_normal(2 * rng.normal(size=(500, 40))))
    heavy = np.asarray(M.mmd2_to_normal(rng.standard_t(2, size=(500, 40)) * 0.6))
    assert M.auc(null, wide) > 0.95
    assert M.auc(null, heavy) > 0.5


def test_auc_known_values():
    assert M.auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 1.0
    rng = np.random.default_rng(1)
    assert abs(M.auc(rng.normal(size=4000), rng.normal(size=4000)) - 0.5) < 0.02
    # normals one sigma apart: Phi(1 / sqrt 2)
    assert abs(M.auc(rng.normal(size=8000), 1 + rng.normal(size=8000)) - 0.760) < 0.02


def test_distances_grow_away_from_the_reference():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(4000, 8))
    near, far = rng.normal(size=(200, 8)), 3 + rng.normal(size=(200, 8))
    fit = M.mahalanobis_fit(ref)
    assert M.auc(M.mahalanobis(near, fit), M.mahalanobis(far, fit)) > 0.99
    knn = M.knn_distance(near, ref, device="cpu"), M.knn_distance(far, ref, device="cpu")
    assert M.auc(*knn) > 0.99
