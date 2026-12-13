"""Unit tests for pure-NumPy PCA / Eigenfaces mathematics."""
from __future__ import annotations

import numpy as np
import pytest

from recognition.pca import EigenfacePCA


def test_turk_pentland_matches_direct_covariance():
    rng = np.random.default_rng(7)
    # High-dimensional regime: N=12 < D=64 (8x8 images)
    X = rng.uniform(0.0, 1.0, size=(12, 8, 8)).astype(np.float32)

    pca = EigenfacePCA(n_components=8).fit(X)
    assert pca.image_shape_ == (8, 8)
    assert pca.n_samples_ == 12
    assert pca.n_features_ == 64
    assert pca.max_components <= 11

    # Direct D x D covariance reference
    Xf = X.reshape(12, 64).astype(np.float64)
    mean_ref = Xf.mean(axis=0)
    centered = Xf - mean_ref
    cov_ref = (centered.T @ centered) / 11.0
    eigvals_ref, eigvecs_ref = np.linalg.eigh(cov_ref)
    order = np.argsort(eigvals_ref)[::-1]
    eigvals_ref = eigvals_ref[order][: pca.max_components]

    np.testing.assert_allclose(pca.mean_, mean_ref, atol=1e-6)
    np.testing.assert_allclose(pca.eigenvalues_, eigvals_ref, rtol=1e-6, atol=1e-8)

    # Eigenfaces must be orthonormal: U @ U^T == I
    U = pca.components()
    np.testing.assert_allclose(U @ U.T, np.eye(8), atol=1e-10)

    # Check subspace consistency against direct eigendecomposition
    U_ref = eigvecs_ref[:, order[:8]].T
    # Each eigenface aligns (up to +/- sign) with reference eigenvector
    dots = np.abs(np.sum(U * U_ref, axis=1))
    assert np.all(dots > 0.9999)


def test_descending_eigenvalues_and_monotonic_reconstruction():
    rng = np.random.default_rng(123)
    # Low-rank structured images + small noise
    base = rng.normal(size=(4, 100))
    coeffs = rng.normal(size=(15, 4))
    X = (coeffs @ base + 0.02 * rng.normal(size=(15, 100))).reshape(15, 10, 10)

    pca = EigenfacePCA().fit(X)
    assert np.all(np.diff(pca.eigenvalues_) <= 1e-12)

    errs = [pca.reconstruction_error(X, n_components=k).mean() for k in (1, 2, 4, 8, pca.max_components)]
    for a, b in zip(errs, errs[1:]):
        assert b <= a + 1e-10
    assert errs[-1] < 1e-10


def test_low_dimensional_branch_when_n_gt_d():
    rng = np.random.default_rng(99)
    X = rng.normal(size=(60, 10))  # N=60 > D=10
    pca = EigenfacePCA(n_components=5).fit(X)
    assert pca.image_shape_ is None
    assert pca.max_components == 10
    U = pca.components(5)
    np.testing.assert_allclose(U @ U.T, np.eye(5), atol=1e-10)


def test_pca_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(11)
    X = rng.uniform(size=(10, 6, 6)).astype(np.float32)
    pca = EigenfacePCA(n_components=4).fit(X)
    path = pca.save(tmp_path / "pca.npz")
    loaded = EigenfacePCA.load(path)

    assert loaded.active_n_components == 4
    assert loaded.image_shape_ == (6, 6)
    np.testing.assert_allclose(loaded.transform(X), pca.transform(X), atol=1e-12)
    np.testing.assert_allclose(loaded.reconstruct(X, as_images=True), pca.reconstruct(X, as_images=True), atol=1e-12)


def test_pca_validation_errors():
    pca = EigenfacePCA()
    with pytest.raises(RuntimeError):
        pca.transform(np.zeros((2, 4, 4)))

    with pytest.raises(ValueError):
        EigenfacePCA().fit(np.zeros((1, 4, 4)))

    with pytest.raises(ValueError):
        EigenfacePCA().fit(np.ones((5, 4, 4)))
