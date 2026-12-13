"""NumPy implementation of Principal Component Analysis (Eigenfaces).

Mathematical formulation
------------------------
Given N training face images flattened to D-dimensional vectors x_i in R^D:

1. Mean face:
       mu = (1 / N) * sum_{i=1}^N x_i

2. Mean-centered data matrix A in R^{N x D}, whose i-th row is:
       phi_i = x_i - mu

3. Covariance matrix C in R^{D x D}:
       C = (1 / (N - 1)) * A^T A

   When D >> N (e.g. 100x100 = 10,000 pixels vs ~1,764 training images),
   forming C directly requires D^2 = 10^8 entries and O(D^3) eigendecomposition.
   Following Turk & Pentland (1991), we instead form the N x N surrogate matrix:
       L = (1 / (N - 1)) * A A^T

   If (lambda_i, v_i) is an eigenpair of L (L v_i = lambda_i v_i), multiplying on
   the left by A^T yields:
       (1 / (N - 1)) * (A^T A) (A^T v_i) = lambda_i (A^T v_i)
   so u_i = (A^T v_i) / ||A^T v_i||_2 is the unit-norm eigenvector (eigenface) of C
   with the exact same eigenvalue lambda_i.

4. Sorting & truncation:
   Eigenpairs are sorted in descending order of lambda_i, and the top K
   eigenfaces form the projection matrix U_K in R^{K x D}.

5. Projection & reconstruction:
       weights       = (X - mu) @ U_K^T        # shape (M, K)
       reconstructed = mu + weights @ U_K      # shape (M, D)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _as_flat_matrix(
    X: np.ndarray,
    dtype: np.dtype | type = np.float64,
    copy: bool = False,
) -> tuple[np.ndarray, tuple[int, int] | None]:
    """Validate and flatten (N, H, W) or (N, D) image arrays to (N, D)."""
    arr = np.asarray(X)
    if arr.ndim == 2:
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Expected non-empty 2D array, got shape {arr.shape}.")
        return arr.astype(dtype, copy=copy), None
    if arr.ndim == 3:
        n, h, w = arr.shape
        if n < 1 or h < 1 or w < 1:
            raise ValueError(f"Expected non-empty 3D image array, got shape {arr.shape}.")
        return arr.reshape(n, h * w).astype(dtype, copy=copy), (int(h), int(w))
    raise ValueError(f"Expected 2D (N, D) or 3D (N, H, W) array, got shape {arr.shape}.")


@dataclass
class EigenfacePCA:
    """Pure-NumPy PCA / Eigenfaces transformer.

    Computes the full valid eigenspectrum during ``fit`` (up to rank min(N-1, D))
    from training data only, and stores the top ``n_components`` (K) eigenfaces.
    All K-dimensional slices ``1 <= k <= max_components`` can be queried without
    re-running the eigendecomposition, which makes K-sweep experiments fast while
    strictly avoiding test/validation data leakage.
    """

    n_components: int | None = None
    eps: float = 1e-12

    mean_: np.ndarray | None = None
    eigenvalues_: np.ndarray | None = None
    eigenfaces_: np.ndarray | None = None
    total_variance_: float = 0.0
    explained_variance_ratio_: np.ndarray | None = None
    image_shape_: tuple[int, int] | None = None
    n_samples_: int = 0
    n_features_: int = 0

    def fit(self, X: np.ndarray) -> "EigenfacePCA":
        """Compute mean face, eigenvalues, and eigenfaces from training images only."""
        arr = np.asarray(X)
        use_f32 = arr.size > 2_000_000
        work_dtype = np.float32 if use_f32 else np.float64

        X_flat, inferred_shape = _as_flat_matrix(arr, dtype=work_dtype, copy=False)
        n_samples, n_features = X_flat.shape
        if n_samples < 2:
            raise ValueError("Need at least 2 training samples to compute covariance.")

        # Step 1: Compute the training mean face without duplicating the full matrix.
        mean = X_flat.mean(axis=0, dtype=np.float64)
        mean_w = mean.astype(work_dtype)

        # Step 2 & 3: Compute covariance eigendecomposition efficiently.
        # Choose between the N x N Turk-Pentland Gram matrix and direct D x D covariance.
        if n_samples <= n_features:
            # Compute L = (1 / (N - 1)) * A @ A^T in row blocks so we never duplicate (N, D).
            gram = np.empty((n_samples, n_samples), dtype=np.float64)
            block_n = 256
            for i0 in range(0, n_samples, block_n):
                i1 = min(i0 + block_n, n_samples)
                ai = X_flat[i0:i1] - mean_w
                gram[i0:i1, i0:i1] = (ai @ ai.T).astype(np.float64)
                for j0 in range(i1, n_samples, block_n):
                    j1 = min(j0 + block_n, n_samples)
                    aj = X_flat[j0:j1] - mean_w
                    blk = (ai @ aj.T).astype(np.float64)
                    gram[i0:i1, j0:j1] = blk
                    gram[j0:j1, i0:i1] = blk.T
            gram /= float(n_samples - 1)
            gram = 0.5 * (gram + gram.T)

            eigvals, eigvecs_small = np.linalg.eigh(gram)
            del gram

            # Sort descending by eigenvalue.
            order = np.argsort(eigvals)[::-1]
            eigvals = np.maximum(eigvals[order], 0.0)
            eigvecs_small = eigvecs_small[:, order]

            # Keep at most N - 1 components (centering removes 1 degree of freedom).
            max_rank = min(n_samples - 1, n_features)
            if self.n_components is not None:
                if self.n_components < 1 or self.n_components > max_rank:
                    raise ValueError(
                        f"n_components={self.n_components} must be in [1, {max_rank}]."
                    )
            eigvals = eigvals[:max_rank]
            eigvecs_small = eigvecs_small[:, :max_rank]

            valid_ev = eigvals > self.eps
            eigvals = eigvals[valid_ev]
            eigvecs_small = eigvecs_small[:, valid_ev]

            # Compute U = V^T @ A in column blocks to keep peak temporary RAM tiny.
            n_keep = len(eigvals)
            vt = eigvecs_small.T.astype(work_dtype)  # shape (R, N)
            eigenfaces = np.empty((n_keep, n_features), dtype=work_dtype)
            block_d = 512
            for c0 in range(0, n_features, block_d):
                c1 = min(c0 + block_d, n_features)
                a_blk = X_flat[:, c0:c1] - mean_w[c0:c1]
                eigenfaces[:, c0:c1] = vt @ a_blk

            norms = np.linalg.norm(eigenfaces, axis=1).astype(np.float64)
            valid_norm = norms > self.eps
            if not np.all(valid_norm):
                eigvals = eigvals[valid_norm]
                eigenfaces = eigenfaces[valid_norm]
                norms = norms[valid_norm]
            eigenfaces /= norms[:, None].astype(work_dtype)
        else:
            # D < N: direct D x D covariance C = (1 / (N - 1)) * A^T @ A is smaller.
            cov = np.zeros((n_features, n_features), dtype=np.float64)
            block_n = 256
            for i0 in range(0, n_samples, block_n):
                i1 = min(i0 + block_n, n_samples)
                ai = (X_flat[i0:i1] - mean_w).astype(np.float64)
                cov += ai.T @ ai
            cov /= float(n_samples - 1)
            total_var_direct = float(np.trace(cov))
            cov = 0.5 * (cov + cov.T)

            eigvals, eigvecs = np.linalg.eigh(cov)
            order = np.argsort(eigvals)[::-1]
            eigvals = np.maximum(eigvals[order], 0.0)
            eigvecs = eigvecs[:, order]

            valid = eigvals > self.eps
            eigvals = eigvals[valid]
            eigenfaces = eigvecs[:, valid].T.astype(work_dtype)  # shape (R, D)

        if len(eigvals) == 0:
            raise ValueError("All training images are identical; PCA variance is zero.")

        # Total variance equals trace(C) = sum of all eigenvalues.
        if n_samples <= n_features:
            total_var = float(np.sum(eigvals))
        else:
            total_var = max(total_var_direct, float(np.sum(eigvals)))

        self.mean_ = mean
        self.eigenvalues_ = eigvals
        self.eigenfaces_ = eigenfaces
        self.total_variance_ = total_var
        self.explained_variance_ratio_ = eigvals / total_var
        self.image_shape_ = inferred_shape
        self.n_samples_ = n_samples
        self.n_features_ = n_features

        if self.n_components is None:
            self.n_components = len(eigvals)
        elif self.n_components < 1 or self.n_components > len(eigvals):
            raise ValueError(
                f"n_components={self.n_components} must be in [1, {len(eigvals)}]."
            )

        return self

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.eigenfaces_ is None or self.eigenvalues_ is None:
            raise RuntimeError("EigenfacePCA is not fitted yet. Call fit() first.")

    @property
    def max_components(self) -> int:
        self._check_fitted()
        return int(len(self.eigenvalues_))

    @property
    def active_n_components(self) -> int:
        self._check_fitted()
        assert self.n_components is not None
        return int(min(self.n_components, len(self.eigenvalues_)))

    def components(self, n_components: int | None = None) -> np.ndarray:
        """Return top-K eigenfaces with shape (K, D)."""
        self._check_fitted()
        k = self.active_n_components if n_components is None else int(n_components)
        if k < 1 or k > self.max_components:
            raise ValueError(f"n_components={k} must be in [1, {self.max_components}].")
        assert self.eigenfaces_ is not None
        return self.eigenfaces_[:k]

    def set_n_components(self, n_components: int) -> "EigenfacePCA":
        """Update the active number of components K without recomputing PCA."""
        self._check_fitted()
        if n_components < 1 or n_components > self.max_components:
            raise ValueError(
                f"n_components={n_components} must be in [1, {self.max_components}]."
            )
        self.n_components = int(n_components)
        return self

    def center(self, X: np.ndarray) -> np.ndarray:
        """Flatten (if needed) and subtract the training mean face."""
        self._check_fitted()
        assert self.eigenfaces_ is not None and self.mean_ is not None
        work_dtype = self.eigenfaces_.dtype
        X_flat, _ = _as_flat_matrix(X, dtype=work_dtype, copy=True)
        if X_flat.shape[1] != self.n_features_:
            raise ValueError(
                f"Expected {self.n_features_} features per image, got {X_flat.shape[1]}."
            )
        X_flat -= self.mean_.astype(work_dtype)
        return X_flat

    def transform(self, X: np.ndarray, n_components: int | None = None) -> np.ndarray:
        """Project images onto the top K eigenfaces: W = (X - mu) @ U_K^T."""
        self._check_fitted()
        assert self.eigenfaces_ is not None and self.mean_ is not None
        work_dtype = self.eigenfaces_.dtype
        X_flat, _ = _as_flat_matrix(X, dtype=work_dtype, copy=False)
        if X_flat.shape[1] != self.n_features_:
            raise ValueError(
                f"Expected {self.n_features_} features per image, got {X_flat.shape[1]}."
            )
        basis = self.components(n_components)
        n = len(X_flat)
        if n <= 256:
            centered = X_flat - self.mean_.astype(work_dtype)
            return (centered @ basis.T).astype(np.float64)

        mean_w = self.mean_.astype(work_dtype)
        out = np.empty((n, len(basis)), dtype=np.float64)
        for i0 in range(0, n, 256):
            i1 = min(i0 + 256, n)
            out[i0:i1] = (X_flat[i0:i1] - mean_w) @ basis.T
        return out

    def inverse_transform(
        self,
        weights: np.ndarray,
        as_images: bool = False,
    ) -> np.ndarray:
        """Reconstruct images from K-dimensional PCA weights: X_hat = mu + W @ U_K."""
        self._check_fitted()
        assert self.eigenfaces_ is not None and self.mean_ is not None
        work_dtype = self.eigenfaces_.dtype
        w = np.asarray(weights, dtype=work_dtype)
        if w.ndim == 1:
            w = w[None, :]
        k = w.shape[1]
        basis = self.components(k)
        recon = self.mean_.astype(work_dtype) + (w @ basis)
        if as_images:
            if self.image_shape_ is None:
                raise ValueError("image_shape_ is unknown; fit was called on 2D vectors.")
            h, width = self.image_shape_
            return recon.reshape(len(recon), h, width)
        return recon

    def reconstruct(
        self,
        X: np.ndarray,
        n_components: int | None = None,
        as_images: bool = False,
    ) -> np.ndarray:
        """Project X into K-D eigenface space and reconstruct back to pixel space."""
        weights = self.transform(X, n_components=n_components)
        return self.inverse_transform(weights, as_images=as_images)

    def reconstruction_error(
        self,
        X: np.ndarray,
        n_components: int | None = None,
    ) -> np.ndarray:
        """Per-sample L2 distance from face space (DFFS): ||(x - mu) - (x_hat - mu)||_2."""
        assert self.eigenfaces_ is not None
        X_flat, _ = _as_flat_matrix(X, dtype=self.eigenfaces_.dtype, copy=False)
        recon = self.reconstruct(X_flat, n_components=n_components, as_images=False)
        return np.linalg.norm(X_flat - recon, axis=1)

    def mean_face_image(self) -> np.ndarray:
        """Return the training mean face reshaped to (H, W) (or 1D if unshaped)."""
        self._check_fitted()
        assert self.mean_ is not None
        if self.image_shape_ is None:
            return self.mean_.copy()
        return self.mean_.reshape(self.image_shape_)

    def eigenface_images(self, n_components: int | None = None) -> np.ndarray:
        """Return top-K eigenfaces reshaped to (K, H, W)."""
        basis = self.components(n_components)
        if self.image_shape_ is None:
            raise ValueError("image_shape_ is unknown; fit was called on 2D vectors.")
        return basis.reshape(len(basis), *self.image_shape_)

    def cumulative_variance_ratio(self, n_components: int | None = None) -> np.ndarray:
        """Cumulative fraction of training variance captured by 1..K eigenfaces."""
        self._check_fitted()
        assert self.explained_variance_ratio_ is not None
        k = self.active_n_components if n_components is None else int(n_components)
        if k < 1 or k > self.max_components:
            raise ValueError(f"n_components={k} must be in [1, {self.max_components}].")
        return np.cumsum(self.explained_variance_ratio_[:k])

    def save(self, path: str | Path) -> Path:
        """Persist fitted PCA parameters to a compressed ``.npz`` archive."""
        self._check_fitted()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        shape_arr = (
            np.array(self.image_shape_, dtype=np.int64)
            if self.image_shape_ is not None
            else np.array([-1, -1], dtype=np.int64)
        )
        np.savez_compressed(
            out,
            mean=self.mean_,
            eigenvalues=self.eigenvalues_,
            eigenfaces=self.eigenfaces_,
            explained_variance_ratio=self.explained_variance_ratio_,
            total_variance=np.array([self.total_variance_], dtype=np.float64),
            n_components=np.array([self.active_n_components], dtype=np.int64),
            n_samples=np.array([self.n_samples_], dtype=np.int64),
            n_features=np.array([self.n_features_], dtype=np.int64),
            image_shape=shape_arr,
            eps=np.array([self.eps], dtype=np.float64),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "EigenfacePCA":
        """Load fitted PCA parameters from a ``.npz`` archive without retraining."""
        with np.load(Path(path), allow_pickle=False) as d:
            shape_arr = d["image_shape"]
            image_shape = (
                (int(shape_arr[0]), int(shape_arr[1]))
                if int(shape_arr[0]) > 0 and int(shape_arr[1]) > 0
                else None
            )
            obj = cls(
                n_components=int(d["n_components"][0]),
                eps=float(d["eps"][0]),
            )
            obj.mean_ = np.array(d["mean"], dtype=np.float64)
            obj.eigenvalues_ = np.array(d["eigenvalues"], dtype=np.float64)
            obj.eigenfaces_ = np.array(d["eigenfaces"])
            obj.explained_variance_ratio_ = np.array(
                d["explained_variance_ratio"], dtype=np.float64
            )
            obj.total_variance_ = float(d["total_variance"][0])
            obj.n_samples_ = int(d["n_samples"][0])
            obj.n_features_ = int(d["n_features"][0])
            obj.image_shape_ = image_shape
        return obj
