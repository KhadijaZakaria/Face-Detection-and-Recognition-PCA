"""Integral images (summed-area tables).

Definition
----------
For an image ``I`` the integral image is

    II(y, x) = sum_{y' < y, x' < x} I(y', x')

We store it *zero-padded*: shape (H + 1, W + 1) with ``II[0, :] = II[:, 0] = 0``.
Thanks to the padding, the sum of any axis-aligned rectangle with top-left
corner (x, y), width w and height h needs exactly four look-ups and no
boundary checks:

    S(x, y, w, h) = II[y+h, x+w] - II[y, x+w] - II[y+h, x] + II[y, x]      (1)

That makes every rectangle sum O(1), independent of the rectangle's size,
which is what lets Viola-Jones evaluate thousands of Haar features per window.

The integral image is built with two cumulative sums (rows, then columns), an
O(HW) operation that NumPy runs in C.

Variance normalisation
----------------------
Viola-Jones normalise each 24x24 window to zero mean and unit variance so the
detector is insensitive to global illumination. With a second integral image of
the *squared* pixels, mean and variance of any window are also O(1):

    mu      = S(I)   / n
    sigma^2 = S(I^2) / n - mu^2,          n = w * h                         (2)

Because every Haar feature in this project has weights summing to zero (see
haar_features.py), subtracting the mean cancels inside the feature. The
normalised feature value is therefore just ``f_raw / sigma``, so we never
materialise a normalised copy of the window.

Precision: float64 is used for detection-time integral images. A 640x480 image
of 8-bit pixels has a squared sum up to about 2e10, and float32 would lose the
small differences in eq. (2).
"""
from __future__ import annotations

import numpy as np

# Variance floor in grey levels^2. A window whose standard deviation is below
# ~1 grey level is flat (blank wall, saturated sky): it cannot contain a face
# and dividing by its tiny sigma would only amplify noise.
MIN_STD = 1.0


def integral_image(image: np.ndarray, dtype=np.float64) -> np.ndarray:
    """Zero-padded integral image of a 2-D array, shape (H+1, W+1)."""
    img = np.asarray(image, dtype=dtype)
    if img.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {img.shape}")
    ii = np.zeros((img.shape[0] + 1, img.shape[1] + 1), dtype=dtype)
    np.cumsum(np.cumsum(img, axis=0), axis=1, out=ii[1:, 1:])
    return ii


def integral_images_batch(images: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Integral images of a stack (N, h, w) -> (N, h+1, w+1), in one vectorised pass."""
    imgs = np.asarray(images, dtype=dtype)
    if imgs.ndim != 3:
        raise ValueError(f"expected (N, h, w), got {imgs.shape}")
    n, h, w = imgs.shape
    ii = np.zeros((n, h + 1, w + 1), dtype=dtype)
    np.cumsum(np.cumsum(imgs, axis=1), axis=2, out=ii[:, 1:, 1:])
    return ii


def rect_sum(ii: np.ndarray, x: int, y: int, w: int, h: int):
    """Sum of the rectangle [y, y+h) x [x, x+w) using eq. (1). Works on (..., H+1, W+1)."""
    return (ii[..., y + h, x + w] - ii[..., y, x + w]
            - ii[..., y + h, x] + ii[..., y, x])


def normalize_patches(patches: np.ndarray, min_std: float = MIN_STD) -> np.ndarray:
    """Zero-mean / unit-variance normalisation of training patches (N, h, w).

    Used to build training samples. At detection time the same normalisation is
    applied implicitly via eq. (2), see ``sliding_window.py``. ``min_std`` matches
    the detection-time floor so training and detection see identical values.
    """
    p = np.asarray(patches, dtype=np.float32)
    mu = p.mean(axis=(1, 2), keepdims=True)
    sd = np.maximum(p.std(axis=(1, 2), keepdims=True), min_std)
    return (p - mu) / sd
