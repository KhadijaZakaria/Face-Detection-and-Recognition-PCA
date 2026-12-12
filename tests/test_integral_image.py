import numpy as np

from face_detection.integral_image import (MIN_STD, integral_image, integral_images_batch,
                                           normalize_patches, rect_sum)


def test_integral_image_matches_bruteforce():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (13, 17)).astype(np.float64)
    ii = integral_image(img)
    assert ii.shape == (14, 18)
    assert np.all(ii[0] == 0) and np.all(ii[:, 0] == 0)
    for _ in range(200):
        x, y = rng.integers(0, 17), rng.integers(0, 13)
        w, h = rng.integers(1, 18 - x), rng.integers(1, 14 - y)
        assert np.isclose(rect_sum(ii, x, y, w, h), img[y:y + h, x:x + w].sum())


def test_batch_equals_single():
    rng = np.random.default_rng(1)
    imgs = rng.random((5, 24, 24)).astype(np.float32)
    b = integral_images_batch(imgs, dtype=np.float64)
    for i in range(5):
        assert np.allclose(b[i], integral_image(imgs[i]))


def test_normalize_patches_zero_mean_unit_std_and_floor():
    rng = np.random.default_rng(2)
    p = rng.integers(0, 256, (4, 24, 24)).astype(np.uint8)
    n = normalize_patches(p)
    assert np.allclose(n.mean((1, 2)), 0, atol=1e-5)
    assert np.allclose(n.std((1, 2)), 1, atol=1e-4)
    flat = np.full((1, 24, 24), 7, np.uint8)
    assert np.all(normalize_patches(flat) == 0)          # std floored at MIN_STD
    assert MIN_STD > 0
