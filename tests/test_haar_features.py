import numpy as np

from face_detection.haar_features import (FEATURE_TYPES, build_feature_set, compute_feature_matrix,
                                          enumerate_specs, feature_values, generate_features)
from face_detection.integral_image import integral_images_batch, normalize_patches


def explicit_value(fs, i, img):
    """Feature value from its rectangles, summing pixels directly (no integral image)."""
    return sum(wt * img[y:y + h, x:x + w].sum() for x, y, w, h, wt in fs.rectangles(i))


def test_full_feature_count_matches_paper():
    # Viola & Jones: 162,336 features for a 24x24 window with these 5 types
    assert sum(1 for _ in enumerate_specs(24)) == 162_336


def test_corner_encoding_equals_rectangle_sums():
    rng = np.random.default_rng(0)
    fs = generate_features(24, position_step=3, size_step=2)
    img = rng.integers(0, 256, (24, 24)).astype(np.float64)
    ii = integral_images_batch(img[None], dtype=np.float64).reshape(1, -1)
    vals = compute_feature_matrix(ii.astype(np.float32), fs)[:, 0]
    idx = rng.choice(len(fs), 300, replace=False)
    for i in idx:
        assert np.isclose(vals[i], explicit_value(fs, i, img), rtol=1e-4, atol=1e-2)


def test_corner_counts():
    for t, n in [("edge_h", 6), ("edge_v", 6), ("line_h", 8), ("line_v", 8), ("diag", 9)]:
        cw, ch, _ = FEATURE_TYPES[t]
        fs = build_feature_set([(t, 2, 3, cw * 2, ch * 3)])
        assert (fs.coeff[0] != 0).sum() == n


def test_features_are_zero_sum_hence_illumination_invariant():
    """f(a*I + b) = a*f(I): adding a constant does not change any feature."""
    rng = np.random.default_rng(1)
    fs = generate_features(24, position_step=4, size_step=3)
    img = rng.random((24, 24))
    ii1 = integral_images_batch((img)[None], np.float64).reshape(1, -1)
    ii2 = integral_images_batch((3 * img + 50)[None], np.float64).reshape(1, -1)
    v1 = feature_values(ii1, fs, np.arange(len(fs)))[:, 0]
    v2 = feature_values(ii2, fs, np.arange(len(fs)))[:, 0]
    assert np.allclose(v2, 3 * v1, atol=1e-6)


def test_feature_values_on_normalised_patch_equal_raw_over_std():
    rng = np.random.default_rng(2)
    fs = generate_features(24, position_step=5, size_step=3)
    p = rng.integers(0, 256, (1, 24, 24)).astype(np.float64)
    raw = feature_values(integral_images_batch(p, np.float64).reshape(1, -1), fs, np.arange(len(fs)))[:, 0]
    nrm = feature_values(integral_images_batch(normalize_patches(p), np.float64).reshape(1, -1),
                         fs, np.arange(len(fs)))[:, 0]
    assert np.allclose(nrm, raw / p.std(), rtol=1e-3, atol=1e-3)
