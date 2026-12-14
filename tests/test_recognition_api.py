"""Tests for EigenfaceRecognizer, preprocessing parity, and FaceDetector integration."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from face_detection import FaceDetector, read_image, to_recognition_format
from recognition import (
    EigenfaceRecognizer,
    preprocess_face,
    recognize_detected_faces,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_dataset(seed: int = 0):
    rng = np.random.default_rng(seed)
    # 4 distinct subject prototypes in (20, 20)
    prototypes = rng.uniform(0.1, 0.9, size=(4, 20, 20)).astype(np.float32)
    X_train, y_train, X_test, y_test = [], [], [], []
    for sid, proto in enumerate(prototypes, start=1):
        for _ in range(5):
            X_train.append(np.clip(proto + rng.normal(0, 0.03, size=(20, 20)), 0, 1).astype(np.float32))
            y_train.append(sid)
        for _ in range(2):
            X_test.append(np.clip(proto + rng.normal(0, 0.03, size=(20, 20)), 0, 1).astype(np.float32))
            y_test.append(sid)
    return np.stack(X_train), np.array(y_train), np.stack(X_test), np.array(y_test)


def test_preprocess_face_matches_face_detection_module():
    rng = np.random.default_rng(5)
    raw_bgr = rng.integers(0, 256, size=(140, 140, 3), dtype=np.uint8)
    a = preprocess_face(raw_bgr)
    b = to_recognition_format(raw_bgr)
    assert a.shape == (100, 100) and a.dtype == np.float32
    assert 0.0 <= float(a.min()) and float(a.max()) <= 1.0
    np.testing.assert_array_equal(a, b)


def test_recognizer_distances_and_predictions():
    X_tr, y_tr, X_te, y_te = _make_synthetic_dataset()
    rec = EigenfaceRecognizer(n_components=6, metric="euclidean").fit(X_tr, y_tr)

    preds = rec.predict_batch(X_te, include_reconstruction_error=True)
    assert len(preds) == len(X_te)
    assert all(p.identity == int(t) for p, t in zip(preds, y_te))
    assert all(0.0 < p.similarity <= 1.0 for p in preds)
    assert all(p.reconstruction_error is not None for p in preds)

    # Verify Euclidean distance calculation against explicit vector norm
    q_w = rec.project(X_te[:1])
    g_w = rec.train_projections_[:, :6]
    expected_dists = np.linalg.norm(g_w - q_w, axis=1)
    got_dists = rec.distances(X_te[:1])[0]
    np.testing.assert_allclose(got_dists, expected_dists, atol=1e-10)

    # Single-face helper matches batch[0]
    p_one = rec.predict_one(X_te[0])
    assert p_one.identity == preds[0].identity
    assert np.isclose(p_one.distance, preds[0].distance)


def test_unknown_rejection_threshold_and_save_load(tmp_path):
    X_tr, y_tr, X_te, _ = _make_synthetic_dataset(seed=2)
    rec = EigenfaceRecognizer(n_components=5, metric="euclidean", threshold=0.25).fit(X_tr, y_tr)

    # Out-of-distribution image should exceed small threshold and return -1 / is_known=False
    impostor = np.zeros((20, 20), dtype=np.float32)
    pred_imp = rec.predict_one(impostor)
    assert not pred_imp.is_known
    assert pred_imp.identity == -1

    model_path = rec.save(tmp_path / "rec_model.npz")
    loaded = EigenfaceRecognizer.load(model_path)
    assert loaded.active_n_components == 5
    assert loaded.threshold == pytest.approx(0.25)

    p_orig = rec.predict_batch(X_te)
    p_load = loaded.predict_batch(X_te)
    assert [p.to_dict() for p in p_orig] == [p.to_dict() for p in p_load]

    # Dynamic K switching works even after loading
    loaded.set_n_components(3)
    assert loaded.active_n_components == 3


def test_cosine_and_mahalanobis_metrics():
    X_tr, y_tr, X_te, y_te = _make_synthetic_dataset(seed=3)
    for metric in ("cosine", "mahalanobis"):
        rec = EigenfaceRecognizer(n_components=4, metric=metric).fit(X_tr, y_tr)
        preds = rec.predict_batch(X_te)
        assert all(p.identity == int(t) for p, t in zip(preds, y_te))
        assert all(0.0 <= p.similarity <= 1.0 for p in preds)


@pytest.mark.skipif(not (ROOT / "data/raw/1-05.jpg").is_file(), reason="FEI sample 1-05.jpg not present")
def test_pipeline_integration_with_face_detector():
    detector = FaceDetector()
    img = read_image(ROOT / "data/raw/1-05.jpg")
    det_res = detector.detect(img)
    assert len(det_res.faces) >= 1

    # Train lightweight recognizer on two crops so pipeline integration is exercised end-to-end
    crop = detector.crop(img, det_res.faces[0])
    proc = preprocess_face(crop)
    other = np.clip(1.0 - proc, 0.0, 1.0).astype(np.float32)
    X_tr = np.stack([proc, np.clip(proc + 0.01, 0, 1), other, np.clip(other - 0.01, 0, 1)])
    y_tr = np.array([1, 1, 99, 99])

    rec = EigenfaceRecognizer(n_components=2).fit(X_tr, y_tr)
    results = recognize_detected_faces(img, detector, rec)
    assert len(results) == len(det_res.faces)
    assert results[0].prediction.identity == 1
    assert results[0].preprocessed_face.shape == (100, 100)
