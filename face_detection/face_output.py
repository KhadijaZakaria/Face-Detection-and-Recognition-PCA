"""Formatting detections for the rest of the pipeline (the Member 1 / 3 / 4 interface).

Member 1's preprocessing (cv_project_dataset_preprocessing.ipynb) turns a face
region into the vector Member 3's PCA consumes:

    gray crop -> resize 100x100 (INTER_AREA) -> equalizeHist -> float32 / 255

``extract_face`` applies exactly that transform to a detected box, so a crop
from this detector is drop-in compatible with ``data/processed/*.npz`` and
``train_mean_face.npy``. ``make_crop_fn`` returns a function with the
``crop_fn(gray) -> crop or None`` signature that Member 1's notebook already
accepts, so the OpenCV placeholder can be swapped out in one line.
"""
from __future__ import annotations

import cv2
import numpy as np

FACE_SIZE = (100, 100)   # (width, height), must match Member 1's IMG_SIZE


def clip_box(box, shape, square: bool = True):
    """Clip (x, y, w, h) to the image; optionally keep it square (Member 1's crops are square)."""
    H, W = shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    if square:
        s = min(max(w, h), W, H)
        cx, cy = x + w / 2.0, y + h / 2.0
        x, y, w, h = int(round(cx - s / 2)), int(round(cy - s / 2)), s, s
    x = min(max(x, 0), W - 1)
    y = min(max(y, 0), H - 1)
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return x, y, w, h


def extract_face(gray: np.ndarray, box, size=FACE_SIZE, equalize: bool = True,
                 as_float: bool = True) -> np.ndarray:
    """Crop + Member 1 normalisation. Returns (100, 100) float32 in [0,1] (or uint8)."""
    x, y, w, h = clip_box(box, gray.shape)
    face = cv2.resize(gray[y:y + h, x:x + w], size, interpolation=cv2.INTER_AREA)
    if equalize:
        face = cv2.equalizeHist(face)
    return face.astype(np.float32) / 255.0 if as_float else face


def extract_faces(gray: np.ndarray, faces, **kw) -> np.ndarray:
    """Stack of crops (k, 100, 100) for a list of Detection objects (k may be 0)."""
    if not faces:
        return np.empty((0, FACE_SIZE[1], FACE_SIZE[0]), np.float32)
    return np.stack([extract_face(gray, f.box, **kw) for f in faces])


def make_crop_fn(detector, params=None):
    """``crop_fn(gray) -> uint8 face crop or None``: drop-in for Member 1's ``haar_crop``.

    Picks the most confident face (Member 1 also keeps a single face per image)
    and returns the raw square crop; the notebook's ``preprocess_image`` then
    resizes / equalises it as before.
    """
    def crop_fn(gray):
        res = detector.detect(gray, params)
        if not res.faces:
            return None
        best = max(res.faces, key=lambda f: (f.neighbors, f.confidence))
        x, y, w, h = clip_box(best.box, gray.shape)
        return gray[y:y + h, x:x + w]
    return crop_fn
