"""The detector's output format must equal Member 1's preprocessing exactly."""
import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from face_detection.face_output import extract_face

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data/detection/annotations/fei_raw_boxes.csv").exists(), reason="no annotations")
def test_extract_face_reproduces_member1_crops():
    rows = [r for r in csv.DictReader(open(ROOT / "data/detection/annotations/fei_raw_boxes.csv")) if r["has_box"] == "1"]
    npz = {s: np.load(ROOT / f"data/processed/{s}.npz", allow_pickle=True) for s in ("train", "val", "test")}
    checked = 0
    for r in rows[:15]:
        if r["split"] not in npz:
            continue
        d = npz[r["split"]]
        names = [str(p).replace("\\", "/").split("/")[-1] for p in d["paths"]]
        i = names.index(r["file"])
        gray = cv2.imread(str(ROOT / "data/raw" / r["file"]), cv2.IMREAD_GRAYSCALE)
        crop = extract_face(gray, (int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])))
        assert crop.shape == (100, 100) and crop.dtype == np.float32
        assert np.abs(crop - d["X"][i]).max() < 1e-6
        checked += 1
    assert checked >= 5


@pytest.mark.skipif(not (ROOT / "models/detection/viola_jones_fei.json").exists(), reason="no trained model")
def test_crop_fn_drop_in_for_member1_notebook():
    from face_detection import FaceDetector, make_crop_fn
    crop_fn = make_crop_fn(FaceDetector.load())
    gray = cv2.imread(str(ROOT / "data/raw/104-11.jpg"), cv2.IMREAD_GRAYSCALE)
    crop = crop_fn(gray)
    assert crop is not None and crop.dtype == np.uint8 and crop.shape[0] == crop.shape[1] > 100
    assert crop_fn(np.full((300, 300), 200, np.uint8)) is None      # blank image -> no face
