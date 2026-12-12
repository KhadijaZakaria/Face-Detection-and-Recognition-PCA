"""Public detection API: ``FaceDetector``.

    from face_detection import FaceDetector
    det = FaceDetector.load()                      # models/detection/viola_jones_fei.json
    result = det.detect(bgr_or_gray_image)
    for face in result.faces:
        print(face.box, face.confidence)

The detector is pure NumPy (integral images, Haar features, cascade, NMS).
OpenCV is used only to read and resize images.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .cascade import Cascade
from .nms import non_max_suppression
from .sliding_window import compile_cascade, detect_multiscale

from project_paths import DETECTOR_MODEL as DEFAULT_MODEL  # noqa: E402   # models/detection/viola_jones_fei.json


@dataclass
class DetectionParams:
    """Detection-time knobs (all exposed in the desktop app).

    scale_factor   pyramid ratio r between consecutive scales (1.1 fine ... 1.5 coarse)
    step           window stride in pixels *of each pyramid level*
    min_size       smallest face side searched, in pixels of the input image
    max_size       largest face side searched (None = image size)
    min_neighbors  raw detections a cluster needs besides its best box (voting)
    iou_threshold  overlap above which two raw detections are the same face
    max_width      images wider than this are downscaled first (speed); boxes are
                   reported in the original image's coordinates

    Defaults = the setting selected on validation subjects by
    scripts/evaluate_detector.py (``selected_params`` in its evaluation.json); after retraining
    under a new split, re-check them. Lower ``min_neighbors`` (1-3) trades a little precision
    for recall; ``test_curve_min_neighbors`` in the same file is the ROC-style curve.
    """
    scale_factor: float = 1.2
    step: int = 1
    min_size: int = 40
    max_size: int | None = None
    min_neighbors: int = 8
    iou_threshold: float = 0.3
    max_width: int | None = 800


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    confidence: float     # mean normalised cascade margin of the cluster, in (0, 1]
    neighbors: int        # raw windows merged into this detection (minus one)

    @property
    def box(self):
        return (self.x, self.y, self.w, self.h)

    def to_dict(self):
        return asdict(self)


@dataclass
class DetectionResult:
    faces: list
    image_shape: tuple
    time_ms: float
    n_levels: int
    n_raw: int                                   # windows accepted before grouping
    stage_counts: list = field(default_factory=list)   # [tested, variance-ok, after stage 1..K]
    params: dict = field(default_factory=dict)
    raw_boxes: list = field(default_factory=list)       # (x, y, w, h) before grouping, if requested

    def to_dict(self):
        d = asdict(self)
        d["faces"] = [f.to_dict() for f in self.faces]
        return d


def to_gray(image: np.ndarray) -> np.ndarray:
    """uint8 grayscale from a gray, BGR or BGRA array (float input in [0,1] is accepted)."""
    img = np.asarray(image)
    if img.dtype != np.uint8:
        if img.size and float(np.nanmax(img)) <= 1.0:
            img = img * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"unsupported image shape {img.shape}")


class FaceDetector:
    def __init__(self, cascade: Cascade, params: DetectionParams | None = None):
        if len(cascade) == 0:
            raise ValueError("cascade has no stages")
        self.cascade = cascade
        self.params = params or DetectionParams()
        self._stages = compile_cascade(cascade)

    @classmethod
    def load(cls, path=DEFAULT_MODEL, params: DetectionParams | None = None) -> "FaceDetector":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"model file not found: {path} (train one with scripts/train_detector.py)")
        return cls(Cascade.load(path), params)

    def detect(self, image: np.ndarray, params: DetectionParams | None = None,
               return_raw: bool = False) -> DetectionResult:
        p = params or self.params
        gray = to_gray(image)
        if gray.size == 0 or min(gray.shape) < self.cascade.window:
            raise ValueError(f"image too small ({gray.shape[1]}x{gray.shape[0]}); "
                             f"need at least {self.cascade.window}x{self.cascade.window}")
        t0 = time.perf_counter()
        H0, W0 = gray.shape
        k = 1.0
        if p.max_width and W0 > p.max_width:
            k = W0 / p.max_width
            gray = cv2.resize(gray, (p.max_width, int(round(H0 / k))), interpolation=cv2.INTER_AREA)
        counts = [0] * (len(self._stages) + 2)
        boxes, conf, n_levels = detect_multiscale(
            gray, self._stages, self.cascade.window, p.scale_factor, p.step,
            min_size=max(self.cascade.window, int(p.min_size / k)),
            max_size=None if p.max_size is None else int(p.max_size / k),
            stage_counts=counts)
        B, S, N = non_max_suppression(boxes, conf, p.iou_threshold, p.min_neighbors)
        faces = [Detection(int(round(b[0] * k)), int(round(b[1] * k)), int(round(b[2] * k)),
                           int(round(b[3] * k)), float(s), int(n)) for b, s, n in zip(B, S, N)]
        faces.sort(key=lambda f: -f.confidence)
        raw = [tuple(int(round(v * k)) for v in b) for b in boxes] if return_raw else []
        return DetectionResult(faces, (H0, W0), (time.perf_counter() - t0) * 1000.0, n_levels,
                               len(boxes), counts, asdict(p), raw)
