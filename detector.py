"""Viola-Jones face detection (Member 2), built on OpenCV's cascade classifier.

The cascades in ``models/`` are OpenCV's *pretrained* Haar cascades. They were NOT
trained on the FEI database. Cascades are loaded once per ``FaceDetector`` and reused.

Integration with Member 1's preprocessing (``preprocess_image(path, crop_fn=...)``)::

    from face_detection import FaceDetector
    detector = FaceDetector()
    X, ok = preprocess_image(path, crop_fn=detector.crop_fn)

``crop_fn(gray)`` returns the raw grayscale crop of the largest face (``uint8``) or
``None``. Resizing to 100x100, histogram equalisation and scaling to [0, 1] stay in
Member 1's pipeline, so the recognition input format is unchanged.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"

# Cascade key -> (xml file, short description)
CASCADES = {
    "alt2": ("haarcascade_frontalface_alt2.xml", "Frontal alt2 - fewest false positives"),
    "default": ("haarcascade_frontalface_default.xml", "Frontal default - highest recall, best with tilt"),
    "alt": ("haarcascade_frontalface_alt.xml", "Frontal alt - balanced"),
}
PROFILE_XML = "haarcascade_profileface.xml"
PREPROCESS_MODES = ("grayscale", "equalize", "clahe")
ROTATION_STEP = 15  # degrees between rotated passes

# Recognition format used by Member 1 (see cv_project_dataset_preprocessing.ipynb).
RECOGNITION_SIZE = (100, 100)  # (width, height)


@dataclass
class DetectorConfig:
    """Every field here changes the detection result (or the crop) in some way."""

    cascade: str = "alt2"            # key of CASCADES
    scale_factor: float = 1.1        # detectMultiScale scaleFactor
    min_neighbors: int = 5           # detectMultiScale minNeighbors
    min_size: int = 60               # px, smallest face side
    max_size: int = 0                # px, largest face side (0 = no limit)
    preprocess: str = "grayscale"    # one of PREPROCESS_MODES (applied to detector input only)
    clahe_clip: float = 2.0          # CLAHE clip limit (preprocess == "clahe")
    clahe_tile: int = 8              # CLAHE tile grid size (preprocess == "clahe")
    profile: bool = False            # also search side views (profile cascade + mirrored image)
    rotation_max: int = 0            # also search tilted faces up to +/- this many degrees (0 = off)
    merge_iou: float = 0.3           # overlap above which extra-pass boxes are dropped
    crop_margin: float = 0.0         # fraction of the face size added around the crop

    def validate(self) -> None:
        if self.cascade not in CASCADES:
            raise ValueError(f"Unknown cascade '{self.cascade}'.")
        if self.preprocess not in PREPROCESS_MODES:
            raise ValueError(f"Unknown preprocessing '{self.preprocess}'.")
        if self.scale_factor <= 1.0:
            raise ValueError("Scale factor must be greater than 1.0.")
        if self.min_neighbors < 0:
            raise ValueError("Min neighbors must be >= 0.")
        if self.min_size < 1:
            raise ValueError("Minimum face size must be >= 1 px.")
        if self.max_size and self.max_size < self.min_size:
            raise ValueError("Maximum face size must be 0 (no limit) or >= minimum size.")
        if self.rotation_max < 0 or self.rotation_max > 90:
            raise ValueError("Rotation search must be between 0 and 90 degrees.")


@dataclass(frozen=True)
class Face:
    """One detected face. ``x, y, w, h`` is the axis-aligned box in the original image."""

    x: int
    y: int
    w: int
    h: int
    score: float                     # cascade level weight (higher = more confident)
    view: str = "frontal"            # "frontal" or "profile"
    angle: int = 0                   # image rotation (deg) that makes this face upright
    size: float = 0.0                # side of the detection window in the upright frame (px)
    quad: tuple = ()                 # 4 corner points (x, y) in the original image

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h,
                "score": round(self.score, 3), "view": self.view, "angle": self.angle}


@dataclass
class DetectionResult:
    faces: list[Face]
    time_ms: float
    image_size: tuple[int, int]      # (width, height)
    detector_input: np.ndarray = field(repr=False, default=None)  # grayscale after preprocessing


# ----------------------------------------------------------------------------- I/O helpers
def read_image(path) -> np.ndarray:
    """Read an image as uint8 BGR/gray (also works for non-ASCII paths on Windows)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return _to_uint8(img)


def write_image(path, image: np.ndarray) -> None:
    """Write an image (format from the file extension); safe for non-ASCII paths."""
    ext = Path(path).suffix or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise IOError(f"Cannot encode image as {ext}")
    buf.tofile(str(path))


def to_gray(image: np.ndarray) -> np.ndarray:
    """uint8 grayscale from a gray, BGR or BGRA image."""
    image = _to_uint8(image)
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return (image >> 8).astype(np.uint8)
    img = np.asarray(image, dtype=np.float32)
    if img.max() <= 1.0:
        img = img * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def to_recognition_format(crop: np.ndarray, size=RECOGNITION_SIZE, equalize=True) -> np.ndarray:
    """Turn a raw face crop into Member 1's recognition input: ``float32`` in [0, 1].

    Same steps as ``preprocess_image``: grayscale -> resize (INTER_AREA) -> equalizeHist -> /255.
    Returns shape ``(height, width)`` = ``(100, 100)`` by default.
    """
    gray = to_gray(crop)
    face = cv2.resize(gray, tuple(size), interpolation=cv2.INTER_AREA)
    if equalize:
        face = cv2.equalizeHist(face)
    return face.astype(np.float32) / 255.0


# ----------------------------------------------------------------------------- detector
class FaceDetector:
    """Loads the cascades once and detects faces with the current ``config``."""

    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()
        self._cascades: dict[str, cv2.CascadeClassifier] = {}
        self._lock = threading.Lock()  # cascade objects are not safe for concurrent use
        # Fail early (not at first detection) if a model file is missing.
        for key in CASCADES:
            self._cascade(key)
        self._profile = self._load(PROFILE_XML)

    # -- model loading -------------------------------------------------------------------
    @staticmethod
    def _load(xml_name: str) -> cv2.CascadeClassifier:
        path = MODELS_DIR / xml_name
        cascade = cv2.CascadeClassifier(str(path))
        if cascade.empty():
            raise FileNotFoundError(f"Could not load cascade model: {path}")
        return cascade

    def _cascade(self, key: str) -> cv2.CascadeClassifier:
        if key not in self._cascades:
            self._cascades[key] = self._load(CASCADES[key][0])
        return self._cascades[key]

    # -- public API ----------------------------------------------------------------------
    def detect(self, image: np.ndarray, config: DetectorConfig | None = None) -> DetectionResult:
        """Detect faces in a gray / BGR / BGRA image. Boxes are in original-image pixels."""
        cfg = config or self.config
        cfg.validate()
        start = time.perf_counter()
        gray = to_gray(image)
        det_input = self._preprocess(gray, cfg)
        h, w = gray.shape

        with self._lock:
            candidates = self._frontal_pass(det_input, cfg, 0, "frontal")
            if cfg.rotation_max:
                for a in range(ROTATION_STEP, cfg.rotation_max + 1, ROTATION_STEP):
                    for angle in (a, -a):
                        candidates += self._frontal_pass(det_input, cfg, angle, "frontal")
            if cfg.profile:
                candidates += self._profile_pass(det_input, cfg)

        faces = self._merge(candidates, cfg.merge_iou, (w, h))
        elapsed = (time.perf_counter() - start) * 1000.0
        return DetectionResult(faces, elapsed, (w, h), det_input)

    def crop(self, image: np.ndarray, face: Face, margin: float | None = None) -> np.ndarray:
        """Raw ``uint8`` grayscale crop of ``face`` (no resizing or equalisation).

        Upright faces are plain array slices (same as Member 1's placeholder). Tilted faces
        are warped upright so the recognizer always sees an upright face.
        """
        gray = to_gray(image)
        m = self.config.crop_margin if margin is None else margin
        if face.angle == 0:
            return _slice_crop(gray, face.box, m)
        quad = np.array(face.quad, dtype=np.float32)
        centre = quad.mean(axis=0)
        quad = centre + (quad - centre) * (1.0 + 2.0 * m)
        side = max(int(round(face.size * (1.0 + 2.0 * m))), 1)
        dst = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], np.float32)
        warp = cv2.getPerspectiveTransform(quad, dst)
        return cv2.warpPerspective(gray, warp, (side, side), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)

    def crop_fn(self, gray: np.ndarray):
        """Drop-in for Member 1's ``crop_fn``: crop of the largest face, or ``None``."""
        faces = self.detect(gray).faces
        if not faces:
            return None
        largest = max(faces, key=lambda f: f.size)
        return self.crop(gray, largest)

    def with_config(self, **changes) -> DetectorConfig:
        """Copy of the current config with some fields changed (does not modify the detector)."""
        return replace(self.config, **changes)

    # -- internals -----------------------------------------------------------------------
    @staticmethod
    def _preprocess(gray: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
        if cfg.preprocess == "equalize":
            return cv2.equalizeHist(gray)
        if cfg.preprocess == "clahe":
            tile = max(int(cfg.clahe_tile), 1)
            return cv2.createCLAHE(clipLimit=float(cfg.clahe_clip), tileGridSize=(tile, tile)).apply(gray)
        return gray

    @staticmethod
    def _run(cascade, gray, cfg: DetectorConfig):
        max_size = (cfg.max_size, cfg.max_size) if cfg.max_size else (0, 0)
        rects, _, weights = cascade.detectMultiScale3(
            gray, scaleFactor=cfg.scale_factor, minNeighbors=cfg.min_neighbors,
            minSize=(cfg.min_size, cfg.min_size), maxSize=max_size, outputRejectLevels=True)
        if len(rects) == 0:
            return [], []
        return [tuple(int(v) for v in r) for r in rects], [float(s) for s in np.ravel(weights)]

    def _frontal_pass(self, gray, cfg: DetectorConfig, angle: int, view: str) -> list[Face]:
        cascade = self._cascade(cfg.cascade)
        h, w = gray.shape
        if angle == 0:
            rects, scores = self._run(cascade, gray, cfg)
            return [_make_face(r, s, view, 0, np.eye(3)[:2], (w, h)) for r, s in zip(rects, scores)]
        # Rotate on an enlarged canvas so nothing is cut off, then map boxes back.
        rad = np.deg2rad(abs(angle))
        nw = int(np.ceil(w * np.cos(rad) + h * np.sin(rad)))
        nh = int(np.ceil(w * np.sin(rad) + h * np.cos(rad)))
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        m[0, 2] += nw / 2.0 - w / 2.0
        m[1, 2] += nh / 2.0 - h / 2.0
        rotated = cv2.warpAffine(gray, m, (nw, nh), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=int(gray.mean()))
        rects, scores = self._run(cascade, rotated, cfg)
        inv = cv2.invertAffineTransform(m)
        return [_make_face(r, s, view, angle, inv, (w, h)) for r, s in zip(rects, scores)]

    def _profile_pass(self, gray, cfg: DetectorConfig) -> list[Face]:
        h, w = gray.shape
        faces = []
        for flipped in (False, True):
            src = cv2.flip(gray, 1) if flipped else gray
            rects, scores = self._run(self._profile, src, cfg)
            for (x, y, rw, rh), s in zip(rects, scores):
                if flipped:
                    x = w - x - rw
                faces.append(_make_face((x, y, rw, rh), s, "profile", 0, np.eye(3)[:2], (w, h)))
        return faces

    @staticmethod
    def _merge(candidates: list[Face], iou_thr: float, size: tuple[int, int]) -> list[Face]:
        """Frontal faces win over profile ones; among overlapping boxes the highest score wins."""
        def rank(f: Face):
            return (f.view == "profile", -f.score)

        kept: list[Face] = []
        for face in sorted(candidates, key=rank):
            if all(_iou(face.box, k.box) < iou_thr for k in kept):
                kept.append(face)
        return sorted(kept, key=lambda f: (f.x, f.y))  # left to right


# ----------------------------------------------------------------------------- helpers
def _make_face(rect, score, view, angle, affine, size_wh) -> Face:
    x, y, w, h = rect
    corners = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)
    mapped = corners @ affine[:, :2].T + affine[:, 2]
    W, H = size_wh
    x0, y0 = np.floor(mapped.min(axis=0)).astype(int)
    x1, y1 = np.ceil(mapped.max(axis=0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, W), min(y1, H)
    quad = tuple((float(px), float(py)) for px, py in mapped)
    return Face(int(x0), int(y0), int(max(x1 - x0, 1)), int(max(y1 - y0, 1)),
                float(score), view, int(angle), float(w), quad)


def _slice_crop(gray: np.ndarray, box, margin: float) -> np.ndarray:
    x, y, w, h = box
    mx, my = int(round(w * margin)), int(round(h * margin))
    H, W = gray.shape
    x0, y0 = max(x - mx, 0), max(y - my, 0)
    x1, y1 = min(x + w + mx, W), min(y + h + my, H)
    return gray[y0:y1, x0:x1].copy()


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0
