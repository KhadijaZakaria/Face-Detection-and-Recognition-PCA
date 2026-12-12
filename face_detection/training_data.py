"""Training data for the cascade: positive faces and bootstrapped negatives.

Positives
---------
Member 1's 100x100 face crops (``data/processed/<split>.npz``), only the ones
whose crop came from a real detection (``detected == True``). The center-crop
fallbacks are not reliably framed faces. Each crop is shrunk to the 24x24
detection window. Augmentation: horizontal mirror (faces are roughly
symmetric) and ``jitter`` random copies per crop, each with

* a similarity transform: rotation +-8 deg, scale +-10 %, shift +-5 %. The
  pyramid (ratio 1.2) and the stride leave up to ~10 % scale and ~4 % position
  mismatch between a face and the nearest window. Without this jitter the
  cascade accepted only near-perfectly aligned windows, so true faces collected
  too few votes for NMS (measured: v1 model, see docs);
* a random gamma I -> I^g, g in [0.6, 1.6]. Member 1's crops are histogram-
  equalised one by one, while the detector sees un-equalised windows. Both
  differ by a monotonic intensity mapping, and random gamma teaches the
  cascade to be insensitive to it (v1 missed dark, low-contrast photos).

Leakage control (subject-wise, see ``splits.py``): positives are Member 1's *train.npz*
crops of the detector's **train** subjects only. Stage thresholds are calibrated on crops of
the **val** subjects (train.npz / val.npz rows; test.npz is never read for training). Test
subjects appear nowhere in training, calibration, hard-negative mining or parameter tuning.
Each loader below checks its own output with ``splits.assert_within``.

Negatives ("bootstrapping", Viola & Jones section 5.2)
------------------------------------------------------
Stage 1 gets random 24x24 windows from face-free material. Every later stage
gets windows that the cascade trained *so far* still accepts, i.e. its current
false positives. These hard negatives are found by running the real
multi-scale detector (sliding_window.evaluate_level) over:

* generic face-free images bundled with scikit-image / scikit-learn
  (texture, objects, scenes; images containing people are excluded), and
* FEI raw photos of **train** subjects (a few per subject): background, hair, ears, neck
  and clothing. Windows overlapping the annotated face (IoU > ``iou_max``) are never used as
  negatives. Photos without a recovered face box are skipped entirely: they may contain a
  face we cannot mask.

Every window is preprocessed exactly as at detection time (pyramid level
resize, variance normalisation), so the negatives match what the detector sees.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .integral_image import MIN_STD, integral_images_batch, normalize_patches
from .dataset import BOXES_CSV, RAW_DIR, load_annotations  # noqa: F401  (re-exported)
from .nms import iou_one_to_many
from .sliding_window import compile_cascade, evaluate_level, pyramid_scales, resize_level
from .splits import DetectorSplit, assert_within

from project_paths import PROCESSED as PROC_DIR, ROOT  # noqa: E402,F401   # PROC_DIR: Member 1's arrays (read-only)


# ----------------------------------------------------------------------------- positives
def load_member1_faces(files, subjects):
    """uint8 crops (N, 100, 100) and subject ids of reliably detected faces.

    ``files``: names of Member 1 arrays to read, e.g. ``("train",)``. Only rows with
    ``detected == True`` (a real detection, not the centre-crop fallback) and whose subject is in
    ``subjects`` are returned.
    """
    subjects = np.asarray(sorted(int(s) for s in subjects))
    X, y = [], []
    for name in ([files] if isinstance(files, str) else files):
        d = np.load(PROC_DIR / f"{name}.npz", allow_pickle=True)
        keep = d["detected"].astype(bool) & np.isin(d["y"], subjects)
        X.append(np.clip(np.round(d["X"][keep] * 255.0), 0, 255).astype(np.uint8))
        y.append(d["y"][keep])
    return np.concatenate(X), np.concatenate(y)


def train_positives(split: DetectorSplit):
    """Crops used to train the cascade: Member 1 train.npz, detector **train** subjects."""
    X, y = load_member1_faces(("train",), split.train)
    assert_within("training positives", y, split.train)
    return X, y


def calibration_positives(split: DetectorSplit):
    """Crops used to set each stage's threshold: detector **val** subjects (train.npz + val.npz rows)."""
    X, y = load_member1_faces(("train", "val"), split.val)
    assert_within("calibration positives", y, split.val)
    return X, y


def random_gamma(img: np.ndarray, rng, lo=0.6, hi=1.6):
    g = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def random_similarity(img: np.ndarray, rng, max_rot=8.0, max_scale=0.10, max_shift=0.05):
    h, w = img.shape
    ang = rng.uniform(-max_rot, max_rot)
    sc = 1.0 + rng.uniform(-max_scale, max_scale)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += rng.uniform(-max_shift, max_shift, 2) * (w, h)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def faces_to_windows(faces: np.ndarray, window: int = 24, mirror: bool = True,
                     jitter: int = 2, seed: int = 0, gamma: bool = True) -> np.ndarray:
    """(N, 100, 100) uint8 face crops -> (M, 24, 24) uint8 windows with augmentation."""
    rng = np.random.default_rng(seed)
    out = []
    for f in faces:
        variants = [f, f[:, ::-1]] if mirror else [f]
        base = list(variants)
        for _ in range(jitter):
            v = random_similarity(base[rng.integers(len(base))], rng)
            variants.append(random_gamma(v, rng) if gamma else v)
        out.extend(cv2.resize(np.ascontiguousarray(v), (window, window), interpolation=cv2.INTER_AREA)
                   for v in variants)
    return np.stack(out)


def windows_to_samples(windows: np.ndarray) -> np.ndarray:
    """(N, 24, 24) windows -> (N, 625) flattened integral images of normalised patches."""
    ii = integral_images_batch(normalize_patches(windows))
    return ii.reshape(len(ii), -1)


# ----------------------------------------------------------------------------- negatives
@dataclass
class NegativeImage:
    gray: np.ndarray
    avoid: list = field(default_factory=list)     # face boxes (x, y, w, h) that must not be used
    name: str = ""
    subject: int | None = None                    # FEI subject (None for generic images); used by leakage checks


def fei_negative_images(subjects, max_per_subject: int | None = None, seed: int = 0,
                        rows=None, raw_dir=None):
    """Raw FEI photos of ``subjects`` with their face boxes to avoid (background mining).

    Only photos with a recovered face box are used, so the face can always be masked. Photos with
    no box (profile poses, cropper misses) and photos without an annotation row are skipped:
    they may contain a face we cannot locate and must never become negatives.
    ``max_per_subject`` keeps a seeded random subset of each subject's photos (memory and time).
    """
    rows = load_annotations() if rows is None else rows
    raw_dir = RAW_DIR if raw_dir is None else Path(raw_dir)
    subjects = {int(s) for s in subjects}
    per = {}
    for r in rows:
        if int(r["subject"]) in subjects and int(r["has_box"]) == 1 and (raw_dir / r["file"]).exists():
            per.setdefault(int(r["subject"]), []).append(r)
    rng = np.random.default_rng(seed)
    imgs = []
    for s in sorted(per):
        sel = sorted(per[s], key=lambda r: r["file"])
        if max_per_subject and len(sel) > max_per_subject:
            sel = [sel[i] for i in sorted(rng.choice(len(sel), max_per_subject, replace=False))]
        for r in sel:
            g = cv2.imread(str(raw_dir / r["file"]), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                imgs.append(NegativeImage(g, [(int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"]))],
                                          r["file"], s))
    return imgs


def mining_images(split: DetectorSplit, max_per_subject: int | None = 3, seed: int = 0,
                  rows=None, raw_dir=None):
    """Hard-negative mining photos: detector **train** subjects only (val and test never)."""
    imgs = fei_negative_images(split.train, max_per_subject, seed, rows, raw_dir)
    assert_within("hard-negative mining", [im.subject for im in imgs], split.train)
    return imgs


GENERIC_SKIMAGE = ["coins", "moon", "page", "text", "checkerboard", "rocket", "coffee", "chelsea",
                   "horse", "hubble_deep_field", "immunohistochemistry", "grass", "gravel", "brick",
                   "colorwheel", "logo", "retina", "cell", "clock", "shepp_logan_phantom",
                   "binary_blobs"]   # 'camera' and 'astronaut' contain people -> excluded


def generic_negative_images(max_side: int = 640):
    """Face-free images that ship with scikit-image / scikit-learn (no download needed)."""
    out = []
    try:
        import skimage.data as sd
        for n in GENERIC_SKIMAGE:
            try:
                out.append((n, getattr(sd, n)()))
            except Exception:
                pass
    except ImportError:
        pass
    try:
        from sklearn.datasets import load_sample_images
        for n, im in zip(("china", "flower"), load_sample_images().images):
            out.append((n, im))
    except ImportError:
        pass
    imgs = []
    for n, im in out:
        im = np.asarray(im)
        if im.dtype == bool:
            im = im.astype(np.uint8) * 255
        if im.dtype != np.uint8:
            im = np.clip(im / max(float(im.max()), 1e-9) * 255, 0, 255).astype(np.uint8)
        if im.ndim == 3:
            im = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
        k = max(im.shape) / max_side
        if k > 1:
            im = cv2.resize(im, (int(im.shape[1] / k), int(im.shape[0] / k)), interpolation=cv2.INTER_AREA)
        imgs.append(NegativeImage(im, [], n))
    return imgs


def augment_negatives(images, photometric: bool = True):
    """Mirror + 90-degree rotations (+ gamma / blur variants): more background, no new faces.

    The photometric variants matter for the *late* stages: each stage needs
    thousands of windows that fool the cascade so far, and with only ~55 source
    images the supply runs out after ~13 stages (v1). Gamma and blur create
    genuinely different normalised patterns from the same images.
    """
    if photometric:
        extra = []
        for im in images:
            for g in (0.6, 1.6):
                lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
                extra.append(NegativeImage(cv2.LUT(im.gray, lut), list(im.avoid), f"{im.name}:gamma{g}", im.subject))
            extra.append(NegativeImage(cv2.GaussianBlur(im.gray, (0, 0), 1.2), list(im.avoid), f"{im.name}:blur", im.subject))
        images = list(images) + extra
    out = []
    for im in images:
        g = im.gray
        H, W = g.shape
        out.append(im)
        mir = [(W - x - w, y, w, h) for x, y, w, h in im.avoid]
        out.append(NegativeImage(np.ascontiguousarray(g[:, ::-1]), mir, im.name + ":mirror", im.subject))
        if not im.avoid:   # rotate only face-free images (no boxes to transform)
            out.append(NegativeImage(np.ascontiguousarray(np.rot90(g)), [], im.name + ":rot90", im.subject))
            out.append(NegativeImage(np.ascontiguousarray(np.rot90(g, 3)), [], im.name + ":rot270", im.subject))
    return out


class NegativeSource:
    """Supplies negative windows; bootstraps hard negatives once a cascade exists."""

    def __init__(self, images, window=24, scale_factor=1.2, iou_max=0.25,
                 per_level_cap=150, seed=0, log=print):
        self.images, self.window = images, window
        self.scale_factor, self.iou_max = scale_factor, iou_max
        self.per_level_cap = per_level_cap
        self.rng = np.random.default_rng(seed)
        self.log = log

    def _ok(self, img: NegativeImage, boxes: np.ndarray) -> np.ndarray:
        keep = np.ones(len(boxes), bool)
        for fb in img.avoid:
            keep &= iou_one_to_many(np.asarray(fb, float), boxes) <= self.iou_max
        return keep

    def _jobs(self):
        jobs = []
        for i, im in enumerate(self.images):
            H, W = im.gray.shape
            s0 = self.rng.uniform(1.0, self.scale_factor)    # random phase of the scale grid
            for s in pyramid_scales(W, H, self.window, self.scale_factor, int(self.window * s0)):
                jobs.append((i, s))
        self.rng.shuffle(jobs)
        return jobs

    def sample(self, cascade, n: int) -> np.ndarray:
        stages = compile_cascade(cascade) if len(cascade) else None
        wins = []
        total, scanned = 0, 0
        jobs = self._jobs()
        if stages is None:
            per_job = max(1, int(np.ceil(1.5 * n / len(jobs))))
        for i, s in jobs:
            im = self.images[i]
            level = resize_level(im.gray, s)
            h, w = level.shape
            if h < self.window or w < self.window:
                continue
            if stages is None:
                ys = self.rng.integers(0, h - self.window + 1, per_job)
                xs = self.rng.integers(0, w - self.window + 1, per_job)
            else:
                ys, xs, _ = evaluate_level(level, stages, self.window, step=1)
                scanned += 1
            if len(ys) == 0:
                continue
            sx, sy = im.gray.shape[1] / w, im.gray.shape[0] / h
            boxes = np.stack([xs * sx, ys * sy, np.full(len(xs), self.window * sx),
                              np.full(len(xs), self.window * sy)], 1)
            keep = self._ok(im, boxes)
            ys, xs = ys[keep], xs[keep]
            if len(ys) > self.per_level_cap:
                sel = self.rng.choice(len(ys), self.per_level_cap, replace=False)
                ys, xs = ys[sel], xs[sel]
            patches = np.stack([level[y:y + self.window, x:x + self.window] for y, x in zip(ys, xs)]) \
                if len(ys) else np.empty((0, self.window, self.window), np.uint8)
            if len(patches):
                sd = patches.reshape(len(patches), -1).astype(np.float32).std(1)
                patches = patches[sd >= MIN_STD]          # flat windows are rejected before stage 1
            wins.append(patches)
            total += len(patches)
            if total >= n:
                break
        if not wins:
            return np.empty((0, (self.window + 1) ** 2), np.float32)
        W = np.concatenate(wins)
        if len(W) > n:
            W = W[self.rng.choice(len(W), n, replace=False)]
        if stages is not None:
            self.log(f"           mined {len(W)} hard negatives from {scanned} pyramid levels "
                     f"(of {len(jobs)} available)")
        return windows_to_samples(W)
