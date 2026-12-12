"""Multi-scale sliding-window evaluation of a cascade (image pyramid).

Pyramid
-------
The cascade only ever looks at 24x24 windows. To find a face of side S we
shrink the image by s = S / 24 so the face becomes 24x24:

    level k:  scale s_k = s_min * r^k,   image size = (W / s_k, H / s_k)

with r the ``scale_factor`` (1.25 by default; smaller = finer scales, slower).
A window at (x, y) of level k maps back to the box (x s_k, y s_k, 24 s_k, 24 s_k).
Viola & Jones scale the *features* instead of the image. That is cheaper
per level but needs re-quantised feature rectangles. Rescaling the image keeps
every feature identical to the one learned in training, which is simpler
to verify and costs little because the integral image is O(HW).

Vectorised window evaluation, the main optimisation
--------------------------------------------------
All window positions of a level are processed together. A window's top-left
corner (x, y) has flat index base = y * (W+1) + x in the row-major integral
image, and a feature corner at (cy, cx) inside the window sits at
base + cy * (W+1) + cx. So for a stage with T features:

    values[n, t] = sum_k coeff[t, k] * II.flat[ base[n] + off[t, k] ] / sigma[n]

is one gather of shape (n_windows, T, 9) and one contraction, no Python loop
over windows. Only the windows that survive stage i are passed (by index) to
stage i+1, so later, larger stages run on a tiny fraction of the windows.

Before stage 1, windows whose standard deviation is under MIN_STD (flat
background) are rejected using the squared integral image (eq. 2).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .cascade import Cascade
from .integral_image import MIN_STD, integral_image


@dataclass
class CompiledStage:
    cy: np.ndarray        # (T, 9) corner rows
    cx: np.ndarray        # (T, 9) corner cols
    coeff: np.ndarray     # (T, 9)
    thr: np.ndarray       # (T,)
    pol: np.ndarray       # (T,)
    alpha: np.ndarray     # (T,)
    threshold: float
    alpha_sum: float


def compile_cascade(cascade: Cascade):
    out = []
    for st in cascade.stages:
        f = st.features
        out.append(CompiledStage(f.corner_y.astype(np.int64), f.corner_x.astype(np.int64),
                                 f.coeff.astype(np.float64), st.thresholds.astype(np.float64),
                                 st.polarities.astype(np.float64), st.alphas.astype(np.float64),
                                 float(st.threshold), float(st.alphas.sum())))
    return out


def pyramid_scales(width: int, height: int, window: int = 24, scale_factor: float = 1.25,
                   min_size: int = 24, max_size: int | None = None):
    """Scales s (face side = window * s) from min_size up to the image size."""
    if scale_factor <= 1.0:
        raise ValueError("scale_factor must be > 1")
    max_side = min(width, height) if max_size is None else min(max_size, width, height)
    s = max(min_size / window, 1e-6)
    scales = []
    while window * s <= max_side + 1e-9:
        scales.append(s)
        s *= scale_factor
    return scales


def resize_level(gray: np.ndarray, scale: float) -> np.ndarray:
    h, w = gray.shape
    nw, nh = max(1, int(round(w / scale))), max(1, int(round(h / scale)))
    interp = cv2.INTER_AREA if scale >= 1 else cv2.INTER_LINEAR
    return cv2.resize(gray, (nw, nh), interpolation=interp)


def evaluate_level(level: np.ndarray, stages, window: int = 24, step: int = 1,
                   offset: tuple = (0, 0), chunk: int = 40000, stage_counts=None):
    """Run the cascade on every window of one pyramid level.

    Returns (ys, xs, confidence) of windows accepted by all stages, in level
    coordinates. ``stage_counts`` (optional list, len = n_stages + 2) is
    incremented with [windows tested, windows passing the variance check,
    windows surviving stage 1, ..., stage K]. That funnel is shown in the GUI.

    confidence = mean over stages of the normalised margin
                 (score - Theta) / (sum alpha - Theta)  in (0, 1],
    i.e. how far inside every stage's accept region the window lies. It is a
    ranking score, not a calibrated probability.
    """
    H, W = level.shape
    if H < window or W < window:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    ii = integral_image(level)
    ii2 = integral_image(level.astype(np.float64) ** 2)
    stride = W + 1
    ys = np.arange(offset[0], H - window + 1, step)
    xs = np.arange(offset[1], W - window + 1, step)
    base_all = (ys[:, None] * stride + xs[None, :]).ravel()
    iif, ii2f = ii.ravel(), ii2.ravel()
    n_px = float(window * window)
    c00, c0w, cw0, cww = 0, window, window * stride, window * stride + window
    offsets = [flat_offsets_from(st, stride) for st in stages]

    acc_y, acc_x, acc_c = [], [], []
    for s in range(0, base_all.size, chunk):
        base = base_all[s:s + chunk]
        if stage_counts is not None:
            stage_counts[0] += base.size
        # eq. (2): window mean and standard deviation from the two integral images
        S = iif[base + cww] - iif[base + c0w] - iif[base + cw0] + iif[base + c00]
        S2 = ii2f[base + cww] - ii2f[base + c0w] - ii2f[base + cw0] + ii2f[base + c00]
        var = S2 / n_px - (S / n_px) ** 2
        sd = np.sqrt(np.maximum(var, 0.0))
        keep = sd >= MIN_STD
        base, inv_sd = base[keep], 1.0 / sd[keep]
        if stage_counts is not None:
            stage_counts[1] += base.size
        margin = np.zeros(base.size)
        for si, (st, off) in enumerate(zip(stages, offsets)):
            if base.size == 0:
                break
            vals = np.einsum("ntk,tk->nt", iif[base[:, None, None] + off[None]], st.coeff)
            vals *= inv_sd[:, None]
            h = st.pol * vals < st.pol * st.thr                  # (n, T) stump outputs
            score = h @ st.alpha
            ok = score >= st.threshold
            margin = margin[ok] + (score[ok] - st.threshold) / max(st.alpha_sum - st.threshold, 1e-9)
            base, inv_sd = base[ok], inv_sd[ok]
            if stage_counts is not None:
                stage_counts[2 + si] += base.size
        if base.size:
            acc_y.append(base // stride)
            acc_x.append(base % stride)
            acc_c.append(margin / len(stages))
    if not acc_y:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    return np.concatenate(acc_y), np.concatenate(acc_x), np.concatenate(acc_c)


def flat_offsets_from(st: CompiledStage, stride: int) -> np.ndarray:
    return st.cy * stride + st.cx


def detect_multiscale(gray: np.ndarray, stages, window: int = 24, scale_factor: float = 1.25,
                      step: int = 2, min_size: int = 24, max_size: int | None = None,
                      stage_counts=None):
    """All raw detections (before grouping) as (boxes (n,4) [x,y,w,h], confidence (n,), n_levels)."""
    H, W = gray.shape
    boxes, confs = [], []
    scales = pyramid_scales(W, H, window, scale_factor, min_size, max_size)
    for s in scales:
        level = resize_level(gray, s)
        # the stride in original pixels grows with the scale (step * s), as in the paper
        ys, xs, c = evaluate_level(level, stages, window, step, stage_counts=stage_counts)
        if len(ys):
            sx, sy = W / level.shape[1], H / level.shape[0]
            boxes.append(np.stack([xs * sx, ys * sy, np.full(len(xs), window * sx),
                                   np.full(len(xs), window * sy)], 1))
            confs.append(c)
    if not boxes:
        return np.empty((0, 4)), np.empty(0), len(scales)
    return np.concatenate(boxes), np.concatenate(confs), len(scales)
