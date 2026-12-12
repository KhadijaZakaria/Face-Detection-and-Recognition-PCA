"""Haar-like features: generation, compact representation and evaluation.

The five feature families (Viola & Jones 2001, Fig. 1)
-----------------------------------------------------
Each feature is a weighted sum of 2-4 adjacent rectangles inside the 24x24
detection window. All weights sum to zero, so a feature responds to *contrast*
(for example "the eye band is darker than the cheeks") and not to brightness:

    type        unit cell   rectangles (weights)            typical face cue
    ----------  ---------   ------------------------------  -------------------
    edge_h      2 x 1       [+1 | -1]                       nose bridge vs eye
    edge_v      1 x 2       [+1 / -1]                       eyes vs cheeks
    line_h      3 x 1       [+1 | -2 | +1]                  nose between eyes
    line_v      1 x 3       [+1 / -2 / +1]                  mouth / eye band
    diag        2 x 2       [+1 -1 / -1 +1]                 diagonal structure

A feature of type with unit cell (cw, ch) can be stretched to any size
(cw*i, ch*j) and placed anywhere it fits. For a 24x24 window this gives the
well-known total of 162,336 features (asserted in tests/).

Corner representation, which is the main optimisation
-----------------------------------------------------
By eq. (1) in integral_image.py, each rectangle is +-1 times four integral-image
corners. Adjacent rectangles share corners, so after merging duplicate corners a
feature is a short list of (corner, coefficient) pairs:

    2-rect -> 6 corners,  3-rect -> 8 corners,  4-rect -> 9 corners.

We store all features as two dense arrays padded to 9 corners:

    corner_y, corner_x : (F, 9) int16   corner coordinates inside the window
    coeff              : (F, 9) float32 corner coefficients (0 for padding)

A feature value is then  f = sum_k coeff[k] * II[corner_y[k], corner_x[k]],
which turns "evaluate F features on N samples" into one fancy-indexing gather
plus one multiply-add: no Python loop over features or rectangles. The same
arrays, converted to flat offsets ``y * (W+1) + x``, evaluate a feature on every
sliding-window position of an image at once (sliding_window.py).

Note that a Haar feature is a *linear functional* of the image. Feature
extraction for many samples is therefore a (sparse) matrix product, which is
why vectorising it is both possible and exact.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

WINDOW = 24
MAX_CORNERS = 9

# name -> (unit width, unit height, list of (x0, y0, x1, y1, weight) in unit-cell coordinates)
FEATURE_TYPES = {
    "edge_h": (2, 1, [(0, 0, 1, 1, +1.0), (1, 0, 2, 1, -1.0)]),
    "edge_v": (1, 2, [(0, 0, 1, 1, +1.0), (0, 1, 1, 2, -1.0)]),
    "line_h": (3, 1, [(0, 0, 1, 1, +1.0), (1, 0, 2, 1, -2.0), (2, 0, 3, 1, +1.0)]),
    "line_v": (1, 3, [(0, 0, 1, 1, +1.0), (0, 1, 1, 2, -2.0), (0, 2, 1, 3, +1.0)]),
    "diag":   (2, 2, [(0, 0, 1, 1, +1.0), (1, 0, 2, 1, -1.0),
                      (0, 1, 1, 2, -1.0), (1, 1, 2, 2, +1.0)]),
}
TYPE_NAMES = list(FEATURE_TYPES)


@dataclass
class FeatureSet:
    """Struct-of-arrays description of F Haar features.

    ``types[i], xs[i], ys[i], ws[i], hs[i]`` fully specify feature i (its
    rectangles follow from the type template). ``corner_y/corner_x/coeff`` is
    the derived integral-image representation used for evaluation.
    """
    types: np.ndarray      # (F,) int8, index into TYPE_NAMES
    xs: np.ndarray         # (F,) int16, top-left x of the whole feature
    ys: np.ndarray         # (F,) int16
    ws: np.ndarray         # (F,) int16, total width
    hs: np.ndarray         # (F,) int16, total height
    corner_y: np.ndarray   # (F, 9) int16
    corner_x: np.ndarray   # (F, 9) int16
    coeff: np.ndarray      # (F, 9) float32
    window: int = WINDOW

    def __len__(self) -> int:
        return len(self.types)

    def subset(self, idx) -> "FeatureSet":
        idx = np.asarray(idx)
        return FeatureSet(self.types[idx], self.xs[idx], self.ys[idx], self.ws[idx],
                          self.hs[idx], self.corner_y[idx], self.corner_x[idx],
                          self.coeff[idx], self.window)

    def describe(self, i: int) -> dict:
        return dict(type=TYPE_NAMES[int(self.types[i])], x=int(self.xs[i]), y=int(self.ys[i]),
                    w=int(self.ws[i]), h=int(self.hs[i]))

    def rectangles(self, i: int):
        """Rectangles (x, y, w, h, weight) of feature i in window coordinates (for drawing)."""
        cw, ch, rects = FEATURE_TYPES[TYPE_NAMES[int(self.types[i])]]
        sx, sy = int(self.ws[i]) // cw, int(self.hs[i]) // ch
        x, y = int(self.xs[i]), int(self.ys[i])
        return [(x + x0 * sx, y + y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy, wt)
                for x0, y0, x1, y1, wt in rects]


def _corners_of(type_name: str, x: int, y: int, w: int, h: int):
    """Merge the 4 corners of every rectangle into a {(cy, cx): coeff} dict (eq. 1)."""
    cw, ch, rects = FEATURE_TYPES[type_name]
    sx, sy = w // cw, h // ch
    acc: dict = {}
    for x0, y0, x1, y1, wt in rects:
        ax, ay, bx, by = x + x0 * sx, y + y0 * sy, x + x1 * sx, y + y1 * sy
        for (cy, cx), s in (((by, bx), +1), ((ay, bx), -1), ((by, ax), -1), ((ay, ax), +1)):
            acc[(cy, cx)] = acc.get((cy, cx), 0.0) + s * wt
    return [(k, v) for k, v in acc.items() if v != 0.0]


def build_feature_set(specs: Iterable[tuple], window: int = WINDOW) -> FeatureSet:
    """Build a FeatureSet from (type_name, x, y, w, h) tuples."""
    specs = list(specs)
    F = len(specs)
    types = np.empty(F, np.int8)
    geo = np.empty((F, 4), np.int16)
    cy = np.zeros((F, MAX_CORNERS), np.int16)
    cx = np.zeros((F, MAX_CORNERS), np.int16)
    co = np.zeros((F, MAX_CORNERS), np.float32)
    for i, (t, x, y, w, h) in enumerate(specs):
        types[i] = TYPE_NAMES.index(t)
        geo[i] = (x, y, w, h)
        for k, ((yy, xx), c) in enumerate(_corners_of(t, x, y, w, h)):
            cy[i, k], cx[i, k], co[i, k] = yy, xx, c
    return FeatureSet(types, geo[:, 0], geo[:, 1], geo[:, 2], geo[:, 3], cy, cx, co, window)


def enumerate_specs(window: int = WINDOW, types=TYPE_NAMES, position_step: int = 1,
                    size_step: int = 1, min_area: int = 0):
    """Yield every (type, x, y, w, h) that fits in the window.

    position_step / size_step > 1 sub-sample the pool uniformly (positions on a
    coarser grid, scale multiples k = 1, 1+size_step, ...). This trades a little
    accuracy for large memory and time savings during training; see
    docs/VIOLA_JONES.md section "Feature pool".
    """
    for t in types:
        cw, ch, _ = FEATURE_TYPES[t]
        for w in range(cw, window + 1, cw * size_step):
            for h in range(ch, window + 1, ch * size_step):
                if w * h < min_area:
                    continue
                for y in range(0, window - h + 1, position_step):
                    for x in range(0, window - w + 1, position_step):
                        yield (t, x, y, w, h)


def generate_features(window: int = WINDOW, **kw) -> FeatureSet:
    """All Haar features for a square window (default: the full 162,336 for 24x24)."""
    return build_feature_set(enumerate_specs(window, **kw), window)


def flat_offsets(fs: FeatureSet, row_stride: int) -> np.ndarray:
    """Corner positions as flat offsets into a row-major integral image of width ``row_stride``."""
    return fs.corner_y.astype(np.int64) * row_stride + fs.corner_x.astype(np.int64)


def compute_feature_matrix(ii_flat: np.ndarray, fs: FeatureSet, chunk: int = 2048,
                           out: np.ndarray | None = None) -> np.ndarray:
    """Evaluate all features on all samples.

    ii_flat : (N, (W+1)^2) integral images of variance-normalised patches, flattened.
    returns : (F, N) float32 feature values. Features are rows, so each row can
              be sorted independently by the stump learner.

    For each chunk of features: gather the 9 corner columns -> (N, Fc, 9), then
    contract with the coefficients. Memory per chunk is N*Fc*9 floats.
    """
    F, N = len(fs), ii_flat.shape[0]
    offs = flat_offsets(fs, fs.window + 1)
    if out is None:
        out = np.empty((F, N), np.float32)
    for s in range(0, F, chunk):
        e = min(F, s + chunk)
        g = ii_flat[:, offs[s:e]]                      # (N, Fc, 9) gather
        out[s:e] = np.einsum("nfk,fk->fn", g, fs.coeff[s:e], optimize=True)
    return out


def feature_values(ii_flat: np.ndarray, fs: FeatureSet, idx) -> np.ndarray:
    """Values of a few selected features (indices ``idx``) on all samples -> (len(idx), N)."""
    idx = np.atleast_1d(idx)
    offs = flat_offsets(fs, fs.window + 1)[idx]          # (k, 9)
    return np.einsum("nfk,fk->fn", ii_flat[:, offs], fs.coeff[idx])
