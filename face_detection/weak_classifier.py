"""Weak classifiers (decision stumps) and their exact, vectorised training.

Weak classifier (Viola & Jones 2001, eq. 3)
-------------------------------------------
    h(x) = 1  if  p * f(x) < p * theta      (face)
           0  otherwise                       (non-face)

f is one Haar feature, theta a threshold and p in {+1, -1} a polarity saying
on which side of theta faces lie.

Optimal stump for one feature in O(N) after sorting
---------------------------------------------------
Sort the N training samples by f. Placing theta between the k-th and (k+1)-th
sorted value puts exactly the first k samples below theta. With

    T+ , T-   total weight of positive / negative samples
    S+_k, S-_k  weight of positive / negative samples among the first k

the weighted error of the two polarities is

    p = +1 (faces below theta):  e_k = S-_k + (T+ - S+_k)
    p = -1 (faces above theta):  e_k = S+_k + (T- - S-_k)                   (4)

so one cumulative sum over the sorted weights gives the error of every
threshold at once. The best stump of a feature is the arg-min over k and p.

Why sort only once per stage: AdaBoost changes the sample *weights* every
round, but never the feature *values*. The sort order of every feature is
therefore computed once per cascade stage (``SortedFeatures``). Each boosting
round only gathers the current weights in that order and takes cumulative sums,
O(F*N) per round instead of O(F*N log N).

Ties: theta must fall strictly between two different values. A split between
two equal values is not a real threshold, so it is masked out (``invalid``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class SortedFeatures:
    """Per-stage precomputation: sort order and sorted values of every feature.

    Memory: order (uint16 if N < 65536) + tie mask (bool) = 3 bytes per
    (feature, sample) pair on top of the feature matrix V itself (4 bytes). The
    sorted values are not stored: the threshold of the *chosen* stump is read
    back from V through ``order`` (``sorted_values``).
    """

    def __init__(self, V: np.ndarray, chunk: int = 4096):
        F, N = V.shape
        idx_dtype = np.uint16 if N < 2 ** 16 else np.uint32
        self.V = V
        self.order = np.empty((F, N), idx_dtype)
        self.invalid = np.empty((F, N), bool)
        for s in range(0, F, chunk):
            e = min(F, s + chunk)
            o = np.argsort(V[s:e], axis=1, kind="stable")
            self.order[s:e] = o
            v = np.take_along_axis(V[s:e], o, axis=1)
            # split after sorted position j (k = j+1 samples below) is invalid if v[j] == v[j+1]
            self.invalid[s:e, :-1] = v[:, :-1] == v[:, 1:]
            self.invalid[s:e, -1] = False
        self.F, self.N = F, N

    def sorted_values(self, f: int) -> np.ndarray:
        return self.V[f][self.order[f]]


@dataclass
class Stump:
    feature: int        # index into the stage's feature pool
    threshold: float
    polarity: int       # +1 or -1
    error: float

    def predict(self, values: np.ndarray) -> np.ndarray:
        """h(x) in {0, 1} from the feature values of this stump's feature."""
        return (self.polarity * values < self.polarity * self.threshold).astype(np.uint8)


def best_stump(sf: SortedFeatures, weights: np.ndarray, labels: np.ndarray,
               chunk: int = 512) -> Stump:
    """Lowest weighted-error stump over all features (eq. 4), vectorised over feature chunks.

    weights : (N,) normalised to sum 1
    labels  : (N,) {0, 1}

    Optimisation: with signed weights  s_i = +w_i (face) / -w_i (non-face)  and
    C_k = S+_k - S-_k = cumsum(s)[k], eq. (4) becomes

        e_k(p=+1) = T+ - C_k ,     e_k(p=-1) = T- + C_k

    so a single gather + cumulative sum per feature gives both polarities.
    float32 halves memory traffic. Its rounding (~1e-7 relative) is far below
    the error differences that matter when choosing a stump.
    """
    signed = np.where(labels == 1, weights, -weights).astype(np.float32)
    Tp = float(weights[labels == 1].sum())
    Tn = float(weights[labels != 1].sum())
    best = (np.inf, -1, -1, 0)                      # (error, feature, j = k-1, polarity)
    for s in range(0, sf.F, chunk):
        e = min(sf.F, s + chunk)
        C = np.cumsum(signed[sf.order[s:e]], axis=1)   # (Fc, N): C_k for k = 1..N
        err = np.minimum(Tp - C, Tn + C)
        err[sf.invalid[s:e]] = np.inf                  # no threshold inside a run of ties
        flat = int(np.argmin(err))
        fi, j = divmod(flat, sf.N)
        if err[fi, j] < best[0]:
            pol = 1 if (Tp - C[fi, j]) <= (Tn + C[fi, j]) else -1
            best = (float(err[fi, j]), s + fi, j, pol)
    error, f, j, pol = best
    v = sf.sorted_values(f)
    # theta halfway between the last value below and the first value above
    theta = (float(v[j]) + float(v[j + 1])) / 2.0 if j + 1 < sf.N else float(v[j]) + 1.0
    return Stump(f, theta, pol, error)
