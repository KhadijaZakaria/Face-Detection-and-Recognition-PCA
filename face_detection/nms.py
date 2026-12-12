"""Grouping overlapping detections: non-maximum suppression with neighbour voting.

A real face fires the cascade at many neighbouring positions and scales; an
isolated false positive usually fires only once or twice. So we

1. sort raw detections by cascade confidence;
2. greedily take the best remaining box, and gather every remaining box whose
   Intersection-over-Union with it exceeds ``iou_threshold`` into its cluster:

       IoU(A, B) = |A n B| / |A u B|

3. keep the cluster only if it has at least ``min_neighbors`` *other* members
   (the voting step that removes most false positives);
4. report the confidence-weighted mean of the cluster's boxes, which localises
   better than any single window on the stride/scale grid;
5. finally drop a kept box if most of its area (``containment_threshold``) lies
   inside a stronger kept box. This removes "a face inside a face" that IoU misses
   when the two boxes have very different sizes.

All IoU computations are vectorised: one best-vs-rest IoU vector per kept box.
"""
from __future__ import annotations

import numpy as np


def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one (x, y, w, h) box against an (n, 4) array."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - inter
    return inter / np.maximum(union, 1e-12)


def intersection_over_self(box, boxes):
    """|box n other| / |box| for each other box."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / max(box[2] * box[3], 1e-12)


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.3,
                        min_neighbors: int = 2, merge: bool = True,
                        containment_threshold: float = 0.7):
    """Return (boxes (k,4), scores (k,), neighbours (k,)) after grouping.

    boxes  : (n, 4) float array of (x, y, w, h)
    scores : (n,) cascade confidence of each raw window
    """
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    scores = np.asarray(scores, np.float64).reshape(-1)
    if len(boxes) == 0:
        return np.empty((0, 4)), np.empty(0), np.empty(0, int)
    order = np.argsort(-scores)
    remaining = order
    out_b, out_s, out_n = [], [], []
    while remaining.size:
        i = remaining[0]
        ious = iou_one_to_many(boxes[i], boxes[remaining])
        member = ious > iou_threshold
        member[0] = True
        cluster = remaining[member]
        remaining = remaining[~member]
        if len(cluster) - 1 < min_neighbors:
            continue
        if merge:
            w = scores[cluster] - scores[cluster].min() + 1e-3
            b = (boxes[cluster] * w[:, None]).sum(0) / w.sum()
        else:
            b = boxes[i]
        out_b.append(b)
        out_s.append(float(scores[cluster].mean()))
        out_n.append(len(cluster) - 1)
    if not out_b:
        return np.empty((0, 4)), np.empty(0), np.empty(0, int)
    B, S, N = np.array(out_b), np.array(out_s), np.array(out_n)
    # containment suppression: rank kept boxes by evidence (neighbours, then score)
    rank = np.lexsort((-S, -N))
    keep = []
    for r in rank:
        if keep and (intersection_over_self(B[r], B[keep]) > containment_threshold).any():
            continue
        keep.append(r)
    keep = np.array(keep)
    return B[keep], S[keep], N[keep]
