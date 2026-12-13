"""Evaluation utilities for Eigenfaces closed-set and open-set recognition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .recognizer import EigenfaceRecognizer, Prediction


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


@dataclass
class ClosedSetResult:
    """Closed-set nearest-neighbor evaluation summary."""

    n_components: int
    metric: str
    accuracy: float
    n_correct: int
    n_total: int
    mean_correct_distance: float | None
    mean_incorrect_distance: float | None
    detected_accuracy: float | None
    fallback_accuracy: float | None
    predictions: list[Prediction]

    def to_dict(self) -> dict:
        return {
            "n_components": self.n_components,
            "metric": self.metric,
            "accuracy": float(self.accuracy),
            "n_correct": int(self.n_correct),
            "n_total": int(self.n_total),
            "mean_correct_distance": self.mean_correct_distance,
            "mean_incorrect_distance": self.mean_incorrect_distance,
            "detected_accuracy": self.detected_accuracy,
            "fallback_accuracy": self.fallback_accuracy,
        }


def evaluate_closed_set(
    recognizer: EigenfaceRecognizer,
    X: np.ndarray,
    y: Sequence[int | str],
    n_components: int | None = None,
    metric: str | None = None,
    detected_mask: np.ndarray | None = None,
) -> ClosedSetResult:
    """Evaluate closed-set 1-NN identification accuracy (without unknown rejection)."""
    y_arr = np.asarray(y)
    k = recognizer.active_n_components if n_components is None else int(n_components)
    chosen_metric = recognizer.metric if metric is None else metric

    preds = recognizer.predict_batch(
        X, n_components=k, metric=chosen_metric, threshold=None
    )
    pred_labels = np.array([p.matched_train_label for p in preds], dtype=y_arr.dtype)
    correct_mask = pred_labels == y_arr
    dists = np.array([p.distance for p in preds], dtype=np.float64)

    n_total = len(y_arr)
    n_correct = int(correct_mask.sum())
    acc = float(n_correct / n_total) if n_total else 0.0

    mean_corr = float(dists[correct_mask].mean()) if correct_mask.any() else None
    mean_inc = float(dists[~correct_mask].mean()) if (~correct_mask).any() else None

    det_acc = None
    fb_acc = None
    if detected_mask is not None:
        dm = np.asarray(detected_mask, dtype=bool)
        if dm.any():
            det_acc = float(correct_mask[dm].mean())
        if (~dm).any():
            fb_acc = float(correct_mask[~dm].mean())

    return ClosedSetResult(
        n_components=k,
        metric=chosen_metric,
        accuracy=acc,
        n_correct=n_correct,
        n_total=n_total,
        mean_correct_distance=mean_corr,
        mean_incorrect_distance=mean_inc,
        detected_accuracy=det_acc,
        fallback_accuracy=fb_acc,
        predictions=preds,
    )


def evaluate_k_sweep(
    recognizer: EigenfaceRecognizer,
    X: np.ndarray,
    y: Sequence[int | str],
    k_values: Sequence[int],
    metric: str | None = None,
    detected_mask: np.ndarray | None = None,
) -> list[dict]:
    """Evaluate accuracy, explained variance, and reconstruction MSE across K values."""
    assert recognizer.pca is not None
    max_k = recognizer.pca.max_components
    chosen_metric = recognizer.metric if metric is None else metric
    X_flat = X.reshape(len(X), -1)

    rows: list[dict] = []
    for k in k_values:
        if k < 1 or k > max_k:
            continue
        res = evaluate_closed_set(
            recognizer,
            X,
            y,
            n_components=int(k),
            metric=chosen_metric,
            detected_mask=detected_mask,
        )
        cum_var = float(recognizer.pca.cumulative_variance_ratio(int(k))[-1])
        sq_err_sum = 0.0
        for i0 in range(0, len(X_flat), 128):
            i1 = min(i0 + 128, len(X_flat))
            recon_blk = recognizer.pca.reconstruct(
                X_flat[i0:i1], n_components=int(k), as_images=False
            )
            diff = X_flat[i0:i1].astype(np.float64) - recon_blk
            sq_err_sum += float(np.sum(diff * diff))
        recon_mse = sq_err_sum / float(X_flat.size)
        row = res.to_dict()
        row["cumulative_variance_ratio"] = cum_var
        row["reconstruction_mse"] = recon_mse
        rows.append(row)
    return rows


@dataclass
class OpenSetResult:
    """Open-set verification / impostor-rejection metrics (ROC, AUC, EER)."""

    n_components: int
    metric: str
    auc: float
    eer: float
    eer_threshold: float
    youden_threshold: float
    tar_at_youden: float
    far_at_youden: float
    dir_at_youden: float
    thresholds: np.ndarray
    far: np.ndarray
    tar: np.ndarray
    dir_curve: np.ndarray
    known_distances: np.ndarray
    impostor_distances: np.ndarray

    def to_dict(self) -> dict:
        return {
            "n_components": self.n_components,
            "metric": self.metric,
            "auc": float(self.auc),
            "eer": float(self.eer),
            "eer_threshold": float(self.eer_threshold),
            "youden_threshold": float(self.youden_threshold),
            "tar_at_youden": float(self.tar_at_youden),
            "far_at_youden": float(self.far_at_youden),
            "dir_at_youden": float(self.dir_at_youden),
            "known_distance_mean": float(self.known_distances.mean()),
            "known_distance_std": float(self.known_distances.std()),
            "impostor_distance_mean": float(self.impostor_distances.mean()),
            "impostor_distance_std": float(self.impostor_distances.std()),
        }


def evaluate_open_set(
    recognizer: EigenfaceRecognizer,
    X_known: np.ndarray,
    y_known: Sequence[int | str],
    X_impostor: np.ndarray,
    n_components: int | None = None,
    metric: str | None = None,
    n_thresholds: int = 400,
) -> OpenSetResult:
    """Compute ROC (TAR vs FAR), AUC, and Equal Error Rate using known vs impostor splits."""
    k = recognizer.active_n_components if n_components is None else int(n_components)
    chosen_metric = recognizer.metric if metric is None else metric

    known_preds = recognizer.predict_batch(
        X_known, n_components=k, metric=chosen_metric, threshold=None
    )
    imp_preds = recognizer.predict_batch(
        X_impostor, n_components=k, metric=chosen_metric, threshold=None
    )

    y_arr = np.asarray(y_known)
    known_correct = np.array(
        [p.matched_train_label for p in known_preds], dtype=y_arr.dtype
    ) == y_arr
    d_known = np.array([p.distance for p in known_preds], dtype=np.float64)
    d_imp = np.array([p.distance for p in imp_preds], dtype=np.float64)

    all_d = np.concatenate([d_known, d_imp])
    lo = float(all_d.min()) - 1e-6
    hi = float(all_d.max()) + 1e-6
    thresholds = np.linspace(lo, hi, n_thresholds)

    # Known accepted if d <= tau; impostor falsely accepted if d <= tau.
    tar = np.array([(d_known <= t).mean() for t in thresholds], dtype=np.float64)
    far = np.array([(d_imp <= t).mean() for t in thresholds], dtype=np.float64)
    dir_curve = np.array(
        [((d_known <= t) & known_correct).mean() for t in thresholds], dtype=np.float64
    )

    # Sort by increasing FAR for ROC AUC integration.
    order = np.argsort(far)
    auc = _trapezoid(tar[order], far[order])

    # EER where FRR (= 1 - TAR) crosses FAR.
    frr = 1.0 - tar
    eer_idx = int(np.argmin(np.abs(far - frr)))
    eer = 0.5 * float(far[eer_idx] + frr[eer_idx])
    eer_thr = float(thresholds[eer_idx])

    youden_idx = int(np.argmax(tar - far))
    youden_thr = float(thresholds[youden_idx])

    return OpenSetResult(
        n_components=k,
        metric=chosen_metric,
        auc=auc,
        eer=eer,
        eer_threshold=eer_thr,
        youden_threshold=youden_thr,
        tar_at_youden=float(tar[youden_idx]),
        far_at_youden=float(far[youden_idx]),
        dir_at_youden=float(dir_curve[youden_idx]),
        thresholds=thresholds,
        far=far,
        tar=tar,
        dir_curve=dir_curve,
        known_distances=d_known,
        impostor_distances=d_imp,
    )
