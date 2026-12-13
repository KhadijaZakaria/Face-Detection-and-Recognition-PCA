"""Eigenfaces nearest-neighbor recognizer and pipeline integration interface.

This module sits downstream of Member 1's preprocessing / Member 2's
``face_detection`` module:

- Training uses labeled preprocessed faces ``(N, 100, 100)`` ``float32`` in ``[0, 1]``
  (e.g. from ``dataset_loader.load_split("train")``).
- Recognition of a new detected face crop applies the exact same preprocessing
  (``face_detection.to_recognition_format``), subtracts the training mean face,
  projects onto the top-K eigenfaces, computes distances to the stored training
  projections, and predicts identity via 1-nearest-neighbor classification.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from face_detection import RECOGNITION_SIZE, to_recognition_format
from .pca import EigenfacePCA

VALID_METRICS = ("euclidean", "cosine", "mahalanobis")


@dataclass(frozen=True)
class Prediction:
    """Recognition result for a single face."""

    identity: int | str
    distance: float
    similarity: float
    is_known: bool
    matched_train_index: int
    matched_train_label: int | str
    reconstruction_error: float | None = None

    def to_dict(self) -> dict[str, Any]:
        ident = int(self.identity) if isinstance(self.identity, np.integer) else self.identity
        matched = (
            int(self.matched_train_label)
            if isinstance(self.matched_train_label, np.integer)
            else self.matched_train_label
        )
        return {
            "identity": ident,
            "distance": float(self.distance),
            "similarity": float(self.similarity),
            "is_known": bool(self.is_known),
            "matched_train_index": int(self.matched_train_index),
            "matched_train_label": matched,
            "reconstruction_error": (
                None if self.reconstruction_error is None else float(self.reconstruction_error)
            ),
        }


@dataclass(frozen=True)
class DetectedFaceRecognition:
    """Combined detection + recognition result for one face in a raw image."""

    face: Any  # face_detection.Face
    preprocessed_face: np.ndarray
    prediction: Prediction


def preprocess_face(
    crop: np.ndarray,
    size: tuple[int, int] = RECOGNITION_SIZE,
    equalize: bool = True,
) -> np.ndarray:
    """Apply the exact training preprocessing to a raw face crop.

    Delegates to ``face_detection.to_recognition_format`` (grayscale ->
    ``cv2.resize(..., INTER_AREA)`` -> ``cv2.equalizeHist`` -> ``float32 / 255.0``)
    so training and inference preprocessing stay identical.
    """
    return to_recognition_format(crop, size=size, equalize=equalize)


def _normalize_faces_batch(faces: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    """Normalize a single (H, W) / (D,) or batch (N, H, W) / (N, D) preprocessed array."""
    arr = np.asarray(faces)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim == 2:
        # Ambiguous only if called on a single (H, W) image vs (N, D) vectors.
        # In this project images are (100, 100); if D != H or arr.shape == RECOGNITION_SIZE[::-1],
        # treat (H, W) as a single image when shape matches common square image or check caller.
        return arr[None, :, :]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"Expected 1D, 2D, or 3D face array, got shape {arr.shape}.")


def _pairwise_distances(
    queries: np.ndarray,
    gallery: np.ndarray,
    metric: str,
    eigenvalues: np.ndarray | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute (M, N) pairwise distance matrix between query and gallery PCA weights."""
    q = np.asarray(queries, dtype=np.float64)
    g = np.asarray(gallery, dtype=np.float64)

    if metric == "euclidean":
        # ||q - g||^2 = ||q||^2 + ||g||^2 - 2 q g^T (avoids allocating M x N x K)
        q2 = np.sum(q * q, axis=1, keepdims=True)
        g2 = np.sum(g * g, axis=1, keepdims=True).T
        sq = np.maximum(q2 + g2 - 2.0 * (q @ g.T), 0.0)
        return np.sqrt(sq)

    if metric == "mahalanobis":
        if eigenvalues is None:
            raise ValueError("Eigenvalues are required for mahalanobis metric.")
        scale = 1.0 / np.sqrt(np.maximum(eigenvalues[: q.shape[1]], eps))
        qw = q * scale
        gw = g * scale
        q2 = np.sum(qw * qw, axis=1, keepdims=True)
        g2 = np.sum(gw * gw, axis=1, keepdims=True).T
        sq = np.maximum(q2 + g2 - 2.0 * (qw @ gw.T), 0.0)
        return np.sqrt(sq)

    if metric == "cosine":
        qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), eps)
        gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), eps)
        cos_sim = np.clip(qn @ gn.T, -1.0, 1.0)
        return 1.0 - cos_sim

    raise ValueError(f"Unsupported metric '{metric}'. Choose from {VALID_METRICS}.")


def _distance_to_similarity(distances: np.ndarray, metric: str) -> np.ndarray:
    """Map distances to a monotonic similarity score in [0, 1]."""
    if metric == "cosine":
        # distance = 1 - cos_sim  =>  cos_sim = 1 - distance in [-1, 1]
        cos_sim = 1.0 - distances
        return np.clip(0.5 * (cos_sim + 1.0), 0.0, 1.0)
    return 1.0 / (1.0 + np.maximum(distances, 0.0))


class EigenfaceRecognizer:
    """Eigenfaces (PCA + 1-NN) face recognizer.

    Stores the fitted ``EigenfacePCA`` model alongside the training gallery's
    PCA projections and identity labels. Supports switching ``n_components`` (K)
    at evaluation time without refitting PCA, and saving/loading the full model.
    """

    def __init__(
        self,
        n_components: int | None = 150,
        metric: str = "euclidean",
        threshold: float | None = None,
        unknown_label: int | str | None = None,
        image_size: tuple[int, int] = RECOGNITION_SIZE,
        equalize: bool = True,
    ):
        if metric not in VALID_METRICS:
            raise ValueError(f"Unsupported metric '{metric}'. Choose from {VALID_METRICS}.")
        self.n_components = n_components
        self.metric = metric
        self.threshold = threshold
        self.unknown_label = unknown_label
        self.image_size = tuple(image_size)
        self.equalize = bool(equalize)

        self.pca: EigenfacePCA | None = None
        self.train_projections_: np.ndarray | None = None  # full (N, K_max) weights
        self.train_labels_: np.ndarray | None = None

    @property
    def active_n_components(self) -> int:
        self._check_fitted()
        assert self.pca is not None
        return self.pca.active_n_components

    def _check_fitted(self) -> None:
        if self.pca is None or self.train_projections_ is None or self.train_labels_ is None:
            raise RuntimeError("EigenfaceRecognizer is not fitted. Call fit() or load() first.")

    def _resolve_unknown_label(self) -> int | str:
        if self.unknown_label is not None:
            return self.unknown_label
        assert self.train_labels_ is not None
        if np.issubdtype(self.train_labels_.dtype, np.integer):
            return -1
        return "unknown"

    @staticmethod
    def _coerce_label(val: Any) -> int | str:
        if isinstance(val, np.integer):
            return int(val)
        if isinstance(val, np.str_):
            return str(val)
        return val

    def fit(self, X_train: np.ndarray, y_train: Sequence[int | str]) -> "EigenfaceRecognizer":
        """Fit PCA on training faces ONLY and store training projections + labels."""
        labels = np.asarray(y_train)
        if labels.ndim != 1:
            raise ValueError(f"Expected 1D label array, got shape {labels.shape}.")
        if len(labels) != len(X_train):
            raise ValueError(
                f"X_train ({len(X_train)}) and y_train ({len(labels)}) length mismatch."
            )
        if labels.dtype == object:
            labels = labels.astype(str)

        pca = EigenfacePCA(n_components=None).fit(X_train)
        if self.n_components is not None:
            pca.set_n_components(self.n_components)

        # Store projections across all valid eigenfaces so K can be adjusted cheaply.
        full_weights = pca.transform(X_train, n_components=pca.max_components)

        self.pca = pca
        self.train_projections_ = full_weights
        self.train_labels_ = labels
        return self

    def set_n_components(self, n_components: int) -> "EigenfaceRecognizer":
        """Change the active number of eigenfaces K without refitting."""
        self._check_fitted()
        assert self.pca is not None
        self.pca.set_n_components(n_components)
        self.n_components = self.pca.active_n_components
        return self

    def project(
        self,
        faces: np.ndarray,
        n_components: int | None = None,
    ) -> np.ndarray:
        """Subtract training mean face and project preprocessed faces onto K eigenfaces."""
        self._check_fitted()
        assert self.pca is not None
        return self.pca.transform(faces, n_components=n_components)

    def distances(
        self,
        faces: np.ndarray,
        n_components: int | None = None,
        metric: str | None = None,
    ) -> np.ndarray:
        """Compute (M, N_train) distance matrix in K-D PCA space."""
        self._check_fitted()
        assert self.pca is not None and self.train_projections_ is not None
        k = self.pca.active_n_components if n_components is None else int(n_components)
        if k < 1 or k > self.pca.max_components:
            raise ValueError(f"n_components={k} must be in [1, {self.pca.max_components}].")
        chosen_metric = self.metric if metric is None else metric
        query_w = self.pca.transform(faces, n_components=k)
        gallery_w = self.train_projections_[:, :k]
        return _pairwise_distances(
            query_w,
            gallery_w,
            metric=chosen_metric,
            eigenvalues=self.pca.eigenvalues_,
        )

    def predict_batch(
        self,
        faces: np.ndarray,
        n_components: int | None = None,
        metric: str | None = None,
        threshold: float | None = ...,  # type: ignore[assignment]
        include_reconstruction_error: bool = False,
    ) -> list[Prediction]:
        """Predict identities and scores for a batch of preprocessed faces.

        ``faces`` should be ``(M, H, W)`` or ``(M, D)`` in ``[0, 1]`` float32/float64.
        """
        self._check_fitted()
        assert self.pca is not None and self.train_labels_ is not None
        chosen_metric = self.metric if metric is None else metric
        active_thr = self.threshold if threshold is ... else threshold
        k = self.pca.active_n_components if n_components is None else int(n_components)

        dist_matrix = self.distances(faces, n_components=k, metric=chosen_metric)
        nn_idx = np.argmin(dist_matrix, axis=1)
        min_dists = dist_matrix[np.arange(len(dist_matrix)), nn_idx]
        sims = _distance_to_similarity(min_dists, chosen_metric)

        recon_errs = (
            self.pca.reconstruction_error(faces, n_components=k)
            if include_reconstruction_error
            else None
        )
        unknown_val = self._resolve_unknown_label()

        preds: list[Prediction] = []
        for i in range(len(min_dists)):
            d = float(min_dists[i])
            s = float(sims[i])
            idx = int(nn_idx[i])
            matched_label = self._coerce_label(self.train_labels_[idx])
            is_known = True if active_thr is None else (d <= float(active_thr))
            ident = matched_label if is_known else unknown_val
            r_err = None if recon_errs is None else float(recon_errs[i])
            preds.append(
                Prediction(
                    identity=ident,
                    distance=d,
                    similarity=s,
                    is_known=is_known,
                    matched_train_index=idx,
                    matched_train_label=matched_label,
                    reconstruction_error=r_err,
                )
            )
        return preds

    def predict_one(
        self,
        face: np.ndarray,
        n_components: int | None = None,
        metric: str | None = None,
        threshold: float | None = ...,  # type: ignore[assignment]
        include_reconstruction_error: bool = False,
    ) -> Prediction:
        """Predict identity and distance/similarity for a single preprocessed face."""
        arr = np.asarray(face)
        if arr.ndim == 2:
            batch = arr[None, :, :]
        elif arr.ndim == 1:
            batch = arr[None, :]
        else:
            raise ValueError(f"Expected single 2D (H, W) or 1D (D,) face, got {arr.shape}.")
        return self.predict_batch(
            batch,
            n_components=n_components,
            metric=metric,
            threshold=threshold,
            include_reconstruction_error=include_reconstruction_error,
        )[0]

    def predict_crops(
        self,
        crops: Sequence[np.ndarray],
        n_components: int | None = None,
        metric: str | None = None,
        threshold: float | None = ...,  # type: ignore[assignment]
        include_reconstruction_error: bool = False,
    ) -> tuple[list[Prediction], np.ndarray]:
        """Preprocess raw face crops (e.g. from ``FaceDetector.crop``) and predict."""
        if len(crops) == 0:
            h, w = self.image_size[1], self.image_size[0]
            return [], np.empty((0, h, w), dtype=np.float32)
        processed = np.stack(
            [preprocess_face(c, size=self.image_size, equalize=self.equalize) for c in crops]
        )
        preds = self.predict_batch(
            processed,
            n_components=n_components,
            metric=metric,
            threshold=threshold,
            include_reconstruction_error=include_reconstruction_error,
        )
        return preds, processed

    def save(self, path: str | Path) -> Path:
        """Save trained PCA parameters, gallery projections, and labels to ``.npz``."""
        self._check_fitted()
        assert self.pca is not None
        assert self.train_projections_ is not None
        assert self.train_labels_ is not None

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        shape_arr = (
            np.array(self.pca.image_shape_, dtype=np.int64)
            if self.pca.image_shape_ is not None
            else np.array([-1, -1], dtype=np.int64)
        )
        has_threshold = self.threshold is not None
        thr_val = float(self.threshold) if has_threshold else 0.0
        unknown_str = "" if self.unknown_label is None else str(self.unknown_label)

        np.savez_compressed(
            out,
            mean=self.pca.mean_,
            eigenvalues=self.pca.eigenvalues_,
            eigenfaces=self.pca.eigenfaces_,
            explained_variance_ratio=self.pca.explained_variance_ratio_,
            total_variance=np.array([self.pca.total_variance_], dtype=np.float64),
            n_components=np.array([self.pca.active_n_components], dtype=np.int64),
            n_samples=np.array([self.pca.n_samples_], dtype=np.int64),
            n_features=np.array([self.pca.n_features_], dtype=np.int64),
            image_shape=shape_arr,
            eps=np.array([self.pca.eps], dtype=np.float64),
            train_projections=self.train_projections_,
            train_labels=self.train_labels_,
            metric=np.array([self.metric]),
            has_threshold=np.array([has_threshold], dtype=bool),
            threshold=np.array([thr_val], dtype=np.float64),
            unknown_label=np.array([unknown_str]),
            unknown_is_int=np.array([isinstance(self.unknown_label, (int, np.integer))], dtype=bool),
            image_size=np.array(self.image_size, dtype=np.int64),
            equalize=np.array([self.equalize], dtype=bool),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "EigenfaceRecognizer":
        """Load a saved ``EigenfaceRecognizer`` model from ``.npz`` without retraining."""
        with np.load(Path(path), allow_pickle=False) as d:
            shape_arr = d["image_shape"]
            image_shape = (
                (int(shape_arr[0]), int(shape_arr[1]))
                if int(shape_arr[0]) > 0 and int(shape_arr[1]) > 0
                else None
            )
            n_comp = int(d["n_components"][0])
            metric = str(d["metric"][0])
            threshold = float(d["threshold"][0]) if bool(d["has_threshold"][0]) else None
            raw_unk = str(d["unknown_label"][0])
            if raw_unk == "":
                unknown_label: int | str | None = None
            elif bool(d["unknown_is_int"][0]):
                unknown_label = int(raw_unk)
            else:
                unknown_label = raw_unk
            img_size = (int(d["image_size"][0]), int(d["image_size"][1]))
            equalize = bool(d["equalize"][0])

            pca = EigenfacePCA(n_components=n_comp, eps=float(d["eps"][0]))
            pca.mean_ = np.array(d["mean"], dtype=np.float64)
            pca.eigenvalues_ = np.array(d["eigenvalues"], dtype=np.float64)
            pca.eigenfaces_ = np.array(d["eigenfaces"])
            pca.explained_variance_ratio_ = np.array(
                d["explained_variance_ratio"], dtype=np.float64
            )
            pca.total_variance_ = float(d["total_variance"][0])
            pca.n_samples_ = int(d["n_samples"][0])
            pca.n_features_ = int(d["n_features"][0])
            pca.image_shape_ = image_shape

            rec = cls(
                n_components=n_comp,
                metric=metric,
                threshold=threshold,
                unknown_label=unknown_label,
                image_size=img_size,
                equalize=equalize,
            )
            rec.pca = pca
            rec.train_projections_ = np.array(d["train_projections"], dtype=np.float64)
            rec.train_labels_ = np.array(d["train_labels"])
        return rec


def recognize_detected_faces(
    image: np.ndarray,
    detector: Any,
    recognizer: EigenfaceRecognizer,
    n_components: int | None = None,
    include_reconstruction_error: bool = False,
) -> list[DetectedFaceRecognition]:
    """Pipeline integration helper: detect faces with Member 2's detector and recognize them.

    Parameters
    ----------
    image:
        Raw image array (gray, BGR, or BGRA), e.g. from ``face_detection.read_image``.
    detector:
        An initialized ``face_detection.FaceDetector`` instance.
    recognizer:
        A fitted or loaded ``EigenfaceRecognizer`` instance.
    """
    detection = detector.detect(image)
    if not detection.faces:
        return []
    crops = [detector.crop(image, face) for face in detection.faces]
    preds, preprocessed = recognizer.predict_crops(
        crops,
        n_components=n_components,
        include_reconstruction_error=include_reconstruction_error,
    )
    return [
        DetectedFaceRecognition(face=face, preprocessed_face=proc, prediction=pred)
        for face, proc, pred in zip(detection.faces, preprocessed, preds)
    ]
