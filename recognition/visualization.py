"""Visualization helpers for Eigenfaces PCA analysis and recognition results."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluation import OpenSetResult
from .pca import EigenfacePCA
from .recognizer import EigenfaceRecognizer


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _normalize_for_display(img: np.ndarray) -> np.ndarray:
    lo = float(img.min())
    hi = float(img.max())
    if hi - lo < 1e-12:
        return np.zeros_like(img, dtype=np.float64)
    return (img - lo) / (hi - lo)


def plot_mean_face(pca: EigenfacePCA, save_path: str | Path) -> Path:
    """Save visualization of the training mean face."""
    out = _ensure_parent(save_path)
    mean_img = pca.mean_face_image()
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    im = ax.imshow(mean_img, cmap="gray")
    ax.set_title(f"Training Mean Face (N={pca.n_samples_})")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_eigenfaces(
    pca: EigenfacePCA,
    save_path: str | Path,
    n_eigenfaces: int = 16,
    ncols: int = 4,
) -> Path:
    """Save a grid of the first ``n_eigenfaces`` principal components."""
    out = _ensure_parent(save_path)
    k = min(int(n_eigenfaces), pca.max_components)
    imgs = pca.eigenface_images(k)
    var_ratios = pca.explained_variance_ratio_[:k] * 100.0  # type: ignore[index]

    nrows = int(np.ceil(k / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for i in range(k):
        ax = axes_flat[i]
        ax.imshow(_normalize_for_display(imgs[i]), cmap="gray")
        ax.set_title(f"PC {i + 1} ({var_ratios[i]:.2f}%)", fontsize=9)
        ax.axis("off")
    for ax in axes_flat[k:]:
        ax.axis("off")

    fig.suptitle(f"Top {k} Eigenfaces (Training PCA)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_reconstructions(
    pca: EigenfacePCA,
    images: np.ndarray,
    labels: Sequence[int | str] | None,
    k_values: Sequence[int],
    save_path: str | Path,
) -> Path:
    """Save original vs reconstructed faces across increasing numbers of components K."""
    out = _ensure_parent(save_path)
    ks = [int(k) for k in k_values if 1 <= int(k) <= pca.max_components]
    n_imgs = len(images)
    ncols = 1 + len(ks)

    fig, axes = plt.subplots(n_imgs, ncols, figsize=(2.1 * ncols, 2.3 * n_imgs))
    if n_imgs == 1:
        axes = axes[None, :]

    for r in range(n_imgs):
        orig = images[r]
        axes[r, 0].imshow(orig, cmap="gray", vmin=0.0, vmax=1.0)
        lbl = f"s{labels[r]}" if labels is not None else f"Sample {r + 1}"
        axes[r, 0].set_title(f"Original ({lbl})", fontsize=9)
        axes[r, 0].axis("off")

        for c, k in enumerate(ks, start=1):
            recon = pca.reconstruct(orig[None, :, :], n_components=k, as_images=True)[0]
            rmse = float(np.sqrt(np.mean((orig - recon) ** 2)))
            axes[r, c].imshow(np.clip(recon, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
            axes[r, c].set_title(f"K={k}\nRMSE={rmse:.3f}", fontsize=8.5)
            axes[r, c].axis("off")

    fig.suptitle("Original vs PCA Reconstruction Across Number of Components (K)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_recognition_examples(
    recognizer: EigenfaceRecognizer,
    X_query: np.ndarray,
    y_query: Sequence[int | str],
    X_train: np.ndarray,
    save_path: str | Path,
    n_components: int | None = None,
    n_correct: int = 4,
    n_incorrect: int = 4,
    detected_mask: np.ndarray | None = None,
) -> Path:
    """Save side-by-side query vs nearest-neighbor match for correct and error cases."""
    out = _ensure_parent(save_path)
    preds = recognizer.predict_batch(X_query, n_components=n_components, threshold=None)
    y_arr = np.asarray(y_query)
    det = np.ones(len(y_arr), dtype=bool) if detected_mask is None else np.asarray(detected_mask, dtype=bool)

    correct_idx = [
        i for i, p in enumerate(preds) if p.matched_train_label == y_arr[i]
    ]
    incorrect_idx = [
        i for i, p in enumerate(preds) if p.matched_train_label != y_arr[i]
    ]

    # Prefer detected faces so real face confusions are shown before fallback crops.
    correct_idx.sort(key=lambda i: (not bool(det[i]), preds[i].distance))
    incorrect_idx.sort(key=lambda i: (not bool(det[i]), preds[i].distance))

    sel_corr = correct_idx[:n_correct]
    sel_inc = incorrect_idx[:n_incorrect]
    nrows = max(len(sel_corr), len(sel_inc), 1)

    fig, axes = plt.subplots(nrows, 4, figsize=(10.5, 2.5 * nrows))
    if nrows == 1:
        axes = axes[None, :]

    col_titles = [
        "Correct Query",
        "Nearest Train Match",
        "Incorrect Query",
        "Nearest Train Match",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].text(
            0.5,
            1.18,
            title,
            transform=axes[0, c].transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    for r in range(nrows):
        for c in range(4):
            axes[r, c].axis("off")

        if r < len(sel_corr):
            qi = sel_corr[r]
            p = preds[qi]
            axes[r, 0].imshow(X_query[qi], cmap="gray", vmin=0.0, vmax=1.0)
            axes[r, 0].set_title(f"True: {y_arr[qi]}", fontsize=8.5, color="#15803d")
            axes[r, 1].imshow(X_train[p.matched_train_index], cmap="gray", vmin=0.0, vmax=1.0)
            axes[r, 1].set_title(
                f"Pred: {p.identity}\nd={p.distance:.2f} | sim={p.similarity:.3f}",
                fontsize=8,
                color="#15803d",
            )

        if r < len(sel_inc):
            qi = sel_inc[r]
            p = preds[qi]
            axes[r, 2].imshow(X_query[qi], cmap="gray", vmin=0.0, vmax=1.0)
            axes[r, 2].set_title(f"True: {y_arr[qi]}", fontsize=8.5, color="#b91c1c")
            axes[r, 3].imshow(X_train[p.matched_train_index], cmap="gray", vmin=0.0, vmax=1.0)
            axes[r, 3].set_title(
                f"Pred: {p.identity}\nd={p.distance:.2f} | sim={p.similarity:.3f}",
                fontsize=8,
                color="#b91c1c",
            )

    k_used = recognizer.active_n_components if n_components is None else n_components
    fig.suptitle(
        f"Recognition Examples (K={k_used}, metric={recognizer.metric})",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_k_sweep(
    val_rows: Sequence[dict],
    test_rows: Sequence[dict] | None,
    save_path: str | Path,
) -> Path:
    """Plot closed-set accuracy and cumulative explained variance across K."""
    out = _ensure_parent(save_path)
    ks = [r["n_components"] for r in val_rows]
    val_acc = [r["accuracy"] * 100.0 for r in val_rows]
    cum_var = [r["cumulative_variance_ratio"] * 100.0 for r in val_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(ks, val_acc, marker="o", linewidth=2, label="Validation Accuracy")
    if test_rows:
        t_ks = [r["n_components"] for r in test_rows]
        t_acc = [r["accuracy"] * 100.0 for r in test_rows]
        ax1.plot(t_ks, t_acc, marker="s", linewidth=2, linestyle="--", label="Test Accuracy")
    ax1.set_xlabel("Number of Principal Components (K)")
    ax1.set_ylabel("Closed-Set Accuracy (%)")
    ax1.set_title("Recognition Accuracy vs K")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(ks, cum_var, marker="o", color="#2563eb", linewidth=2)
    ax2.set_xlabel("Number of Principal Components (K)")
    ax2.set_ylabel("Cumulative Explained Variance (%)")
    ax2.set_title("Training Variance Retained vs K")
    ax2.set_ylim(0, 102)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_open_set_roc(res: OpenSetResult, save_path: str | Path) -> Path:
    """Plot known vs impostor distance distributions and the resulting ROC curve."""
    out = _ensure_parent(save_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.hist(res.known_distances, bins=35, alpha=0.65, density=True, label="Known Test Faces")
    ax1.hist(res.impostor_distances, bins=35, alpha=0.65, density=True, label="Impostor Faces")
    ax1.axvline(res.eer_threshold, color="black", linestyle="--", label=f"EER thr={res.eer_threshold:.2f}")
    ax1.set_xlabel(f"PCA Nearest-Neighbor Distance ({res.metric})")
    ax1.set_ylabel("Density")
    ax1.set_title("Known vs Impostor Distance Distribution")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(res.far, res.tar, linewidth=2, label=f"ROC (AUC={res.auc:.3f}, EER={res.eer:.3f})")
    ax2.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Random")
    ax2.set_xlabel("False Acceptance Rate (FAR)")
    ax2.set_ylabel("True Acceptance Rate (TAR)")
    ax2.set_title(f"Open-Set ROC Curve (K={res.n_components})")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
