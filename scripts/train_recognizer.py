"""Train and save the Eigenfaces PCA recognition model on the FEI training split.

Usage (from repository root):
    python -m scripts.train_recognizer --n-components 150 --metric euclidean
    python -m scripts.train_recognizer --tune-k --metric euclidean
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_loader import load_split  # noqa: E402
from recognition import (  # noqa: E402
    VALID_METRICS,
    EigenfaceRecognizer,
    evaluate_k_sweep,
)

DEFAULT_MODEL_PATH = ROOT / "models" / "recognition" / "eigenfaces_model.npz"
DEFAULT_K_GRID = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit Eigenfaces PCA recognizer on training data only and save model."
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=150,
        help="Number of principal components K to select (default: 150).",
    )
    parser.add_argument(
        "--tune-k",
        action="store_true",
        help="Select K that maximizes validation accuracy (fits PCA on train only).",
    )
    parser.add_argument(
        "--k-grid",
        type=int,
        nargs="+",
        default=DEFAULT_K_GRID,
        help="Candidate K values when --tune-k is enabled.",
    )
    parser.add_argument(
        "--metric",
        choices=VALID_METRICS,
        default="euclidean",
        help="Distance metric in PCA space (default: euclidean).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional open-set distance threshold for unknown rejection.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Where to save the trained .npz model (default: {DEFAULT_MODEL_PATH}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    t0 = time.perf_counter()
    X_train, y_train, _ = load_split("train")
    recognizer = EigenfaceRecognizer(
        n_components=None,
        metric=args.metric,
        threshold=args.threshold,
    ).fit(X_train, y_train)
    fit_ms = (time.perf_counter() - t0) * 1000.0

    assert recognizer.pca is not None
    selected_k = min(args.n_components, recognizer.pca.max_components)

    if args.tune_k:
        X_val, y_val, _ = load_split("val")
        rows = evaluate_k_sweep(recognizer, X_val, y_val, args.k_grid, metric=args.metric)
        best = max(rows, key=lambda r: (r["accuracy"], -r["n_components"]))
        selected_k = int(best["n_components"])
        print(
            f"[tune-k] Best validation K={selected_k}: "
            f"val_acc={best['accuracy'] * 100:.2f}% "
            f"(var={best['cumulative_variance_ratio'] * 100:.2f}%)"
        )

    recognizer.set_n_components(selected_k)
    saved_path = recognizer.save(args.output)
    cum_var = float(recognizer.pca.cumulative_variance_ratio(selected_k)[-1]) * 100.0

    print(f"Trained EigenfaceRecognizer in {fit_ms:.1f} ms")
    print(f"  Train samples : {len(X_train)} across {len(set(map(int, y_train)))} subjects")
    print(f"  Image shape   : {X_train.shape[1:]}")
    print(f"  Max PCA rank  : {recognizer.pca.max_components}")
    print(f"  Selected K    : {selected_k} ({cum_var:.2f}% training variance retained)")
    print(f"  Metric        : {recognizer.metric}")
    print(f"  Model saved   : {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
