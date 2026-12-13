"""Evaluate a saved Eigenfaces model, run K-sweep & ROC experiments, and generate plots.

Usage (from repository root):
    python -m scripts.evaluate_recognizer
    python -m scripts.evaluate_recognizer --model models/recognition/eigenfaces_model.npz
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_loader import load_split  # noqa: E402
from face_detection import FaceDetector, read_image  # noqa: E402
from recognition import (  # noqa: E402
    VALID_METRICS,
    EigenfaceRecognizer,
    evaluate_closed_set,
    evaluate_k_sweep,
    evaluate_open_set,
    plot_eigenfaces,
    plot_k_sweep,
    plot_mean_face,
    plot_open_set_roc,
    plot_recognition_examples,
    plot_reconstructions,
    recognize_detected_faces,
)

DEFAULT_MODEL_PATH = ROOT / "models" / "recognition" / "eigenfaces_model.npz"
DEFAULT_RESULTS_DIR = ROOT / "results" / "recognition"
DEFAULT_K_VALUES = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 800, 1200]
RECON_K_VALUES = [5, 15, 50, 150, 300, 600]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved Eigenfaces model and produce metrics/visualizations."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--k-values", type=int, nargs="+", default=DEFAULT_K_VALUES)
    parser.add_argument(
        "--skip-detector-e2e",
        action="store_true",
        help="Skip end-to-end FaceDetector check on raw images in data/raw/.",
    )
    return parser.parse_args(argv)


def _evaluate_raw_e2e(
    recognizer: EigenfaceRecognizer,
    test_paths: np.ndarray,
    test_labels: np.ndarray,
) -> dict:
    """Run Member 2's FaceDetector + recognition on available raw test photos."""
    raw_dir = ROOT / "data" / "raw"
    pattern = re.compile(r"^(\d+)-(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)

    available: list[tuple[Path, int]] = []
    for p_str, lbl in zip(test_paths, test_labels):
        name = Path(str(p_str).replace("\\", "/")).name
        cand = raw_dir / name
        if cand.is_file() and pattern.match(name):
            available.append((cand, int(lbl)))

    if not available:
        return {
            "available_raw_test_images": 0,
            "detected_images": 0,
            "correct_on_detected": 0,
            "accuracy_on_detected": None,
            "end_to_end_accuracy": None,
        }

    detector = FaceDetector()
    detected_images = 0
    correct_on_detected = 0
    examples: list[dict] = []

    for img_path, true_id in available:
        img = read_image(img_path)
        recs = recognize_detected_faces(img, detector, recognizer)
        if not recs:
            continue
        detected_images += 1
        # Pick largest detected face (same convention as FaceDetector.crop_fn).
        primary = max(recs, key=lambda r: r.face.size)
        is_correct = int(primary.prediction.matched_train_label) == true_id
        if is_correct:
            correct_on_detected += 1
        if len(examples) < 10:
            examples.append(
                {
                    "file": img_path.name,
                    "true_id": true_id,
                    "predicted_id": int(primary.prediction.identity),
                    "distance": round(primary.prediction.distance, 4),
                    "similarity": round(primary.prediction.similarity, 4),
                    "correct": is_correct,
                }
            )

    n_avail = len(available)
    return {
        "available_raw_test_images": n_avail,
        "detected_images": detected_images,
        "detection_rate": detected_images / n_avail,
        "correct_on_detected": correct_on_detected,
        "accuracy_on_detected": (
            correct_on_detected / detected_images if detected_images else None
        ),
        "end_to_end_accuracy": correct_on_detected / n_avail,
        "sample_predictions": examples,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model.is_file():
        raise FileNotFoundError(
            f"Model file not found: {args.model}. Run scripts.train_recognizer first."
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    recognizer = EigenfaceRecognizer.load(args.model)
    assert recognizer.pca is not None

    X_train, y_train, _ = load_split("train")
    X_val, y_val, _, det_val = load_split("val", with_detected=True)
    X_test, y_test, paths_test, det_test = load_split("test", with_detected=True)
    X_imp, y_imp, _ = load_split("impostor")

    active_k = recognizer.active_n_components
    val_eval = evaluate_closed_set(
        recognizer, X_val, y_val, n_components=active_k, detected_mask=det_val
    )
    test_eval = evaluate_closed_set(
        recognizer, X_test, y_test, n_components=active_k, detected_mask=det_test
    )

    k_sweep_val = evaluate_k_sweep(
        recognizer, X_val, y_val, args.k_values, detected_mask=det_val
    )
    k_sweep_test = evaluate_k_sweep(
        recognizer, X_test, y_test, args.k_values, detected_mask=det_test
    )

    metric_comparison_val = {}
    metric_comparison_test = {}
    for m in VALID_METRICS:
        metric_comparison_val[m] = evaluate_closed_set(
            recognizer, X_val, y_val, n_components=active_k, metric=m, detected_mask=det_val
        ).to_dict()
        metric_comparison_test[m] = evaluate_closed_set(
            recognizer, X_test, y_test, n_components=active_k, metric=m, detected_mask=det_test
        ).to_dict()

    open_set_val = evaluate_open_set(
        recognizer, X_val, y_val, X_imp, n_components=active_k
    )
    open_set_test = evaluate_open_set(
        recognizer, X_test, y_test, X_imp, n_components=active_k
    )

    e2e_summary = (
        None
        if args.skip_detector_e2e
        else _evaluate_raw_e2e(recognizer, paths_test, y_test)
    )

    # Visualizations
    plot_mean_face(recognizer.pca, args.results_dir / "mean_face.png")
    plot_eigenfaces(recognizer.pca, args.results_dir / "eigenfaces.png", n_eigenfaces=16)

    # Pick 3 distinct subjects (detected faces where possible) for reconstruction grid.
    recon_indices: list[int] = []
    seen_subjects: set[int] = set()
    for i in np.linspace(0, len(X_test) - 1, min(len(X_test), 30), dtype=int):
        sid = int(y_test[i])
        if det_test[i] and sid not in seen_subjects:
            recon_indices.append(int(i))
            seen_subjects.add(sid)
        if len(recon_indices) == 3:
            break
    if len(recon_indices) < 3:
        recon_indices = list(range(min(3, len(X_test))))
    plot_reconstructions(
        recognizer.pca,
        X_test[recon_indices],
        y_test[recon_indices],
        RECON_K_VALUES,
        args.results_dir / "reconstruction_vs_k.png",
    )
    plot_recognition_examples(
        recognizer,
        X_test,
        y_test,
        X_train,
        args.results_dir / "recognition_examples.png",
        n_components=active_k,
        n_correct=4,
        n_incorrect=4,
        detected_mask=det_test,
    )
    plot_k_sweep(k_sweep_val, k_sweep_test, args.results_dir / "accuracy_vs_k.png")
    plot_open_set_roc(open_set_test, args.results_dir / "roc_impostor.png")

    summary = {
        "model_path": str(args.model),
        "active_n_components": active_k,
        "metric": recognizer.metric,
        "max_pca_rank": recognizer.pca.max_components,
        "active_cumulative_variance_ratio": float(
            recognizer.pca.cumulative_variance_ratio(active_k)[-1]
        ),
        "val_closed_set": val_eval.to_dict(),
        "test_closed_set": test_eval.to_dict(),
        "k_sweep_val": k_sweep_val,
        "k_sweep_test": k_sweep_test,
        "metric_comparison_val": metric_comparison_val,
        "metric_comparison_test": metric_comparison_test,
        "open_set_val": open_set_val.to_dict(),
        "open_set_test": open_set_test.to_dict(),
        "end_to_end_raw_detector": e2e_summary,
    }
    summary_path = args.results_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Evaluated model (K={active_k}, metric={recognizer.metric}):")
    print(
        f"  Val  accuracy : {val_eval.accuracy * 100:.2f}% "
        f"({val_eval.n_correct}/{val_eval.n_total})"
    )
    print(
        f"  Test accuracy : {test_eval.accuracy * 100:.2f}% "
        f"({test_eval.n_correct}/{test_eval.n_total}) "
        f"[detected={test_eval.detected_accuracy * 100:.2f}%, "
        f"fallback={test_eval.fallback_accuracy * 100:.2f}%]"
    )
    print(
        f"  Open-set test : AUC={open_set_test.auc:.4f}, "
        f"EER={open_set_test.eer * 100:.2f}% @ thr={open_set_test.eer_threshold:.3f}"
    )
    if e2e_summary is not None:
        print(
            f"  E2E raw test  : {e2e_summary['detected_images']}/"
            f"{e2e_summary['available_raw_test_images']} detected, "
            f"acc_on_detected={e2e_summary['accuracy_on_detected'] * 100:.2f}%"
            if e2e_summary["accuracy_on_detected"] is not None
            else f"  E2E raw test  : {e2e_summary}"
        )
    print(f"  Summary JSON  : {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
