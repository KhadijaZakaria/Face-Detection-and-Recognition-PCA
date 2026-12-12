"""Single definition of every shared path in the project (all members import from here).

Paths are resolved from this file's location, so they do not depend on the current folder.
Member 1's notebook and ``dataset_loader.py`` still use ``Path("data/...")`` relative to the
repository root; they point at the same folders, so run them from the repo root.

    data/raw/              Member 1  original FEI photos (shared, one copy)
    data/processed/        Member 1  100x100 crops (*.npz) and train_mean_face.npy
    data/splits/           Member 1  RECOGNITION split (image-wise) + manifest all_images.csv
    data/detection/        Member 2  DETECTION split (subject-wise) + face-box annotations
    models/detection/      Member 2  trained Viola-Jones cascade
    models/recognition/    Member 3  PCA / Eigenfaces model
    results/<area>/        generated metrics: detection (M2), recognition (M3), end_to_end (M4)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data"
RAW = DATA / "raw"                                   # Member 1
PROCESSED = DATA / "processed"                       # Member 1
SPLITS_RECOGNITION = DATA / "splits"                 # Member 1: train/val/test/impostor CSVs, split_info.json
MANIFEST_CSV = SPLITS_RECOGNITION / "all_images.csv"
RECOGNITION_SPLIT_INFO = SPLITS_RECOGNITION / "split_info.json"

DETECTION_DIR = DATA / "detection"                   # Member 2
DETECTOR_SPLIT = DETECTION_DIR / "detector_subjects.json"
ANNOTATIONS_DIR = DETECTION_DIR / "annotations"
BOXES_CSV = ANNOTATIONS_DIR / "fei_raw_boxes.csv"
MANUAL_BOXES_CSV = ANNOTATIONS_DIR / "manual_boxes.csv"

MODELS = ROOT / "models"
MODELS_DETECTION = MODELS / "detection"              # Member 2
DETECTOR_MODEL = MODELS_DETECTION / "viola_jones_fei.json"
MODELS_RECOGNITION = MODELS / "recognition"          # Member 3 (created by their training script)

RESULTS = ROOT / "results"
RESULTS_DETECTION = RESULTS / "detection"            # Member 2
RESULTS_RECOGNITION = RESULTS / "recognition"        # Member 3
RESULTS_END_TO_END = RESULTS / "end_to_end"          # Member 4
