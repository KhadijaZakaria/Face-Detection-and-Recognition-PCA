"""Run the trained Viola-Jones detector on new images (Member 2).

    python scripts/detect_images.py photo.jpg                     # one image
    python scripts/detect_images.py data/raw/104-*.jpg other/     # files, globs shell-expanded, folders
    python scripts/detect_images.py imgs/ --out my_run --min-neighbors 3

For every image it writes, under ``--out`` (default ``detections/``):

    annotated/<name>.jpg          the image with boxes and confidences
    faces/<name>_NN.png           one 100x100 crop per face, Member 1's format
                                  (grayscale, INTER_AREA resize, equalizeHist)
    detections.csv                file, face, x, y, w, h, confidence, neighbors, time_ms

No model is trained here: the cascade is read from ``--model``
(default ``models/detection/viola_jones_fei.json``). Unreadable files are reported and skipped.
"""
import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from face_detection import DEFAULT_MODEL, DetectionParams, FaceDetector, extract_face  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        else:
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--out", default="detections")
    ap.add_argument("--min-neighbors", type=int, help="votes needed per face (default 8; 1-3 = higher recall)")
    ap.add_argument("--scale-factor", type=float, help="pyramid ratio (default 1.2)")
    ap.add_argument("--step", type=int, help="window stride (default 1; 2 is about 2x faster)")
    ap.add_argument("--min-size", type=int, help="smallest face side in pixels (default 40)")
    a = ap.parse_args()

    overrides = {k: v for k, v in dict(min_neighbors=a.min_neighbors, scale_factor=a.scale_factor,
                                       step=a.step, min_size=a.min_size).items() if v is not None}
    params = replace(DetectionParams(), **overrides)
    detector = FaceDetector.load(a.model, params)

    out = Path(a.out)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    (out / "faces").mkdir(parents=True, exist_ok=True)
    rows, total, skipped = [], 0, 0
    files = collect(a.inputs)
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"skip {f}: not a readable image", file=sys.stderr)
            skipped += 1
            continue
        try:
            res = detector.detect(img)
        except ValueError as exc:
            print(f"skip {f}: {exc}", file=sys.stderr)
            skipped += 1
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for i, d in enumerate(res.faces, 1):
            cv2.rectangle(img, (d.x, d.y), (d.x + d.w, d.y + d.h), (80, 220, 60), 3)
            cv2.putText(img, f"{d.confidence:.2f}", (d.x + 4, max(20, d.y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 220, 60), 2, cv2.LINE_AA)
            crop = extract_face(gray, d.box, as_float=False)
            cv2.imwrite(str(out / "faces" / f"{f.stem}_{i:02d}.png"), crop)
            rows.append([f.name, i, d.x, d.y, d.w, d.h, f"{d.confidence:.4f}", d.neighbors, f"{res.time_ms:.1f}"])
        if not res.faces:
            rows.append([f.name, 0, "", "", "", "", "", "", f"{res.time_ms:.1f}"])
        cv2.imwrite(str(out / "annotated" / f"{f.stem}.jpg"), img)
        total += len(res.faces)
        print(f"{f.name}: {len(res.faces)} face(s), {res.time_ms:.0f} ms")

    with open(out / "detections.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "face", "x", "y", "w", "h", "confidence", "neighbors", "time_ms"])
        w.writerows(rows)
    print(f"{total} face(s) in {len(files) - skipped} image(s); results in {out}/")


if __name__ == "__main__":
    main()
