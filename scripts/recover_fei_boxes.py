"""Recover ground-truth face boxes for the FEI raw images (Member 2 annotation tool).

FEI ships no face bounding boxes. Member 1's preprocessing, however, stored for
every raw image the 100x100 crop it produced:

    crop = equalizeHist(resize(gray[y:y+s, x:x+s], 100x100))

This script inverts that step: for each raw image whose crop came from a real
detection (``detected == True``) it searches for the square box (x, y, s) that
reproduces the stored crop.

1. Coarse search: normalised cross-correlation (cv2.matchTemplate) of the crop,
   resized to every candidate size s, against the raw grayscale image.
   Histogram equalisation is a monotonic intensity map, so the correlation peak
   still sits at the true location.
2. Exact refinement: around the coarse peak, re-run Member 1's exact pipeline on
   every (x +- 3, y +- 3, s +- 3) box and keep the one with the smallest mean
   absolute difference to the stored crop.

The result is written to ``data/detection/annotations/fei_raw_boxes.csv``. These boxes
inherit the framing of Member 1's placeholder cropper; they are used only as
ground truth for training-negative mining and evaluation, never as a detector.

These boxes are RECOVERED, not hand-drawn: they exist only where Member 1's OpenCV cropper
fired (``detected == True``). Photos where it did not (profile poses, misses) get ``has_box = 0``
and are never used as negatives; they are excluded from recall. Optional hand-verified boxes go
in ``data/detection/annotations/manual_boxes.csv`` (see docs) and are reported separately by the evaluation.

Usage:  python scripts/recover_fei_boxes.py            # only photos not yet in the CSV (resumable)
        python scripts/recover_fei_boxes.py --force    # recompute everything (about 25 min for 2,800)
"""
from pathlib import Path
import argparse
import csv
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_paths import BOXES_CSV as OUT, PROCESSED as PROC, RAW  # noqa: E402


def member1_crop(gray, x, y, s):
    """Member 1's exact crop pipeline (uint8 output, before /255)."""
    face = cv2.resize(gray[y:y + s, x:x + s], (100, 100), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(face)


def recover(gray, crop_u8, sizes=range(80, 400, 4)):
    H, W = gray.shape
    best = (-2.0, None)
    for s in sizes:
        if s >= min(H, W):
            break
        tpl = cv2.resize(crop_u8, (s, s), interpolation=cv2.INTER_LINEAR)
        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (mx, (loc[0], loc[1], s))
    ncc, (x0, y0, s0) = best
    target = crop_u8.astype(np.int16)
    best_err, best_box = 1e9, None
    for s in range(s0 - 4, s0 + 5):
        for y in range(max(0, y0 - 4), y0 + 5):
            for x in range(max(0, x0 - 4), x0 + 5):
                if y + s > H or x + s > W:
                    continue
                err = np.abs(member1_crop(gray, x, y, s).astype(np.int16) - target).mean()
                if err < best_err:
                    best_err, best_box = err, (x, y, s)
    return best_box, ncc, best_err


def typed(r):
    """CSV strings -> the types main() writes, so reused rows behave like fresh ones."""
    for k in ("subject", "image_id", "has_box", "x", "y", "w", "h"):
        r[k] = int(r[k])
    for k in ("ncc", "mae"):
        r[k] = float(r[k])
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="recompute boxes already in the CSV")
    a = ap.parse_args()
    old = {}
    if OUT.exists() and not a.force:
        with open(OUT, newline="") as f:
            old = {r["file"]: typed(r) for r in csv.DictReader(f)}
    rows = []
    for split in ("train", "val", "test", "impostor"):
        d = np.load(PROC / f"{split}.npz", allow_pickle=True)
        for X, subj, img_id, det, p in zip(d["X"], d["y"], d["image_id"], d["detected"], d["paths"]):
            name = str(p).replace("\\", "/").split("/")[-1]
            path = RAW / name
            if not path.exists():
                continue
            if name in old:
                rows.append(old[name])
                continue
            row = dict(file=name, subject=int(subj), image_id=int(img_id), split=split,
                       has_box=int(bool(det)), x=-1, y=-1, w=-1, h=-1, ncc=0.0, mae=-1.0)
            if det:
                gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                crop = np.round(X * 255).astype(np.uint8)
                (x, y, s), ncc, mae = recover(gray, crop)
                row.update(x=x, y=y, w=s, h=s, ncc=round(float(ncc), 4), mae=round(float(mae), 3))
            rows.append(row)
            print(f"{name:10s} {split:8s} det={det!s:5s} box={row['x'],row['y'],row['w']} "
                  f"ncc={row['ncc']} mae={row['mae']}", file=sys.stderr)
    rows.sort(key=lambda r: (int(r["subject"]), int(r["image_id"])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    boxed = [r for r in rows if r["has_box"]]
    maes = np.array([r["mae"] for r in boxed])
    print(f"{len(rows)} raw images, {len(boxed)} with boxes; "
          f"reconstruction MAE (grey levels) median={np.median(maes):.2f} max={maes.max():.2f}")
    report_coverage(rows)


def report_coverage(rows):
    """Missing annotations per detector split (needs data/detection/detector_subjects.json)."""
    from face_detection.dataset import annotation_coverage
    from face_detection.splits import SPLIT_FILE, load_split
    if not SPLIT_FILE.exists():
        return
    sp = load_split()
    print("\nannotation coverage per detector split (photos on disk):")
    for name in ("train", "val", "test"):
        c = annotation_coverage(sp.role(name), rows)
        print(f"  {name:5s}: {c['on_disk']:4d} of {c['manifest_images']:4d} photos on disk, "
              f"{c['with_box']} with a box, {c['no_box']} without (excluded from recall and from negatives)")


if __name__ == "__main__":
    main()
