"""Verify the FEI raw images in data/raw/ (Member 2).

    python scripts/check_dataset.py             # fast: file names against Member 1's manifest
    python scripts/check_dataset.py --decode    # also open every image (about a minute)
    python scripts/check_dataset.py --json report.json

Reports missing files, duplicates (the same subject/image under two names or two folders),
files outside the manifest, images in sub-folders (the other scripts expect a flat data/raw/),
subjects with fewer images than expected, and optionally unreadable files. Exit code 0 only if
the full dataset (2,800 images, 200 subjects x 14) is in place.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from face_detection.dataset import RAW_DIR, check_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    r = check_dataset(a.raw_dir, decode=a.decode)
    show = lambda xs, n=12: ", ".join(map(str, xs[:n])) + (f" ... (+{len(xs) - n} more)" if len(xs) > n else "")
    print(f"folder: {r['raw_dir']}")
    print(f"expected {r['expected_images']} images ({r['expected_subjects']} subjects) per Member 1's manifest")
    print(f"present  {r['images_present']} images; {r['subjects_fully_present']} subjects complete")
    if r["missing"]:
        print(f"MISSING  {r['n_missing']}: {show(r['missing'])}")
    if r["subjects_incomplete"]:
        inc = {s: n for s, n in r["subjects_incomplete"].items() if n}
        print(f"incomplete subjects: {len(r['subjects_incomplete'])} "
              f"({len(inc)} with some images, {len(r['subjects_incomplete']) - len(inc)} with none)")
    if r["duplicates"]:
        print(f"DUPLICATES {len(r['duplicates'])}: {show(list(r['duplicates'].items()), 5)}")
    if r["extra_not_in_manifest"]:
        print(f"not in manifest: {show(r['extra_not_in_manifest'])}")
    if r["nested_not_flat"]:
        print(f"IN SUB-FOLDERS ({len(r['nested_not_flat'])}): move them directly into {r['raw_dir']}: "
              f"{show(r['nested_not_flat'])}")
    if r["unmatched_image_files"]:
        print(f"image files whose name is not <subject>-<image>.jpg: {show(r['unmatched_image_files'])}")
    if r["decoded"]:
        print(f"unreadable: {len(r['unreadable'])} {show(r['unreadable'])}")
    print("RESULT:", "complete" if r["complete"] else "INCOMPLETE - results on this data are not full-dataset results")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))
    sys.exit(0 if r["complete"] else 1)


if __name__ == "__main__":
    main()
