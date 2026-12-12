"""Checks of the FEI raw images in ``data/raw/`` and of the box annotations (Member 2).

File naming follows Member 1's notebook, which finds images with the regular expression
``^(\\d+)-(\\d+)\\.(jpg|jpeg)$`` (case-insensitive) anywhere under ``data/raw``
and records them in ``data/splits/all_images.csv`` (the manifest). That manifest, not an
assumed ``200 x 14`` layout, defines which (subject, image) pairs must exist. Nothing here
writes to Member 1's files.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import cv2

from project_paths import BOXES_CSV, MANIFEST_CSV, MANUAL_BOXES_CSV, RAW as RAW_DIR, ROOT  # noqa: E402,F401

FILENAME_RE = re.compile(r"^(\d+)-(\d+)\.(jpg|jpeg)$", re.IGNORECASE)   # same as Member 1
EXPECTED_SUBJECTS, EXPECTED_PER_SUBJECT = 200, 14


def load_manifest(path=MANIFEST_CSV) -> dict:
    """{(subject, image): file name} from Member 1's manifest."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[(int(r["subject_id"]), int(r["image_id"]))] = r["path"].replace("\\", "/").split("/")[-1]
    return out


def check_dataset(raw_dir=RAW_DIR, manifest_path=MANIFEST_CSV, decode: bool = False) -> dict:
    """Compare the folder with the manifest. ``complete`` is True only if all of it is in place."""
    raw_dir = Path(raw_dir)
    manifest = load_manifest(manifest_path) if Path(manifest_path).exists() else {}
    found, unmatched = defaultdict(list), []
    for p in sorted(raw_dir.rglob("*")) if raw_dir.exists() else []:
        if not p.is_file() or p.name.startswith("."):
            continue
        m = FILENAME_RE.match(p.name)
        if m:
            found[(int(m.group(1)), int(m.group(2)))].append(p)
        elif p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif"}:
            unmatched.append(str(p.relative_to(raw_dir)))

    expected = set(manifest) if manifest else {(s, i) for s in range(1, EXPECTED_SUBJECTS + 1)
                                               for i in range(1, EXPECTED_PER_SUBJECT + 1)}
    present = {k for k, v in found.items() if any(q.parent == raw_dir for q in v)}
    missing = sorted(expected - set(found))
    nested_only = sorted(k for k, v in found.items() if all(q.parent != raw_dir for q in v))
    duplicates = {f"{k[0]}-{k[1]}": [str(q.relative_to(raw_dir)) for q in v]
                  for k, v in found.items() if len(v) > 1}
    extra = sorted(k for k in found if k not in expected)
    per_subject = defaultdict(int)
    for s, _ in present & expected:
        per_subject[s] += 1
    subjects_expected = sorted({s for s, _ in expected})
    incomplete = {s: per_subject.get(s, 0) for s in subjects_expected
                  if per_subject.get(s, 0) < sum(1 for k in expected if k[0] == s)}
    unreadable = []
    if decode:
        for k in sorted(present & expected):
            p = raw_dir / (manifest.get(k) or found[k][0].name)
            if cv2.imread(str(p)) is None:
                unreadable.append(p.name)
    rep = dict(
        raw_dir=str(raw_dir), manifest_images=len(manifest), expected_images=len(expected),
        expected_subjects=len(subjects_expected), images_present=len(present & expected),
        subjects_fully_present=len(subjects_expected) - len(incomplete),
        missing=[f"{s}-{i:02d}" for s, i in missing], n_missing=len(missing),
        duplicates=duplicates, extra_not_in_manifest=[f"{s}-{i}" for s, i in extra],
        nested_not_flat=[f"{s}-{i}" for s, i in nested_only],
        unmatched_image_files=unmatched[:50], subjects_incomplete=incomplete,
        unreadable=unreadable, decoded=bool(decode))
    rep["complete"] = bool(len(expected) == EXPECTED_SUBJECTS * EXPECTED_PER_SUBJECT
                           and not missing and not duplicates and not nested_only and not unreadable)
    return rep


def load_annotations(path=BOXES_CSV) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_manual_boxes(path=MANUAL_BOXES_CSV) -> dict:
    """Hand-verified boxes {file: (x, y, w, h)}; optional file, columns: file,x,y,w,h."""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, newline="") as f:
        return {r["file"]: (int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])) for r in csv.DictReader(f)}


def annotation_coverage(subjects, rows=None, raw_dir=RAW_DIR, manifest_path=MANIFEST_CSV) -> dict:
    """What is available for ``subjects``: manifest images, files on disk, boxes recovered or missing.

    ``no_box`` photos are those where Member 1's OpenCV cropper found no face, so no box could be
    recovered (profile poses and misses). They are never used as negatives and are excluded from
    recall; a model's recall is therefore measured only on photos the OpenCV cropper handled.
    """
    subjects = set(int(s) for s in subjects)
    rows = load_annotations() if rows is None and BOXES_CSV.exists() else (rows or [])
    manifest = load_manifest(manifest_path) if Path(manifest_path).exists() else {}
    want = {k: v for k, v in manifest.items() if k[0] in subjects}
    on_disk = {k for k, v in want.items() if (Path(raw_dir) / v).exists()}
    by_file = {r["file"]: r for r in rows}
    flag = lambda k: int(by_file[want[k]]["has_box"]) if want[k] in by_file else -1
    with_box = sum(1 for k in on_disk if flag(k) == 1)
    no_box = sum(1 for k in on_disk if flag(k) == 0)
    no_row = sum(1 for k in on_disk if want[k] not in by_file)
    return dict(subjects=len(subjects), manifest_images=len(want), on_disk=len(on_disk),
                subjects_with_images=len({k[0] for k in on_disk}), with_box=with_box, no_box=no_box,
                on_disk_without_annotation_row=no_row)
