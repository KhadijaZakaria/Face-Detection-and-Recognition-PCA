"""Subject-wise detector split, leakage guards and dataset checks (no trained model needed)."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from face_detection import dataset, splits  # noqa: E402
from face_detection import training_data as td  # noqa: E402

SUBJECTS = list(range(1, 201))
IMPOSTORS = [16, 31, 46, 57, 67, 69, 70, 79, 83, 96, 116, 129, 153, 159, 166, 171, 175, 178, 183, 187]


def test_make_split_sizes_disjointness_and_impostors():
    s = splits.make_split(SUBJECTS, IMPOSTORS, seed=42)
    assert (len(s.train), len(s.val), len(s.test)) == (140, 20, 40)
    assert not set(s.train) & set(s.val) and not set(s.train) & set(s.test) and not set(s.val) & set(s.test)
    assert set(IMPOSTORS) <= set(s.test)
    assert len(set(s.test) - set(IMPOSTORS)) == 20
    assert set(s.train) | set(s.val) | set(s.test) == set(SUBJECTS)
    s.validate(SUBJECTS, strict_sizes=True)


def test_split_is_reproducible_and_seed_dependent():
    a, b = splits.make_split(SUBJECTS, IMPOSTORS, 42), splits.make_split(SUBJECTS, IMPOSTORS, 42)
    c = splits.make_split(SUBJECTS, IMPOSTORS, 7)
    assert a == b and a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint() and set(a.test) != set(c.test)
    assert set(c.test) >= set(IMPOSTORS)


def test_validate_rejects_overlap():
    s = splits.make_split(SUBJECTS, IMPOSTORS)
    bad = splits.DetectorSplit(s.seed, s.train + (s.test[0],), s.val, s.test, s.impostors)
    with pytest.raises(splits.LeakageError):
        bad.validate()
    with pytest.raises(splits.LeakageError):               # impostor outside the test set
        splits.DetectorSplit(1, (1, 2), (3,), (4,), (2,)).validate()


def test_committed_split_file_matches_member1_metadata():
    s = splits.load_split()                                   # also checks the fingerprint
    manifest = {k[0] for k in dataset.load_manifest()}
    s.validate(manifest, strict_sizes=True)
    m1_impostors = json.loads((ROOT / "data/splits/split_info.json").read_text())["impostor_subject_ids"]
    assert set(s.impostors) == set(m1_impostors) and set(m1_impostors) <= set(s.test)
    assert s.seed == splits.SEED


def test_hand_edited_split_file_is_detected(tmp_path):
    d = json.loads(splits.SPLIT_FILE.read_text())
    d["train"] = d["train"][1:] + [d["test"][0]]              # moves a test subject into train
    with pytest.raises(splits.LeakageError):
        splits.DetectorSplit.from_dict(d)


def test_assert_within_blocks_foreign_subjects():
    splits.assert_within("positives", [1, 2, 3], [1, 2, 3, 4])
    with pytest.raises(splits.LeakageError, match="positives"):
        splits.assert_within("positives", [1, 99], [1, 2, 3])


def test_training_loaders_only_return_their_own_subjects():
    s = splits.load_split()
    _, y_tr = td.train_positives(s)
    _, y_va = td.calibration_positives(s)
    assert len(y_tr) > 500 and len(y_va) > 50
    assert set(y_tr) <= set(s.train) and not set(y_tr) & (set(s.val) | set(s.test))
    assert set(y_va) <= set(s.val) and not set(y_va) & (set(s.train) | set(s.test))


def test_train_positives_never_read_test_or_impostor_files(monkeypatch):
    seen = []
    real = np.load
    monkeypatch.setattr(np, "load", lambda p, *a, **k: (seen.append(Path(p).name), real(p, *a, **k))[1])
    s = splits.load_split()
    td.train_positives(s)
    td.calibration_positives(s)
    assert set(seen) <= {"train.npz", "val.npz"}


def _write_photo(path, seed):
    img = np.random.default_rng(seed).integers(0, 255, (120, 160), dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_mining_uses_only_train_subjects_and_only_photos_with_boxes(tmp_path):
    s = splits.make_split(SUBJECTS, IMPOSTORS)
    tr, va, te = s.train[0], s.val[0], s.test[0]
    rows = []
    for subj, img, has in [(tr, 2, 1), (tr, 3, 1), (tr, 1, 0), (va, 2, 1), (te, 2, 1), (te, 5, 1)]:
        name = f"{subj}-{img:02d}.jpg"
        _write_photo(tmp_path / name, subj * 10 + img)
        rows.append(dict(file=name, subject=subj, image_id=img, split="train", has_box=has,
                         x=10 if has else -1, y=10 if has else -1, w=50 if has else -1, h=50 if has else -1))
    imgs = td.mining_images(s, max_per_subject=None, rows=rows, raw_dir=tmp_path)
    assert {im.subject for im in imgs} == {tr}
    assert {im.name for im in imgs} == {f"{tr}-02.jpg", f"{tr}-03.jpg"}      # the has_box=0 photo is excluded
    assert all(im.avoid for im in imgs)                                       # every mined photo has a face mask
    aug = td.augment_negatives(imgs)
    assert {im.subject for im in aug} == {tr}                                 # augmentation keeps the subject tag
    capped = td.mining_images(s, max_per_subject=1, rows=rows, raw_dir=tmp_path)
    assert len(capped) == 1


def test_mining_ignores_photos_without_annotation_row(tmp_path):
    s = splits.make_split(SUBJECTS, IMPOSTORS)
    name = f"{s.train[0]}-04.jpg"
    _write_photo(tmp_path / name, 1)
    assert td.mining_images(s, rows=[], raw_dir=tmp_path) == []


def test_check_model_split():
    s = splits.load_split()
    with pytest.raises(splits.LeakageError, match="no subject split"):
        splits.check_model_split({}, s)                       # legacy model without split metadata
    splits.check_model_split({"split": s.meta()}, s)          # trained under this split: fine
    other = splits.make_split(SUBJECTS, IMPOSTORS, seed=1)
    with pytest.raises(splits.LeakageError, match="trained under split"):
        splits.check_model_split({"split": other.meta()}, s)
    leaky = dict(s.meta(), train=list(s.train) + [s.test[0]])
    with pytest.raises(splits.LeakageError, match="test subjects were part"):
        splits.check_model_split({"split": leaky}, s)


def test_evaluation_refuses_model_without_split(tmp_path):
    from face_detection import Cascade
    from face_detection.detector import DEFAULT_MODEL
    meta = Cascade.load(DEFAULT_MODEL).meta
    if "split" in meta:                                        # a retrained model: must pass instead
        splits.check_model_split(meta, splits.load_split())
    else:
        with pytest.raises(splits.LeakageError):
            splits.check_model_split(meta, splits.load_split())


# ------------------------------------------------------------------ dataset check
def _manifest(tmp_path, pairs):
    p = tmp_path / "all_images.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "subject_id", "image_id", "label"])
        for s, i in pairs:
            w.writerow([f"data\\raw\\{s}-{i:02d}.jpg", s, i, f"s{s:03d}"])
    return p


def test_check_dataset_reports_missing_duplicates_nested_and_extra(tmp_path):
    raw = tmp_path / "raw"
    (raw / "sub").mkdir(parents=True)
    pairs = [(s, i) for s in (1, 2) for i in (1, 2, 3)]
    for s, i in [(1, 1), (1, 2), (1, 3), (2, 1)]:
        _write_photo(raw / f"{s}-{i:02d}.jpg", s + i)
    _write_photo(raw / "sub" / "1-01.jpg", 99)                # duplicate in a sub-folder
    _write_photo(raw / "2-2.JPG", 5)                          # same pair (2, 2) under another spelling
    _write_photo(raw / "9-01.jpg", 6)                         # not in the manifest
    (raw / "notes.txt").write_text("x")
    rep = dataset.check_dataset(raw, _manifest(tmp_path, pairs))
    assert rep["n_missing"] == 1 and rep["missing"] == ["2-03"]
    assert "1-1" in rep["duplicates"] and rep["extra_not_in_manifest"] == ["9-1"]
    assert rep["subjects_incomplete"] == {2: 2}
    assert rep["complete"] is False


def test_check_dataset_flags_nested_only_images(tmp_path):
    raw = tmp_path / "raw"
    (raw / "part1").mkdir(parents=True)
    _write_photo(raw / "part1" / "1-01.jpg", 1)
    rep = dataset.check_dataset(raw, _manifest(tmp_path, [(1, 1)]))
    assert rep["nested_not_flat"] == ["1-1"] and rep["images_present"] == 0 and not rep["complete"]


def test_annotation_coverage_counts_missing_boxes(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for n in ("1-01.jpg", "1-02.jpg", "1-03.jpg"):
        _write_photo(raw / n, 1)
    man = _manifest(tmp_path, [(1, 1), (1, 2), (1, 3), (1, 4)])
    rows = [dict(file="1-01.jpg", has_box="1"), dict(file="1-02.jpg", has_box="0")]
    c = dataset.annotation_coverage([1], rows, raw, man)
    assert (c["manifest_images"], c["on_disk"], c["with_box"], c["no_box"],
            c["on_disk_without_annotation_row"]) == (4, 3, 1, 1, 1)


def test_evaluation_scores_recovered_and_manual_separately():
    import evaluate_detector as ev
    boxes = np.array([[10, 10, 50, 50]], float)
    ok, bad = ev.score(boxes, (12, 12, 50, 50)), ev.score(boxes, (200, 200, 50, 50))
    assert ok["tp"] == 1 and ok["fp"] == 0 and bad["tp"] == 0 and bad["fp"] == 1
    items = [dict(recovered=ok, manual=None, n_det=1, time_ms=5.0),
             dict(recovered=None, manual=bad, n_det=1, time_ms=5.0)]
    assert ev.summarize(items, "recovered")["images"] == 1 and ev.summarize(items, "recovered")["recall"] == 1.0
    m = ev.summarize(items, "manual")
    assert m["images"] == 1 and m["recall"] == 0.0 and m["ground_truth"] == "manual"
    assert ev.summarize([dict(recovered=ok, manual=None, n_det=1, time_ms=1.0)], "manual") is None
