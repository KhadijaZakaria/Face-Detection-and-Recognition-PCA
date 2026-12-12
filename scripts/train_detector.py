"""Train the Viola-Jones cascade on FEI (Member 2), under the subject-wise detector split.

    python scripts/train_detector.py                    # default settings
    python scripts/train_detector.py --resume           # continue from the checkpoint
    python scripts/train_detector.py --out models/detection/run2.json

Prerequisites (see docs/member2_face_detection.md):
    python scripts/check_dataset.py          # all 2,800 images present
    python scripts/make_detector_split.py    # data/detection/detector_subjects.json (already in the repo)
    python scripts/recover_fei_boxes.py      # data/detection/annotations/fei_raw_boxes.csv

What it uses (``splits.py`` enforces it):
    positives     Member 1 train.npz crops of the 140 detector-train subjects
    calibration   crops of the 20 validation subjects (sets each stage's threshold)
    negatives     face-free images + a few photos per TRAIN subject with the face masked,
                  mined for hard negatives stage by stage. Validation and test subjects are
                  never mined. Photos without a recovered face box are never used.
The model file stores the split (subject lists + fingerprint) and every setting used.
"""
import argparse
import datetime
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from project_paths import DETECTOR_MODEL  # noqa: E402
from face_detection import splits  # noqa: E402
from face_detection import training_data as td  # noqa: E402
from face_detection.cascade import Cascade, CascadeConfig, train_cascade  # noqa: E402
from face_detection.dataset import annotation_coverage, check_dataset, load_annotations  # noqa: E402
from face_detection.haar_features import generate_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DETECTOR_MODEL))
    ap.add_argument("--position-step", type=int, default=1)
    ap.add_argument("--size-step", type=int, default=2)
    ap.add_argument("--stage-dr", type=float, default=0.995)
    ap.add_argument("--stage-fpr", type=float, default=0.5)
    ap.add_argument("--target-fpr", type=float, default=1e-6)
    ap.add_argument("--max-stages", type=int, default=20)
    ap.add_argument("--max-weak", type=int, default=200)
    ap.add_argument("--neg-per-stage", type=int, default=4000)
    ap.add_argument("--neg-val-per-stage", type=int, default=2000)
    ap.add_argument("--jitter", type=int, default=2, help="random similarity+gamma copies per face")
    ap.add_argument("--mine-per-subject", type=int, default=3,
                    help="raw photos per TRAIN subject used for hard-negative mining (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-partial", action="store_true",
                    help="train even though data/raw is incomplete (the model is marked partial; "
                         "its results are NOT full-dataset results)")
    a = ap.parse_args()

    out = Path(a.out)
    try:
        split = splits.load_split().validate()
    except (FileNotFoundError, splits.LeakageError) as exc:
        sys.exit(f"split problem: {exc}")
    ds = check_dataset()
    if not ds["complete"] and not a.allow_partial:
        sys.exit(f"data/raw is incomplete ({ds['images_present']} of {ds['expected_images']} images; "
                 f"run  python scripts/check_dataset.py ). Add the missing files, or pass "
                 f"--allow-partial to train on what is there (not a full-dataset result).")
    rows = load_annotations() if td.BOXES_CSV.exists() else []
    cov = annotation_coverage(set(split.train) | set(split.val), rows)
    if not rows or cov["on_disk_without_annotation_row"]:
        sys.exit("fei_raw_boxes.csv is missing or does not cover every raw photo: run "
                 "python scripts/recover_fei_boxes.py")

    if out.exists() and not a.resume:                # never silently destroy an earlier model
        backup = out.with_name(out.stem + ".prev" + out.suffix)
        shutil.copy2(out, backup)
        print(f"existing {out.name} backed up to {backup.name}")
    log_path = out.with_suffix(".log")
    logf = open(log_path, "a")

    def log(msg):
        line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    t0 = time.time()
    pool = generate_features(24, position_step=a.position_step, size_step=a.size_step)
    log(f"feature pool: {len(pool)} Haar features (position_step={a.position_step}, size_step={a.size_step})")
    log(f"split {split.fingerprint()} (seed {split.seed}): train {len(split.train)}, val {len(split.val)}, "
        f"test {len(split.test)} subjects; dataset complete: {ds['complete']} "
        f"({ds['images_present']}/{ds['expected_images']} images)")

    faces_tr, subj_tr = td.train_positives(split)
    faces_va, subj_va = td.calibration_positives(split)
    pos_train = td.windows_to_samples(td.faces_to_windows(faces_tr, jitter=a.jitter, seed=a.seed))
    pos_val = td.windows_to_samples(td.faces_to_windows(faces_va, jitter=0, gamma=False))
    log(f"positives: train {len(faces_tr)} crops / {len(np.unique(subj_tr))} subjects -> {len(pos_train)} windows; "
        f"calibration {len(faces_va)} crops / {len(np.unique(subj_va))} val subjects -> {len(pos_val)} windows")

    fei = td.mining_images(split, max_per_subject=a.mine_per_subject or None, seed=a.seed, rows=rows)
    generic = td.generic_negative_images()
    neg_images = td.augment_negatives(fei + generic)
    mined_subjects = sorted({im.subject for im in fei})
    log(f"negative images: {len(fei)} FEI photos of {len(mined_subjects)} train subjects (faces masked) + "
        f"{len(generic)} generic -> {len(neg_images)} with augmentation")

    # ---- leakage check on what is actually about to be used ---------------------------------
    try:
        splits.assert_within("training positives", subj_tr, split.train)
        splits.assert_within("calibration positives", subj_va, split.val)
        splits.assert_within("hard-negative mining", [im.subject for im in neg_images], split.train)
    except splits.LeakageError as exc:
        sys.exit(f"LEAKAGE, training stopped: {exc}")
    log("leakage check passed: no validation or test subject in positives, calibration or mining")

    source = td.NegativeSource(neg_images, seed=a.seed, log=log)
    cfg = CascadeConfig(a.stage_dr, a.stage_fpr, a.target_fpr, a.max_stages, a.max_weak,
                        a.neg_per_stage, a.neg_val_per_stage, a.seed)
    meta = dict(
        trained=datetime.datetime.now().isoformat(timespec="seconds"),
        config=vars(cfg), feature_pool=len(pool),
        pool_steps=dict(position=a.position_step, size=a.size_step),
        training_args=vars(a),
        split=split.meta(),
        dataset=dict(complete=ds["complete"], images_present=ds["images_present"],
                     images_expected=ds["expected_images"], train_subjects_with_photos=len(mined_subjects)),
        positives=dict(source="Member 1 data/processed/train.npz (detected==True), detector-train subjects",
                       n_crops=int(len(faces_tr)), n_windows=int(len(pos_train)),
                       calibration_crops=int(len(faces_va)), calibration_source="detector-val subjects"),
        negatives=dict(fei_subjects=[int(s) for s in mined_subjects], n_fei_photos=len(fei),
                       per_subject_cap=a.mine_per_subject, generic=[g.name for g in generic]),
        annotations="face boxes recovered from Member 1's OpenCV crops (not hand-drawn)",
        preprocessing="grayscale + per-window variance normalisation (no histogram equalisation)",
        framing="square box matching Member 1's 100x100 face crops",
    )
    initial = Cascade.load(out) if a.resume and out.exists() else None
    cascade = train_cascade(pos_train, pos_val, source, pool, cfg, log=log, checkpoint=str(out),
                            meta=meta, initial=initial)
    cascade.meta["training_minutes"] = round((time.time() - t0) / 60, 1)
    cascade.save(out)
    log(f"saved {out}: {len(cascade)} stages, {cascade.n_features} features, "
        f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
