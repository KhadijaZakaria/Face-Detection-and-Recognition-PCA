"""Evaluate the trained cascade on the detector's held-out subjects (Member 2).

    python scripts/evaluate_detector.py              # tune on validation subjects, then report on test subjects
    python scripts/evaluate_detector.py --no-tune    # evaluate the default parameters only
    python scripts/evaluate_detector.py --val-only   # model selection: validation subjects only, test untouched

Before anything runs, ``splits.check_model_split`` refuses a model that was not trained under
data/detection/detector_subjects.json (or that saw a test subject).

Evaluation levels, all on subjects the model never saw:

1. Window level  - crops of the TEST subjects (Member 1's crops of those people) and random
   background windows from their photos: per-window detection / false-positive rate and the
   stage-by-stage rejection funnel.
2. Image level   - full 640x480 photos of the TEST subjects: recall, precision, false positives
   per image, IoU and run time (a detection is correct at IoU >= 0.5, PASCAL VOC). Detection
   parameters are chosen on the VALIDATION subjects only and the test subjects are scored once.
3. Pipeline level - crops produced by this detector vs Member 1's crops of the same photos.

Ground truth, reported separately:
  * "recovered"  boxes inverted from Member 1's OpenCV crops (data/detection/annotations/fei_raw_boxes.csv).
                 They exist only where OpenCV found a face and are NOT hand-verified.
  * "manual"     boxes you verified by hand in data/detection/annotations/manual_boxes.csv (file,x,y,w,h),
                 optional. Their metrics are a separate block.
Photos with no recovered box are listed, not scored (see ``annotation_coverage`` in the output).

Writes <out-dir>/evaluation.json (default results/detection/).
"""
import argparse
import itertools
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from face_detection import DetectionParams, FaceDetector, extract_face, splits  # noqa: E402
from face_detection import training_data as td  # noqa: E402
from face_detection.dataset import (RAW_DIR, annotation_coverage, check_dataset, load_annotations,  # noqa: E402
                                    load_manual_boxes)
from face_detection.nms import iou_one_to_many  # noqa: E402

from project_paths import DETECTOR_MODEL, RESULTS_DETECTION as OUT  # noqa: E402
M1_FILES = ("train", "val", "test", "impostor")


# ------------------------------------------------------------------------------ helpers
def crop_windows(subjects):
    """24x24 windows of Member 1's face crops of ``subjects`` (all of Member 1's arrays)."""
    faces, subj = td.load_member1_faces(M1_FILES, subjects)
    return td.windows_to_samples(td.faces_to_windows(faces, mirror=False, jitter=0)), subj


def background_windows(subjects, rows, n=60000, seed=0, per_subject=4):
    """Windows from face-masked photos of ``subjects`` (evaluation only; never used for training)."""
    imgs = td.fei_negative_images(subjects, max_per_subject=per_subject, seed=seed, rows=rows)
    src = td.NegativeSource(imgs, seed=seed, log=lambda *_: None)
    return src.sample(type("Empty", (), {"__len__": lambda self: 0})(), n)


def image_records(subjects, rows, manual):
    """One record per photo of ``subjects`` that is on disk and annotated."""
    subjects = {int(s) for s in subjects}
    recs = []
    for r in rows:
        if int(r["subject"]) not in subjects or not (RAW_DIR / r["file"]).exists():
            continue
        box = (int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])) if int(r["has_box"]) == 1 else None
        recs.append(dict(file=r["file"], split=r["split"], subject=int(r["subject"]),
                         image_id=int(r["image_id"]), box=box, manual=manual.get(r["file"])))
    return recs


def score(boxes, gt):
    ious = iou_one_to_many(np.array(gt, float), boxes) if len(boxes) else np.zeros(0)
    best = float(ious.max()) if len(ious) else 0.0
    tp = int(best >= 0.5)
    return dict(gt=list(gt), best_iou=best, tp=tp, fp=int(len(boxes) - tp))


def run_images(det, recs, params, keep_faces=False):
    out = []
    for r in recs:
        img = cv2.imread(str(RAW_DIR / r["file"]))
        res = det.detect(img, params)
        boxes = np.array([f.box for f in res.faces], float).reshape(-1, 4)
        item = dict(file=r["file"], n_det=len(boxes), time_ms=res.time_ms, stage_counts=res.stage_counts,
                    recovered=score(boxes, r["box"]) if r["box"] is not None else None,
                    manual=score(boxes, r["manual"]) if r["manual"] is not None else None)
        if keep_faces:
            item["faces"] = [f.to_dict() for f in res.faces]
        out.append(item)
    return out


def summarize(items, source="recovered"):
    """Metrics against one ground-truth source ("recovered" or "manual")."""
    gt = [i for i in items if i[source] is not None]
    if not gt:
        return None
    tp = sum(i[source]["tp"] for i in gt)
    fp = sum(i[source]["fp"] for i in gt)
    ious = [i[source]["best_iou"] for i in gt if i[source]["tp"]]
    s = dict(ground_truth=source, images=len(gt), recall=tp / len(gt), precision=tp / max(1, tp + fp),
             f1=2 * tp / max(1, 2 * tp + fp + (len(gt) - tp)), fp_per_image=fp / len(gt),
             mean_iou=float(np.mean(ious)) if ious else 0.0,
             mean_time_ms=float(np.mean([i["time_ms"] for i in items])))
    if source == "recovered":
        nobox = [i for i in items if i["recovered"] is None]
        s.update(no_box_images=len(nobox), no_box_images_with_detection=sum(i["n_det"] > 0 for i in nobox))
    return s


def window_level(casc, split, rows):
    """Per-window rates on crops and background windows of the test subjects, plus funnels."""
    pos = {}
    known = sorted(set(split.test) - set(split.impostors))
    for name, subj in (("known_test_subjects", known), ("impostor_subjects", split.impostors)):
        X, _ = crop_windows(subj)
        pos[name] = dict(subjects=len(subj), crops=int(len(X)),
                         detection_rate=float(casc.passes(X).mean()) if len(X) else None)
    bg = background_windows(split.test, rows)
    keep = np.ones(len(bg), bool)
    funnel = [int(keep.sum())]
    for st in casc.stages:
        idx = np.flatnonzero(keep)
        keep[idx] = st.scores(bg[idx]) >= st.threshold
        funnel.append(int(keep.sum()))
    Xt, _ = crop_windows(split.test)
    keep_p = np.ones(len(Xt), bool)
    funnel_p = [int(keep_p.sum())]
    for st in casc.stages:
        idx = np.flatnonzero(keep_p)
        keep_p[idx] = st.scores(Xt[idx]) >= st.threshold
        funnel_p.append(int(keep_p.sum()))
    wl = dict(positives=pos, background_windows=len(bg), background_fpr=float(keep.mean()) if len(bg) else None,
              funnel_background=funnel, funnel_test_faces=funnel_p)
    print(json.dumps(wl, indent=1))
    return dict(window_level=wl)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DETECTOR_MODEL))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--val-only", action="store_true",
                    help="tune + report on validation subjects only (model selection, test untouched)")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)

    split = splits.load_split().validate()
    det = FaceDetector.load(a.model)
    casc = det.cascade
    try:
        splits.check_model_split(casc.meta, split)        # no evaluation on a model that may have seen test subjects
    except splits.LeakageError as exc:
        sys.exit(f"REFUSED: {exc}")
    print(f"model trained under split {split.fingerprint()}: no overlap with the {len(split.test)} test subjects")

    rows = load_annotations() if td.BOXES_CSV.exists() else []
    manual = load_manual_boxes()
    ds = check_dataset()
    cov = {k: annotation_coverage(split.role(k), rows) for k in ("train", "val", "test")}
    scope = dict(full_dataset=ds["complete"], images_present=ds["images_present"], images_expected=ds["expected_images"],
                 test_subjects=len(split.test), test_subjects_with_photos=cov["test"]["subjects_with_images"],
                 manual_boxes=len(manual))
    if not ds["complete"]:
        print(f"\n*** PARTIAL DATA: {ds['images_present']} of {ds['expected_images']} images on disk; "
              f"{cov['test']['subjects_with_images']} of {len(split.test)} test subjects have photos. "
              f"These numbers are NOT full-dataset results. ***\n")
    report = dict(model=dict(stages=len(casc), features=casc.n_features,
                             features_per_stage=[len(s) for s in casc.stages],
                             stage_stats=[s.stats for s in casc.stages], meta=casc.meta),
                  split=dict(fingerprint=split.fingerprint(), seed=split.seed, train=len(split.train),
                             val=len(split.val), test=len(split.test)),
                  scope=scope, annotation_coverage=cov,
                  ground_truth_note="'recovered' boxes come from Member 1's OpenCV crops and are not hand-verified; "
                                    "'manual' boxes (if any) were verified by hand. Photos without a recovered box "
                                    "are excluded from recall.")

    val_recs = image_records(split.val, rows, manual)
    test_recs = image_records(split.test, rows, manual)
    if not val_recs or (not a.val_only and not test_recs):
        sys.exit("no annotated photos of the validation/test subjects on disk: put the FEI images in data/raw/ "
                 "and run scripts/recover_fei_boxes.py")

    # ---------------------------------------------------------------- 1. window level
    if not a.val_only:
        report.update(window_level(casc, split, rows))

    # ---------------------------------------------------------------- 2. image level
    base = DetectionParams()
    tuning = []
    if not a.no_tune:
        for sf, step, mn in itertools.product((1.1, 1.2, 1.25), (1, 2), (1, 2, 3, 4, 6, 8)):
            p = replace(base, scale_factor=sf, step=step, min_neighbors=mn)
            s = summarize(run_images(det, val_recs, p))
            tuning.append(dict(params=dict(scale_factor=sf, step=step, min_neighbors=mn), **s))
            print(f"val sf={sf} step={step} mn={mn}: R={s['recall']:.3f} P={s['precision']:.3f} "
                  f"FP/img={s['fp_per_image']:.2f} t={s['mean_time_ms']:.0f}ms")
        # best F1; ties -> fewer FP/image -> more conservative voting (higher min_neighbors,
        # safer on photos unlike FEI) -> faster. Rule fixed before looking at test results.
        best = max(tuning, key=lambda t: (round(t["f1"], 3), -round(t["fp_per_image"], 3),
                                          t["params"]["min_neighbors"], -t["mean_time_ms"]))
        base = replace(base, **best["params"])
        print("selected", best["params"])
    report["tuning_val_subjects"] = tuning
    report["selected_params"] = asdict(base)
    val_items = run_images(det, val_recs, base)
    report["image_level_val"] = dict(recovered=summarize(val_items), manual=summarize(val_items, "manual"))
    if a.val_only:
        print("VAL", json.dumps(report["image_level_val"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "evaluation_val.json").write_text(json.dumps(report, indent=1, default=float))
        return

    test_items = run_images(det, test_recs, base, keep_faces=True)       # test subjects scored once, here
    report["image_level_test"] = dict(recovered=summarize(test_items), manual=summarize(test_items, "manual"))
    # detection-rate vs false-positive curve (Viola-Jones Fig. 7 style) by sweeping min_neighbors
    curve = []
    for mn in range(0, 13):
        s = summarize(run_images(det, test_recs, replace(base, min_neighbors=mn)))
        curve.append(dict(min_neighbors=mn, recall=s["recall"], fp_per_image=s["fp_per_image"],
                          precision=s["precision"]))
    report["test_curve_min_neighbors"] = curve
    print(json.dumps(report["image_level_test"], indent=1))

    # ---------------------------------------------------------------- 3. pipeline level
    m1 = {}
    for s in M1_FILES:
        d = np.load(td.PROC_DIR / f"{s}.npz", allow_pickle=True)
        X, paths = d["X"], d["paths"]                  # read each array once (NpzFile re-decompresses on every access)
        for i, p in enumerate(paths):
            m1[str(p).replace("\\", "/").split("/")[-1]] = X[i]
    diffs = []
    for it, r in zip(test_items, test_recs):
        if r["box"] is None or not it["faces"] or r["file"] not in m1:
            continue
        gray = cv2.imread(str(RAW_DIR / r["file"]), cv2.IMREAD_GRAYSCALE)
        f = max(it["faces"], key=lambda f: (f["neighbors"], f["confidence"]))
        diffs.append(float(np.abs(extract_face(gray, (f["x"], f["y"], f["w"], f["h"])) - m1[r["file"]]).mean()))
    report["pipeline_crop_mae_vs_member1"] = dict(n=len(diffs), mean=float(np.mean(diffs)) if diffs else None)

    # timing on a full-size image with the selected parameters
    img = cv2.imread(str(RAW_DIR / test_recs[0]["file"]))
    ts = []
    for _ in range(5):
        t = time.perf_counter(); det.detect(img, base); ts.append((time.perf_counter() - t) * 1000)
    report["timing_ms_640x480"] = dict(median=float(np.median(ts)), min=float(np.min(ts)))
    report["test_items"] = test_items
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation.json").write_text(json.dumps(report, indent=1, default=float))
    print("pipeline", report["pipeline_crop_mae_vs_member1"], "timing", report["timing_ms_640x480"])
    print(f"wrote {out_dir / 'evaluation.json'}" + ("" if ds["complete"] else "  (PARTIAL DATA, not a full-dataset result)"))


if __name__ == "__main__":
    main()
