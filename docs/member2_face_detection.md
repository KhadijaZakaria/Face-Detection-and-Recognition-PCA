# Member 2: face detection with Viola–Jones (from scratch)

This part implements the complete Viola–Jones detector in Python/NumPy: integral images,
Haar features, AdaBoost decision stumps, an attentional cascade with bootstrapped
negatives, multi-scale sliding windows on an image pyramid, and non-maximum suppression.
It also includes a desktop application (**FaceScope**) that demonstrates the detector.
OpenCV is used only to read, resize and draw images. No `cv2.CascadeClassifier`,
pretrained model or detection library is used anywhere in the detector.

| | |
|---|---|
| math and design decisions | [`docs/VIOLA_JONES.md`](VIOLA_JONES.md) |
| how teammates use it | [`docs/INTEGRATION.md`](INTEGRATION.md) |
| evaluation output | `results/detection/evaluation.json` (written by `evaluate_detector.py`) |

![FaceScope](results/app_screenshot.png)

## 1. Workflow (what to run, in order)

### 1.1 Put the dataset in place

Extract the four FEI zips so that all 2,800 JPEGs sit **directly in `data/raw/`**, named
`<subject>-<image>.jpg` (`1-01.jpg` … `200-14.jpg`). This is the layout Member 1's notebook
produces; if `data/processed/` is missing, run that notebook first. Then:

```bash
pip install -r requirements-detection.txt
python scripts/check_dataset.py              # add --decode to also open every image
```

The check compares the folder with Member 1's manifest (`data/splits/all_images.csv`) and
reports missing files, duplicates (same subject/image twice, in any spelling or folder), files in
sub-folders (the scripts expect a flat folder), unknown files and subjects with fewer than 14
images. Exit code 0 means the full dataset is in place. **Only then are results full-dataset
results**; training refuses incomplete data unless you pass `--allow-partial`, and every model
and evaluation file records whether the data was complete.

### 1.2 Split, annotate, train, evaluate

| step | command | notes |
|---|---|---|
| 1. subject split | `python scripts/make_detector_split.py` | already in the repo (`data/detection/detector_subjects.json`); the script refuses to overwrite it. `--check` verifies it |
| 2. boxes | `python scripts/recover_fei_boxes.py` | ≈25 min for 2,800 photos; resumable (only photos not yet in the CSV); prints missing annotations per split |
| 3. train | `python scripts/train_detector.py` | `--resume` continues; `--out` changes the file; an existing model is backed up as `*.prev.json` |
| 4. evaluate | `python scripts/evaluate_detector.py` | tunes on validation subjects, scores the test subjects once; refuses a model that did not train under this split |
| 5. test | `python -m pytest -q tests` | 36 tests, a few seconds |

Training time on the full data has not been measured yet (the 26-minute figure below was for
the earlier 11-subject protocol); hard-negative mining uses up to `--mine-per-subject 3` photos
per training subject.

**Saving and loading.** Training writes the whole cascade as one human-readable JSON file
(every feature, threshold and weight), plus its split and settings in `meta`. Detection only
loads it; nothing is retrained:

```python
from face_detection import FaceDetector
det = FaceDetector.load()                          # models/detection/viola_jones_fei.json
det = FaceDetector.load("models/my_run.json")      # or any other file
```

### 1.3 Detect faces in new images

```bash
python -m app                                     # desktop app: open or drag an image in
python -m app data/raw/104-11.jpg                 # open an image straight away
python scripts/detect_images.py photo.jpg folder/ # batch: annotated images, 100x100 crops, detections.csv
python scripts/detect_images.py folder/ --min-neighbors 3   # fewer votes = higher recall
```

```python
import cv2
from face_detection import FaceDetector, extract_faces
img = cv2.imread("photo.jpg")
result = FaceDetector.load().detect(img)           # result.faces: boxes + confidence
crops = extract_faces(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), result.faces)   # (k, 100, 100), Member 1 format
```

## 2. Architecture

```
face_detection/                 algorithm only - no UI code, no file dialogs
  integral_image.py             summed-area tables, O(1) rectangle sums, window variance
  haar_features.py              5 feature families, corner encoding, vectorised evaluation
  weak_classifier.py            exact optimal decision stumps (sort once per stage)
  adaboost.py                   strong classifier = one cascade stage
  cascade.py                    cascade training (bootstrapping) + JSON model I/O
  sliding_window.py             image pyramid, vectorised window evaluation
  nms.py                        NMS with neighbour voting and containment suppression
  detector.py                   FaceDetector / DetectionParams / Detection - the public API
  face_output.py                crops in Member 1's format, crop_fn for the notebook
  training_data.py              positives (Member 1 crops) + negative mining, per detector subject set
  splits.py                     subject-wise split, leakage guards (LeakageError), model-split check
  dataset.py                    raw-image check against Member 1's manifest, annotation coverage
app/                            PySide6 desktop UI, talks only to the public API
  main.py  widgets.py  worker.py (background thread)  theme.py
  integration.py                plug-in point for Member 3's recognizer
scripts/                        check_dataset / make_detector_split / recover_fei_boxes /
                                train_detector / evaluate_detector / detect_images
models/detection/viola_jones_fei.json     trained cascade (human-readable: every feature, threshold, alpha)
data/detection/detector_subjects.json   the detector's subject split (seed, lists, fingerprint)
data/detection/annotations/fei_raw_boxes.csv   recovered face boxes (+ optional manual_boxes.csv)
tests/                          pytest suite
```

The four layers the brief asks to keep separate:

1. **Detection**: `FaceDetector.detect(image) -> DetectionResult`
2. **Preprocessing / output formatting**: `extract_face(s)` → (100, 100) float32 crops, pixel-identical to Member 1's format
3. **UI**: `app/`, which only calls 1 and 2
4. **Recognition / evaluation hooks**: `make_crop_fn` (Member 1's notebook), `recognition.get_recognizer()` plug-in (Member 3), `scripts/evaluate_detector.py` and `DetectionResult.to_dict()` (Member 4)

## 3. Data split, annotations and leakage control

### The split is by subject, not by image

Member 1's train/val/test CSVs split the *images* of the same 180 people (right for
recognition). The detector has its own split in `data/detection/detector_subjects.json`, made by
`scripts/make_detector_split.py` (seed 42): every photo of a subject belongs to exactly one set.

| set | subjects | photos | used for |
|---|---|---|---|
| train | 140 | 1,960 | positives, hard-negative mining |
| validation | 20 | 280 | stage thresholds, tuning of detection parameters |
| test | 40 = the 20 impostor subjects of `data/splits/split_info.json` + 20 random known subjects | 560 | final evaluation only |

The impostor subjects are in the test set so that Member 4's "unknown person" photos are also
unseen by the detector. The file stores the seed, the lists and a fingerprint; a hand edit is
detected when the file is loaded.

### What each set contributes

| | positives | negatives |
|---|---|---|
| train | Member 1 `train.npz` crops (`detected == True`) of train subjects, mirrored and jittered | face-free images + up to 3 photos per train subject, face masked, mined for hard negatives stage by stage |
| validation | crops of validation subjects (`train.npz`/`val.npz` rows) set each stage's threshold | masked photos of validation subjects, only to measure false positives while tuning parameters |
| test | full photos of test subjects with their boxes; crops of test subjects for the window-level rates | none mined; false positives are counted on the whole photo |

`test.npz` is never read for training. Photos **without a recovered box are never used as
negatives** (they may contain a face that cannot be masked).

### Leakage guards (all tested in `tests/test_split_leakage.py`)

- every loader checks its subjects against its own set (`splits.assert_within`); the training
  script checks again on the final positives, calibration crops and mined images and stops with
  `LEAKAGE` if anything is out of place;
- the model stores the split in `meta["split"]` (subject lists, fingerprint, seed) together with
  all training settings; `evaluate_detector.py` **refuses** a model with no recorded split, a
  different split, or any test subject among its training/validation subjects;
- the earlier shipped model was trained under the old 11-subject protocol. It records no split,
  so evaluation rejects it: retrain it (step 3).

### Annotations: recovered vs manually verified

FEI has no face boxes. `recover_fei_boxes.py` inverts Member 1's crop step to get a box for every
photo where Member 1's OpenCV cropper found a face (pixel-exact). Consequences:

- These boxes are **recovered, not hand-verified**, and they follow OpenCV's framing.
- Photos where OpenCV found nothing (profile poses and misses) have **no box**: they are not
  negatives and not counted in recall. If those misses are the hard cases, recall is optimistic.
  `evaluation.json` lists the counts per split (`annotation_coverage`) and how many no-box photos
  still received a detection.
- To get a verified number, put hand-checked boxes in `data/detection/annotations/manual_boxes.csv`
  (header `file,x,y,w,h`, e.g. `105-02.jpg,171,120,208,208`). They need not exist for every
  photo. The evaluation then reports `image_level_test.manual` as a **separate block** next to
  `image_level_test.recovered`. Quote the two separately.

### What was reused from the team

Member 1's processed crops (`data/processed/*.npz`, read-only), the 100×100 equalised face
format, the training mean face and the notebook's `crop_fn` hook. Nothing of Member 1's was
modified. Positives inherit the framing of Member 1's OpenCV placeholder, which is deliberate:
detections then produce exactly the crop format PCA was built on.

## 4. Results

> **Status.** The numbers below come from the **earlier, preliminary protocol**: a model trained
> with 11 subjects' photos available, a test set of 6 subjects, and Member 1's image-wise crops.
> They are **not** results of the 140/20/40 subject split and **not** full-dataset results, and
> the model has no recorded split. They are kept in `results/detection/legacy_11_subjects/` as a
> record. Results under the new protocol do not exist yet: they require the full dataset on
> your machine (section 1) and will be written to `results/detection/evaluation.json`. Note also that
> the window-level rates below used Member 1's test crops of people the model had trained on
> (other photos of them), so they are image-held-out, not subject-held-out.

### Training

| model | stages | features | features per stage | stop reason | time |
|---|---|---|---|---|---|
| **shipped** | **16** | **286** | 2, 2, 5, 5, 10, 11, 7, 12, 17, 15, 18, 12, 55, 48, 39, 28 | estimated FPR 8.3·10⁻⁷ < target 10⁻⁶ | 26 min |

Every stage keeps ≥ 99.5 % of the validation faces and passes ≤ 50 % of the validation
negatives.

### Window level (crops and windows never used in training)

| | shipped model |
|---|---|
| Member 1 **test** face crops accepted (424) | **92.9 %** |
| Member 1 **impostor** face crops accepted (239) | **95.8 %** |
| background windows of held-out subjects accepted (60,000) | **0** |

![funnel](results/legacy_11_subjects/cascade_funnel.png)

### Image level: full 640×480 photos of held-out subjects (IoU ≥ 0.5)

Parameters were chosen on the validation subjects (scale 1.2, step 1, min_neighbors 8) and
evaluated once on the test subjects:

| | validation (24 photos) | **test (66 photos)** |
|---|---|---|
| recall | 95.8 % | **89.4 %** |
| precision | 100 % | **100 %** |
| false positives per image | 0 | **0** |
| mean IoU of correct detections | 0.89 | **0.88** |
| time per image (2-core VM) | 44 ms | **44 ms** |

**Detection ROC (test subjects, sweeping the voting threshold):**

![roc](results/legacy_11_subjects/roc_min_neighbors.png)

| min_neighbors | 0 | 1–3 | 4 | 6 | 8 (selected) |
|---|---|---|---|---|---|
| recall | 98.5 % | **98.5 %** | 97.0 % | 92.4 % | 89.4 % |
| FP / image | 0.11 | **0** | 0 | 0 | 0 |

The validation set has only 24 photos, so almost every setting tied there. The tie-break
rule, fixed before looking at test results, preferred the most conservative voting. The
curve shows `min_neighbors = 1–3` would have reached 98.5 % recall with no false
positives on these test subjects. We report the pre-registered operating point and keep
it as the default. With the full FEI set, re-tune on a larger validation set
(`scripts/evaluate_detector.py`) and expect a lower `min_neighbors`. In the app the
threshold is a single control.

![detections](results/legacy_11_subjects/detections_test.jpg)

*Blue: recovered ground truth. Green: detections with confidence. Top row: test misses (strong head rotation); bottom right: near-profile photos (frontal detector, no box).*

### How the model was chosen (read this before quoting the test numbers)

The shipped model is the second training iteration. Its wider jitter, gamma augmentation and
extra negative variants were motivated by inspecting the first iteration's **test** misses.
The two iterations were then compared on the **validation** subjects only: on clean photos they
tied within one photo, and under gamma 0.6 / 1.6 and 50 % darkening the shipped model found
229 of 288 faces against 210 of 288. The first iteration is not kept in the repository. Because
the design was informed by test failures, the test numbers above may be slightly optimistic.

### Pipeline level (what Member 3 receives)

On the 59 test photos where a face was found, the crop produced from our detection differs
from Member 1's crop of the same photo by **0.076** mean absolute intensity (on the [0, 1]
scale). This difference comes from small box offsets (mean IoU 0.88). Crops from a known
box are pixel-identical (`tests/test_member1_compat.py`).

## 5. Limitations (honest list)

- **Frontal faces only.** FEI poses 1 and 10 (near profile) are not detected (2 of 16
  near-profile test photos had a detection). Strong head rotations are the main source of
  misses.
- **Trained on one studio.** All positives come from 172 people photographed against a
  uniform background. Other photos may be missed: on scikit-image's *astronaut* portrait,
  a window on the face passes 15 of the 16 stages and is rejected by the last one. More
  diverse positives (e.g. LFW) would fix this but are outside the project dataset.
- **Recovered annotations.** Ground truth exists only where Member 1's OpenCV cropper fired, and it
  follows OpenCV's framing. Hand-verify a sample (`manual_boxes.csv`) before quoting final numbers.
- **The preliminary results are small.** They used 66 test and 24 validation photos from 8
  subjects; the 140/20/40 protocol results will replace them.
- **Confidence is a margin, not a probability.** Use it to rank detections. Use
  `neighbors` (votes) as the second piece of evidence.

## 6. Tests

`python -m pytest -q tests` runs 36 tests in a few seconds, including:

- integral image and rectangle sums vs brute force; the 162,336-feature count; the corner
  encoding vs explicit rectangle sums; illumination invariance f(aI+b) = a·f(I);
- the optimal stump vs an exhaustive search on data full of ties; AdaBoost error decreasing;
- stage-threshold selection; JSON round trip of the cascade;
- **the vectorised sliding window accepts the same windows as the training-time path**;
  flat windows rejected; pyramid scales; NMS voting and containment;
- **split and leakage:** 140/20/40 sizes, disjoint sets, impostors in test, reproducibility, hand-edit
  detection, loaders return only their own subjects, mining excludes val/test subjects and photos
  without boxes, a model without a recorded split is refused, dataset check (missing, duplicate,
  nested, extra files);
- crops pixel-identical to Member 1's data; `crop_fn` drop-in; headless app smoke test
  (invalid file → error banner; detection → stats, crops and export).
