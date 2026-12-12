# Integration guide: using Member 2's face detector

Everything below uses the public API exported by `face_detection/__init__.py`.
Nothing in this guide requires reading the algorithm code.

## The contract

| item | value |
|---|---|
| input image | `np.ndarray`: grayscale `uint8` (H, W), BGR `uint8` (H, W, 3) as returned by `cv2.imread`, BGRA, or float in [0, 1] |
| output | `DetectionResult.faces`: list of `Detection(x, y, w, h, confidence, neighbors)`, most confident first |
| box convention | `(x, y, w, h)` in pixels of the **input** image, top-left origin, square |
| `confidence` | mean normalised cascade margin in (0, 1]. Use it to rank detections; it is not a probability |
| `neighbors` | number of raw windows merged into the detection. More votes means stronger evidence |
| face crop format | `extract_face(gray, box)` → `(100, 100) float32` in [0, 1], histogram-equalised: **identical** to Member 1's `data/processed/*.npz` (`tests/test_member1_compat.py` checks pixel equality) |
| frontal only | Viola–Jones with frontal training data: near-profile poses (FEI images 1 and 10) are generally not detected |

```python
import cv2
from face_detection import FaceDetector, DetectionParams, extract_faces

detector = FaceDetector.load()                   # models/detection/viola_jones_fei.json
img = cv2.imread("data/raw/104-11.jpg")
result = detector.detect(img)                    # or detector.detect(img, DetectionParams(min_neighbors=5))
print(len(result.faces), "faces in", round(result.time_ms), "ms")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
X = extract_faces(gray, result.faces)            # (k, 100, 100) float32, Member 1 format
```

`result.to_dict()` gives a JSON-serialisable record (boxes, timing, the stage funnel and
the parameters used).

## Member 1: replace the OpenCV placeholder in preprocessing

The notebook's `preprocess_image(path, crop_fn=haar_crop, ...)` already accepts any
`crop_fn(gray) -> crop | None`. Our detector provides one with the same behaviour (largest
evidence face, `None` when there is no face, so the notebook's center-crop fallback still
applies):

```python
from face_detection import FaceDetector, make_crop_fn
vj_crop = make_crop_fn(FaceDetector.load())

# section 5 of cv_project_dataset_preprocessing.ipynb
processed = {}
for name, part in splits.items():
    part = part.sort_values(["subject_id", "image_id"]).reset_index(drop=True)
    X, y, img_id, det, paths_ = build_split(part, crop_fn=vj_crop)   # <- only change
    ...
```

**Leakage note.** The detector was trained on crops from Member 1's *train* split only and
calibrated on *val*. Re-running preprocessing with `vj_crop` therefore does not leak test
or impostor data into anything.

**Caution before swapping.** The current detector was trained on crops that Member 1's
OpenCV placeholder produced, so its framing matches them. If the team rebuilds the dataset
with `vj_crop`, rebuild **all** splits with it, so PCA training and testing see the same
framing.

## Member 3: feeding PCA / Eigenfaces

Crops from `extract_faces` can go straight into the same code path as
`load_split(...)` data:

```python
from dataset_loader import flatten, load_train_mean
X = extract_faces(gray, result.faces)             # (k, 100, 100)
Xc = flatten(X) - load_train_mean().ravel()        # centred with the TRAIN mean, as in training
weights = Xc @ eigenfaces.T                        # your projection
```

**Plugging recognition into the desktop app.** Create a module `recognition.py` (or a
package `recognition/`) at the repository root that exposes:

```python
class EigenfaceRecognizer:
    name = "Eigenfaces (k=…)"
    def predict(self, faces):            # faces: (k, 100, 100) float32, Member 1 format
        return [("s042", 0.87), ...]     # one (identity, score) per face; "unknown" allowed

def get_recognizer():
    return EigenfaceRecognizer(...)      # load your saved PCA model here
```

The app finds it automatically (`app/integration.py`) and shows the identity under each
detected face. If the plug-in raises an error, the app reports it and detection keeps
working.

## Member 4: evaluation and the end-to-end pipeline

- **Detection quality** (recall, precision, false positives per image, IoU, timing) is measured
  on the 40 held-out test subjects by `scripts/evaluate_detector.py` and written to
  `results/detection/evaluation.json`, with recovered and hand-verified ground truth reported in
  separate blocks (`docs/member2_face_detection.md` §3). Check `scope.full_dataset` in that file
  before quoting numbers: it is `false` if `data/raw/` was incomplete.
- **Pipeline:** for each raw test/impostor photo → `detector.detect` → pick the face with
  the most votes → `extract_face` → Member 3's recognizer. Count a photo with no detection
  as a recognition failure (or report it separately). That way detection misses show up in
  the recognition ROC rather than being silently skipped.
- **Clean splits:** the detector has its own subject-wise split (`data/detection/detector_subjects.json`:
  140 train / 20 validation / 40 test subjects). The 20 impostor subjects are all in the detector's
  test set, so they were never seen by detector training, calibration or mining. Detector positives
  come only from `train.npz` of detector-train subjects; `test.npz` is never used for training.
  Member 1's own image-wise split is unchanged and remains the one for recognition.

## Whole-project layout (shared repository)

```
project_paths.py          every path below, defined once (import from here)
dataset_loader.py ...     Member 1 (unchanged): load_split / flatten / load_train_mean
face_detection/           Member 2: FaceDetector, extract_face(s), make_crop_fn
recognition/              Member 3: get_recognizer()            (placeholder README only)
pipeline/                 Member 4: end-to-end + ROC             (placeholder README only)
app/                      final desktop app (picks up recognition.get_recognizer automatically)
data/raw  data/processed  data/splits      Member 1: shared photos, crops, RECOGNITION split
data/detection/                            Member 2: DETECTION split + box annotations
models/detection  models/recognition       trained models, one folder per member
results/detection  results/recognition  results/end_to_end     generated metrics
```

**Member 3** reads `dataset_loader.load_split("train" | "val" | "test" | "impostor")` and saves into
`project_paths.MODELS_RECOGNITION`. It does not need the detector or the detector split.

**Member 4** reads the photo names from `data/splits/test.csv` and `impostor.csv`, the photos from
`project_paths.RAW`, and calls `FaceDetector.load()`, `extract_face` and `recognition.get_recognizer()`.
Two cuts should be reported:

- **Recognition protocol:** all 784 photos (504 known test + 280 impostor).
- **Detection claims:** only photos of detector-test subjects (55 known test photos + the 280 impostor
  photos = 335). The other 393 known test photos belong to subjects the detector trained on, so
  detection there is optimistic. `face_detection.splits.load_split().test` lists the 40 subjects.

Run everything from the repository root.

## Retraining

Put all FEI images in `data/raw/` and follow the workflow in
[`member2_face_detection.md`](member2_face_detection.md#1-workflow-what-to-run-in-order)
(`check_dataset.py`, `recover_fei_boxes.py`, `train_detector.py`, `evaluate_detector.py`). The
subject split is fixed in `data/detection/detector_subjects.json`; do not regenerate it once models
are trained on it. The default `DetectionParams` (e.g. `min_neighbors=8`) were chosen under the
earlier preliminary protocol: after retraining, read `selected_params` in `evaluation.json` and
update the defaults in `face_detection/detector.py` if they differ.
