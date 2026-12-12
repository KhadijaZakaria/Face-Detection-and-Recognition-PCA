# Face-Detection-and-Recognition-PCA
A Computer Vision project implementing face detection and PCA-based face recognition using Eigenfaces, with performance evaluation and ROC curve analysis.

## Repository layout

One shared `data/`, one package per member, paths defined once in `project_paths.py`
(details: [`data/README.md`](data/README.md), [`docs/INTEGRATION.md`](docs/INTEGRATION.md)).

| area | owner | where |
|---|---|---|
| preprocessing, shared data | Member 1 | `cv_project_dataset_preprocessing.ipynb`, `dataset_loader.py`, `data/raw`, `data/processed`, `data/splits` (recognition split) |
| detection | Member 2 | `face_detection/`, `data/detection/` (detection split, annotations), `models/detection/`, `results/detection/` |
| recognition | Member 3 | `recognition/`, `models/recognition/`, `results/recognition/` |
| integration, evaluation | Member 4 | `pipeline/`, `results/end_to_end/`, `app/` |

`pip install -r requirements.txt` installs everything the project needs so far.

## Member 2: face detection (Viola–Jones from scratch)

`face_detection/` is a NumPy implementation of Viola–Jones (integral images, Haar features,
AdaBoost, attentional cascade, image pyramid, NMS), with a trained model in `models/` and a
desktop demo app in `app/`.

Put all 2,800 FEI images directly in `data/raw/`, then:

```bash
pip install -r requirements-detection.txt   # or the shared requirements.txt
python scripts/check_dataset.py          # 0. all images present? (missing/duplicate files are listed)
python scripts/recover_fei_boxes.py      # 1. face boxes from Member 1's crops (~25 min, resumable)
python scripts/train_detector.py         # 2. train on the 140 train subjects -> models/detection/viola_jones_fei.json
python scripts/evaluate_detector.py      # 3. validate/tune on 20 val subjects, score 40 test subjects once
python scripts/detect_images.py photo.jpg folder/   # detect in new images (annotated images, crops, CSV)
python -m app                            # desktop app
python -m pytest -q tests                # tests (36)
```

The detector has its own subject-wise split (`data/detection/detector_subjects.json`: 140 train /
20 validation / 40 test subjects, the 20 impostors of Member 1 all in test). Member 1's files
are read-only inputs: `data/processed/train.npz`, `val.npz`, `data/splits/all_images.csv`,
`split_info.json` and `data/raw/*.jpg`. The shipped model predates this split and is for demos;
retrain before evaluating.

- Overview, results and limitations: [`docs/member2_face_detection.md`](docs/member2_face_detection.md)
- Math and design decisions: [`docs/VIOLA_JONES.md`](docs/VIOLA_JONES.md)
- Integration with preprocessing, PCA and evaluation: [`docs/INTEGRATION.md`](docs/INTEGRATION.md)
