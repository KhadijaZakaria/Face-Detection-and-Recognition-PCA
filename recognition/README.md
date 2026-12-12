# recognition/: Member 3 (PCA / Eigenfaces)

Placeholder for Member 3's package. Nothing here is implemented yet.

Inputs (read-only, already shared): `from dataset_loader import load_split, flatten, load_train_mean`
(`train`, `val`, `test`, `impostor`; Member 1's image-wise recognition split).
Paths: `from project_paths import MODELS_RECOGNITION, RESULTS_RECOGNITION`
(`models/recognition/`, `results/recognition/`).

The desktop app finds your work automatically if this package exposes (add `__init__.py`):

```python
def get_recognizer():            # object with .name and .predict(faces)
    ...                          # faces: (k, 100, 100) float32 in Member 1's format
                                 # returns one (identity, score) per face; "unknown" is allowed
```

Details: `docs/INTEGRATION.md`. Scripts: add `scripts/train_recognizer.py`, `scripts/evaluate_recognition.py`;
tests: `tests/test_recognition_*.py`.
