# data/: one shared folder for the whole project

| folder | owner | content | split type |
|---|---|---|---|
| `raw/` | Member 1 | original FEI photos, flat (`<subject>-<image>.jpg`), one copy for everyone | – |
| `processed/` | Member 1 | 100x100 crops `train/val/test/impostor.npz`, `train_mean_face.npy`, figures | – |
| `splits/` | Member 1 | **recognition split**: `train/val/test/impostor.csv`, `split_info.json`, manifest `all_images.csv` | image-wise (same 180 people in train/val/test, 20 impostor subjects) |
| `detection/` | Member 2 | **detection split** `detector_subjects.json` and `annotations/` (face boxes) | subject-wise (140 / 20 / 40 subjects; the 20 impostors are all in test) |

The two splits answer different questions and are never mixed: recognition code reads only
`splits/` (through `dataset_loader.py`); detection code reads only `detection/` (plus Member 1's
`raw/`, `processed/` and manifest as read-only inputs). Nothing here is copied between folders.

Every path in code comes from `project_paths.py` at the repository root. Run Member 1's notebook
and `dataset_loader.py` from the repository root (they use relative `data/...` paths).
