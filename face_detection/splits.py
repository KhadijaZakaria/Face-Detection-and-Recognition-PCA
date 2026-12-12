"""Detector-specific, subject-wise split and leakage guards (Member 2).

Member 1's train/val/test CSVs split *images* of the same 180 people (right for
recognition, wrong for detection). The detector needs its own split by *subject*:

    train  140 subjects   positives (Member 1 train.npz crops) + hard-negative mining
    val     20 subjects   stage-threshold calibration + tuning of detection parameters
    test    40 subjects   20 impostor subjects from Member 1's metadata + 20 random
                          known subjects; touched only by the final evaluation

Every photo of a subject belongs to exactly one set. The split is generated once by
``scripts/make_detector_split.py`` from a fixed seed and stored in
``data/detection/detector_subjects.json``; every script reads that file.

Leakage guards
--------------
``assert_within(role, used, allowed)`` is called on the subject ids of everything that
enters training (positives, calibration crops, mined negatives), so a test or
validation subject cannot slip into training. ``check_model_split`` is called before
an evaluation and refuses a model that was trained under another split, or that
recorded no split at all. A trained model stores its split (subject lists and
fingerprint) in ``cascade.meta["split"]``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from project_paths import DETECTOR_SPLIT, MANIFEST_CSV, RECOGNITION_SPLIT_INFO, ROOT  # noqa: E402,F401

SPLIT_FILE = DETECTOR_SPLIT                         # data/detection/detector_subjects.json
MEMBER1_SPLIT_INFO = RECOGNITION_SPLIT_INFO         # Member 1 (read-only)

SEED = 42
N_VAL = 20
N_TEST_KNOWN = 20      # random known subjects added to the 20 impostors in the test set


class LeakageError(RuntimeError):
    """A subject outside its allowed set was about to be used."""


@dataclass(frozen=True)
class DetectorSplit:
    seed: int
    train: tuple
    val: tuple
    test: tuple
    impostors: tuple

    # ------------------------------------------------------------------ checks
    def validate(self, all_subjects=None, strict_sizes: bool = False) -> "DetectorSplit":
        sets = {"train": set(self.train), "val": set(self.val), "test": set(self.test)}
        for k, v in sets.items():
            if len(v) != len(getattr(self, k)):
                raise LeakageError(f"duplicate subject ids inside {k}")
        names = list(sets)
        for i in range(3):
            for j in range(i + 1, 3):
                both = sets[names[i]] & sets[names[j]]
                if both:
                    raise LeakageError(f"subjects in both {names[i]} and {names[j]}: {sorted(both)}")
        if not set(self.impostors) <= sets["test"]:
            raise LeakageError("impostor subjects must all be in the test set")
        if all_subjects is not None and set().union(*sets.values()) != set(all_subjects):
            raise LeakageError("train + val + test must cover exactly the dataset's subjects")
        if strict_sizes and (len(self.train), len(self.val), len(self.test)) != (140, 20, 40):
            raise LeakageError(f"expected 140/20/40 subjects, got "
                               f"{len(self.train)}/{len(self.val)}/{len(self.test)}")
        return self

    def role(self, name: str) -> tuple:
        return getattr(self, name)

    # ------------------------------------------------------------------ io
    def fingerprint(self) -> str:
        blob = json.dumps(dict(seed=self.seed, train=self.train, val=self.val, test=self.test,
                               impostors=self.impostors), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        known_test = sorted(set(self.test) - set(self.impostors))
        return dict(
            protocol="subject-wise detector split: every photo of a subject is in exactly one set",
            seed=self.seed,
            rng="numpy.random.default_rng(seed).permutation(sorted known subjects): "
                f"first {len(known_test)} -> test, next {len(self.val)} -> val, rest -> train",
            source=dict(subjects="data/splits/all_images.csv",
                        impostors="data/splits/split_info.json (Member 1)"),
            counts=dict(train=len(self.train), val=len(self.val), test=len(self.test),
                        impostors_in_test=len(self.impostors), known_in_test=len(known_test)),
            impostor_subject_ids=list(self.impostors),
            known_test_subject_ids=known_test,
            train=list(self.train), val=list(self.val), test=list(self.test),
            fingerprint=self.fingerprint())

    def meta(self) -> dict:
        """What a trained model records about its split."""
        return dict(file="data/detection/detector_subjects.json", seed=self.seed,
                    fingerprint=self.fingerprint(), train=list(self.train), val=list(self.val),
                    test=list(self.test), impostors=list(self.impostors))

    @classmethod
    def from_dict(cls, d: dict) -> "DetectorSplit":
        s = cls(int(d["seed"]), tuple(map(int, d["train"])), tuple(map(int, d["val"])),
                tuple(map(int, d["test"])), tuple(map(int, d["impostor_subject_ids"])))
        if d.get("fingerprint") and d["fingerprint"] != s.fingerprint():
            raise LeakageError("detector_subjects.json was edited by hand (fingerprint mismatch); "
                               "regenerate it with scripts/make_detector_split.py")
        return s


def make_split(subjects, impostors, seed: int = SEED, n_val: int = N_VAL,
               n_test_known: int = N_TEST_KNOWN) -> DetectorSplit:
    """Reproducible split. ``impostors`` all go to test; known subjects are shuffled with ``seed``."""
    subjects = sorted({int(s) for s in subjects})
    impostors = sorted({int(s) for s in impostors})
    if not set(impostors) <= set(subjects):
        raise ValueError("impostor ids that are not dataset subjects: "
                         f"{sorted(set(impostors) - set(subjects))}")
    known = np.array(sorted(set(subjects) - set(impostors)))
    if n_test_known + n_val >= len(known):
        raise ValueError("not enough known subjects for the requested split sizes")
    perm = np.random.default_rng(seed).permutation(known)
    test_known = sorted(int(s) for s in perm[:n_test_known])
    val = sorted(int(s) for s in perm[n_test_known:n_test_known + n_val])
    train = sorted(int(s) for s in perm[n_test_known + n_val:])
    test = sorted(set(test_known) | set(impostors))
    return DetectorSplit(seed, tuple(train), tuple(val), tuple(test), tuple(impostors)).validate(subjects)


def save_split(split: DetectorSplit, path=SPLIT_FILE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.to_dict(), indent=1) + "\n")
    return path


def load_split(path=SPLIT_FILE) -> DetectorSplit:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python scripts/make_detector_split.py")
    return DetectorSplit.from_dict(json.loads(path.read_text())).validate()


# ---------------------------------------------------------------------------- guards
def assert_within(role: str, used, allowed) -> None:
    """Raise LeakageError unless every subject id in ``used`` is in ``allowed``."""
    bad = sorted({int(s) for s in used if s is not None} - {int(s) for s in allowed})
    if bad:
        raise LeakageError(f"{role}: subjects {bad[:10]}{' ...' if len(bad) > 10 else ''} "
                           f"are not allowed there ({len(bad)} in total)")


def check_model_split(meta: dict, split: DetectorSplit) -> None:
    """Refuse to evaluate a model that was not trained under ``split``."""
    rec = (meta or {}).get("split")
    if not rec:
        raise LeakageError(
            "this model records no subject split (trained before the subject-wise protocol), so it "
            "may have seen the test subjects. Retrain it with scripts/train_detector.py.")
    if rec.get("fingerprint") != split.fingerprint():
        raise LeakageError(
            f"model was trained under split {rec.get('fingerprint')}, but data/detection/"
            f"detector_subjects.json is {split.fingerprint()}. Evaluate only with the split it was trained on.")
    seen = set(rec.get("train", [])) | set(rec.get("val", []))
    clash = sorted(seen & set(split.test))
    if clash:
        raise LeakageError(f"test subjects were part of this model's training/validation: {clash}")
