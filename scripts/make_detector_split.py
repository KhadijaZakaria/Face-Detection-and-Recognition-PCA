"""Create the detector's subject-wise split (Member 2).

    python scripts/make_detector_split.py            # writes data/detection/detector_subjects.json
    python scripts/make_detector_split.py --check    # verify the existing file, write nothing

Train 140 / validation 20 / test 40 subjects. The test set is Member 1's 20 impostor
subjects (data/splits/split_info.json) plus 20 known subjects drawn with a fixed seed. Subject
ids come from Member 1's manifest data/splits/all_images.csv, so the split does not depend on
which raw images happen to be on this machine. Member 1's own files are only read.
The result is deterministic: same inputs and seed give the same file.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from face_detection import splits  # noqa: E402
from face_detection.dataset import load_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=splits.SEED)
    ap.add_argument("--out", default=str(splits.SPLIT_FILE))
    ap.add_argument("--force", action="store_true", help="overwrite an existing split file")
    ap.add_argument("--check", action="store_true", help="only validate the existing file")
    a = ap.parse_args()

    subjects = sorted({s for s, _ in load_manifest()})
    impostors = json.loads(splits.MEMBER1_SPLIT_INFO.read_text())["impostor_subject_ids"]
    if a.check:
        s = splits.load_split(a.out).validate(subjects, strict_sizes=True)
        assert set(impostors) == set(s.impostors), "impostors differ from Member 1's split_info.json"
        print(f"OK: {len(s.train)}/{len(s.val)}/{len(s.test)} subjects, seed {s.seed}, fingerprint {s.fingerprint()}")
        return
    out = Path(a.out)
    if out.exists() and not a.force:
        sys.exit(f"{out} exists; the split must stay fixed once models are trained on it. "
                 f"Use --check to verify it, or --force to replace it (then retrain everything).")
    s = splits.make_split(subjects, impostors, seed=a.seed).validate(subjects, strict_sizes=True)
    splits.save_split(s, out)
    print(f"wrote {out}: train {len(s.train)}, val {len(s.val)}, test {len(s.test)} "
          f"({len(s.impostors)} impostors + {len(s.test) - len(s.impostors)} known), "
          f"seed {s.seed}, fingerprint {s.fingerprint()}")


if __name__ == "__main__":
    main()
