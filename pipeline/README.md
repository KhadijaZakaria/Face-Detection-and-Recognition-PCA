# pipeline/: Member 4 (integration, end-to-end evaluation, ROC)

Placeholder for Member 4's package. Nothing here is implemented yet.

Chain: `cv2.imread(RAW / name)` -> `FaceDetector.load().detect(img)` -> `extract_face(gray, box)`
-> `recognition.get_recognizer().predict(faces)`. A photo with no detection counts as a recognition
failure and is reported separately. Paths: `from project_paths import RAW, SPLITS_RECOGNITION, RESULTS_END_TO_END`.

Which photos to use: see "Whole-project layout" in `docs/INTEGRATION.md` (full recognition protocol vs.
the detector-held-out subset for detection claims). Scripts: `scripts/run_pipeline.py`,
`scripts/evaluate_end_to_end.py`; tests: `tests/test_pipeline_*.py`; outputs: `results/end_to_end/`.
