"""Plug-in points for the other team members (nothing here implements their work).

Recognition (Member 3)
----------------------
If a module ``recognition`` exists at the repo root and exposes

    def get_recognizer() -> object with
        name: str
        def predict(faces: np.ndarray) -> list[tuple[str, float]]

the app passes it every detected face as a (k, 100, 100) float32 array in
Member 1's format (``face_detection.extract_faces``) and shows the returned
(identity, score) under each face. Without it the app shows
"recognition: not connected".
"""
from __future__ import annotations

import importlib


def load_recognizer():
    try:
        mod = importlib.import_module("recognition")
    except ImportError:
        return None
    get = getattr(mod, "get_recognizer", None)
    if get is None:
        return None
    try:
        return get()
    except Exception as exc:              # a broken plug-in must not break detection
        print(f"[app] recognition plug-in failed to load: {exc}")
        return None
