"""PCA / Eigenfaces face recognition package.

Public API
----------
- ``EigenfacePCA``: pure-NumPy PCA / Eigenfaces computation, projection, reconstruction, persistence.
- ``EigenfaceRecognizer``: 1-NN Eigenfaces recognizer with distance/similarity scores and open-set threshold.
- ``Prediction`` / ``DetectedFaceRecognition``: structured recognition outputs.
- ``preprocess_face``: applies Member 1 / Member 2 recognition preprocessing to raw crops.
- ``recognize_detected_faces``: runs Member 2's ``FaceDetector`` and predicts identities for detected faces.
- Evaluation & visualization helpers for K-sweep experiments, ROC analysis, and plots.
"""
from .evaluation import (
    ClosedSetResult,
    OpenSetResult,
    evaluate_closed_set,
    evaluate_k_sweep,
    evaluate_open_set,
)
from .pca import EigenfacePCA
from .recognizer import (
    VALID_METRICS,
    DetectedFaceRecognition,
    EigenfaceRecognizer,
    Prediction,
    preprocess_face,
    recognize_detected_faces,
)
from .visualization import (
    plot_eigenfaces,
    plot_k_sweep,
    plot_mean_face,
    plot_open_set_roc,
    plot_recognition_examples,
    plot_reconstructions,
)

__all__ = [
    "VALID_METRICS",
    "ClosedSetResult",
    "DetectedFaceRecognition",
    "EigenfacePCA",
    "EigenfaceRecognizer",
    "OpenSetResult",
    "Prediction",
    "evaluate_closed_set",
    "evaluate_k_sweep",
    "evaluate_open_set",
    "plot_eigenfaces",
    "plot_k_sweep",
    "plot_mean_face",
    "plot_open_set_roc",
    "plot_recognition_examples",
    "plot_reconstructions",
    "preprocess_face",
    "recognize_detected_faces",
]
