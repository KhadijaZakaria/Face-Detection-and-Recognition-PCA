"""Member 2 - Viola-Jones face detection implemented from scratch with NumPy.

Modules (in the order the algorithm uses them):
    integral_image  summed-area tables, O(1) rectangle sums, window variance
    haar_features   the 5 Haar feature families, corner encoding, vectorised evaluation
    weak_classifier decision stumps trained exactly in O(N) per feature after one sort
    adaboost        strong classifier (one cascade stage)
    cascade         attentional cascade + its training procedure, JSON model I/O
    sliding_window  image pyramid and vectorised window evaluation
    nms             non-maximum suppression with neighbour voting
    detector        FaceDetector: the public API used by the app and teammates
    face_output     crops in Member 1's format for Member 3's PCA
    training_data   positives (Member 1 crops) and bootstrapped negatives
"""
from .cascade import Cascade, CascadeConfig
from .detector import DEFAULT_MODEL, Detection, DetectionParams, DetectionResult, FaceDetector
from .face_output import extract_face, extract_faces, make_crop_fn

__all__ = ["Cascade", "CascadeConfig", "DEFAULT_MODEL", "Detection", "DetectionParams",
           "DetectionResult", "FaceDetector", "extract_face", "extract_faces", "make_crop_fn"]
