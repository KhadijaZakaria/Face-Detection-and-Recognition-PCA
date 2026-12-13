"""Face detection module (Viola-Jones via OpenCV).

    from face_detection import FaceDetector, DetectorConfig
    detector = FaceDetector()                    # loads the cascades once
    result = detector.detect(image)              # gray / BGR / BGRA uint8 array
    crops = [detector.crop(image, f) for f in result.faces]

Plug into Member 1's preprocessing:  ``preprocess_image(path, crop_fn=detector.crop_fn)``.
Desktop app (run from the repository root):  ``python -m face_detection.app``
"""
from .detector import (CASCADES, RECOGNITION_SIZE, DetectionResult, DetectorConfig, Face,
                       FaceDetector, read_image, to_gray, to_recognition_format, write_image)

__all__ = ["CASCADES", "RECOGNITION_SIZE", "DetectionResult", "DetectorConfig", "Face",
           "FaceDetector", "read_image", "to_gray", "to_recognition_format", "write_image"]
