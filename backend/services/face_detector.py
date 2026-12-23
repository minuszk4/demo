"""RetinaFace detection and model-specific online face preprocessing.

The service exposes both expanded bounding-box crops and five-landmark affine
alignment. Each adapter must choose the path that matches its own input
contract. Frames without a usable detected face do not fall back to a center
crop and cannot be labelled authentic by a face-crop detector.
"""
from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np


CROP_MARGIN = 0.30
DETECTOR_THRESHOLD = 0.85
MAX_DETECT_SIDE = 640
MAX_FACE_COUNT = 10


@lru_cache(maxsize=1)
def _retinaface_class():
    # Keep face detection on ONNX Runtime too. This avoids mixing RetinaFace's
    # TensorFlow/Keras 2 graph with the classifier's Keras 3 environment.
    os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"
    from retinaface import RetinaFace
    return RetinaFace


def detect_and_crop_face(
    image: np.ndarray,
    crop_size: int = 380,
    margin: float = CROP_MARGIN,
    min_confidence: float = DETECTOR_THRESHOLD,
    interpolation: int = cv2.INTER_LINEAR,
) -> tuple[np.ndarray | None, bool, tuple[int, int, int, int] | None]:
    """Return the largest detected face for callers that need one crop."""
    faces = detect_and_crop_faces(image, crop_size, margin, min_confidence, interpolation=interpolation)
    if not faces:
        return None, False, None
    crop, bbox = faces[0]
    return crop, True, bbox


def detect_and_crop_faces(
    image: np.ndarray,
    crop_size: int = 380,
    margin: float = CROP_MARGIN,
    min_confidence: float = DETECTOR_THRESHOLD,
    max_faces: int = MAX_FACE_COUNT,
    interpolation: int = cv2.INTER_LINEAR,
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Return face crops and original-image boxes, largest first.

    ``image`` is RGB uint8. RetinaFace receives BGR. Bounding boxes are expanded
    by ``margin`` and resized for the adapter that requests this crop policy.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Face detector expects an RGB image with three channels.")
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        return []
    if max_faces < 1:
        return []

    scale = min(1.0, MAX_DETECT_SIDE / max(height, width))
    if scale < 1.0:
        detect_image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                                  interpolation=cv2.INTER_AREA)
    else:
        detect_image = image
    detector_input = cv2.cvtColor(detect_image, cv2.COLOR_RGB2BGR)
    detections = _retinaface_class().detect_faces(
        detector_input,
        threshold=float(min_confidence),
        allow_upscaling=False,
    )
    if not isinstance(detections, dict) or not detections:
        return []

    choices = []
    for detection in detections.values():
        if not isinstance(detection, dict):
            continue
        try:
            confidence = float(detection.get("score", 0.0))
            x1, y1, x2, y2 = map(float, detection["facial_area"])
        except (KeyError, TypeError, ValueError):
            continue
        if confidence < min_confidence or x2 <= x1 or y2 <= y1:
            continue
        choices.append((confidence, (x1, y1, x2, y2)))
    if not choices:
        return []

    choices.sort(
        key=lambda item: max(0, item[1][2] - item[1][0]) * max(0, item[1][3] - item[1][1]),
        reverse=True,
    )
    faces: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
    for _, (x1, y1, x2, y2) in choices[:max_faces]:
        if scale < 1.0:
            x1, y1, x2, y2 = (value / scale for value in (x1, y1, x2, y2))
        face_w, face_h = x2 - x1, y2 - y1
        left = max(0, int(round(x1 - face_w * margin)))
        top = max(0, int(round(y1 - face_h * margin)))
        right = min(width, int(round(x2 + face_w * margin)))
        bottom = min(height, int(round(y2 + face_h * margin)))
        if right <= left or bottom <= top:
            continue
        crop = cv2.resize(image[top:bottom, left:right], (crop_size, crop_size), interpolation=interpolation)
        faces.append((crop, (left, top, right, bottom)))
    return faces


def align_retinaface_landmarks(
    image: np.ndarray,
    landmarks: np.ndarray | list | tuple,
    scale: float = 1.3,
) -> np.ndarray | None:
    """Align one face with the five-point affine transform used by GenD.

    The GenD preprocessing script uses RetinaFace landmarks, a 1.3 context
    scale, and ``cv2.estimateAffinePartial2D(..., method=cv2.LMEDS)``. It first
    estimates a square intermediate size from the pairwise landmark distances.
    The model's image processor then resizes that aligned square to 224x224.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Face alignment expects an RGB image with three channels.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Face alignment scale must be positive.")

    if isinstance(landmarks, dict):
        try:
            landmarks = [
                landmarks[name]
                for name in ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")
            ]
        except KeyError:
            return None
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return None

    # InsightFace / RetinaFace order used by GenD is right eye, left eye,
    # nose, right mouth corner, left mouth corner.
    destination = np.asarray(
        [[0.34, 0.46], [0.66, 0.46], [0.50, 0.64], [0.37, 0.82], [0.63, 0.82]],
        dtype=np.float32,
    )
    source_distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    target_distances = np.linalg.norm(destination[:, None, :] - destination[None, :, :], axis=-1)
    upper = np.triu_indices(5, k=1)
    reference = target_distances[upper]
    observed = source_distances[upper]
    valid = reference > 1e-6
    if not valid.any():
        return None
    target_size = int(np.round(np.mean(observed[valid] / reference[valid]) * scale))
    target_size = max(16, target_size)

    destination[:, 0] *= target_size
    destination[:, 1] *= target_size
    margin_rate = scale - 1.0
    x_margin = target_size * margin_rate / 2.0
    y_margin = target_size * margin_rate / 2.0
    destination[:, 0] += x_margin
    destination[:, 1] += y_margin
    destination[:, 0] *= target_size / (target_size + 2.0 * x_margin)
    destination[:, 1] *= target_size / (target_size + 2.0 * y_margin)

    transform, _ = cv2.estimateAffinePartial2D(points, destination, method=cv2.LMEDS)
    if transform is None or not np.isfinite(transform).all():
        return None
    aligned = cv2.warpAffine(
        image,
        transform,
        (target_size, target_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return aligned if aligned.size and np.isfinite(aligned).all() else None


def detect_and_align_faces(
    image: np.ndarray,
    scale: float = 1.3,
    min_confidence: float = 0.1,
    max_faces: int = MAX_FACE_COUNT,
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Detect and landmark-align faces using the GenD face preparation path.

    The official GenD FF++ preparation uses RetinaFace at a 0.1 detection
    threshold and five-point affine alignment with scale 1.3. This returns
    aligned RGB face images plus bounding boxes in the original image space.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Face detector expects an RGB image with three channels.")
    height, width = image.shape[:2]
    if height < 2 or width < 2 or max_faces < 1:
        return []

    downscale = min(1.0, MAX_DETECT_SIDE / max(height, width))
    detect_image = (
        cv2.resize(
            image,
            (max(1, round(width * downscale)), max(1, round(height * downscale))),
            interpolation=cv2.INTER_AREA,
        )
        if downscale < 1.0
        else image
    )
    detections = _retinaface_class().detect_faces(
        cv2.cvtColor(detect_image, cv2.COLOR_RGB2BGR),
        threshold=float(min_confidence),
        allow_upscaling=False,
    )
    if not isinstance(detections, dict) or not detections:
        return []

    records = []
    for detection in detections.values():
        if not isinstance(detection, dict):
            continue
        try:
            confidence = float(detection.get("score", 0.0))
            x1, y1, x2, y2 = map(float, detection["facial_area"])
            points = detection["landmarks"]
            if isinstance(points, dict):
                points = np.asarray(
                    [points[name] for name in ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")],
                    dtype=np.float32,
                )
            else:
                points = np.asarray(points, dtype=np.float32)
        except (KeyError, TypeError, ValueError):
            continue
        if confidence < min_confidence or x2 <= x1 or y2 <= y1 or points.shape != (5, 2):
            continue
        if downscale < 1.0:
            x1, y1, x2, y2 = (value / downscale for value in (x1, y1, x2, y2))
            points = points / downscale
        bbox = (
            max(0, min(width, int(round(x1)))),
            max(0, min(height, int(round(y1)))),
            max(0, min(width, int(round(x2)))),
            max(0, min(height, int(round(y2)))),
        )
        area = max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])
        if area:
            records.append((area, points, bbox))

    records.sort(key=lambda item: item[0], reverse=True)
    aligned_faces = []
    for _, points, bbox in records[:max_faces]:
        aligned = align_retinaface_landmarks(image, points, scale=scale)
        if aligned is not None:
            aligned_faces.append((aligned, bbox))
    return aligned_faces


def detect_faces_count(image: np.ndarray) -> int:
    """Count candidate faces for metadata; detector failures are surfaced."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return 0
    h, w = image.shape[:2]
    scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else image
    detections = _retinaface_class().detect_faces(
        cv2.cvtColor(small, cv2.COLOR_RGB2BGR), threshold=DETECTOR_THRESHOLD, allow_upscaling=False,
    )
    return len(detections) if isinstance(detections, dict) else 0
