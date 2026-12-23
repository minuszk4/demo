from __future__ import annotations

import numpy as np

from services import face_detector
from services.model_adapters.gend_dinov3_l import GenDDinov3LAdapter


def _landmarks():
    return {
        "right_eye": [35.0, 35.0],
        "left_eye": [65.0, 35.0],
        "nose": [50.0, 52.0],
        "mouth_right": [40.0, 70.0],
        "mouth_left": [60.0, 70.0],
    }


def test_gend_alignment_produces_square_13_scale_face():
    image = np.full((100, 100, 3), 127, dtype=np.uint8)
    aligned = face_detector.align_retinaface_landmarks(image, _landmarks(), scale=1.3)

    assert aligned is not None
    assert aligned.ndim == 3
    assert aligned.shape[0] == aligned.shape[1]
    assert aligned.shape[2] == 3
    assert aligned.shape[0] > 0


def test_gend_face_extractor_uses_10_percent_detector_threshold_and_landmark_alignment(monkeypatch):
    call = {}

    class FakeRetinaFace:
        @staticmethod
        def detect_faces(image, threshold, allow_upscaling):
            call.update(threshold=threshold, allow_upscaling=allow_upscaling)
            return {
                "face_1": {
                    "score": 0.2,
                    "facial_area": [20, 20, 80, 82],
                    "landmarks": _landmarks(),
                }
            }

    monkeypatch.setattr(face_detector, "_retinaface_class", lambda: FakeRetinaFace)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    aligned = face_detector.detect_and_align_faces(image)

    assert call == {"threshold": 0.1, "allow_upscaling": False}
    assert len(aligned) == 1
    crop, bbox = aligned[0]
    assert crop.shape[0] == crop.shape[1]
    assert bbox == (20, 20, 80, 82)


def test_gend_adapter_routes_faces_through_aligned_detector(monkeypatch, tmp_path):
    seen = {}

    def fake_detect(image, scale, min_confidence, max_faces):
        seen.update(scale=scale, min_confidence=min_confidence, max_faces=max_faces)
        return []

    monkeypatch.setattr(face_detector, "detect_and_align_faces", fake_detect)
    adapter = GenDDinov3LAdapter(weights_path=tmp_path / "missing.safetensors")
    adapter._extract_faces(np.zeros((32, 32, 3), dtype=np.uint8))

    assert seen == {"scale": 1.3, "min_confidence": 0.1, "max_faces": 10}
