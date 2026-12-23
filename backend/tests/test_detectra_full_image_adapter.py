"""Unit tests for the optional Detectra full-image ONNX adapter."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from schemas.model import ModelInfo, PipelineStatus, ScoreType
from services.model_adapters.detectra_full_image import DetectraFullImageAdapter


class FakeOnnxSession:
    def __init__(self, logit: float):
        self.logit = logit
        self.inputs: list[np.ndarray] = []

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _outputs, feeds):
        self.inputs.append(feeds["pixel_values"])
        return [np.asarray([[self.logit]], dtype=np.float32)]


class DetectraFullImageAdapterTests(unittest.TestCase):
    def _ready(self, logit: float):
        adapter = DetectraFullImageAdapter(expected_sha256="", threshold=0.65)
        adapter.settings = SimpleNamespace(mock_adapters=False)
        adapter._session = FakeOnnxSession(logit)
        adapter.get_model_info = lambda: ModelInfo(
            configured=True, loaded=True, version="Detectra-v3-test"
        )
        return adapter

    def test_preprocessing_follows_full_image_shape_and_normalization(self):
        image = np.full((480, 640, 3), 128, dtype=np.uint8)
        batch = DetectraFullImageAdapter._prepare_input(image)
        self.assertEqual(batch.shape, (1, 3, 384, 384))
        expected = (128.0 / 255.0 - 0.485) / 0.229
        self.assertAlmostEqual(float(batch[0, 0, 192, 192]), expected, places=5)
        self.assertTrue(batch.flags.c_contiguous)

    def test_predict_uses_whole_image_without_face_detection(self):
        adapter = self._ready(2.0)
        result = adapter.predict(np.zeros((512, 512, 3), dtype=np.uint8))
        self.assertEqual(result.status, PipelineStatus.COMPLETED)
        self.assertEqual(result.classification, "DEEPFAKE")
        self.assertEqual(result.score_type, ScoreType.MODEL_SCORE_UNCALIBRATED)
        self.assertGreater(result.score, 65.0)
        self.assertEqual(result.metadata["analysis_scope"], "whole_image")
        self.assertFalse(result.metadata["face_detected"])
        self.assertFalse(result.metadata["grad_cam_available"])
        self.assertEqual(adapter._session.inputs[0].shape, (1, 3, 384, 384))

    def test_predict_applies_card_threshold_to_real_score(self):
        adapter = self._ready(-2.0)
        result = adapter.predict(np.zeros((384, 384, 3), dtype=np.uint8))
        self.assertEqual(result.classification, "AUTHENTIC")
        self.assertLess(result.score, 15.0)

    def test_invalid_image_returns_model_error(self):
        adapter = self._ready(2.0)
        result = adapter.predict(np.zeros((384, 384), dtype=np.uint8))
        self.assertEqual(result.status, PipelineStatus.MODEL_ERROR)
        self.assertIn("RGB or RGBA", result.explanation[0]["message"])


if __name__ == "__main__":
    unittest.main()
