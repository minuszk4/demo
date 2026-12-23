from __future__ import annotations

import base64
import unittest

import cv2
import numpy as np

from services.model_adapters.gradcam import _overlay


class GradCamVisualTests(unittest.TestCase):
    def test_localized_positive_evidence_is_rendered_with_visible_contrast(self):
        image = np.empty((160, 160, 3), dtype=np.uint8)
        image[:, :] = (200, 30, 20)  # RGB source color, used to catch channel swaps.
        activation = np.zeros((14, 14), dtype=np.float32)
        activation[4:10, 4:10] = 1.0
        encoded = _overlay(image, activation)
        self.assertIsNotNone(encoded)
        payload = base64.b64decode(encoded.split(",", 1)[1])
        overlay = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(overlay.shape[:2], image.shape[:2])
        center_change = np.mean(np.abs(overlay[55:105, 55:105].astype(np.int16) - image[55:105, 55:105, ::-1].astype(np.int16)))
        outside_change = np.mean(np.abs(overlay[0:20, 0:20].astype(np.int16) - image[0:20, 0:20, ::-1].astype(np.int16)))
        self.assertGreater(center_change, 15.0)
        self.assertGreater(center_change, outside_change * 2.0)
        outside_bgr = overlay[0:20, 0:20].mean(axis=(0, 1))
        self.assertGreater(float(outside_bgr[2]), float(outside_bgr[0]) + 100.0)

    def test_uniform_map_does_not_claim_a_localized_region(self):
        image = np.full((64, 64, 3), 100, dtype=np.uint8)
        self.assertIsNone(_overlay(image, np.ones((8, 8), dtype=np.float32)))


if __name__ == "__main__":
    unittest.main()
