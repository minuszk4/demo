from __future__ import annotations

import unittest

from schemas.deepfake import MediaResult
from schemas.model import PipelineStatus
from services.deepfake_service import _classification_from_items


def result(label: str, score: float) -> MediaResult:
    return MediaResult(
        id=f"frame-{score}",
        src="data:image/jpeg;base64,AA==",
        type="image",
        deepfake_score=score,
        classification=label,
        status=PipelineStatus.COMPLETED,
        model_version="trial-model",
    )


class DeepfakePipelineParityTests(unittest.TestCase):
    def test_video_label_uses_majority_of_model_frame_labels(self):
        frames = [result("AUTHENTIC", 12), result("DEEPFAKE", 99), result("AUTHENTIC", 18)]
        self.assertEqual(_classification_from_items(frames, majority=True), "AUTHENTIC")

    def test_video_fake_majority_is_preserved_even_when_scores_vary(self):
        frames = [result("DEEPFAKE", 51), result("DEEPFAKE", 54), result("AUTHENTIC", 99)]
        self.assertEqual(_classification_from_items(frames, majority=True), "DEEPFAKE")

    def test_video_tie_has_no_majority_label(self):
        frames = [result("DEEPFAKE", 99), result("AUTHENTIC", 1)]
        self.assertIsNone(_classification_from_items(frames, majority=True))


if __name__ == "__main__":
    unittest.main()
