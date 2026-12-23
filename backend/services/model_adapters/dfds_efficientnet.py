"""DFDS EfficientNet-B2 local image-classification adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from services.model_adapters.torch_face_trial import TorchFaceTrialAdapter


DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parents[3]
    / "backend" / "models" / "weights" / "trials" / "dfds_efficientnet_b2" / "pytorch_model.bin"
)
DEFAULT_SHA256 = "444efd63dd3a312ee3515b608ac238c7b748c75a1e7d9cd3b9c19343694a2279"


class DFDSEfficientNetB2Adapter(TorchFaceTrialAdapter):
    model_name = "dfds_efficientnet_b2"
    model_version = "DFDS-EfficientNet-B2-Run5-local"
    architecture = "DFDS EfficientNet-B2 + dropout and 2-class linear head"
    fake_class_index = 0
    input_size = 260
    threshold = 0.5
    crop_margin = 0.15
    expected_sha256 = DEFAULT_SHA256
    input_contract = "RetinaFace face crop with model-card ImageNet normalization, bicubic resize to 260x260"

    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS, **kwargs) -> None:
        super().__init__(weights_path=weights_path, **kwargs)

    def _build_and_load(self, torch):
        from torch import nn
        from torchvision.models import efficientnet_b2

        model = efficientnet_b2(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1408, 2),
        )
        checkpoint = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state, strict=True)
        return model

    def _preprocess(self, crop: np.ndarray):
        import torch

        image = Image.fromarray(crop.astype(np.uint8), mode="RGB")
        image = image.resize((260, 260), resample=Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.float32) / 255.0
        mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
        std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
        tensor = torch.from_numpy(((array - mean) / std).transpose(2, 0, 1).copy()).unsqueeze(0)
        return tensor.to(self._device)

    def _score_crop(self, tensor) -> tuple[float, dict[str, Any]]:
        logits = self._model(tensor)
        probabilities = logits.softmax(dim=1)[0]
        # DFDS model card maps class 0 to Fake and class 1 to Real.
        return float(probabilities[0].item()), {
            "fake_probability_raw": float(probabilities[0].item()),
            "class_order": ["FAKE", "REAL"],
        }

