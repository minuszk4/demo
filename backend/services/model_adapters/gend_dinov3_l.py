"""GenD DINOv3 ViT-L/16 local checkpoint adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from services.model_adapters.torch_face_trial import TorchFaceTrialAdapter


DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parents[3]
    / "backend" / "models" / "weights" / "trials" / "gend_dinov3_l" / "model.safetensors"
)
DEFAULT_SHA256 = "76d45aa5528a9f82520b8c251578248ea4569e32ea2bf5b4e7cd850bbe51f1aa"


class GenDDinov3LAdapter(TorchFaceTrialAdapter):
    model_name = "gend_dinov3_l"
    model_version = "GenD-DINOv3-ViT-L/16-WACV2026-local"
    architecture = "GenD DINOv3 ViT-L/16 + normalized linear head"
    input_size = 224
    threshold = 0.5
    crop_margin = 0.15
    detector_threshold = 0.1
    alignment_scale = 1.3
    expected_sha256 = DEFAULT_SHA256
    input_contract = (
        "RetinaFace 5-landmark affine face alignment at scale 1.3, then the DINOv3 "
        "224x224 bicubic/ImageNet processor; matches the released GenD preprocessing geometry"
    )

    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS, **kwargs) -> None:
        super().__init__(weights_path=weights_path, **kwargs)

    def _extract_faces(self, image: np.ndarray):
        from services.face_detector import detect_and_align_faces

        return detect_and_align_faces(
            image,
            scale=self.alignment_scale,
            min_confidence=self.detector_threshold,
            max_faces=10,
        )

    def _build_and_load(self, torch):
        from safetensors.torch import load_file
        from torch import nn
        from torch.nn import functional as F
        from transformers.models.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig
        from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel

        config = DINOv3ViTConfig(
            patch_size=16,
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            image_size=224,
            num_channels=3,
            query_bias=True,
            key_bias=False,
            value_bias=True,
            proj_bias=True,
            mlp_bias=True,
            num_register_tokens=4,
            use_gated_mlp=False,
        )

        class GenDClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = DINOv3ViTModel(config)
                self.linear = nn.Linear(1024, 2)

            def forward(self, pixel_values):
                features = self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0]
                return self.linear(F.normalize(features, p=2, dim=1))

        state = load_file(str(self.weights_path), device="cpu")
        prefix = "feature_extractor.backbone."
        backbone_state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        head_state = {
            "weight": state["model.linear.weight"],
            "bias": state["model.linear.bias"],
        }
        model = GenDClassifier()
        model.backbone.load_state_dict(backbone_state, strict=True)
        model.linear.load_state_dict(head_state, strict=True)
        return model

    def _preprocess(self, crop: np.ndarray):
        import torch

        image = Image.fromarray(crop.astype(np.uint8), mode="RGB")
        image = image.resize((224, 224), resample=Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.float32) / 255.0
        mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
        std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
        tensor = torch.from_numpy(((array - mean) / std).transpose(2, 0, 1).copy()).unsqueeze(0)
        return tensor.to(self._device)

    def _score_crop(self, tensor) -> tuple[float, dict[str, Any]]:
        logits = self._model(tensor)
        probabilities = logits.softmax(dim=1)[0]
        return float(probabilities[1].item()), {
            "fake_probability_raw": float(probabilities[1].item()),
            "class_order": ["REAL", "FAKE"],
        }

