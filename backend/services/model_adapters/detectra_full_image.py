"""Optional whole-image AI-generation detector using the Detectra v3 ONNX file.

This model is intentionally a standalone trial. It targets AI-generated images
and social-media image transforms, not face-swap detection. The checkpoint is a
local, ignored artifact and is verified against the published SHA-256 before it
is loaded.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
from PIL import Image

from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType


MODEL_VERSION = "Detectra-v3-ViT-S16-WildRF-full-image-onnx"
EXPECTED_SHA256 = "1414b9aafaa01a644ed706224973f09b53a1388282104409862df9893b1b962b"
DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parents[3]
    / "backend" / "models" / "weights" / "trials" / "detectra_v3_full_image_ai" / "detectra_v3.onnx"
)
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class DetectraFullImageAdapter:
    """Score one full image for AI generation; never crops or requires a face."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        threshold: float = 0.65,
        expected_sha256: str = EXPECTED_SHA256,
        cpu_threads: int = 2,
    ) -> None:
        self.weights_path = Path(weights_path).expanduser()
        if not self.weights_path.is_absolute():
            self.weights_path = (Path.cwd() / self.weights_path).resolve()
        self.threshold = float(threshold)
        self.expected_sha256 = str(expected_sha256).casefold().strip()
        self.cpu_threads = max(1, min(int(cpu_threads), 8))
        self._session = None
        self._gradcam_mirror = None
        self._error: str | None = None
        self._artifact_sha256: str | None = None
        from config import get_settings
        self.settings = get_settings()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _model_info(self) -> ModelInfo:
        return ModelInfo(
            configured=self.weights_path.is_file(),
            loaded=self._session is not None,
            version=MODEL_VERSION,
            error=self._error,
            model_details=[{
                "name": "detectra_v3_full_image_ai",
                "architecture": "ViT-S/16, 384px, ONNX FP16 weights with FP32 input/output",
                "runtime": "ONNX Runtime",
                "providers": self._session.get_providers() if self._session is not None else [],
                "artifact": str(self.weights_path),
                "artifact_sha256": self._artifact_sha256,
                "license": "MIT",
                "input_shape": [1, 3, 384, 384],
                "input_scope": "whole_image_ai_generation",
                "preprocessing": "shortest edge 440px, bilinear, center crop 384px, ImageNet normalization",
                "threshold": self.threshold,
                "threshold_status": "MODEL_CARD_REPORTED_NOT_CALIBRATED_FOR_LOCAL_DATA",
                "supported_task": "AI-generated whole-image detection",
                "unsupported_task": "face-swap detection is not established",
                "grad_cam_available": bool(
                    self._gradcam_mirror is not None
                    and self._gradcam_mirror._model is not None
                    and self._gradcam_mirror._error is None
                ),
                "grad_cam_method": "Class-specific ViT patch Grad-CAM with ONNX-parity-checked suffix",
            }],
        )

    def load_model(self) -> ModelInfo:
        if self._session is not None:
            return self._model_info()
        if not 0.0 <= self.threshold <= 1.0:
            self._error = "threshold must be between 0 and 1."
            return self._model_info()
        if not self.weights_path.is_file():
            self._error = f"Detectra v3 ONNX artifact is missing: {self.weights_path}"
            return self._model_info()
        try:
            self._artifact_sha256 = self._sha256(self.weights_path)
            if self.expected_sha256 and self._artifact_sha256 != self.expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch: expected {self.expected_sha256}, got {self._artifact_sha256}."
                )
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.cpu_threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(self.weights_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if len(inputs) != 1 or inputs[0].name != "pixel_values" or inputs[0].shape != [1, 3, 384, 384]:
                raise ValueError("Expected one pixel_values input with shape [1, 3, 384, 384].")
            if len(outputs) != 1 or outputs[0].name != "logit":
                raise ValueError("Expected one logit output.")
            self._session = session
            from services.model_adapters.gradcam import OnnxGradCamMirror
            self._gradcam_mirror = OnnxGradCamMirror(
                str(self.weights_path),
                "pixel_values",
                tolerance=0.02,
                output_name="logit",
                target_output_name="add_22",
            )
            self._error = None
        except Exception as error:
            self._session = None
            self._error = f"Detectra v3 could not be loaded: {str(error)[:220]}"
        return self._model_info()

    def get_model_info(self) -> ModelInfo:
        if self._session is None:
            return self.load_model()
        return self._model_info()

    def validate_model(self) -> ModelInfo:
        return self.get_model_info()

    @staticmethod
    def _prepare_input(image: np.ndarray) -> np.ndarray:
        """Apply the model-card resize, center crop, RGB scaling, and normalization."""
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] not in (3, 4) or array.shape[0] < 1 or array.shape[1] < 1:
            raise ValueError("Expected a non-empty H×W RGB or RGBA image.")
        if array.shape[2] == 4:
            array = array[:, :, :3]
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        height, width = array.shape[:2]
        if height <= width:
            resized_h = 440
            resized_w = max(440, int(440 * width / height))
        else:
            resized_w = 440
            resized_h = max(440, int(440 * height / width))
        resized = Image.fromarray(array, mode="RGB").resize(
            (resized_w, resized_h), resample=Image.Resampling.BILINEAR
        )
        left = int(round((resized_w - 384) / 2.0))
        top = int(round((resized_h - 384) / 2.0))
        cropped = np.asarray(resized.crop((left, top, left + 384, top + 384)), dtype=np.float32) / 255.0
        normalized = (cropped - MEAN) / STD
        return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    def predict(self, image: np.ndarray) -> NormalizedPrediction:
        started = time.perf_counter()
        info = self.get_model_info()
        if not info.loaded:
            state = PipelineStatus.MODEL_ERROR if info.configured and info.error else PipelineStatus.MODEL_NOT_CONFIGURED
            return NormalizedPrediction(status=state, metadata={"model": info.model_dump(), "model_version": info.version})
        if self.settings.mock_adapters:
            return NormalizedPrediction(
                status=PipelineStatus.MOCK,
                classification="MOCK",
                score=50.0,
                score_type=ScoreType.MOCK,
                metadata={"model_version": f"{MODEL_VERSION} [MOCK]", "mock": True},
            )
        try:
            batch = self._prepare_input(image)
            output = np.asarray(self._session.run(["logit"], {"pixel_values": batch})[0], dtype=np.float64).reshape(-1)
            if output.size != 1 or not np.isfinite(output[0]):
                raise ValueError("Model returned an invalid logit.")
            logit = float(np.clip(output[0], -80.0, 80.0))
            score = 1.0 / (1.0 + np.exp(-logit))
            from services.model_adapters.gradcam import OnnxGradCamMirror
            if self._gradcam_mirror is None:
                self._gradcam_mirror = OnnxGradCamMirror(
                    str(self.weights_path),
                    "pixel_values",
                    tolerance=0.02,
                    output_name="logit",
                    target_output_name="add_22",
                )
            normalized_crop = batch[0].transpose(1, 2, 0)
            display_crop = np.clip((normalized_crop * STD + MEAN) * 255.0, 0, 255).astype(np.uint8)
            cam_started = time.perf_counter()
            artifact, grad_cam_error = self._gradcam_mirror.render(
                batch,
                np.asarray(output, dtype=np.float32).reshape(1, 1),
                display_crop,
                lambda raw: raw.reshape(-1)[0] if score >= self.threshold else -raw.reshape(-1)[0],
            )
            grad_cam_ms = (time.perf_counter() - cam_started) * 1000.0
            return NormalizedPrediction(
                status=PipelineStatus.COMPLETED,
                classification="DEEPFAKE" if score >= self.threshold else "AUTHENTIC",
                score=round(score * 100.0, 1),
                score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
                processing_time_ms=round((time.perf_counter() - started) * 1000.0, 1),
                metadata={
                    "model_version": MODEL_VERSION,
                    "inference_runtime": "ONNX Runtime",
                    "onnx_providers": self._session.get_providers(),
                    "face_detected": False,
                    "face_count": 0,
                    "face_findings": [],
                    "analysis_scope": "whole_image",
                    "grad_cam_available": bool(artifact),
                    "grad_cam_signed": False,
                    "grad_cam_target_class": "DEEPFAKE" if score >= self.threshold else "AUTHENTIC",
                    "artifacts": [artifact] if artifact else [],
                    "grad_cam_ms": round(grad_cam_ms, 2),
                    "grad_cam_error": grad_cam_error if not artifact else None,
                    "threshold": self.threshold,
                    "threshold_status": "MODEL_CARD_REPORTED_NOT_CALIBRATED_FOR_LOCAL_DATA",
                    "score_type": "MODEL_SCORE_UNCALIBRATED",
                    "supported_task": "AI-generated whole-image detection",
                    "task_limit": "This score is not evidence of a face swap and does not localize a manipulated face.",
                    "preprocessing": "resize shortest edge to 440, center crop 384, ImageNet normalization",
                },
                explanation=[{
                    "code": "DETECTRA_FULL_IMAGE_SCOPE",
                    "message": "Detectra v3 scores AI-generation cues across the full image. It is not a face-swap-specific detector.",
                }],
                explanation_method="MODEL_SCOPE_NOTE",
            )
        except Exception as error:
            return NormalizedPrediction(
                status=PipelineStatus.MODEL_ERROR,
                metadata={"model_version": MODEL_VERSION},
                explanation=[{"code": "DETECTRA_INFERENCE_ERROR", "message": str(error)[:220]}],
                processing_time_ms=round((time.perf_counter() - started) * 1000.0, 1),
            )
