"""Shared inference contract for locally installed face-crop PyTorch trials."""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType


class TorchFaceTrialAdapter:
    model_name = "torch_face_trial"
    model_version = "local-trial"
    architecture = "PyTorch face-crop classifier"
    input_size = 224
    threshold = 0.5
    crop_margin = 0.15
    expected_sha256 = ""
    input_contract = "RetinaFace face crop, resized and normalized for the selected model"
    fake_class_index = 1

    def __init__(
        self,
        weights_path: str | Path,
        model_name: str | None = None,
        model_version: str | None = None,
        threshold: float | None = None,
        expected_sha256: str | None = None,
        cpu_threads: int = 4,
        device: str = "auto",
        crop_margin: float | None = None,
    ) -> None:
        self.weights_path = Path(weights_path).expanduser().resolve()
        self.model_name = model_name or type(self).model_name
        self.model_version = model_version or type(self).model_version
        self.threshold = float(type(self).threshold if threshold is None else threshold)
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Trial model threshold must be between zero and one.")
        self.expected_sha256 = str(expected_sha256 if expected_sha256 is not None else type(self).expected_sha256).casefold()
        self.cpu_threads = max(1, min(int(cpu_threads), 16))
        self.requested_device = str(device)
        self.crop_margin = float(type(self).crop_margin if crop_margin is None else crop_margin)
        if not 0.0 <= self.crop_margin <= 1.0:
            raise ValueError("crop_margin must be between zero and one.")
        self._torch = None
        self._model = None
        self._device = None
        self._artifact_sha256: str | None = None
        self._error: str | None = None
        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _build_and_load(self, torch):
        raise NotImplementedError

    def _model_info(self) -> ModelInfo:
        return ModelInfo(
            configured=self.weights_path.is_file(),
            loaded=self._model is not None,
            version=self.model_version,
            error=self._error,
            model_details=[{
                "runtime": "PyTorch",
                "architecture": self.architecture,
                "artifact": str(self.weights_path),
                "artifact_sha256": self._artifact_sha256,
                "input_size": [self.input_size, self.input_size],
                "input_contract": self.input_contract,
                "analysis_scope": "detected_face_crops",
                "threshold": self.threshold,
                "threshold_status": "UNVALIDATED_TRIAL_THRESHOLD",
                "device": str(self._device) if self._device is not None else None,
                "grad_cam_method": "Class-specific Grad-CAM with robust normalization at the final spatial feature layer",
            }],
        )

    def load_model(self) -> ModelInfo:
        if self._model is not None:
            return self._model_info()
        if not self.weights_path.is_file():
            self._error = f"Checkpoint file is missing: {self.weights_path}"
            return self._model_info()
        with self._load_lock:
            if self._model is not None:
                return self._model_info()
            try:
                import torch

                torch.set_num_threads(self.cpu_threads)
                self._torch = torch
                self._device = torch.device(
                    "cuda" if self.requested_device in ("", "auto") and torch.cuda.is_available()
                    else "cpu" if self.requested_device in ("", "auto")
                    else self.requested_device
                )
                self._artifact_sha256 = self._sha256(self.weights_path)
                if self.expected_sha256 and self._artifact_sha256 != self.expected_sha256:
                    raise ValueError(
                        f"Checkpoint SHA-256 mismatch: expected {self.expected_sha256}, "
                        f"received {self._artifact_sha256}."
                    )
                self._model = self._build_and_load(torch).to(self._device).eval()
                self._error = None
            except Exception as error:
                self._model = None
                self._error = f"{type(self).__name__} could not load checkpoint: {str(error)[:280]}"
        return self._model_info()

    def validate_model(self) -> ModelInfo:
        return self.load_model()

    def get_model_info(self) -> ModelInfo:
        return self.load_model()

    def _preprocess(self, crop: np.ndarray):
        raise NotImplementedError

    def _score_crop(self, tensor) -> tuple[float, dict[str, Any]]:
        raise NotImplementedError

    def _extract_faces(self, image: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
        """Return the model-specific face crops to score."""
        from services.face_detector import detect_and_crop_faces

        return detect_and_crop_faces(
            image,
            crop_size=self.input_size,
            margin=self.crop_margin,
            min_confidence=0.85,
            max_faces=10,
        )

    def _fake_score_tensor(self, output):
        """Differentiable fake-class score used only by the Grad-CAM pass."""
        import torch

        if isinstance(output, dict):
            value = output.get("cls")
            if not isinstance(value, torch.Tensor):
                raise TypeError("Trial model did not expose its class logit tensor.")
            return torch.sigmoid(value.reshape(-1)[0])
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            raise TypeError("Trial model did not return a differentiable tensor.")
        if output.ndim >= 2 and output.shape[-1] == 2:
            return torch.softmax(output.reshape(-1, 2), dim=1)[0, self.fake_class_index]
        return torch.sigmoid(output.reshape(-1)[0])

    def _target_score_tensor(self, output, target_is_fake: bool):
        import torch

        # Some official networks return nested containers such as ``[dict]``
        # while others return a flat tensor or tuple. Unwrap the container
        # before inspecting the classifier output so the Grad-CAM target stays
        # connected to the original differentiable logit.
        while isinstance(output, (tuple, list)):
            if not output:
                raise TypeError("Trial model returned an empty output container.")
            output = output[0]
        if isinstance(output, dict):
            value = output.get("cls")
            if not isinstance(value, torch.Tensor):
                raise TypeError("Trial model did not expose its class logit tensor.")
            logit = value.reshape(-1)[0]
            return logit if target_is_fake else -logit
        if not isinstance(output, torch.Tensor):
            raise TypeError("Trial model did not return a differentiable tensor.")
        if output.ndim >= 2 and output.shape[-1] == 2:
            logits = output.reshape(-1, 2)[0]
            target = self.fake_class_index if target_is_fake else 1 - self.fake_class_index
            other = 1 - target
            return logits[target] - logits[other]
        logit = output.reshape(-1)[0]
        return logit if target_is_fake else -logit

    def predict(self, image: Any) -> NormalizedPrediction:
        started = time.perf_counter()
        info = self.get_model_info()
        if not info.loaded:
            return NormalizedPrediction(
                status=PipelineStatus.MODEL_ERROR if info.configured else PipelineStatus.MODEL_NOT_CONFIGURED,
                metadata={"model_version": self.model_version, "model": info.model_dump(mode="json"),
                          "error": info.error},
            )
        try:
            if not isinstance(image, np.ndarray):
                image = np.asarray(image)
            image = np.ascontiguousarray(image[:, :, :3], dtype=np.uint8)
            faces = self._extract_faces(image)
            if not faces:
                return NormalizedPrediction(
                    status=PipelineStatus.NO_DATA,
                    metadata={"model_version": self.model_version, "face_detected": False,
                              "analysis_scope": "detected_face_crops",
                              "no_data_reason": "RetinaFace did not detect a usable face."},
                    processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                )

            from services.model_adapters.gradcam import render_torch_gradcam

            rows: list[dict[str, Any]] = []
            scores: list[float] = []
            grad_cam_ms_total = 0.0
            grad_cam_error = None
            with self._predict_lock:
                for face_index, (crop, bbox) in enumerate(faces, start=1):
                    inference_started = time.perf_counter()
                    tensor = self._preprocess(crop)
                    with self._torch.inference_mode():
                        score, detail = self._score_crop(tensor)
                    inference_ms = (time.perf_counter() - inference_started) * 1000
                    gradcam_started = time.perf_counter()
                    artifact = None
                    try:
                        artifact = render_torch_gradcam(
                            self._model, tensor, crop,
                            score_fn=lambda output, is_fake=(float(score) >= self.threshold):
                                self._target_score_tensor(output, is_fake),
                        )
                    except Exception as cam_error:
                        grad_cam_error = f"{type(cam_error).__name__}: {str(cam_error)[:180]}"
                    grad_cam_ms_total += (time.perf_counter() - gradcam_started) * 1000
                    score = float(np.clip(score, 0.0, 1.0) * 100.0)
                    scores.append(score)
                    rows.append({
                        "face_index": face_index,
                        "face_bbox": list(map(int, bbox)),
                        "deepfake_score": round(score, 1),
                        "classification": "DEEPFAKE" if score / 100.0 >= self.threshold else "AUTHENTIC",
                        "artifacts": [artifact] if artifact else [],
                        "grad_cam_available": bool(artifact),
                        "grad_cam_signed": False,
                        "grad_cam_target_class": "DEEPFAKE" if score / 100.0 >= self.threshold else "AUTHENTIC",
                        "inference_ms": round(inference_ms, 2),
                        "grad_cam_ms": round((time.perf_counter() - gradcam_started) * 1000, 2),
                        **detail,
                    })

            representative_index = int(np.argmax(scores))
            representative = rows[representative_index]
            score = scores[representative_index]
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            return NormalizedPrediction(
                status=PipelineStatus.COMPLETED,
                classification="DEEPFAKE" if score / 100.0 >= self.threshold else "AUTHENTIC",
                score=round(score, 1),
                score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,
                processing_time_ms=elapsed_ms,
                metadata={
                    "model_version": self.model_version,
                    "inference_runtime": "PyTorch",
                    "device": str(self._device),
                    "face_detected": True,
                    "face_bbox": representative["face_bbox"],
                    "face_count": len(rows),
                    "face_findings": rows,
                    "artifacts": representative["artifacts"],
                    "grad_cam_available": any(row["grad_cam_available"] for row in rows),
                    "grad_cam_signed": False,
                    "grad_cam_target_class": representative["classification"],
                    "grad_cam_error": grad_cam_error if not any(row["grad_cam_available"] for row in rows) else None,
                    "grad_cam_ms": round(grad_cam_ms_total, 2),
                    "analysis_scope": "detected_face_crops",
                    "threshold": self.threshold,
                    "threshold_status": "UNVALIDATED_TRIAL_THRESHOLD",
                    "processing_ms_including_face_detection": elapsed_ms,
                    "model_inference_ms": round(sum(row["inference_ms"] for row in rows), 2),
                },
                explanation=[{
                    "name": "Face-crop classifier output",
                    "evidence": [
                        f"The model evaluated {len(rows)} detected face crop(s). The reported image score is the highest face score.",
                        "This trial score and the 0.5 decision threshold are uncalibrated for the supplied videos.",
                    ],
                    "method": self.architecture,
                    "contribution_scale": "model_score_uncalibrated",
                }],
                explanation_method=self.architecture,
            )
        except Exception as error:
            return NormalizedPrediction(
                status=PipelineStatus.MODEL_ERROR,
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
                metadata={"model_version": self.model_version, "error": str(error)[:280]},
                explanation=[{"code": "TRIAL_INFERENCE_ERROR", "message": str(error)[:280]}],
            )

