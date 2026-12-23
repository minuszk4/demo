"""Deepfake input pipeline, independent from model architecture and weights."""
import asyncio
import base64
import binascii
import io
import logging
import time
from urllib.parse import urlparse

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

from config import get_settings
from schemas.deepfake import (
    DeepfakeRequest, DeepfakeResponse, FrameFinding, MediaItem, MediaResult, VideoAnalysisRequest,
    XAIFactor, XAIResult,
)
from schemas.explanations import ExplanationBundle, ExplanationItem, ExplanationStatus
from schemas.model import ModelPrediction, NormalizedPrediction, PipelineStatus, ScoreType
from services.model_adapters.registry import get_deepfake_adapter
from services.explanation_aggregation import aggregate_explanations, normalize_model_explanation

logger = logging.getLogger(__name__)


def _is_deepfake_label(value: str | None) -> bool:
    return str(value or "").upper() in {"DEEPFAKE", "FAKE", "MANIPULATED", "AI_GENERATED"}


def _is_authentic_label(value: str | None) -> bool:
    return str(value or "").upper() in {"AUTHENTIC", "REAL"}


def _classification_from_items(items: list[MediaResult], *, majority: bool = False) -> str | None:
    labels = [item.classification for item in items if item.status == PipelineStatus.COMPLETED]
    fake_count = sum(_is_deepfake_label(label) for label in labels)
    authentic_count = sum(_is_authentic_label(label) for label in labels)
    if majority:
        if fake_count > authentic_count:
            return "DEEPFAKE"
        if authentic_count > fake_count:
            return "AUTHENTIC"
        return None
    if fake_count:
        return "DEEPFAKE"
    if labels and authentic_count == len(labels):
        return "AUTHENTIC"
    return None


async def download_image(url: str) -> np.ndarray | None:
    """Validate and decode one browser-provided image, without model preprocessing."""
    settings = get_settings()
    max_bytes = settings.max_image_size_mb * 1024 * 1024
    try:
        if url.startswith("data:image/"):
            header, encoded = url.split(",", 1)
            if ";base64" not in header:
                return None
            raw = base64.b64decode(encoded, validate=True)
            if len(raw) > max_bytes:
                return None
        else:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                return None
            chunks: list[bytes] = []
            size = 0
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds, follow_redirects=True,
                                         headers={"User-Agent": "AIWebExtension/1.0"}) as client:
                async with client.stream("GET", url) as response:
                    if response.status_code != 200 or not response.headers.get("content-type", "").startswith("image/"):
                        return None
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > max_bytes:
                            return None
                        chunks.append(chunk)
            raw = b"".join(chunks)
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            return np.asarray(image.convert("RGB"))
    except (ValueError, binascii.Error, UnidentifiedImageError, OSError, httpx.HTTPError) as error:
        logger.info("[DeepfakePipeline] Input rejected: %s", str(error)[:160])
        return None


async def _analyze_single_media(item: MediaItem, detector_model: str | None = None) -> MediaResult:
    started = time.perf_counter()
    if item.type != "image":
        return MediaResult(id=item.id, src=item.src, type=item.type, deepfake_score=None,
                           classification=None, status=PipelineStatus.NO_DATA,
                           model_version="", error="This pipeline accepts image inputs only.", face_detected=False,
                           explanation=ExplanationBundle(message="No model explanation is available for this input."))
    image = await download_image(item.analysis_data_url or item.src)
    if image is None:
        return MediaResult(id=item.id, src=item.src, type=item.type, deepfake_score=None,
                           classification=None, status=PipelineStatus.NO_DATA, model_version="",
                           error="Image could not be validated or decoded.", face_detected=False,
                           explanation=ExplanationBundle(message="No model explanation is available because the image was not decoded."))
    try:
        adapter = get_deepfake_adapter(detector_model)
        prediction = await asyncio.to_thread(adapter.predict, image)
    except Exception:
        logger.exception("[DeepfakePipeline] Model adapter failed")
        prediction = NormalizedPrediction(
            status=PipelineStatus.MODEL_ERROR,
            metadata={"model_version": "deepfake-adapter-error"},
        )
    model_version = str(prediction.metadata.get("model_version") or
                        prediction.metadata.get("model", {}).get("version", "deepfake-unconfigured"))
    face_detected = bool(prediction.metadata.get("face_detected", False))
    error = None
    if prediction.status == PipelineStatus.MODEL_NOT_CONFIGURED:
        error = prediction.metadata.get("model", {}).get("error", "Deepfake model is not configured.")
    elif prediction.status == PipelineStatus.MODEL_ERROR:
        error = next((str(item.get("message")) for item in prediction.explanation if item.get("message")),
                     "Deepfake inference failed.")
    elif prediction.status == PipelineStatus.NO_DATA:
        error = str(prediction.metadata.get("no_data_reason") or "No usable face was detected; this input was not classified.")
    elif prediction.status == PipelineStatus.PARTIAL:
        model_rows = prediction.metadata.get("model_predictions", [])
        if isinstance(model_rows, list):
            completed_count = sum(1 for item in model_rows if isinstance(item, dict)
                                  and item.get("status") == PipelineStatus.COMPLETED.value
                                  and item.get("score") is not None)
            error = f"{completed_count}/{len(model_rows)} configured models returned results; no ensemble score is available."
    explanation = normalize_model_explanation(
        prediction.explanation, prediction.status, "DEEPFAKE_MODEL",
        prediction.explanation_method, scope=item.id,
    )
    score_type = prediction.score_type or (
        ScoreType.MODEL_SCORE_UNCALIBRATED if prediction.status == PipelineStatus.COMPLETED
        else ScoreType.MOCK if prediction.status == PipelineStatus.MOCK else None
    )
    artifacts = prediction.metadata.get("artifacts", [])
    artifacts = [str(value)[:1_000_000] for value in artifacts[:3] if isinstance(value, str)] if isinstance(artifacts, list) else []
    model_predictions = prediction.metadata.get("model_predictions", [])
    model_predictions = model_predictions if isinstance(model_predictions, list) else []
    return MediaResult(
        id=item.id, src=item.src, type=item.type,
        deepfake_score=prediction.score if prediction.status == PipelineStatus.COMPLETED else None,
        score_type=score_type,
        classification=prediction.classification if prediction.status == PipelineStatus.COMPLETED else None,
        confidence=prediction.confidence if prediction.status == PipelineStatus.COMPLETED else None,
        status=prediction.status, model_version=model_version,
        model_predictions=model_predictions,
        face_bbox=prediction.metadata.get("face_bbox"),
        face_count=int(prediction.metadata.get("face_count", 1 if face_detected else 0) or 0),
        analysis_scope=prediction.metadata.get("analysis_scope"),
        face_findings=prediction.metadata.get("face_findings", []),
        grad_cam_regions=prediction.metadata.get("grad_cam_regions", []),
        grad_cam_available=bool(prediction.metadata.get("grad_cam_available", False)),
        grad_cam_signed=bool(prediction.metadata.get("grad_cam_signed", False)),
        grad_cam_target_class=prediction.metadata.get("grad_cam_target_class"),
        artifacts=artifacts, face_detected=face_detected, error=error, explanation=explanation,
        processing_time_ms=prediction.processing_time_ms if prediction.processing_time_ms is not None else round((time.perf_counter() - started) * 1000, 1),
    )


async def analyze_deepfake(request: DeepfakeRequest) -> DeepfakeResponse:
    started = time.perf_counter()
    maximum = min(10, get_settings().max_media_per_request)
    if len(request.media) > maximum:
        raise ValueError(f"At most {maximum} images may be submitted per scan.")
    if any(item.type != "image" for item in request.media):
        raise ValueError("Deepfake image pipeline accepts images only; use the video pipeline for video.")
    if not request.media:
        return DeepfakeResponse(success=False, status=PipelineStatus.NO_DATA, overall_score=None,
                                media_count=0, flagged_count=0, items=[], xai=XAIResult(factors=[]),
                                model_version="", error="No image was selected.",
                                explanation=ExplanationBundle(message="No media was available to explain."))
    results = await asyncio.gather(*(
        _analyze_single_media(item, request.detector_model) for item in request.media
    ))
    statuses = {result.status for result in results}
    if PipelineStatus.COMPLETED in statuses:
        status = PipelineStatus.COMPLETED if statuses == {PipelineStatus.COMPLETED} else PipelineStatus.PARTIAL
    elif PipelineStatus.PARTIAL in statuses:
        status = PipelineStatus.PARTIAL
    elif PipelineStatus.MOCK in statuses:
        status = PipelineStatus.MOCK
    elif PipelineStatus.MODEL_ERROR in statuses:
        status = PipelineStatus.MODEL_ERROR
    elif PipelineStatus.MODEL_NOT_CONFIGURED in statuses:
        status = PipelineStatus.MODEL_NOT_CONFIGURED
    else:
        status = PipelineStatus.NO_DATA
    valid = [result.deepfake_score for result in results if result.status == PipelineStatus.COMPLETED and result.deepfake_score is not None]
    # A top-level branch score is meaningful only when every submitted item
    # produced a real model result. Per-item completed results remain available.
    score = round(max(valid), 1) if valid and status == PipelineStatus.COMPLETED else None
    return DeepfakeResponse(
        success=status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK), status=status,
        classification=_classification_from_items(results) if score is not None else None,
        overall_score=score,
        score_type=(ScoreType.MODEL_SCORE_UNCALIBRATED if status == PipelineStatus.COMPLETED else ScoreType.MOCK if status == PipelineStatus.MOCK else None),
        media_count=len(results),
        flagged_count=sum(1 for result in results if _is_deepfake_label(result.classification)) if status == PipelineStatus.COMPLETED else None,
        items=results,
        xai=XAIResult(factors=_legacy_factors(aggregate_explanations([item.explanation for item in results]))),
        explanation=aggregate_explanations([item.explanation for item in results]),
        model_version=next((result.model_version for result in results if result.model_version), ""),
        processing_time_ms=round((time.perf_counter() - started) * 1000, 1),
        error="; ".join(dict.fromkeys(result.error for result in results if result.error)) or None,
    )


async def analyze_video_frames(request: VideoAnalysisRequest) -> DeepfakeResponse:
    """Validate a bounded segment and run its browser-captured frames through the image pipeline."""
    started = time.perf_counter()
    settings = get_settings()
    if len(request.frames) > min(10, settings.max_media_per_request):
        raise ValueError("Frame count exceeds the configured server limit.")
    if request.segment_end_seconds <= request.segment_start_seconds:
        raise ValueError("Segment end must follow segment start.")
    if request.segment_end_seconds > request.duration_seconds:
        raise ValueError("Selected segment exceeds the video duration.")
    if request.segment_end_seconds - request.segment_start_seconds > 120:
        raise ValueError("Video analysis segments cannot exceed 120 seconds.")
    timestamps = [frame.timestamp_seconds for frame in request.frames]
    if any(not request.segment_start_seconds <= point <= request.segment_end_seconds for point in timestamps):
        raise ValueError("A frame timestamp is outside the selected segment.")
    if timestamps != sorted(timestamps) or len(set(timestamps)) != len(timestamps):
        raise ValueError("Frame timestamps must be unique and increasing.")
    frame_request = DeepfakeRequest(url=request.url, detector_model=request.detector_model, media=[
        MediaItem(id=f"{request.id}_frame_{i + 1}", src=frame.data_url, type="image")
        for i, frame in enumerate(request.frames)
    ])
    frame_response = await analyze_deepfake(frame_request)
    completed = [item for item in frame_response.items if item.status == PipelineStatus.COMPLETED and item.deepfake_score is not None]
    score = round(sum(item.deepfake_score for item in completed) / len(completed), 1) if completed and frame_response.status == PipelineStatus.COMPLETED else None
    status = frame_response.status
    representative = next((item for item in completed if item.face_bbox), None)
    summary = MediaResult(
        id=request.id, src=request.src, type="video", deepfake_score=score,
        score_type=(ScoreType.MODEL_SCORE_UNCALIBRATED if status == PipelineStatus.COMPLETED else ScoreType.MOCK if status == PipelineStatus.MOCK else None),
        classification=_classification_from_items(completed, majority=True) if score is not None else None,
        confidence=None, status=status, model_version=frame_response.model_version,
        model_predictions=_aggregate_video_model_predictions(frame_response.items),
        face_bbox=representative.face_bbox if representative else None,
        face_count=max((item.face_count for item in completed), default=0),
        analysis_scope=next((item.analysis_scope for item in completed if item.analysis_scope), None),
        face_findings=[finding for item in completed for finding in item.face_findings],
        grad_cam_regions=[region for item in completed for region in item.grad_cam_regions],
        client_filter_stats=request.client_filter_stats,
        grad_cam_available=any(item.grad_cam_available for item in completed),
        grad_cam_signed=any(item.grad_cam_signed for item in completed),
        grad_cam_target_class=next((item.grad_cam_target_class for item in completed if item.grad_cam_target_class), None),
        artifacts=next((item.artifacts for item in completed if item.artifacts), []),
        face_detected=any(item.face_detected for item in completed),
        error=frame_response.error, analyzed_segment_start_seconds=request.segment_start_seconds,
        analyzed_segment_end_seconds=request.segment_end_seconds, analyzed_frame_count=len(request.frames),
        processing_time_ms=frame_response.processing_time_ms,
        explanation=frame_response.explanation,
        frame_findings=[FrameFinding(
            timestamp_seconds=frame.timestamp_seconds,
            status=item.status,
            score=item.deepfake_score if item.status == PipelineStatus.COMPLETED else None,
            classification=item.classification if item.status == PipelineStatus.COMPLETED else None,
            model_version=item.model_version,
            model_predictions=item.model_predictions,
            face_bbox=item.face_bbox,
            face_count=item.face_count,
            face_findings=item.face_findings,
            grad_cam_regions=item.grad_cam_regions,
            analysis_scope=item.analysis_scope,
            grad_cam_available=item.grad_cam_available,
            grad_cam_signed=item.grad_cam_signed,
            grad_cam_target_class=item.grad_cam_target_class,
            artifacts=item.artifacts,
            explanation=item.explanation,
        ) for frame, item in zip(request.frames, frame_response.items)],
    )
    return DeepfakeResponse(
        success=status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK), status=status,
        classification=summary.classification, confidence=None, overall_score=score,
        media_count=1,
        flagged_count=(1 if _is_deepfake_label(summary.classification) else 0) if status == PipelineStatus.COMPLETED else None,
        items=[summary], xai=frame_response.xai, explanation=frame_response.explanation, model_version=summary.model_version,
        processing_time_ms=round((time.perf_counter() - started) * 1000, 1), error=summary.error,
    )


def _legacy_factors(bundle: ExplanationBundle) -> list[XAIFactor]:
    factors = []
    for item in bundle.items:
        if item.contribution is None or abs(item.contribution) > 1:
            continue
        factors.append(XAIFactor(
            name=item.name, weight=abs(item.contribution),
            direction="negative" if item.contribution < 0 else "positive",
        ))
    return factors


def _aggregate_video_model_predictions(items: list[MediaResult]) -> list[ModelPrediction]:
    grouped: dict[str, list[ModelPrediction]] = {}
    for item in items:
        for prediction in item.model_predictions:
            grouped.setdefault(prediction.model_name, []).append(prediction)

    summaries: list[ModelPrediction] = []
    for model_name, predictions in grouped.items():
        valid = [item for item in predictions
                 if item.status == PipelineStatus.COMPLETED and item.score is not None]
        if len(predictions) == len(items) and len(valid) == len(items):
            scores = [item.score for item in valid if item.score is not None]
            labels = [item.classification for item in valid if item.classification]
            counts = {label: labels.count(label) for label in set(labels)}
            winners = [label for label, count in counts.items() if count == max(counts.values())] if counts else []
            summaries.append(ModelPrediction(
                model_name=model_name,
                status=PipelineStatus.COMPLETED,
                classification=winners[0] if len(winners) == 1 else None,
                score=round(sum(scores) / len(scores), 1),
                score_type=valid[0].score_type,
                model_version=valid[0].model_version,
                processing_time_ms=sum(item.processing_time_ms or 0 for item in valid),
            ))
        else:
            summaries.append(ModelPrediction(
                model_name=model_name,
                status=PipelineStatus.PARTIAL,
                model_version=predictions[0].model_version,
                error="This model did not return a completed score for every analyzed frame.",
            ))
    return summaries
