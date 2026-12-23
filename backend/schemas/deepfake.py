"""
Pydantic schemas for the Deepfake module
"""
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing import Literal, Optional
from schemas.model import ModelPrediction, PipelineStatus, ScoreType
from schemas.explanations import ExplanationBundle


# ── Request ─────────────────────────────────────────────────
class MediaItem(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    src: str = Field(min_length=1, max_length=2_100_000)
    analysis_data_url: Optional[str] = Field(default=None, min_length=32, max_length=2_100_000)
    type: Literal["image", "video", "video_embed"]
    width: Optional[int] = None
    height: Optional[int] = None

    @field_validator("src")
    @classmethod
    def bound_source(cls, value: str) -> str:
        if not value.startswith("data:") and len(value) > 4096:
            raise ValueError("Media URL exceeds 4096 characters.")
        return value

    @field_validator("analysis_data_url")
    @classmethod
    def validate_analysis_data_url(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and (not value.startswith("data:image/") or ";base64," not in value):
            raise ValueError("analysis_data_url must be a base64-encoded image data URL.")
        return value


class DeepfakeRequest(BaseModel):
    url: str          # URL trang web đang xét
    media: list[MediaItem] = Field(default_factory=list, max_length=10)
    detector_model: Optional[str] = Field(default=None, min_length=1, max_length=120)


class VideoFrameRequest(BaseModel):
    timestamp_seconds: float = Field(ge=0)
    data_url: str = Field(min_length=32, max_length=2_100_000)


class VideoAnalysisRequest(BaseModel):
    url: str
    id: str
    src: str
    session_id: str = Field(min_length=16, max_length=64)
    duration_seconds: float = Field(gt=0)
    segment_start_seconds: float = Field(ge=0)
    segment_end_seconds: float = Field(gt=0)
    frames: list[VideoFrameRequest] = Field(min_length=3, max_length=10)
    client_filter_stats: dict = Field(default_factory=dict)
    detector_model: Optional[str] = Field(default=None, min_length=1, max_length=120)


class ScanSessionRequest(BaseModel):
    mode: Literal["image", "video"]


# ── Response ────────────────────────────────────────────────
class XAIFactor(BaseModel):
    name: str
    weight: float     # 0.0 – 1.0
    direction: str    # "positive" (tăng risk) | "negative" (giảm risk)


class XAIResult(BaseModel):
    factors: list[XAIFactor]


class FaceFinding(BaseModel):
    """Model result and explanation artifact for one detected face."""

    face_index: int = Field(ge=1)
    face_bbox: list[int] = Field(min_length=4, max_length=4)
    deepfake_score: Optional[float] = Field(default=None, ge=0, le=100)
    classification: Optional[str] = None
    score_scope: Optional[Literal["face", "whole_image"]] = None
    inference_ms: Optional[float] = Field(default=None, ge=0)
    artifacts: list[str] = Field(default_factory=list)
    grad_cam_available: bool = False
    grad_cam_signed: bool = False
    grad_cam_target_class: Optional[str] = None


class GradCamRegion(BaseModel):
    """Grad-CAM artifact associated with one detected face."""

    face_index: int = Field(ge=1)
    face_bbox: list[int] = Field(min_length=4, max_length=4)
    artifact: str = Field(min_length=1, max_length=1_000_000)


class FrameFinding(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    timestamp_seconds: float = Field(ge=0)
    status: PipelineStatus
    score: Optional[float] = Field(default=None, ge=0, le=100)
    classification: Optional[str] = None
    model_version: str = ""
    model_predictions: list[ModelPrediction] = Field(default_factory=list)
    face_bbox: Optional[list[int]] = None
    face_count: int = Field(default=0, ge=0)
    face_findings: list[FaceFinding] = Field(default_factory=list)
    grad_cam_regions: list[GradCamRegion] = Field(default_factory=list)
    analysis_scope: Optional[str] = None
    grad_cam_available: bool = False
    grad_cam_signed: bool = False
    grad_cam_target_class: Optional[str] = None
    artifacts: list[str] = Field(default_factory=list)
    explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)


class MediaResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    id: str
    src: str
    type: str
    deepfake_score: Optional[float] = Field(default=None, ge=0, le=100)  # absent until inference is available
    score_type: Optional[ScoreType] = None
    classification: Optional[str] = None
    status: PipelineStatus = PipelineStatus.COMPLETED
    confidence: Optional[float] = Field(default=None, ge=0, le=100)  # Supplied only when the model returns a real confidence value
    model_version: str
    model_predictions: list[ModelPrediction] = Field(default_factory=list)
    face_bbox: Optional[list[int]] = None
    face_count: int = Field(default=0, ge=0)
    analysis_scope: Optional[str] = None
    face_findings: list[FaceFinding] = Field(default_factory=list)
    grad_cam_regions: list[GradCamRegion] = Field(default_factory=list)
    client_filter_stats: Optional[dict] = None
    grad_cam_available: bool = False
    grad_cam_signed: bool = False
    grad_cam_target_class: Optional[str] = None
    artifacts: list[str] = Field(default_factory=list)
    face_detected: bool = True
    error: Optional[str] = None
    explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)
    frame_findings: list[FrameFinding] = Field(default_factory=list)
    analyzed_segment_start_seconds: Optional[float] = None
    analyzed_segment_end_seconds: Optional[float] = None
    analyzed_frame_count: Optional[int] = None
    processing_time_ms: Optional[float] = None


class DeepfakeResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    success: bool
    status: PipelineStatus = PipelineStatus.COMPLETED
    classification: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0, le=100)
    overall_score: Optional[float] = Field(default=None, ge=0, le=100)  # null when a model is unavailable
    score_type: Optional[ScoreType] = None
    media_count: int
    flagged_count: Optional[int] = None  # null when inference is unavailable
    items: list[MediaResult]
    xai: XAIResult
    explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)
    model_version: str
    processing_time_ms: Optional[float] = None
    error: Optional[str] = None

    @model_validator(mode="after")
    def prevent_non_model_top_level_scores(self):
        if self.status != PipelineStatus.COMPLETED and self.overall_score is not None:
            raise ValueError("A top-level Deepfake model score requires a COMPLETED model result.")
        return self
