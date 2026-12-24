"""
Backend configuration for the browser extension
Đọc từ file .env hoặc biến môi trường
"""
from typing import Any

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    # ── Chế độ ──────────────────────────────────────────────
    demo_mode: bool = False

    # ── Model ───────────────────────────────────────────────
    model_weights_dir: Path = Path("./models/weights")
    active_model: str = "dinov2_frequency"
    deepfake_default_detector: str | None = None
    deepfake_threshold: float = 0.92
    deepfake_model_dir: Path = Path(__file__).resolve().parent.parent / "moduleDeepfake"
    phishing_model_dir: Path = Path(__file__).resolve().parent.parent / "modulePhishing"
    deepfake_model_version: str = "dinov2-vit-b14-frequency-hidf-gravex-segdeep-seed42"
    phishing_model_version: str = "phishing-unconfigured"
    deepfake_adapter: str = "services.model_adapters.dinov2:Dinov2Adapter"
    # Optional Deepfake model list. When present, each configured adapter is
    # run and reported separately; a mean score remains explicitly uncalibrated.
    deepfake_models: list[dict[str, Any]] = Field(default_factory=list)
    # Experimental detectors are exposed individually and loaded only when
    # selected, keeping large trial checkpoints out of the active memory set.
    deepfake_trial_models: list[dict[str, Any]] = Field(default_factory=list)
    mock_adapters: bool = False
    dinov2_checkpoint_path: Path = (
        Path(__file__).resolve().parent.parent / "moduleDeepfake" / "weights" / "dinov2_frequency_selected.keras"
    )

    # Provisional, transparent Phishing heuristics. These are independent from
    # model scores and must be calibrated against a validation dataset later.
    phishing_risk_medium: int = 20
    phishing_risk_high: int = 40
    phishing_risk_critical: int = 70
    phishing_url_feed_path: Path | None = None
    phishing_url_feed_max_age_hours: int = 36
    phishing_rule_points: dict[str, int] = {
        "public_url_feed_match": 100,
        "url_long": 2, "url_very_long": 5, "long_domain": 2, "high_digit_ratio": 3,
        "many_hyphens": 2, "special_characters": 2, "many_query_parameters": 2,
        "ip_address": 8, "at_symbol": 10,
        "many_subdomains": 3, "shortener": 2, "http_only": 1, "unicode_domain": 3,
        "typosquatting": 22, "homograph": 28, "brand_in_subdomain": 18, "brand_in_domain_label": 15,
        "keyword_login": 1, "keyword_verification": 2, "keyword_otp": 3,
        "keyword_banking_payment": 2, "keyword_urgency": 2, "keyword_prize": 2,
        "password_form": 2, "external_form": 5, "external_sensitive_form": 12,
        "external_password_form": 20,
        "cross_domain_refresh": 5, "brand_form_mismatch": 8,
    }

    # ── Server ──────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000
    allowed_origins: str = "*"

    # ── Giới hạn ────────────────────────────────────────────
    max_media_per_request: int = 10
    max_image_size_mb: int = 10
    request_timeout_seconds: int = 30

    # ── Backbone sizes (phải khớp với notebook) ─────────────
    backbone_sizes: dict = {
        "xception": 299,
        "xception_frequency_v2": 380,
        "xception_frequency_v2_deepfakefusion": 380,
        "dinov2_frequency": 380,
        "resnet50": 224,
        "efficientnet_b4": 380,
        "mobilenetv3_large": 224,
    }

    # ── Crop size gốc của face crops trong notebook ──────────
    crop_size: int = 380

    @model_validator(mode="after")
    def resolve_module_directories(self):
        for name in ("deepfake_model_dir", "phishing_model_dir"):
            value = getattr(self, name)
            if value.is_absolute():
                continue
            candidates = (Path.cwd() / value, Path(__file__).resolve().parent / value,
                          Path(__file__).resolve().parent.parent / value)
            resolved = next((candidate.resolve() for candidate in candidates if candidate.is_dir()), candidates[1].resolve())
            setattr(self, name, resolved)
        if not self.dinov2_checkpoint_path.is_absolute():
            candidates = (
                Path.cwd() / self.dinov2_checkpoint_path,
                self.deepfake_model_dir / self.dinov2_checkpoint_path,
                Path(__file__).resolve().parent / self.dinov2_checkpoint_path,
            )
            self.dinov2_checkpoint_path = next(
                (candidate.resolve() for candidate in candidates if candidate.is_file()),
                candidates[1].resolve(),
            )
        return self

    @model_validator(mode="after")
    def validate_phishing_heuristic_config(self):
        thresholds = (self.phishing_risk_medium, self.phishing_risk_high, self.phishing_risk_critical)
        if any(value < 1 or value > 100 for value in thresholds) or tuple(sorted(thresholds)) != thresholds:
            raise ValueError("Phishing risk thresholds must be ordered and within 1..100.")
        if any(not isinstance(value, int) or value < 0 or value > 100 for value in self.phishing_rule_points.values()):
            raise ValueError("Phishing rule points must be integers within 0..100.")
        if not 1 <= self.phishing_url_feed_max_age_hours <= 168:
            raise ValueError("Phishing URL feed age must be between 1 and 168 hours.")
        return self

    @property
    def public_phishing_feed_path(self) -> Path:
        if self.phishing_url_feed_path is None:
            return self.phishing_model_dir / "data" / "openphish_community.txt"
        if self.phishing_url_feed_path.is_absolute():
            return self.phishing_url_feed_path
        return (self.phishing_model_dir / self.phishing_url_feed_path).resolve()

    @property
    def weights_path(self) -> Path | None:
        """Tìm file weights của active model."""
        return self.weights_path_for_model(self.active_model)

    def weights_path_for_model(self, model_name: str) -> Path | None:
        """Find the model-specific weights file in preferred and legacy folders."""
        candidates = [
            self.deepfake_model_dir / "weights" / f"{model_name}_selected.weights.h5",
            self.deepfake_model_dir / "weights" / f"{model_name}.weights.h5",
            self.model_weights_dir / f"{model_name}_selected.weights.h5",
            self.model_weights_dir / f"{model_name}.weights.h5",
        ]
        for path in candidates:
            if path.is_file():
                return path
        return None

    def onnx_model_path_for_model(self, model_name: str) -> Path | None:
        """Find the standalone ONNX artifact used for server inference."""
        candidates = [
            self.deepfake_model_dir / "weights" / f"{model_name}_selected.onnx",
            self.deepfake_model_dir / "weights" / f"{model_name}.onnx",
            self.model_weights_dir / f"{model_name}_selected.onnx",
            self.model_weights_dir / f"{model_name}.onnx",
        ]
        return next((path for path in candidates if path.is_file()), None)

    @property
    def onnx_model_path(self) -> Path | None:
        return self.onnx_model_path_for_model(self.active_model)

    @property
    def deepfake_weights_path(self) -> Path | None:
        return self.weights_path

    @property
    def model_input_size(self) -> int:
        return self.backbone_sizes.get(self.active_model, 299)

    def model_input_size_for_model(self, model_name: str) -> int:
        return self.backbone_sizes.get(model_name, 299)

    @property
    def cors_origins(self) -> list[str]:
        if self.allowed_origins == "*":
            return ["*"]
        return [o.strip() for o in self.allowed_origins.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()
