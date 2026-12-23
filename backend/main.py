"""
FastAPI backend for the browser extension
Entry point: uvicorn main:app --reload
"""
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ai_web_extension")

# ── Config ────────────────────────────────────────────────────
from config import get_settings
settings = get_settings()


# ── Lifespan (startup / shutdown) ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 55)
    logger.info("  AI Web Analysis Backend — Starting")
    logger.info(f"  Mock adapters: {settings.mock_adapters}")
    if settings.demo_mode:
        logger.warning("  Legacy DEMO_MODE is ignored; set MOCK_ADAPTERS=true only for labeled integration simulations.")
    if settings.deepfake_models:
        logger.info("  Deepfake models: %s", [item.get("name", "unnamed") for item in settings.deepfake_models])
    elif settings.deepfake_trial_models:
        logger.info("  Deepfake trial models: %s", [item.get("name", "unnamed") for item in settings.deepfake_trial_models])
        logger.info("  Default detector: %s", settings.deepfake_default_detector)
    else:
        logger.info(f"  Active model: {settings.active_model}")
    logger.info(f"  Weights dir : {settings.model_weights_dir}")

    from services.model_adapters.registry import (
        get_configured_deepfake_detector_names, get_deepfake_adapter, get_phishing_adapter,
    )
    deepfake_start_adapter = (
        get_deepfake_adapter(settings.deepfake_default_detector)
        if settings.deepfake_trial_models and settings.deepfake_default_detector
        else get_deepfake_adapter()
    )
    for name, adapter in (("deepfake", deepfake_start_adapter), ("phishing", get_phishing_adapter())):
        info = adapter.validate_model()
        logger.info("  %s adapter: configured=%s loaded=%s version=%s", name, info.configured, info.loaded, info.version)
        if not info.loaded:
            logger.warning("  %s status: MODEL_NOT_CONFIGURED (%s)", name, info.error)

    logger.info("=" * 55)
    yield
    logger.info("[AI Web] Shutting down...")


# ── FastAPI App ───────────────────────────────────────────────
app = FastAPI(
    title="AI Web Analysis Backend",
    description=(
        "Backend API cho tiện ích trình duyệt phân tích nội dung web.\n\n"
        "Phát hiện **Deepfake** (hình ảnh/video bị làm giả) và **Phishing/Scam** (trang web lừa đảo)."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS Middleware ───────────────────────────────────────────
# Chrome Extension cần được phép gọi từ chrome-extension://
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# ── Request timing middleware ─────────────────────────────────
@app.middleware("http")
async def add_process_time(request: Request, call_next):
    t0 = time.time()
    response = await call_next(request)
    elapsed = round((time.time() - t0) * 1000, 1)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    return response


# ── Global exception handler ──────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": str(exc)},
    )


# ── Health check ──────────────────────────────────────────────
@app.get("/health", tags=["system"])
async def health():
    """
    Kiểm tra trạng thái backend.
    Extension gọi endpoint này để hiển thị trạng thái kết nối.
    """
    from services.model_adapters.registry import (
        get_configured_deepfake_detector_names, get_deepfake_adapter, get_phishing_adapter,
    )
    phishing_info = get_phishing_adapter().get_model_info()
    detector_names = get_configured_deepfake_detector_names()
    default_detector = settings.deepfake_default_detector
    if default_detector not in detector_names:
        default_detector = settings.active_model if settings.active_model in detector_names else detector_names[0]
    deepfake_info = get_deepfake_adapter(default_detector).get_model_info()
    model_loaded = deepfake_info.loaded
    deepfake_public_info = deepfake_info.model_dump()
    for detail in deepfake_public_info.get("model_details", []):
        if isinstance(detail, dict) and detail.get("artifact"):
            detail["artifact"] = Path(str(detail["artifact"])).name
    artifact_name = None
    if deepfake_info.model_details and not settings.deepfake_models:
        artifact = deepfake_info.model_details[0].get("artifact")
        artifact_name = Path(str(artifact)).name if artifact else None

    return {
        "status": "ok",
        "version": "1.0.0",
        "demo_mode": settings.mock_adapters,
        "legacy_demo_mode_ignored": settings.demo_mode,
        "mock_adapters": settings.mock_adapters,
        "model": {
            "active": "ensemble" if settings.deepfake_models else default_detector,
            "configured_models": detector_names,
            "default_detector": default_detector,
            "loaded": model_loaded,
            "version": deepfake_info.version,
            "weights_found": model_loaded,
            "artifact_name": artifact_name,
        },
        "modules": {
            "deepfake": deepfake_public_info,
            "phishing": phishing_info.model_dump(),
        },
    }


@app.get("/", tags=["system"])
async def root():
    return {
        "message": "AI Web Analysis Backend is running",
        "docs": "/docs",
        "health": "/health",
    }


# ── Routers ───────────────────────────────────────────────────
from routers import deepfake, phishing, fusion

app.include_router(deepfake.router)
app.include_router(phishing.router)
app.include_router(fusion.router)


# ── Run trực tiếp ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level="info",
    )
