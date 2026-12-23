"""Run a backend video API smoke test for the three local Deepfake detectors.

The harness decodes ten midpoint frames with OpenCV, applies the extension's
1280x720 size limit and JPEG quality, then mirrors YuNet filtering in Python.
It does not capture frames through Brave's HTMLVideoElement and Canvas path, so
its numeric scores are not a browser-pipeline parity test. Example from backend::

    python scripts/test_three_deepfake_detectors.py C:/path/fake.mp4 C:/path/other.mp4
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import requests


MODELS = [
    "dfds_efficientnet_b2",
    "gend_dinov3_l",
    "detectra_v3_full_image_ai",
]
MAX_WIDTH = 1280
MAX_HEIGHT = 720
FRAME_COUNT = 10
YUNET_THRESHOLD = 0.60
YUNET_STRIDES = (8, 16, 32)


def make_yunet_session(model_path: Path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])


def has_face_yunet(image_rgb: np.ndarray, session) -> int:
    """Mirror the popup YuNet score, box decode, and NMS checks."""
    src_height, src_width = image_rgb.shape[:2]
    scale = min(1.0, 320.0 / max(src_width, src_height))
    width = max(32, math.ceil(src_width * scale / 32) * 32)
    height = max(32, math.ceil(src_height * scale / 32) * 32)
    ys = np.minimum(src_height - 1, np.floor(np.arange(height) / scale).astype(np.int32))
    xs = np.minimum(src_width - 1, np.floor(np.arange(width) / scale).astype(np.int32))
    sampled = image_rgb[ys[:, None], xs[None, :], :]
    tensor = np.ascontiguousarray(sampled[:, :, ::-1].transpose(2, 0, 1)[None, ...], dtype=np.float32)
    names = [output.name for output in session.get_outputs()]
    output_values = session.run(names, {"input": tensor})
    outputs = dict(zip(names, output_values))
    proposals: list[tuple[float, float, float, float, float]] = []
    for stride in YUNET_STRIDES:
        feature_width = width // stride
        cls = np.asarray(outputs[f"cls_{stride}"]).reshape(-1)
        obj = np.asarray(outputs[f"obj_{stride}"]).reshape(-1)
        boxes = np.asarray(outputs[f"bbox_{stride}"]).reshape(-1, 4)
        for index, (class_value, object_value) in enumerate(zip(cls, obj)):
            score = math.sqrt(max(0.0, min(1.0, float(class_value))) * max(0.0, min(1.0, float(object_value))))
            if score < YUNET_THRESHOLD:
                continue
            row, col = divmod(index, feature_width)
            dx, dy, dw, dh = map(float, boxes[index])
            center_x = (col + dx) * stride
            center_y = (row + dy) * stride
            box_w = math.exp(max(-10.0, min(10.0, dw))) * stride
            box_h = math.exp(max(-10.0, min(10.0, dh))) * stride
            proposals.append(((center_x - box_w / 2) / scale,
                              (center_y - box_h / 2) / scale,
                              box_w / scale, box_h / scale, score))
    proposals.sort(key=lambda item: item[4], reverse=True)
    kept: list[tuple[float, float, float, float, float]] = []
    for candidate in proposals[:5000]:
        x, y, box_w, box_h, _ = candidate
        overlaps = False
        for other in kept:
            ox, oy, ow, oh, _ = other
            left, top = max(x, ox), max(y, oy)
            right, bottom = min(x + box_w, ox + ow), min(y + box_h, oy + oh)
            intersection = max(0.0, right - left) * max(0.0, bottom - top)
            union = box_w * box_h + ow * oh - intersection
            if union > 0 and intersection / union > 0.30:
                overlaps = True
                break
        if not overlaps:
            kept.append(candidate)
        if len(kept) >= 50:
            break
    return len(kept)


def prepare_video(path: Path, yunet) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or total <= 0:
        capture.release()
        raise RuntimeError(f"Invalid video metadata for {path}")
    duration = total / fps
    frames: list[dict[str, Any]] = []
    sampled = 0
    rejected = 0
    for index in range(FRAME_COUNT):
        timestamp = duration * ((index + 0.5) / FRAME_COUNT)
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        success, bgr = capture.read()
        if not success:
            capture.release()
            raise RuntimeError(f"Could not read frame {index + 1}/10 from {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        scale = min(1.0, MAX_WIDTH / rgb.shape[1], MAX_HEIGHT / rgb.shape[0])
        width = max(1, round(rgb.shape[1] * scale))
        height = max(1, round(rgb.shape[0] * scale))
        if (height, width) != rgb.shape[:2]:
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            capture.release()
            raise RuntimeError(f"Could not encode frame {index + 1}/10 from {path}")
        browser_decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        browser_decoded = cv2.cvtColor(browser_decoded, cv2.COLOR_BGR2RGB)
        sampled += 1
        face_count = has_face_yunet(browser_decoded, yunet)
        if face_count <= 0:
            rejected += 1
            continue
        frames.append({
            "timestamp_seconds": round(timestamp, 4),
            "data_url": "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii"),
            "yunet_face_count": face_count,
        })
    capture.release()
    if len(frames) < 3:
        raise RuntimeError(f"YuNet kept only {len(frames)}/10 frames from {path.name}. At least 3 are required.")
    return {
        "path": str(path.resolve()), "duration_seconds": duration,
        "fps": fps, "source_resolution": [source_width, source_height],
        "sampled_frames": sampled, "kept_frames": len(frames), "rejected_frames": rejected,
    }, frames


def summarize_model_response(model: str, video_info: dict[str, Any], response: dict[str, Any], elapsed: float) -> dict[str, Any]:
    item = (response.get("items") or [{}])[0]
    frame_findings = item.get("frame_findings") or []
    face_rows = [face for frame in frame_findings for face in (frame.get("face_findings") or [])]
    inference_times = [float(face["inference_ms"]) for face in face_rows if face.get("inference_ms") is not None]
    return {
        "model": model,
        "video": Path(video_info["path"]).name,
        "duration_seconds": round(float(video_info["duration_seconds"]), 3),
        "status": item.get("status"),
        "classification": item.get("classification"),
        "score": item.get("deepfake_score"),
        "score_type": item.get("score_type"),
        "sampled_frames": video_info["sampled_frames"],
        "kept_frames": video_info["kept_frames"],
        "rejected_frames": video_info["rejected_frames"],
        "face_count_per_frame": [frame.get("face_count", 0) for frame in frame_findings],
        "frame_scores": [frame.get("score") for frame in frame_findings],
        "frame_classes": [frame.get("classification") for frame in frame_findings],
        "grad_cam_frames": sum(
            bool(frame.get("grad_cam_available") or frame.get("artifacts")
                 or any(face.get("grad_cam_available") or face.get("artifacts")
                        for face in (frame.get("face_findings") or [])))
            for frame in frame_findings
        ),
        "analysis_scope": item.get("analysis_scope"),
        "face_inference_mean_ms": round(sum(inference_times) / len(inference_times), 2) if inference_times else None,
        "api_elapsed_seconds": round(elapsed, 3),
        "error": item.get("error") or response.get("error"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--api", default="http://127.0.0.1:8766")
    parser.add_argument("--output", type=Path, default=Path("reports/deepfake-three-model-demo.json"))
    parser.add_argument("--yunet", type=Path, default=Path("../extension/vendor/face_detection_yunet_2026may.onnx"))
    args = parser.parse_args()
    videos = [path.resolve() for path in args.videos]
    missing = [str(path) for path in videos if not path.is_file()]
    if missing:
        raise SystemExit("Missing video file(s): " + ", ".join(missing))
    yunet_path = args.yunet if args.yunet.is_absolute() else (Path.cwd() / args.yunet).resolve()
    if not yunet_path.is_file():
        raise SystemExit(f"YuNet model is missing: {yunet_path}")
    yunet = make_yunet_session(yunet_path)
    prepared = {path: prepare_video(path, yunet) for path in videos}
    results: list[dict[str, Any]] = []
    with requests.Session() as client:
        health = client.get(args.api.rstrip("/") + "/health", timeout=30)
        health.raise_for_status()
        configured = health.json().get("model", {}).get("configured_models", [])
        not_found = [name for name in MODELS if name not in configured]
        if not_found:
            raise SystemExit(f"API does not expose selectors {not_found}. Configured: {configured}")
        for model in MODELS:
            for path in videos:
                video_info, frames = prepared[path]
                created = client.post(args.api.rstrip("/") + "/api/v1/deepfake/session", json={"mode": "video"}, timeout=30)
                created.raise_for_status()
                session_id = created.json()["session_id"]
                payload = {
                    "url": "https://local-video-demo.invalid/",
                    "id": path.name,
                    "src": path.as_uri(),
                    "duration_seconds": video_info["duration_seconds"],
                    "segment_start_seconds": 0,
                    "segment_end_seconds": video_info["duration_seconds"],
                    "frames": [{"timestamp_seconds": row["timestamp_seconds"], "data_url": row["data_url"]} for row in frames],
                    "client_filter_stats": {
                        "model": "YuNet 2026may · ONNX Runtime Web WASM (mirrored locally)",
                        "sampled_frames": video_info["sampled_frames"],
                        "candidate_frames": video_info["kept_frames"],
                        "rejected_frames": video_info["rejected_frames"],
                    },
                    "detector_model": model,
                    "session_id": session_id,
                }
                print(f"Testing {model} on {path.name} ({len(frames)}/10 YuNet frames)", flush=True)
                started = time.perf_counter()
                try:
                    r = client.post(args.api.rstrip("/") + "/api/v1/deepfake/video/analyze", json=payload, timeout=1800)
                    r.raise_for_status()
                    response = r.json()
                finally:
                    try:
                        client.delete(args.api.rstrip("/") + f"/api/v1/deepfake/session/{session_id}", timeout=30)
                    except requests.RequestException:
                        pass
                row = summarize_model_response(model, video_info, response, time.perf_counter() - started)
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    output = args.output if args.output.is_absolute() else (Path.cwd() / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "protocol": "backend API smoke test; OpenCV midpoint decode; 1280x720 limit; JPEG quality 0.82; Python-mirrored YuNet filter",
        "browser_capture_used": False,
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_output = output.with_suffix(".csv")
    with csv_output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows({**row, "frame_scores": json.dumps(row["frame_scores"]), "frame_classes": json.dumps(row["frame_classes"]), "face_count_per_frame": json.dumps(row["face_count_per_frame"])} for row in results)
    print(f"Saved {output}")
    print(f"Saved {csv_output}")


if __name__ == "__main__":
    main()
