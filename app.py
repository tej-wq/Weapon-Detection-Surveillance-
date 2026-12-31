"""FastAPI application for the AI-powered object detection dashboard."""

import base64
import binascii
import asyncio
import hmac
import io
import logging
import math
import os
import signal
import smtplib
import ssl
import sqlite3
import threading
import tempfile
import time
import uuid
import datetime
import shutil
import psutil
from contextlib import asynccontextmanager
from email.message import EmailMessage
from email.utils import parseaddr
from pathlib import Path
from typing import Any, Dict, Generator, List, Literal, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.requests import Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT_DIR / ".ultralytics"))
load_dotenv(ROOT_DIR / ".env")
os.chdir(ROOT_DIR)

import database
from utils.cnn_module import run_cnn_pipeline
from utils.dataset_manager import (
    export_quality_report_and_review,
    inspect_dataset,
    inspect_sample_annotations,
    list_dataset_configs,
)
from utils.detector import (
    _draw_boxes,
    _heatmap_b64,
    _infer,
    _load,
    detect as ensemble_detect,
)
from utils.evaluator import (
    evaluate_model_on_dataset,
    get_evaluation_artifacts,
    get_evaluation_metrics,
    run_benchmark_comparison,
)
from utils.models_engine import (
    DEFAULT_MODEL_KEY,
    _bbox_iou,
    _get_or_load,
    _weight_path_for_key,
    available_models as engine_available_models,
    discover_weapon_checkpoints,
    get_model_status,
    infer_bgr_detections,
    reload_models,
    run_inference,
)
from utils.report_generator import (
    REPORTS_DIR,
    export_history_to_csv,
    generate_comparison_report_pdf,
    generate_evaluation_report_pdf,
    generate_history_report_pdf,
    generate_individual_pdf,
    generate_session_report_pdf,
    get_all_reports,
)
from utils.trainer import training_manager
from utils.video_processor import OUTPUTS_DIR, process_video_file

database.init_db()


def _storage_directory(environment_name: str, default: str) -> Path:
    directory = Path(os.getenv(environment_name, default))
    return directory if directory.is_absolute() else ROOT_DIR / directory


UPLOADS_DIR = _storage_directory("UPLOAD_DIR", "uploads")
PROCESSED_IMAGES_DIR = _storage_directory("PROCESSED_IMAGES_DIR", "processed_images")
RUNS_DIR = ROOT_DIR / "runs"
UPLOADS_DIR.mkdir(exist_ok=True)
PROCESSED_IMAGES_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)

_initial_settings = database.get_app_settings()
_saved_ckpt = str(_initial_settings.get("active_checkpoint") or "").strip()
if _saved_ckpt and not os.getenv("WEAPON_MODEL_PATH"):
    _ckpt_cand = (ROOT_DIR / _saved_ckpt).resolve()
    if _ckpt_cand.is_file() and _ckpt_cand.is_relative_to(ROOT_DIR.resolve()):
        os.environ["WEAPON_MODEL_PATH"] = str(_ckpt_cand)
ALERT_COOLDOWN_SECONDS = float(os.getenv("ALERT_COOLDOWN_SECONDS", "12.0"))
WEAPON_CONFIRM_FRAMES = max(
    1,
    int(os.getenv("WEAPON_CONFIRM_FRAMES", str(_initial_settings.get("frame_verification_threshold", 3)))),
)
IOU_THRESHOLD = min(
    0.90,
    max(0.10, float(os.getenv("IOU_THRESHOLD", str(_initial_settings.get("iou_threshold", 0.45))))),
)
WEAPON_HIGH_CONF_INSTANT = float(os.getenv("WEAPON_HIGH_CONF_INSTANT", "0.85"))
WEAPON_TEMPORAL_WINDOW_SEC = float(os.getenv("WEAPON_TEMPORAL_WINDOW_SEC", "6.0"))
_alert_cooldowns: Dict[str, float] = {}
_temporal_weapon_tracker: Dict[str, Dict[str, Any]] = {}

monitoring_state: Dict[str, Any] = {
    "active": False,
    "paused": False,
    "session_id": None,
    "session_code": None,
    "start_time": None,
    "camera_source": "Webcam 0",
    "last_capture_time": None,
    "last_detection_time": None,
    "last_incident_time": None,
    "frames_analyzed": 0,
    "incidents_count": 0,
    "last_error": None,
    "camera_connected": False,
    "started_monotonic": None,
    "model": DEFAULT_MODEL_KEY,
    "confidence": 0.35,
    "last_inference_ms": 0.0,
    "last_fps": 0.0,
}
monitoring_lock = threading.RLock()

tags_metadata = [
    {"name": "Core & Health", "description": "System health probes, root dashboard, and baseline telemetry."},
    {"name": "Object Detection", "description": "Single-image, batch inference, video processing, and CNN feature decomposition."},
    {"name": "Detection Summary", "description": "Structured object-level summaries with bounding boxes, confidence, and safety statuses."},
    {"name": "Live Camera & Monitoring", "description": "Live hardware camera capture, browser webcam streams, and monitoring lifecycle controls."},
    {"name": "Security Alert Management", "description": "Human-verified incident alert workflows, lifecycle transitions, and notification dispatch."},
    {"name": "System Diagnostics & Telemetry", "description": "Real hardware utilization, camera resource release, and safe administrative shutdown."},
    {"name": "Models & Benchmarks", "description": "Model availability queries, architecture specs, and empirical CPU latency benchmarks."},
    {"name": "Dataset & Training", "description": "Dataset split audit, configuration inspection, and threaded training manager."},
    {"name": "History & Reports", "description": "Historical detection inspection, SQLite record deletion, and PDF/CSV report exports."},
]

@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    if monitoring_state["active"]:
        await stop_monitoring()


app = FastAPI(
    title="Real-Time Weapon Detection Surveillance System",
    description="Full-stack AI Computer Vision platform powered by YOLOv8, CNN feature maps, and surveillance alerts.",
    version="3.0",
    openapi_tags=tags_metadata,
    lifespan=lifespan,
)
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000,http://localhost:8001,http://127.0.0.1:8001",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory=str(ROOT_DIR / "templates"))
app.mount(
    "/processed_videos",
    StaticFiles(directory=str(OUTPUTS_DIR), check_dir=True),
    name="processed_videos",
)
app.mount(
    "/processed_images",
    StaticFiles(directory=str(PROCESSED_IMAGES_DIR), check_dir=True),
    name="processed_images",
)
app.mount(
    "/runs",
    StaticFiles(directory=str(RUNS_DIR), check_dir=True),
    name="runs",
)


@app.get("/", response_class=HTMLResponse, tags=["Core & Health"])
async def home(request: Request):
    html = templates.env.get_template("index.html").render(
        request=request,
        models=available_models(),
    )
    return HTMLResponse(html)


@app.get("/health", tags=["Core & Health"])
async def health():
    return {
        "status": "ok",
        "service": "AI-Powered Object Detection System",
        "version": app.version,
        "models": available_models(),
    }


def available_models() -> Dict[str, bool]:
    return engine_available_models()


@app.get("/models", tags=["Models & Benchmarks"])
async def models():
    return {
        "default_model": DEFAULT_MODEL_KEY,
        "checkpoints": discover_weapon_checkpoints(),
        "models": get_model_status(),
    }


@app.get("/model/info", tags=["Models & Benchmarks"])
async def model_info():
    custom_path, path_err = _weight_path_for_key("custom")
    info = available_models()
    info.update({
        "default_model": DEFAULT_MODEL_KEY,
        "custom_model_path": str(custom_path) if custom_path else None,
        "custom_model_error": path_err,
        "checkpoints": discover_weapon_checkpoints(),
    })
    return info


@app.post("/models/reload", tags=["Models & Benchmarks"])
async def reload_loaded_models():
    """Reload model cache from disk and return actual weight validation status."""
    reload_models()
    return {
        "success": True,
        "models": get_model_status(),
        "available": available_models(),
    }


@app.post("/models/select", tags=["Models & Benchmarks"])
async def select_active_model(
    model: str = Form(DEFAULT_MODEL_KEY),
    checkpoint_path: Optional[str] = Form(None),
):
    """Validate, load, and persist the active YOLO model key or custom checkpoint."""
    selected = _validate_model(model)
    updates: Dict[str, Any] = {"active_model": selected}
    if checkpoint_path and checkpoint_path.strip():
        cand = Path(checkpoint_path.strip())
        if not cand.is_absolute():
            cand = ROOT_DIR / cand
        resolved_ckpt = cand.resolve()
        if not resolved_ckpt.is_relative_to(ROOT_DIR.resolve()) or not resolved_ckpt.is_file():
            raise HTTPException(status_code=404, detail=f"Checkpoint not found: {checkpoint_path}")
        os.environ["WEAPON_MODEL_PATH"] = str(resolved_ckpt)
        reload_models()
        updates["active_checkpoint"] = str(resolved_ckpt.relative_to(ROOT_DIR.resolve())).replace("\\", "/")

    if selected != "ensemble":
        weight_path, path_err = _weight_path_for_key(selected)
        if path_err:
            raise HTTPException(status_code=503, detail=path_err)
        loaded = _get_or_load(selected)
        if loaded is None:
            raise HTTPException(
                status_code=503,
                detail=f"Failed to load model '{selected}' from '{weight_path}'.",
            )
    saved = database.save_app_settings(updates)
    return {
        "success": True,
        "active_model": selected,
        "settings": saved,
        "models": get_model_status(),
    }


def _validate_model(model: str) -> str:
    norm = (model or DEFAULT_MODEL_KEY).strip().lower()
    if norm not in {"yolov8", "yolo11", "custom", "ensemble"}:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model}")
    if norm == "ensemble" and not available_models()["ensemble"]:
        raise HTTPException(status_code=503, detail="Ensemble requires trained custom weights or both YOLOv8 and YOLO11 weights.")
    return norm


def _persist_detection_with_path(
    filename: str,
    model_name: str,
    result: Dict[str, Any],
    media_type: str = "image",
    camera_source: str = "Upload / File",
) -> tuple[int, Optional[str]]:
    detections = result.get("detections", [])
    avg_confidence = (
        sum(float(d.get("confidence", 0)) for d in detections) / len(detections)
        if detections
        else 0.0
    )
    image_data = result.get("annotated_image_base64", "") or result.get("annotated_image", "")
    image_path = None
    if image_data.startswith("data:image/") and "," in image_data:
        image_path = PROCESSED_IMAGES_DIR / f"{uuid.uuid4().hex}.jpg"
        image_path.write_bytes(base64.b64decode(image_data.split(",", 1)[1], validate=True))
    weapon_flag = bool(result.get("weapon_detected")) or any(
        d.get("is_weapon") for d in detections
    )
    alert_status = "WEAPON_DETECTED" if weapon_flag else "SAFE"
    try:
        detection_id = database.insert_detection_record(
            filename=filename,
            model_name=model_name,
            model_version=result.get("model_version", model_name),
            total_objects=len(detections),
            detected_classes=[d.get("class_name", "unknown") for d in detections],
            avg_confidence=avg_confidence,
            inference_time_ms=result.get("inference_time_ms", 0.0),
            detections=detections,
            media_type=media_type,
            annotated_path=str(image_path) if image_path else None,
            camera_source=camera_source,
            alert_status=alert_status,
        )
        return detection_id, str(image_path) if image_path else None
    except Exception:
        if image_path:
            image_path.unlink(missing_ok=True)
        raise


def _persist_detection(
    filename: str,
    model_name: str,
    result: Dict[str, Any],
    media_type: str = "image",
    camera_source: str = "Upload / File",
) -> int:
    detection_id, _ = _persist_detection_with_path(
        filename=filename,
        model_name=model_name,
        result=result,
        media_type=media_type,
        camera_source=camera_source,
    )
    return detection_id


def _maybe_trigger_weapon_alert(
    result: Dict[str, Any],
    camera_source: str,
    detection_id: Optional[int] = None,
    annotated_path: Optional[str] = None,
    media_type: str = "image",
    respect_cooldown: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Create an immediate SQLite incident + evidence screenshot when a weapon class is detected.
    Applies per-(camera_source, weapon_class) cooldown for continuous streams so static frames
    do not flood the database with duplicate rows.
    """
    detections = result.get("detections", [])
    weapon_dets = result.get("weapon_detections") or [
        d for d in detections if d.get("is_weapon")
    ]
    if not weapon_dets:
        return None

    top = max(weapon_dets, key=lambda d: float(d.get("confidence", 0.0)))
    weapon_class = str(top.get("class_name", "weapon"))
    conf = float(top.get("confidence", 0.0))
    conf_pct = round(conf * 100.0, 1)
    severity = str(top.get("severity") or ("CRITICAL" if weapon_class.lower() in {"rifle", "shot-gun", "submachine-gun"} else "HIGH"))
    if severity not in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
        severity = "HIGH"

    person_with_weapon = bool(result.get("person_with_weapon"))
    status_message = "Person Detected With Weapon" if person_with_weapon else "Weapon Detected"
    cooldown_key = f"{camera_source}:{weapon_class.lower()}"
    now_mono = time.monotonic()
    with monitoring_lock:
        last_ts = _alert_cooldowns.get(cooldown_key, -1e9)
        if respect_cooldown and (now_mono - last_ts) < ALERT_COOLDOWN_SECONDS:
            return {
                "triggered": True,
                "cooldown_suppressed": True,
                "title": "EMERGENCY ALERT - WEAPON DETECTED!",
                "weapon_class": weapon_class,
                "confidence": conf,
                "confidence_pct": conf_pct,
                "severity": severity,
                "person_with_weapon": person_with_weapon,
                "status_message": status_message,
                "camera_source": camera_source,
            }
        _alert_cooldowns[cooldown_key] = now_mono

    if detection_id is None:
        snap_name = f"live_weapon_{uuid.uuid4().hex[:10]}.jpg"
        detection_id, saved_path = _persist_detection_with_path(
            filename=snap_name,
            model_name=result.get("model_name", "Custom Weapon Model"),
            result=result,
            media_type=media_type,
            camera_source=camera_source,
        )
        annotated_path = annotated_path or saved_path

    det_record = database.get_detection_by_id(detection_id)
    detail_id = None
    if det_record and det_record.get("details"):
        matching = [
            item for item in det_record["details"]
            if str(item.get("class_name", "")).lower() == weapon_class.lower()
        ]
        if matching:
            detail_id = max(matching, key=lambda item: float(item.get("confidence", 0.0)))["id"]
    snapshot_path = annotated_path or (det_record.get("annotated_path") if det_record else None)

    prefix = "PERSON DETECTED WITH WEAPON - " if person_with_weapon else ""
    alert = database.create_security_alert(
        description=f"EMERGENCY ALERT! {prefix}Detected {weapon_class} ({conf_pct}%) on {camera_source}.",
        severity=severity,
        camera_source=camera_source,
        snapshot_path=snapshot_path,
        review_notes=f"Automated YOLOv8 surveillance alert ({status_message}).",
        detection_id=detection_id,
        detection_detail_id=detail_id,
    )

    now_local = datetime.datetime.now().astimezone()
    with monitoring_lock:
        monitoring_state["last_incident_time"] = now_local.strftime("%Y-%m-%d %H:%M:%S")
        if monitoring_state["active"]:
            monitoring_state["incidents_count"] += 1

    database.log_health_event(
        "WEAPON_ALERT",
        "SURVEILLANCE",
        "RED",
        f"Weapon detected: {weapon_class} ({conf_pct}%) at {camera_source} [Alert {alert['incident_code']}].",
    )

    return {
        "triggered": True,
        "cooldown_suppressed": False,
        "title": "EMERGENCY ALERT - WEAPON DETECTED!",
        "alert_id": alert["id"],
        "incident_code": alert["incident_code"],
        "weapon_class": weapon_class,
        "confidence": conf,
        "confidence_pct": conf_pct,
        "severity": severity,
        "person_with_weapon": person_with_weapon,
        "status_message": status_message,
        "status": alert["status"],
        "detection_id": detection_id,
        "detection_date": now_local.strftime("%Y-%m-%d"),
        "detection_time": now_local.strftime("%H:%M:%S"),
        "camera_source": camera_source,
        "snapshot_url": f"/processed_images/{Path(snapshot_path).name}" if snapshot_path and Path(snapshot_path).is_file() else None,
        "alert": alert,
    }


async def _decode_image(file: UploadFile) -> Image.Image:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image upload exceeds the 15 MB limit.")
    try:
        decoded = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc
    if decoded is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    return Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))


def _run_image_detection(
    image: Image.Image,
    model: str,
    confidence: float,
    iou_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    if not math.isfinite(confidence) or not 0.01 <= confidence <= 0.99:
        raise HTTPException(status_code=400, detail="Confidence must be between 0.01 and 0.99.")
    active_iou = iou_threshold if iou_threshold is not None else IOU_THRESHOLD
    if not math.isfinite(active_iou) or not 0.05 <= active_iou <= 0.95:
        raise HTTPException(status_code=400, detail="IoU threshold must be between 0.05 and 0.95.")
    if model == "ensemble":
        started = time.perf_counter()
        try:
            result = ensemble_detect(
                image,
                model_key="ensemble",
                conf=confidence,
                iou=active_iou,
                preprocess_mode="none",
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        detections = result["detections"]
        for detection in detections:
            bbox = detection["bbox"]
            bbox["width"] = round(abs(bbox["x2"] - bbox["x1"]), 1)
            bbox["height"] = round(abs(bbox["y2"] - bbox["y1"]), 1)
            detection["confidence_pct"] = round(detection["confidence"] * 100, 1)
            detection.update({
                "x1": bbox["x1"],
                "y1": bbox["y1"],
                "x2": bbox["x2"],
                "y2": bbox["y2"],
                "box_width": bbox["width"],
                "box_height": bbox["height"],
            })
        original_buffer = io.BytesIO()
        image.convert("RGB").save(original_buffer, format="JPEG")
        original_data = base64.b64encode(original_buffer.getvalue()).decode("ascii")
        model_name = result.get("model_used", "Ensemble Model")
        return {
            **result,
            "success": True,
            "model_key": model,
            "model_name": model_name,
            "model_used": model_name,
            "inference_time_ms": round((time.perf_counter() - started) * 1000, 2),
            "original_image_base64": f"data:image/jpeg;base64,{original_data}",
            "annotated_image_base64": result["annotated_image"],
            "total_detections": len(detections),
            "annotated_image": result["annotated_image"],
            "preprocess_mode": "none",
        }

    result = run_inference(
        image,
        model_key=model,
        confidence_threshold=confidence,
        iou_threshold=active_iou,
    )
    if not result.get("success"):
        raise HTTPException(status_code=503, detail=result.get("error", "Model inference failed."))

    for detection in result["detections"]:
        bbox = detection.get("bbox", {})
        detection.update({
            "x1": bbox.get("x1", 0),
            "y1": bbox.get("y1", 0),
            "x2": bbox.get("x2", 0),
            "y2": bbox.get("y2", 0),
            "box_width": bbox.get("width", 0),
            "box_height": bbox.get("height", 0),
        })
    result["model_used"] = {
        "yolov8": "YOLOv8n Baseline",
        "yolo11": "YOLO11n Baseline",
        "custom": "Custom Trained Weapon Model (best.pt)",
    }.get(model, model)
    result["annotated_image"] = result["annotated_image_base64"]
    width, height = image.size
    result["heatmap_image"] = (
        "data:image/png;base64,"
        + _heatmap_b64(result["detections"], np.array(image.convert("RGB")), width, height)
    )
    result.setdefault("preprocess_mode", "none")
    return result


@app.post("/detect", tags=["Object Detection"])
async def detect_image(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL_KEY),
    confidence: float = Form(0.25),
    conf: Optional[float] = Form(None),
):
    image = await _decode_image(file)
    selected_model = _validate_model(model)
    result = _run_image_detection(image, selected_model, conf if conf is not None else confidence)
    detection_id, ann_path = _persist_detection_with_path(
        file.filename or "uploaded_image.jpg",
        result["model_name"],
        result,
        media_type="image",
        camera_source="Image Upload",
    )
    result["detection_id"] = detection_id
    alert_info = _maybe_trigger_weapon_alert(
        result,
        camera_source="Image Upload",
        detection_id=detection_id,
        annotated_path=ann_path,
        media_type="image",
        respect_cooldown=False,
    )
    if alert_info:
        result["emergency_alert"] = alert_info
    result["safety"] = _current_safety_status()
    return JSONResponse(result)


@app.post("/detect/batch", tags=["Object Detection"])
async def detect_batch(
    files: List[UploadFile] = File(...),
    model: str = Form(DEFAULT_MODEL_KEY),
    confidence: float = Form(0.25),
):
    if not files or len(files) > 10:
        raise HTTPException(status_code=400, detail="Upload between 1 and 10 images.")
    selected_model = _validate_model(model)
    results = []
    for file in files:
        try:
            image = await _decode_image(file)
            result = _run_image_detection(image, selected_model, confidence)
            result["filename"] = file.filename or "batch_image.jpg"
            det_id, ann_path = _persist_detection_with_path(
                result["filename"],
                result["model_name"],
                result,
                media_type="image",
                camera_source="Batch Upload",
            )
            result["detection_id"] = det_id
            alert_info = _maybe_trigger_weapon_alert(
                result,
                camera_source="Batch Upload",
                detection_id=det_id,
                annotated_path=ann_path,
                media_type="image",
                respect_cooldown=False,
            )
            if alert_info:
                result["emergency_alert"] = alert_info
            result["safety"] = _current_safety_status()
            results.append(result)
        except HTTPException as exc:
            results.append({
                "filename": file.filename or "batch_image.jpg",
                "error": exc.detail,
                "success": False,
            })
    return {"batch_count": len(results), "results": results}


@app.get("/detections/summary", tags=["Detection Summary"])
async def detection_summary_endpoint(
    limit: int = Query(100, ge=1, le=500),
    status: Optional[str] = Query("ALL"),
    weapon_type: Optional[str] = Query(None),
    date: Optional[str] = Query(None),
):
    """
    Retrieve structured object detection summary displaying Object Name, Object Type,
    Confidence, Bounding Box coordinates, Timestamp, Source, Model, and Safety Status.
    """
    allowed_statuses = {"ALL", "SAFE", "REVIEW REQUIRED"}
    if status and status.upper() not in allowed_statuses:
        raise HTTPException(status_code=400, detail="Unsupported detection summary status filter.")
    items = database.get_detection_summary(
        limit=limit,
        status_filter=status,
        weapon_type=weapon_type,
        date_filter=date,
    )
    return {"total": len(items), "detections": items}


@app.post("/detect/video", tags=["Object Detection"])
async def detect_video(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL_KEY),
    confidence: float = Form(0.25),
    max_frames: int = Form(120),
):
    selected_model = _validate_model(model)
    if selected_model == "ensemble":
        selected_model = "custom" if available_models().get("custom") else "yolov8"
    if not file.filename:
        raise HTTPException(status_code=400, detail="A video filename is required.")
    if max_frames < 1 or max_frames > 300:
        raise HTTPException(status_code=400, detail="max_frames must be between 1 and 300.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail="Video must be MP4, AVI, MOV, MKV, or WEBM.")
    video_bytes = await file.read()
    if len(video_bytes) > 200 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video upload exceeds the 200 MB limit.")

    with tempfile.NamedTemporaryFile(
        dir=UPLOADS_DIR, suffix=suffix, delete=False
    ) as temp_file:
        temp_path = Path(temp_file.name)
        temp_file.write(video_bytes)
    try:
        result = process_video_file(
            str(temp_path),
            model_key=selected_model,
            conf_threshold=confidence,
            max_frames=max_frames,
            iou_threshold=IOU_THRESHOLD,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    if not result.get("success"):
        error_msg = result.get("error", "Video processing failed.")
        status_code = 503 if "not found" in error_msg.lower() or "could not be loaded" in error_msg.lower() else 422
        raise HTTPException(status_code=status_code, detail=error_msg)

    detections = result.get("detections", [])
    model_info_entry = next(
        (entry for entry in get_model_status() if entry["key"] == selected_model),
        None,
    )
    if model_info_entry is None or not model_info_entry["available"]:
        Path(result["output_video_path"]).unlink(missing_ok=True)
        raise HTTPException(
            status_code=503,
            detail=model_info_entry.get("load_error") if model_info_entry else f"Selected model '{selected_model}' is unavailable.",
        )

    avg_confidence = (
        sum(float(detection["confidence"]) for detection in detections) / len(detections)
        if detections
        else 0.0
    )
    evidence_snaps = result.get("evidence_snapshots", [])
    first_evidence_path = evidence_snaps[0]["path"] if evidence_snaps else None

    try:
        result["detection_id"] = database.insert_detection_record(
            filename=file.filename,
            model_name=model_info_entry["display_name"],
            model_version=model_info_entry["version"],
            total_objects=len(detections),
            detected_classes=result.get("unique_classes", []),
            avg_confidence=avg_confidence,
            inference_time_ms=float(result["processing_time_seconds"]) * 1000,
            detections=detections,
            media_type="video",
            annotated_path=first_evidence_path,
            camera_source=f"Video Upload ({file.filename})",
            alert_status="WEAPON_DETECTED" if result.get("weapon_detected") else "SAFE",
        )
    except sqlite3.Error as exc:
        Path(result["output_video_path"]).unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Video was processed but detection history could not be saved.") from exc

    if result.get("weapon_detected"):
        weapon_dets = [d for d in detections if d.get("is_weapon")]
        alert_info = _maybe_trigger_weapon_alert(
            {"detections": detections, "weapon_detections": weapon_dets, "model_name": model_info_entry["display_name"]},
            camera_source=f"Video Upload ({file.filename})",
            detection_id=result["detection_id"],
            annotated_path=first_evidence_path,
            media_type="video",
            respect_cooldown=False,
        )
        if alert_info:
            result["emergency_alert"] = alert_info

    result["model"] = selected_model
    result["media_type"] = "video"
    result["output_video_path"] = f"processed_videos/{result['output_filename']}"
    result["safety"] = _current_safety_status()
    return result


@app.post("/cnn/analyze", tags=["Object Detection"])
async def cnn_analyze(file: UploadFile = File(...)):
    image = await _decode_image(file)
    return run_cnn_pipeline(image)


def _resolve_safe_dataset_yaml(yaml_file: Optional[str]) -> Path:
    candidate = Path(yaml_file or "dataset/data.yaml")
    if not candidate.is_absolute():
        candidate = ROOT_DIR / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(ROOT_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Dataset YAML must remain inside the workspace directory.")
    return resolved


@app.get("/dataset/info", tags=["Dataset & Training"])
async def dataset_info(yaml_file: Optional[str] = Query(None)):
    resolved_yaml = _resolve_safe_dataset_yaml(yaml_file)
    report = inspect_dataset(str(resolved_yaml.parent), yaml_file=str(resolved_yaml))
    report["available_configs"] = list_dataset_configs(ROOT_DIR)
    return report


@app.get("/dataset/samples", tags=["Dataset & Training"])
async def dataset_samples(
    yaml_file: Optional[str] = Query(None),
    split: str = Query("valid", pattern="^(train|valid|test)$"),
    limit: int = Query(12, ge=1, le=40),
):
    resolved_yaml = _resolve_safe_dataset_yaml(yaml_file)
    data = inspect_sample_annotations(str(resolved_yaml), split=split, limit=limit)
    for item in data.get("samples", []):
        img_p = Path(item["image_rel_path"]).resolve()
        if img_p.is_relative_to(ROOT_DIR.resolve()):
            rel_url = img_p.relative_to(ROOT_DIR.resolve()).as_posix()
            item["preview_url"] = f"/dataset/sample-image?path={rel_url}"
        else:
            item["preview_url"] = None
    return data


@app.post("/dataset/quality-report", tags=["Dataset & Training"])
async def dataset_quality_report(
    yaml_file: Optional[str] = Query(None),
    isolate_unlabeled: bool = Query(False),
):
    resolved_yaml = _resolve_safe_dataset_yaml(yaml_file)
    report = export_quality_report_and_review(
        dataset_dir=str(resolved_yaml.parent),
        yaml_file=str(resolved_yaml),
        isolate_unlabeled=isolate_unlabeled,
    )
    return report


@app.get("/dataset/sample-image", tags=["Dataset & Training"])
async def dataset_sample_image(path: str = Query(...)):
    candidate = (ROOT_DIR / path).resolve()
    if not candidate.is_relative_to(ROOT_DIR.resolve()) or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    if candidate.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image extension.")
    return FileResponse(candidate)


class TrainingRequest(BaseModel):
    model_type: str = Field(default="yolov8", pattern="^(yolov8|yolo11)$")
    dataset_yaml: str = "dataset/data.yaml"
    epochs: int = Field(default=10, ge=1, le=150)
    batch_size: int = Field(default=8, ge=1, le=32)
    img_size: int = Field(default=640, ge=32, le=1280)


@app.post("/training/start", tags=["Dataset & Training"])
async def start_training(request: TrainingRequest):
    dataset_yaml = Path(request.dataset_yaml)
    if not dataset_yaml.is_absolute():
        dataset_yaml = ROOT_DIR / dataset_yaml
    dataset_report = inspect_dataset(
        str(dataset_yaml.parent),
        yaml_file=str(dataset_yaml),
        check_duplicates=False,
    )
    if not dataset_report["training_allowed"]:
        reasons = dataset_report["warnings"] or ["Dataset is not ready for training."]
        return {
            "success": False,
            "error": "Training was not started. " + " ".join(reasons),
        }
    return training_manager.start_training(
        model_type=request.model_type,
        dataset_yaml=str(dataset_yaml),
        epochs=request.epochs,
        batch_size=request.batch_size,
        img_size=request.img_size,
    )


@app.get("/training/status", tags=["Dataset & Training"])
async def training_status():
    return training_manager.get_status()


@app.post("/training/stop", tags=["Dataset & Training"])
async def stop_training():
    return training_manager.stop_training()


@app.get("/evaluation", tags=["Models & Benchmarks"])
async def evaluation():
    return {"metrics": get_evaluation_metrics()}


@app.get("/evaluation/artifacts", tags=["Models & Benchmarks"])
async def evaluation_artifacts():
    return get_evaluation_artifacts()


@app.post("/evaluation/run", tags=["Models & Benchmarks"])
def evaluation_run(
    model_key: str = Query(DEFAULT_MODEL_KEY),
    split: str = Query("val", pattern="^(val|test)$"),
    dataset_yaml: str = Query("dataset/data.yaml"),
):
    safe_yaml = _resolve_safe_dataset_yaml(dataset_yaml)
    return evaluate_model_on_dataset(model_key=model_key, dataset_yaml=str(safe_yaml), split=split)


@app.get("/evaluation/compare", tags=["Models & Benchmarks"])
def evaluation_compare(iterations: int = Query(2, ge=1, le=20)):
    return run_benchmark_comparison(iterations=iterations)


@app.get("/stats", tags=["System Diagnostics & Telemetry"])
async def get_stats():
    return database.get_dashboard_stats()


@app.get("/history", tags=["History & Reports"])
async def get_history(
    limit: int = Query(50, ge=1, le=200),
    model: Optional[str] = None,
    search: Optional[str] = None,
    date: Optional[str] = None,
):
    records = database.get_all_history(limit=limit, model=model, search=search, date=date)
    return {"records": records, "history": records}


@app.get("/history/{detection_id}", tags=["History & Reports"])
async def get_history_item(detection_id: int):
    record = database.get_detection_by_id(detection_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Detection record not found.")
    return record


@app.delete("/history/{detection_id}", tags=["History & Reports"])
async def delete_history_item(detection_id: int):
    record = database.get_detection_by_id(detection_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Detection record not found.")
    if not database.delete_detection_by_id(detection_id):
        raise HTTPException(status_code=404, detail="Detection record not found.")
    _remove_generated_image(record.get("annotated_path"))
    return {"deleted": True}


def _remove_generated_image(image_path: Optional[str]) -> None:
    if not image_path:
        return
    resolved = Path(image_path).resolve()
    try:
        resolved.relative_to(PROCESSED_IMAGES_DIR.resolve())
    except ValueError:
        return
    if resolved.is_file():
        resolved.unlink()


@app.delete("/history", tags=["History & Reports"])
async def clear_history():
    conn = database.get_db_connection()
    image_paths = [
        row[0] for row in conn.execute(
            "SELECT annotated_path FROM detection_history WHERE annotated_path IS NOT NULL"
        )
    ]
    conn.close()
    deleted = database.clear_all_history()
    for image_path in image_paths:
        _remove_generated_image(image_path)
    return {"cleared": True, "deleted": deleted}


@app.get("/reports", tags=["History & Reports"])
async def reports():
    return {"reports": get_all_reports()}


@app.post("/reports/generate", tags=["History & Reports"])
async def generate_report(
    request: Request,
    report_type: Optional[str] = Form(None),
    detection_id: Optional[int] = Form(None),
    session_id: Optional[int] = Form(None),
):
    selected_type = report_type
    selected_det_id = detection_id
    selected_session_id = session_id
    if not selected_type:
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            try:
                body = await request.json()
                selected_type = body.get("report_type")
                selected_det_id = body.get("detection_id")
                selected_session_id = body.get("session_id")
            except Exception:
                pass

    if not selected_type:
        raise HTTPException(status_code=400, detail="report_type is required.")

    norm_type = selected_type.lower()
    if norm_type in ("comparison", "model_comparison"):
        path = generate_comparison_report_pdf()
    elif norm_type in ("history", "complete_history", "full_history"):
        path = generate_history_report_pdf()
    elif norm_type in ("session", "monitoring_session"):
        path = generate_session_report_pdf(int(selected_session_id) if selected_session_id is not None else None)
    elif norm_type in ("evaluation", "model_evaluation"):
        path = generate_evaluation_report_pdf()
    elif norm_type in ("individual", "detection"):
        if selected_det_id is None:
            raise HTTPException(status_code=400, detail="detection_id is required.")
        path = generate_individual_pdf(int(selected_det_id))
        if path is None:
            raise HTTPException(status_code=404, detail="Detection record not found.")
    elif norm_type == "csv":
        path = export_history_to_csv()
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported report type: {selected_type}")

    return {"success": True, "path": Path(path).name}


@app.get("/reports/export/csv", tags=["History & Reports"])
async def export_csv():
    path = export_history_to_csv()
    return FileResponse(path, filename=Path(path).name, media_type="text/csv")


@app.get("/reports/{report_id}/download", tags=["History & Reports"])
async def download_report(report_id: int):
    report = next((r for r in get_all_reports() if r["id"] == report_id), None)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    path = Path(report["file_path"]).resolve()
    if not path.is_relative_to(REPORTS_DIR.resolve()) or not path.is_file():
        raise HTTPException(status_code=404, detail="Report file is unavailable.")
    return FileResponse(path, filename=path.name)


def _validated_cctv_source(source_url: Optional[str], camera_index: int) -> Any:
    """Validate CCTV stream URL scheme or local hardware camera index."""
    if source_url and source_url.strip():
        url = source_url.strip()
        lower = url.lower()
        if not (
            lower.startswith("rtsp://")
            or lower.startswith("rtsps://")
            or lower.startswith("http://")
            or lower.startswith("https://")
        ):
            raise HTTPException(
                status_code=400,
                detail="CCTV source_url must start with rtsp://, rtsps://, http://, or https://.",
            )
        return url
    return int(camera_index)


def _gen_webcam(model_key: str, conf: float, source: Any = 0) -> Generator[bytes, None, None]:
    active_key = model_key if model_key != "ensemble" else "custom"
    yolo = _get_or_load(active_key)
    if yolo is None and model_key == "ensemble":
        active_key = "yolo11" if _get_or_load("yolo11") is not None else "yolov8"
        yolo = _get_or_load(active_key)
    if yolo is None:
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return
    try:
        while True:
            t0 = time.perf_counter()
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            # Ultralytics expects OpenCV BGR order directly!
            detections, _, _ = infer_bgr_detections(
                frame_bgr,
                model_key=active_key,
                confidence_threshold=conf,
                auto_enhance=True,
                include_person_context=True,
            )
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            annotated = _draw_boxes(frame_rgb, detections)
            out_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)

            fps = 1.0 / max(1e-4, time.perf_counter() - t0)
            weapon_dets = [d for d in detections if d.get("is_weapon")]
            if weapon_dets:
                ok_enc, enc_buf = cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                snap_b64 = (
                    "data:image/jpeg;base64," + base64.b64encode(enc_buf.tobytes()).decode("ascii")
                    if ok_enc else ""
                )
                _maybe_trigger_weapon_alert(
                    {
                        "detections": detections,
                        "weapon_detections": weapon_dets,
                        "model_name": active_key,
                        "annotated_image_base64": snap_b64,
                    },
                    camera_source=f"Stream {source}",
                    media_type="live_stream",
                    respect_cooldown=True,
                )
            header_color = (0, 0, 255) if weapon_dets else (0, 230, 118)
            status_txt = (
                f"EMERGENCY ALERT - WEAPON DETECTED! ({weapon_dets[0]['class_name']} {weapon_dets[0]['confidence_pct']}%)"
                if weapon_dets
                else f"NO WEAPON | FPS: {fps:.1f} | Objects: {len(detections)}"
            )
            cv2.rectangle(out_bgr, (0, 0), (out_bgr.shape[1], 36), (15, 23, 42), -1)
            cv2.putText(
                out_bgr,
                status_txt,
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                header_color,
                2,
                cv2.LINE_AA,
            )
            success, buffer = cv2.imencode(".jpg", out_bgr)
            if success:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )
    finally:
        cap.release()


@app.get("/stream", tags=["Live Camera & Monitoring"])
async def webcam_stream(
    model: str = Query(DEFAULT_MODEL_KEY),
    conf: float = Query(0.35, ge=0.01, le=0.99),
    camera_index: int = Query(0, ge=0, le=10),
    source_url: Optional[str] = Query(None),
):
    selected_model = _validate_model(model)
    if selected_model != "ensemble":
        _, path_err = _weight_path_for_key(selected_model)
        if path_err:
            raise HTTPException(status_code=503, detail=path_err)
    source = _validated_cctv_source(source_url, camera_index)
    return StreamingResponse(
        _gen_webcam(selected_model, conf, source=source),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ==============================================================================
# Live Camera Capture & Safety Status
# ==============================================================================


def _current_safety_status() -> Dict[str, Any]:
    open_alerts = (
        database.get_security_alerts(status_filter="NEW", limit=10000)
        + database.get_security_alerts(status_filter="ACKNOWLEDGED", limit=10000)
    )
    open_alerts.sort(key=lambda alert: alert.get("id", 0), reverse=True)
    if open_alerts:
        return {
            "status": "REVIEW_REQUIRED",
            "status_color": "RED",
            "message": "RED STATUS: POTENTIAL SECURITY INCIDENT - HUMAN VERIFICATION REQUIRED",
            "open_incidents": len(open_alerts),
            "latest_incident": open_alerts[0],
        }
    return {
        "status": "SAFE",
        "status_color": "GREEN",
        "message": "GREEN STATUS: SAFE / NO INCIDENT REPORTED",
        "open_incidents": 0,
        "latest_incident": None,
    }


@app.post("/camera/capture", tags=["Live Camera & Monitoring"])
async def camera_capture(
    file: Optional[UploadFile] = File(None),
    model: str = Form(DEFAULT_MODEL_KEY),
    conf: float = Form(0.35),
    camera_source: str = Form("Webcam 0"),
    camera_index: int = Form(0),
):
    """Capture one operator-requested frame, detect weapons/objects, and persist the result."""
    selected_model = _validate_model(model)
    if len(camera_source) > 120:
        raise HTTPException(status_code=400, detail="Camera source must be 120 characters or fewer.")

    if file and file.filename:
        image = await _decode_image(file)
    else:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            cap.release()
            raise HTTPException(
                status_code=503,
                detail="Local camera is unavailable. Start browser camera capture and send a frame.",
            )
        try:
            ret, frame_bgr = cap.read()
        finally:
            cap.release()
        if not ret or frame_bgr is None:
            raise HTTPException(status_code=503, detail="The camera did not return a frame.")
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    result = _run_image_detection(image, selected_model, conf)
    snapshot_filename = f"capture_{uuid.uuid4().hex}.jpg"
    snapshot_path = PROCESSED_IMAGES_DIR / snapshot_filename
    raw_image = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(snapshot_path), raw_image):
        raise HTTPException(status_code=500, detail="Could not save the captured image.")

    now_str = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    detections = result.get("detections", [])
    model_name = result.get("model_name", selected_model)
    detection_id: Optional[int] = None
    ann_path: Optional[str] = None
    try:
        detection_id, ann_path = _persist_detection_with_path(
            snapshot_filename,
            model_name,
            result,
            media_type="camera_capture",
            camera_source=camera_source,
        )
        with monitoring_lock:
            session_id = monitoring_state.get("session_id")
        capture_id = database.insert_camera_capture(
            session_id,
            camera_source,
            snapshot_filename,
        )
    except Exception:
        snapshot_path.unlink(missing_ok=True)
        if detection_id is not None:
            saved_record = database.get_detection_by_id(detection_id)
            database.delete_detection_by_id(detection_id)
            if saved_record:
                _remove_generated_image(saved_record.get("annotated_path"))
        raise

    alert_info = _maybe_trigger_weapon_alert(
        result,
        camera_source=camera_source,
        detection_id=detection_id,
        annotated_path=ann_path or str(snapshot_path),
        media_type="camera_capture",
        respect_cooldown=False,
    )

    avg_confidence = (
        sum(float(d.get("confidence", 0.0)) for d in detections) / len(detections)
        if detections else 0.0
    )
    with monitoring_lock:
        monitoring_state["last_capture_time"] = now_str
        monitoring_state["last_detection_time"] = now_str
        monitoring_state["frames_analyzed"] += 1
        monitoring_state["camera_connected"] = True
        monitoring_state["last_error"] = None
    capture_has_weapon = bool(result.get("weapon_detected"))

    response_payload = {
        "success": True,
        "detection_id": detection_id,
        "capture_id": capture_id,
        "timestamp": now_str,
        "camera_source": camera_source,
        "model_key": selected_model,
        "model_name": model_name,
        "model_path": result.get("model_path"),
        "inference_time_ms": result["inference_time_ms"],
        "total_detections": len(detections),
        "weapon_detected": capture_has_weapon,
        "detected_classes": sorted({d.get("class_name", "unknown") for d in detections}),
        "avg_confidence": round(avg_confidence, 4),
        "detections": detections,
        "safety_status": (
            "RED STATUS: WEAPON DETECTED!"
            if capture_has_weapon
            else "GREEN STATUS: SAFE / NO WEAPON DETECTED"
        ),
        "status_color": "RED" if capture_has_weapon else "GREEN",
        "threat_level": result.get("overall_threat", {}).get("level", "SAFE"),
        "overall_threat": result.get("overall_threat"),
        "annotated_image_base64": result["annotated_image_base64"],
        "snapshot_filename": snapshot_filename,
        "snapshot_url": f"/processed_images/{snapshot_filename}",
    }
    if alert_info:
        response_payload["emergency_alert"] = alert_info
    return response_payload


def _weapon_boxes_consistent(prev_obs: Dict[str, Any], cur_det: Dict[str, Any]) -> Tuple[bool, float]:
    """Compare consecutive frame detections by class compatibility and bounding-box IoU/proximity."""
    prev_cls = str(prev_obs.get("weapon_class", "")).strip().lower()
    cur_cls = str(cur_det.get("class_name", "")).strip().lower()
    gun_group = {"rifle", "pistol", "shot-gun", "submachine-gun", "gun"}
    cls_ok = (prev_cls == cur_cls) or (prev_cls in gun_group and cur_cls in gun_group)
    prev_box = prev_obs.get("bbox")
    if not isinstance(prev_box, dict):
        return cls_ok, 0.0
    a = {"x1": prev_box.get("x1", 0), "y1": prev_box.get("y1", 0), "x2": prev_box.get("x2", 0), "y2": prev_box.get("y2", 0)}
    iou = _bbox_iou(a, cur_det)
    acx = 0.5 * (float(a["x1"]) + float(a["x2"]))
    acy = 0.5 * (float(a["y1"]) + float(a["y2"]))
    bcx = 0.5 * (float(cur_det["x1"]) + float(cur_det["x2"]))
    bcy = 0.5 * (float(cur_det["y1"]) + float(cur_det["y2"]))
    diag = max(
        1.0,
        float(np.hypot(float(cur_det["x2"]) - float(cur_det["x1"]), float(cur_det["y2"]) - float(cur_det["y1"]))),
        float(np.hypot(float(a["x2"]) - float(a["x1"]), float(a["y2"]) - float(a["y1"]))),
    )
    near_center = float(np.hypot(acx - bcx, acy - bcy)) <= 0.70 * diag
    return bool(cls_ok and (iou >= 0.12 or near_center)), round(float(iou), 3)


def _evaluate_temporal_weapon_frame(
    result: Dict[str, Any],
    cam_source: str,
    frame_id: int = 0,
) -> Tuple[str, str, str, int, Dict[str, Any]]:
    """
    Three-frame temporal verification pipeline tracking weapon class, bounding-box
    overlap, confidence, and timestamps across consecutive frames.
    Provides immediate provisional alerts when confidence >= WEAPON_HIGH_CONF_INSTANT
    and upgrades status cleanly once WEAPON_CONFIRM_FRAMES consecutive frames match.
    """
    weapon_dets = result.get("weapon_detections") or [
        d for d in result.get("detections", []) if d.get("is_weapon")
    ]
    now_mono = time.monotonic()
    now_iso = datetime.datetime.now().astimezone().strftime("%H:%M:%S")
    req = max(1, int(WEAPON_CONFIRM_FRAMES))

    with monitoring_lock:
        if not weapon_dets:
            _temporal_weapon_tracker.pop(cam_source, None)
            meta = {
                "status": "SAFE",
                "matched_frames": 0,
                "required_frames": req,
                "max_iou_overlap": 0.0,
                "avg_confidence": 0.0,
                "tracked_class": None,
                "frame_history": [],
            }
            return "SAFE", "GREEN", "GREEN: NO VISIBLE WEAPON DETECTED", 0, meta

        top = max(weapon_dets, key=lambda d: float(d.get("confidence", 0.0)))
        top_cls = str(top.get("class_name", "weapon"))
        top_conf = float(top.get("confidence", 0.0))
        top_bbox = top.get("bbox") or {
            "x1": top.get("x1", 0), "y1": top.get("y1", 0),
            "x2": top.get("x2", 0), "y2": top.get("y2", 0),
        }

        prev = _temporal_weapon_tracker.get(cam_source)
        history: List[Dict[str, Any]] = []
        max_iou = 0.0
        if prev and (now_mono - prev["ts"]) <= WEAPON_TEMPORAL_WINDOW_SEC:
            matched, iou_val = _weapon_boxes_consistent(prev, top)
            max_iou = iou_val
            if matched:
                streak = int(prev.get("streak", 1)) + 1
                history = list(prev.get("history", []))
            else:
                streak = 1
        else:
            streak = 1

        obs = {
            "frame_id": frame_id,
            "timestamp": now_iso,
            "weapon_class": top_cls.lower(),
            "confidence": round(top_conf, 4),
            "bbox": top_bbox,
            "iou_with_prev": max_iou,
        }
        history = (history + [obs])[-max(3, req):]
        avg_hist_conf = round(sum(o["confidence"] for o in history) / len(history), 4)
        _temporal_weapon_tracker[cam_source] = {
            "weapon_class": top_cls.lower(),
            "bbox": top_bbox,
            "streak": streak,
            "ts": now_mono,
            "history": history,
        }

    is_temporally_verified = streak >= req
    is_provisional_high = (not is_temporally_verified) and (top_conf >= WEAPON_HIGH_CONF_INSTANT)
    temporal_status = (
        "TEMPORALLY_VERIFIED" if is_temporally_verified
        else ("PROVISIONAL_ALERT" if is_provisional_high else "PROVISIONAL")
    )
    meta = {
        "status": temporal_status,
        "matched_frames": min(streak, req),
        "raw_streak": streak,
        "required_frames": req,
        "max_iou_overlap": max_iou,
        "avg_confidence": avg_hist_conf,
        "tracked_class": top_cls,
        "frame_history": history,
    }

    if is_temporally_verified:
        msg = (
            f"RED: TEMPORALLY VERIFIED PERSON WITH WEAPON ({top_cls.upper()} | {min(streak, req)}/{req} FRAMES)"
            if result.get("person_with_weapon")
            else f"RED: TEMPORALLY VERIFIED WEAPON DETECTED ({top_cls.upper()} | {min(streak, req)}/{req} FRAMES)"
        )
        return "CONFIRMED", "RED", msg, streak, meta

    if is_provisional_high:
        msg = (
            f"RED (PROVISIONAL): POSSIBLE {top_cls.upper()} ({round(top_conf * 100.0, 1)}% | {streak}/{req} FRAMES - VERIFYING)"
        )
        return "CONFIRMED", "RED", msg, streak, meta

    return (
        "PENDING_VERIFICATION",
        "YELLOW",
        f"YELLOW: PROVISIONAL {top_cls.upper()} ({round(top_conf * 100.0, 1)}%) - VERIFYING ({streak}/{req})",
        streak,
        meta,
    )


@app.post("/monitoring/frame", tags=["Live Camera & Monitoring"])
async def analyze_monitoring_frame(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL_KEY),
    conf: float = Form(0.35),
):
    """Run live inference on one operator-authorized camera frame with 3-frame temporal verification & cooldown."""
    selected_model = _validate_model(model)
    with monitoring_lock:
        if not monitoring_state["active"]:
            raise HTTPException(status_code=409, detail="Start monitoring before sending frames.")
        if monitoring_state["paused"]:
            raise HTTPException(status_code=409, detail="Monitoring is paused.")
        cam_source = monitoring_state.get("camera_source", "Webcam 0")

    image = await _decode_image(file)
    try:
        result = _run_image_detection(image, selected_model, conf)
    except HTTPException as exc:
        with monitoring_lock:
            monitoring_state["last_error"] = str(exc.detail)
        raise

    detected_at = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    infer_ms = float(result.get("inference_time_ms") or 0.0)
    with monitoring_lock:
        monitoring_state["last_detection_time"] = detected_at
        monitoring_state["frames_analyzed"] += 1
        frame_id = int(monitoring_state["frames_analyzed"])
        monitoring_state["camera_connected"] = True
        monitoring_state["model"] = selected_model
        monitoring_state["last_error"] = None
        monitoring_state["last_inference_ms"] = round(infer_ms, 2)
        if infer_ms > 0:
            monitoring_state["last_fps"] = round(1000.0 / infer_ms, 1)

    ver_state, status_color, safety_msg, streak, temporal_meta = _evaluate_temporal_weapon_frame(
        result, cam_source, frame_id=frame_id
    )
    result["frame_id"] = frame_id
    result["verification_state"] = ver_state
    result["temporal_status"] = temporal_meta["status"]
    result["temporal_verification"] = temporal_meta
    result["status_color"] = status_color
    result["safety_status"] = safety_msg
    result["temporal_streak"] = streak
    result["confirm_frames_required"] = WEAPON_CONFIRM_FRAMES
    result["camera_status"] = "ACTIVE"

    if ver_state == "CONFIRMED":
        alert_info = _maybe_trigger_weapon_alert(
            result,
            camera_source=cam_source,
            media_type="live_webcam",
            respect_cooldown=True,
        )
        if alert_info:
            alert_info["temporal_status"] = temporal_meta["status"]
            alert_info["temporal_matched_frames"] = temporal_meta["matched_frames"]
            alert_info["temporal_required_frames"] = temporal_meta["required_frames"]
            result["emergency_alert"] = alert_info
    elif ver_state == "PENDING_VERIFICATION":
        weapon_dets = result.get("weapon_detections") or [
            d for d in result.get("detections", []) if d.get("is_weapon")
        ]
        top = max(weapon_dets, key=lambda d: float(d.get("confidence", 0.0)))
        result["emergency_alert"] = {
            "triggered": False,
            "pending_verification": True,
            "temporal_status": temporal_meta["status"],
            "weapon_class": str(top.get("class_name", "weapon")),
            "confidence": float(top.get("confidence", 0.0)),
            "confidence_pct": round(float(top.get("confidence", 0.0)) * 100.0, 1),
            "streak": streak,
            "required_frames": WEAPON_CONFIRM_FRAMES,
            "status_message": safety_msg,
        }

    emg_payload = result.get("emergency_alert") or {}
    result["alert_status"] = (
        "EMERGENCY_TRIGGERED" if emg_payload.get("triggered")
        else ("PENDING_TEMPORAL_VERIFICATION" if emg_payload.get("pending_verification") else "NONE")
    )
    result["evidence_image"] = emg_payload.get("snapshot_url") or result.get("annotated_image_base64")
    result["timestamp"] = detected_at
    result["safety"] = _current_safety_status()
    return result


@app.get("/safety/status", tags=["Live Camera & Monitoring"])
async def safety_status():
    """Report only operator-flagged or weapon-triggered unresolved alerts."""
    return _current_safety_status()


# ==============================================================================
# Live Monitoring Session Lifecycle
# ==============================================================================

@app.post("/monitoring/start", tags=["Live Camera & Monitoring"])
async def start_monitoring(
    camera_source: str = Form("Webcam 0"),
    model: str = Form(DEFAULT_MODEL_KEY),
    conf: float = Form(0.35),
):
    """Validate selected model and register a live monitoring session."""
    selected_model = _validate_model(model)
    if selected_model != "ensemble":
        _, path_err = _weight_path_for_key(selected_model)
        if path_err:
            raise HTTPException(status_code=503, detail=path_err)
    if not math.isfinite(conf) or not 0.01 <= conf <= 0.99:
        raise HTTPException(status_code=400, detail="Confidence must be between 0.01 and 0.99.")
    if not camera_source.strip() or len(camera_source) > 120:
        raise HTTPException(status_code=400, detail="A camera source of 1-120 characters is required.")

    with monitoring_lock:
        if monitoring_state["active"]:
            raise HTTPException(status_code=409, detail="A monitoring session is already active.")
        _temporal_weapon_tracker.pop(camera_source.strip(), None)
        session = database.start_monitoring_session(camera_source.strip())
        monitoring_state.update({
            "active": True,
            "paused": False,
            "session_id": session["id"],
            "session_code": session["session_code"],
            "start_time": session["start_time"],
            "camera_source": camera_source.strip(),
            "frames_analyzed": 0,
            "incidents_count": 0,
            "last_capture_time": None,
            "last_detection_time": None,
            "last_error": None,
            "camera_connected": True,
            "started_monotonic": time.monotonic(),
            "model": selected_model,
            "confidence": conf,
        })
    database.log_health_event(
        "MONITORING", "CAMERA", "GREEN", f"Started session {session['session_code']} ({selected_model})."
    )
    return {"success": True, "session": session}


@app.post("/monitoring/stop", tags=["Live Camera & Monitoring"])
async def stop_monitoring():
    """Stop the active monitoring session and compute session metrics."""
    with monitoring_lock:
        _temporal_weapon_tracker.clear()
        if not monitoring_state["active"] or not monitoring_state["session_id"]:
            monitoring_state["camera_connected"] = False
            return {"success": True, "message": "No active monitoring session to stop."}
        session_id = monitoring_state["session_id"]
        frames = monitoring_state.get("frames_analyzed", 0)
        incidents = monitoring_state.get("incidents_count", 0)
        completed = database.end_monitoring_session(
            session_id=session_id,
            total_frames=frames,
            incidents=incidents,
        )
        monitoring_state["active"] = False
        monitoring_state["paused"] = False
        monitoring_state["session_id"] = None
        monitoring_state["camera_connected"] = False
        monitoring_state["started_monotonic"] = None
    database.log_health_event("MONITORING", "CAMERA", "YELLOW", "Monitoring session ended cleanly.")
    return {"success": True, "completed_session": completed}


@app.post("/monitoring/pause", tags=["Live Camera & Monitoring"])
async def pause_monitoring():
    """Pause live frame processing without ending the monitoring session."""
    with monitoring_lock:
        if not monitoring_state["active"]:
            raise HTTPException(status_code=409, detail="No active monitoring session.")
        if monitoring_state["paused"]:
            return {"success": True, "paused": True}
        monitoring_state["paused"] = True
    return {"success": True, "paused": True}


@app.post("/monitoring/resume", tags=["Live Camera & Monitoring"])
async def resume_monitoring():
    """Resume live frame processing after an operator pause."""
    with monitoring_lock:
        if not monitoring_state["active"]:
            raise HTTPException(status_code=409, detail="No active monitoring session.")
        if not monitoring_state["paused"]:
            return {"success": True, "paused": False}
        monitoring_state["paused"] = False
    return {"success": True, "paused": False}


@app.post("/monitoring/error", tags=["Live Camera & Monitoring"])
async def record_monitoring_error(error: str = Form(...)):
    message = error.strip()
    if not message or len(message) > 500:
        raise HTTPException(status_code=400, detail="Provide an error message of 1-500 characters.")
    with monitoring_lock:
        monitoring_state["last_error"] = message
        monitoring_state["camera_connected"] = False
    database.log_health_event("MONITORING", "CAMERA", "RED", message)
    return {"success": True}


@app.get("/monitoring/status", tags=["Live Camera & Monitoring"])
async def get_monitoring_status():
    """Return local clock, camera state, session duration, and real frame telemetry."""
    now = datetime.datetime.now().astimezone()
    with monitoring_lock:
        active = monitoring_state["active"]
        paused = monitoring_state["paused"]
        started = monitoring_state.get("started_monotonic")
        duration_sec = max(0, int(time.monotonic() - started)) if active and started else 0
        status = dict(monitoring_state)
    safety = _current_safety_status()
    latest_incident = safety.get("latest_incident")
    last_incident_local = None
    if latest_incident:
        incident_utc = datetime.datetime.fromisoformat(
            f"{latest_incident['incident_date']}T{latest_incident['incident_time']}+00:00"
        )
        last_incident_local = incident_utc.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "active": active,
        "paused": paused,
        "session_id": status["session_id"],
        "session_code": status["session_code"],
        "start_time": status["start_time"],
        "duration_seconds": duration_sec,
        "camera_source": status["camera_source"],
        "camera_connected": status["camera_connected"],
        "frames_analyzed": status["frames_analyzed"],
        "incidents_count": status["incidents_count"],
        "last_capture_time": status["last_capture_time"],
        "last_detection_time": status["last_detection_time"],
        "last_incident_time": last_incident_local,
        "last_error": status["last_error"],
        "model": status["model"],
        "safety": safety,
        "current_time": now.strftime("%H:%M:%S"),
        "current_date": now.strftime("%Y-%m-%d"),
        "current_day": now.strftime("%A"),
        "timezone": now.tzname() or "Local",
    }


@app.get("/monitoring/captures", tags=["Live Camera & Monitoring"])
async def get_monitoring_captures(limit: int = Query(50, ge=1, le=200)):
    captures = database.get_camera_captures(limit)
    for capture in captures:
        capture["image_url"] = f"/processed_images/{Path(capture['capture_path']).name}"
    return {"captures": captures, "total": len(captures)}


@app.get("/monitoring/sessions", tags=["Live Camera & Monitoring"])
async def get_monitoring_sessions(limit: int = Query(50, ge=1, le=200)):
    sessions = database.get_monitoring_sessions(limit)
    return {"sessions": sessions, "total": len(sessions)}


# ==============================================================================
# Security Incident Alert Management
# ==============================================================================

class AlertCreateRequest(BaseModel):
    description: str = Field(min_length=1, max_length=1000)
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = "MEDIUM"
    camera_source: str = Field(default="Webcam 0", min_length=1, max_length=120)
    snapshot_base64: Optional[str] = Field(default=None, max_length=22_000_000)
    review_notes: Optional[str] = Field(default="", max_length=2000)
    detection_id: Optional[int] = Field(default=None)
    detection_detail_id: Optional[int] = Field(default=None)


class AlertActionRequest(BaseModel):
    action: Literal["acknowledge", "resolve", "dismiss", "update_notes"]
    notes: Optional[str] = Field(default="", max_length=2000)


class AlertEmailAuthorizationRequest(BaseModel):
    confirm_send: bool = False
    authorized_by: str = Field(min_length=2, max_length=120)
    authorization_token: str = Field(default="", max_length=256)


@app.post("/alerts/create", tags=["Security Alert Management"])
async def create_alert(payload: AlertCreateRequest):
    """Record an incident only after an operator explicitly flags it."""
    if not payload.description.strip():
        raise HTTPException(status_code=400, detail="Incident description cannot be blank.")
    if not payload.camera_source.strip():
        raise HTTPException(status_code=400, detail="Camera source cannot be blank.")
    snapshot_path_str = None

    if payload.snapshot_base64:
        try:
            clean_b64 = payload.snapshot_base64.partition(",")[2] or payload.snapshot_base64
            raw_bytes = base64.b64decode(clean_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Incident snapshot is not valid base64.") from exc
        if len(raw_bytes) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Incident snapshot exceeds the 15 MB limit.")
        decoded = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise HTTPException(status_code=400, detail="Incident snapshot is not a valid image.")
        filename = f"incident_{uuid.uuid4().hex}.jpg"
        save_path = PROCESSED_IMAGES_DIR / filename
        if not cv2.imwrite(str(save_path), decoded):
            raise HTTPException(status_code=500, detail="Could not save the incident snapshot.")
        snapshot_path_str = str(save_path)

    try:
        alert = database.create_security_alert(
            description=payload.description.strip(),
            severity=payload.severity,
            camera_source=payload.camera_source.strip(),
            snapshot_path=snapshot_path_str,
            review_notes=payload.review_notes or "Awaiting human operator review.",
            detection_id=payload.detection_id,
            detection_detail_id=payload.detection_detail_id,
        )
    except ValueError as exc:
        if snapshot_path_str:
            Path(snapshot_path_str).unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        if snapshot_path_str:
            Path(snapshot_path_str).unlink(missing_ok=True)
        raise

    now_str = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    with monitoring_lock:
        monitoring_state["last_incident_time"] = now_str
        if monitoring_state["active"]:
            monitoring_state["incidents_count"] += 1
    database.log_health_event(
        "SECURITY", "ALERT", "WARNING", f"Operator flagged incident {alert['incident_code']}."
    )

    return {"success": True, "alert": alert}


@app.get("/alerts", tags=["Security Alert Management"])
async def list_alerts(
    status: Optional[str] = Query("ALL"),
    limit: int = Query(50, ge=1, le=200),
):
    """Retrieve security incident history with optional review status filter."""
    allowed_statuses = {"ALL", "NEW", "ACKNOWLEDGED", "RESOLVED", "DISMISSED"}
    if status and status.upper() not in allowed_statuses:
        raise HTTPException(status_code=400, detail="Unsupported alert status filter.")
    alerts = database.get_security_alerts(status_filter=status, limit=limit)
    for alert in alerts:
        snapshot_path = alert.get("snapshot_path")
        alert["snapshot_url"] = (
            f"/processed_images/{Path(snapshot_path).name}"
            if snapshot_path and Path(snapshot_path).is_file()
            else None
        )
    return {"total": len(alerts), "alerts": alerts}


@app.get("/alerts/{alert_id}", tags=["Security Alert Management"])
async def get_alert(alert_id: int):
    """Retrieve detailed audit record of a specific security incident."""
    alert = database.get_security_alert_by_id(alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert incident not found.")
    snapshot_path = alert.get("snapshot_path")
    alert["snapshot_url"] = (
        f"/processed_images/{Path(snapshot_path).name}"
        if snapshot_path and Path(snapshot_path).is_file()
        else None
    )
    return alert


@app.delete("/alerts/{alert_id}", tags=["Security Alert Management"])
async def delete_alert(alert_id: int):
    """Delete a specific security incident alert after operator confirmation."""
    current = database.get_security_alert_by_id(alert_id)
    if not current:
        raise HTTPException(status_code=404, detail="Alert incident not found.")
    if not database.delete_security_alert(alert_id):
        raise HTTPException(status_code=404, detail="Alert incident not found.")
    database.log_health_event("SECURITY", "ALERT", "INFO", f"Deleted alert {current['incident_code']}.")
    return {"deleted": True, "alert_id": alert_id}


@app.post("/alerts/{alert_id}/action", tags=["Security Alert Management"])
async def update_alert_action(alert_id: int, payload: AlertActionRequest):
    """Lifecycle actions: Acknowledge, Resolve, Dismiss, or Append Review Notes."""
    current = database.get_security_alert_by_id(alert_id)
    if not current:
        raise HTTPException(status_code=404, detail="Alert incident not found.")

    new_status = {
        "acknowledge": "ACKNOWLEDGED",
        "resolve": "RESOLVED",
        "dismiss": "DISMISSED",
        "update_notes": current["status"],
    }[payload.action]
    updated = database.update_security_alert_status(
        alert_id=alert_id,
        status=new_status,
        review_notes=payload.notes if payload.notes is not None else current.get("review_notes", ""),
    )
    database.log_health_event(
        "SECURITY", "ALERT", "INFO", f"Alert {alert_id} marked as {new_status}."
    )
    return {"success": True, "alert": updated}


@app.post("/alerts/{alert_id}/notify", tags=["Security Alert Management"])
async def notify_alert(alert_id: int, payload: AlertEmailAuthorizationRequest):
    """Send email only after a human has reviewed and explicitly authorized it."""
    alert = database.get_security_alert_by_id(alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert incident not found.")
    if not payload.confirm_send:
        raise HTTPException(status_code=400, detail="Explicit email authorization is required.")
    configured_token = os.getenv("ALERT_EMAIL_AUTH_TOKEN", "")
    if not configured_token:
        raise HTTPException(
            status_code=503,
            detail="Email escalation is disabled until ALERT_EMAIL_AUTH_TOKEN is configured.",
        )
    if not hmac.compare_digest(payload.authorization_token, configured_token):
        raise HTTPException(status_code=403, detail="Email authorization failed.")
    if alert["status"] not in {"ACKNOWLEDGED", "RESOLVED"}:
        raise HTTPException(
            status_code=409,
            detail="An operator must acknowledge or resolve the incident before emailing it.",
        )

    host = os.getenv("SMTP_HOST", "").strip()
    sender = os.getenv("SMTP_FROM", "").strip()
    recipients = [
        parseaddr(item.strip())[1]
        for item in os.getenv("ALERT_EMAIL_RECIPIENTS", "").split(",")
        if item.strip()
    ]
    try:
        port = int(os.getenv("SMTP_PORT", "587"))
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="SMTP_PORT must be an integer.") from exc
    if not host or not sender or not recipients or any(not item for item in recipients):
        raise HTTPException(
            status_code=503,
            detail="Email is disabled until SMTP and authorized recipients are configured.",
        )

    message = EmailMessage()
    message["Subject"] = f"Human-reviewed incident {alert['incident_code']}"
    message["From"] = sender
    message["To"] = ", ".join(recipients)
    message.set_content(
        "\n".join((
            f"Incident: {alert['incident_code']}",
            f"Severity: {alert['severity']}",
            f"UTC date/time: {alert['incident_date']} {alert['incident_time']}",
            f"Camera source: {alert['camera_source']}",
            f"Description: {alert['description']}",
            f"Review status: {alert['status']}",
            f"Review notes: {alert.get('review_notes') or 'None'}",
            f"Authorized by: {payload.authorized_by.strip()}",
        ))
    )
    try:
        with smtplib.SMTP(host, port, timeout=10) as smtp:
            if os.getenv("SMTP_STARTTLS", "true").strip().lower() in {"1", "true", "yes"}:
                smtp.starttls(context=ssl.create_default_context())
            username = os.getenv("SMTP_USERNAME", "")
            password = os.getenv("SMTP_PASSWORD", "")
            if username:
                smtp.login(username, password)
            smtp.send_message(message)
    except (OSError, smtplib.SMTPException) as exc:
        database.log_health_event("NOTIFICATION", "EMAIL", "RED", str(exc))
        raise HTTPException(status_code=502, detail="Configured email delivery failed.") from exc

    database.log_health_event(
        "NOTIFICATION",
        "EMAIL",
        "GREEN",
        f"Human-authorized email sent for {alert['incident_code']} by {payload.authorized_by.strip()}.",
    )
    return {"success": True, "recipient_count": len(recipients)}


# ==============================================================================
# System Health & Operational Telemetry
# ==============================================================================

@app.get("/system/health", tags=["System Diagnostics & Telemetry"])
async def system_health():
    """Return measured service, model, database, camera, and host health."""
    templates.env.get_template("index.html")
    cpu_pct = psutil.cpu_percent(interval=0.1)
    memory_pct = psutil.virtual_memory().percent
    disk = shutil.disk_usage(str(ROOT_DIR))
    disk_pct = round(disk.used / disk.total * 100, 1)

    conn = None
    try:
        conn = database.get_db_connection()
        conn.execute("SELECT 1").fetchone()
        db_status = "GREEN"
        db_message = "SQLite is responding."
    except sqlite3.Error as exc:
        db_status = "RED"
        db_message = f"SQLite error: {exc}"
    finally:
        if conn is not None:
            conn.close()

    model_entries = get_model_status()
    model_map = {entry["key"]: entry for entry in model_entries}
    custom_ready = bool(model_map.get("custom", {}).get("available"))
    available_model_count = sum(
        bool(model_map.get(key, {}).get("available"))
        for key in ("yolov8",)
    )
    models_status = (
        "GREEN" if custom_ready
        else "YELLOW" if available_model_count >= 1
        else "RED"
    )
    cnn_status = "GREEN" if callable(run_cnn_pipeline) else "RED"
    cnn_message = (
        "CNN feature-map module is available (educational visualization; not an object detector)."
        if cnn_status == "GREEN"
        else "CNN feature-map module is unavailable."
    )
    with monitoring_lock:
        state = dict(monitoring_state)
    if state["camera_connected"] and state["active"]:
        camera_status, camera_message = "GREEN", "Camera feed is active."
    elif state["last_error"]:
        camera_status, camera_message = "RED", state["last_error"]
    else:
        camera_status, camera_message = "YELLOW", "Camera is not active; start it from the dashboard."

    health_statuses = [
        db_status,
        models_status,
        cnn_status,
        camera_status,
        "YELLOW" if cpu_pct >= 85 or memory_pct >= 90 or disk_pct >= 90 else "GREEN",
    ]
    overall_status = (
        "RED" if "RED" in health_statuses
        else "YELLOW" if "YELLOW" in health_statuses
        else "GREEN"
    )
    now = datetime.datetime.now().astimezone()
    last_detection = None
    if db_status == "GREEN":
        latest_records = database.get_all_history(limit=1)
        if latest_records:
            record = latest_records[0]
            detection_utc = datetime.datetime.strptime(
                f"{record['detection_date']} {record['detection_time']}",
                "%Y-%m-%d %H:%M:%S",
            ).replace(tzinfo=datetime.timezone.utc)
            last_detection = {
                "timestamp_utc": detection_utc.isoformat(timespec="seconds"),
                "local_time": detection_utc.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                "detection_id": record["id"],
            }

    cuda_available = torch.cuda.is_available()
    gpu_info: Dict[str, Any] = {
        "available": cuda_available,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU Mode (No CUDA GPU detected)",
        "memory_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1) if cuda_available else 0.0,
        "memory_total_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1) if cuda_available else 0.0,
    }
    stats_now = database.get_dashboard_stats() if db_status == "GREEN" else {}
    effective_latency = float(state.get("last_inference_ms") or stats_now.get("avg_inference_time_ms") or 0.0)
    effective_fps = float(state.get("last_fps") or (round(1000.0 / effective_latency, 1) if effective_latency > 0 else 0.0))

    return {
        "status": overall_status,
        "backend": {"status": "GREEN", "service": "FastAPI ASGI", "version": app.version},
        "api": {"status": "GREEN", "message": "Health endpoint responded successfully."},
        "frontend": {"status": "GREEN", "template_engine": "Jinja2 + Bootstrap 5"},
        "database": {
            "status": db_status,
            "message": db_message,
            "path": str(database.DB_PATH),
        },
        "models": {
            "status": models_status,
            "default_model": DEFAULT_MODEL_KEY,
            "custom": custom_ready,
            "custom_file": model_map.get("custom", {}).get("file"),
            "custom_error": model_map.get("custom", {}).get("load_error"),
            "custom_classes": model_map.get("custom", {}).get("class_names", []),
            "yolov8": bool(model_map.get("yolov8", {}).get("available")),
            "yolo11": bool(model_map.get("yolo11", {}).get("available")),
            "yolov8_file": model_map.get("yolov8", {}).get("file"),
            "yolo11_file": model_map.get("yolo11", {}).get("file"),
            "yolov8_error": model_map.get("yolov8", {}).get("load_error"),
            "yolo11_error": model_map.get("yolo11", {}).get("load_error"),
        },
        "cnn": {"status": cnn_status, "message": cnn_message},
        "camera": {
            "status": camera_status,
            "message": camera_message,
            "source": state["camera_source"],
        },
        "webcam": {"status": camera_status, "message": camera_message},
        "hardware": {
            "cpu_percent": cpu_pct,
            "cpu_status": "GREEN" if cpu_pct < 85 else "YELLOW",
            "memory_percent": memory_pct,
            "memory_status": "GREEN" if memory_pct < 90 else "YELLOW",
            "disk_percent": disk_pct,
            "disk_status": "GREEN" if disk_pct < 90 else "YELLOW",
            "gpu": gpu_info,
        },
        "monitoring": {
            "status": "PAUSED" if state["paused"] else "ACTIVE" if state["active"] else "STOPPED",
            "session_code": state["session_code"],
            "frames_analyzed": state["frames_analyzed"],
            "fps": effective_fps,
            "inference_latency_ms": round(effective_latency, 2),
        },
        "last_error": state["last_error"],
        "last_detection": last_detection,
        "timestamp": now.isoformat(timespec="seconds"),
    }


class AppSettingsRequest(BaseModel):
    camera_index: int = Field(default=0, ge=0, le=10)
    camera_resolution: str = Field(default="640x480", pattern=r"^\d{3,4}x\d{3,4}$")
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.45, ge=0.10, le=0.90)
    frame_verification_threshold: int = Field(default=2, ge=1, le=10)
    active_model: str = Field(default="custom", pattern=r"^(custom|yolov8|yolo11|ensemble)$")
    alert_sound_enabled: bool = True
    browser_notifications_enabled: bool = True
    screenshot_storage_path: str = Field(default="processed_images", min_length=1, max_length=120)
    video_storage_path: str = Field(default="processed_videos", min_length=1, max_length=120)


@app.get("/settings", tags=["System Diagnostics & Telemetry"])
async def get_settings():
    saved = database.get_app_settings()
    saved["database_path"] = str(database.DB_PATH)
    saved["weights_path"] = str(_weight_path_for_key("custom")[0] or "runs/weapon_model/weights/best.pt")
    return {"success": True, "settings": saved}


@app.post("/settings", tags=["System Diagnostics & Telemetry"])
async def update_settings(payload: AppSettingsRequest):
    global WEAPON_CONFIRM_FRAMES, IOU_THRESHOLD
    saved = database.save_app_settings(payload.model_dump())
    WEAPON_CONFIRM_FRAMES = max(1, int(saved["frame_verification_threshold"]))
    IOU_THRESHOLD = min(0.90, max(0.10, float(saved.get("iou_threshold", 0.45))))
    saved["database_path"] = str(database.DB_PATH)
    saved["weights_path"] = str(_weight_path_for_key("custom")[0] or "runs/weapon_model/weights/best.pt")
    database.log_health_event("SETTINGS", "CONFIG", "INFO", "Updated runtime surveillance settings.")
    return {"success": True, "message": "Settings saved cleanly.", "settings": saved}


@app.post("/settings/reset", tags=["System Diagnostics & Telemetry"])
async def reset_settings():
    global WEAPON_CONFIRM_FRAMES, IOU_THRESHOLD
    saved = database.reset_app_settings()
    WEAPON_CONFIRM_FRAMES = max(1, int(saved["frame_verification_threshold"]))
    IOU_THRESHOLD = min(0.90, max(0.10, float(saved.get("iou_threshold", 0.45))))
    saved["database_path"] = str(database.DB_PATH)
    saved["weights_path"] = str(_weight_path_for_key("custom")[0] or "runs/weapon_model/weights/best.pt")
    database.log_health_event("SETTINGS", "CONFIG", "YELLOW", "Runtime settings reset to defaults.")
    return {"success": True, "message": "Settings restored to defaults.", "settings": saved}


@app.get("/system/health/events", tags=["System Diagnostics & Telemetry"])
async def system_health_events(limit: int = Query(20, ge=1, le=200)):
    events = database.get_health_events(limit)
    return {"events": events, "total": len(events)}


@app.post("/system/camera/release", tags=["System Diagnostics & Telemetry"])
async def release_camera_resources():
    """End the active backend session; browser tracks are stopped by the dashboard."""
    result = await stop_monitoring()
    database.log_health_event(
        "SYSTEM", "CAMERA", "YELLOW", "Camera release requested by the operator."
    )
    return {"success": True, "message": "Monitoring stopped and camera state released.", "result": result}


class ShutdownRequest(BaseModel):
    confirm: bool = False
    authorization_token: str = Field(default="", max_length=256)


@app.post("/system/shutdown", tags=["System Diagnostics & Telemetry"])
async def application_shutdown(payload: ShutdownRequest):
    """
    Stop only this application after confirmation and a configured admin token.
    """
    if not payload.confirm:
        raise HTTPException(
            status_code=400,
            detail="Shutdown requires explicit confirmation ('confirm': true).",
        )
    configured_token = os.getenv("ADMIN_SHUTDOWN_TOKEN", "")
    if not configured_token:
        raise HTTPException(
            status_code=503,
            detail="Application shutdown is disabled until ADMIN_SHUTDOWN_TOKEN is configured.",
        )
    if not hmac.compare_digest(payload.authorization_token, configured_token):
        raise HTTPException(status_code=403, detail="Administrator authorization failed.")

    await stop_monitoring()
    database.log_health_event(
        "SYSTEM", "SERVER", "INFO", "Authorized application shutdown requested."
    )
    asyncio.get_running_loop().call_later(
        1.0, os.kill, os.getpid(), signal.SIGTERM
    )

    return {
        "success": True,
        "message": "The application server is shutting down; the host computer will remain on.",
    }


def _is_port_available(host: str, port: int) -> bool:
    """Return True when *host*:*port* can be bound cleanly without address collision."""
    import socket

    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((probe_host, port), timeout=0.4):
            return False
    except OSError:
        pass

    bind_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        exclusive_flag = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        if exclusive_flag is not None:
            bind_sock.setsockopt(socket.SOL_SOCKET, exclusive_flag, 1)
        bind_sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        bind_sock.close()


def _select_server_port(host: str, preferred_port: int, allow_fallback: bool = True) -> int:
    """Use *preferred_port* when free, or scan nearby ports when fallback is enabled."""
    if _is_port_available(host, preferred_port):
        return preferred_port
    if not allow_fallback:
        return preferred_port
    for candidate in range(preferred_port + 1, preferred_port + 20):
        if _is_port_available(host, candidate):
            print(
                f"[INFO] Port {preferred_port} is already in use on {host}; "
                f"starting server on http://{host}:{candidate} instead."
            )
            return candidate
    return preferred_port


if __name__ == "__main__":
    import asyncio
    import sys
    import uvicorn

    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    server_host = os.getenv("HOST", "127.0.0.1")
    explicit_port = os.getenv("PORT")
    preferred_port = int(explicit_port or "8000")
    selected_port = _select_server_port(
        server_host,
        preferred_port,
        allow_fallback=explicit_port is None,
    )
    print(f"[INFO] Launching WEAPON SHIELD AI on http://{server_host}:{selected_port}")
    uvicorn.run(
        "app:app",
        host=server_host,
        port=selected_port,
        reload=os.getenv("RELOAD", "false").lower() == "true",
    )
