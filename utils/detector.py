"""
Multi-model YOLO detector supporting custom trained weapon weights (best.pt via WEAPON_MODEL_PATH),
YOLOv8, YOLO11, and Ensemble mode without silent generic-model substitution.
"""

import base64
import io
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from utils.models_engine import (
    DEFAULT_MODEL_KEY,
    _draw_bounding_boxes,
    _get_or_load,
    _weight_path_for_key,
    get_model_status,
)
from utils.preprocessor import (
    build_heatmap,
    compute_overall_threat,
    enhance_image,
    get_threat,
    is_weapon_class,
)

EXECUTION_DEVICE = os.getenv("EXECUTION_DEVICE", "").strip()
DEFAULT_IOU = float(os.getenv("IOU_THRESHOLD", "0.45"))


def _load(path_or_key: str) -> Optional[YOLO]:
    """Load either by known model key ('custom', 'yolov8', 'yolo11') or explicit file path."""
    key = path_or_key.lower()
    if key in {"custom", "yolov8", "yolo11"}:
        return _get_or_load(key)
    p = Path(path_or_key)
    if not p.is_file():
        return None
    return YOLO(str(p))


def available_models() -> Dict[str, bool]:
    statuses = {entry["key"]: entry["available"] for entry in get_model_status()}
    return {
        "custom": statuses.get("custom", False),
        "yolov8": statuses.get("yolov8", False),
        "yolo11": statuses.get("yolo11", False),
        "ensemble": statuses.get("yolov8", False) and statuses.get("yolo11", False),
    }


def _infer(model: YOLO, img_bgr: np.ndarray, conf: float, iou: float = DEFAULT_IOU) -> List[Dict[str, Any]]:
    """Run one YOLO model on an OpenCV BGR array and return standardized detections."""
    options: Dict[str, Any] = {"verbose": False, "conf": conf, "iou": iou}
    if EXECUTION_DEVICE and EXECUTION_DEVICE.lower() != "auto":
        options["device"] = EXECUTION_DEVICE
    results = model(img_bgr, **options)[0]
    dets: List[Dict[str, Any]] = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = str(results.names[cls_id])
        confidence = round(float(box.conf[0]), 4)
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        bw = round(abs(x2 - x1), 1)
        bh = round(abs(y2 - y1), 1)
        threat = get_threat(cls_name, confidence)
        dets.append({
            "class_id": cls_id,
            "class_name": cls_name,
            "confidence": confidence,
            "confidence_pct": round(confidence * 100.0, 1),
            "is_weapon": is_weapon_class(cls_name),
            "severity": threat["level"],
            "threat": threat,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "box_width": bw,
            "box_height": bh,
            "bbox": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": bw,
                "height": bh,
            },
        })
    return dets


def _nms_merge(dets: List[Dict[str, Any]], iou_thr: float = 0.5) -> List[Dict[str, Any]]:
    """IoU-based Non-Maximum Suppression to deduplicate ensemble detections."""
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d["confidence"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for d in dets:
        b1 = d["bbox"]
        suppress = False
        for k in kept:
            b2 = k["bbox"]
            xi1, yi1 = max(b1["x1"], b2["x1"]), max(b1["y1"], b2["y1"])
            xi2, yi2 = min(b1["x2"], b2["x2"]), min(b1["y2"], b2["y2"])
            inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
            a1 = (b1["x2"] - b1["x1"]) * (b1["y2"] - b1["y1"])
            a2 = (b2["x2"] - b2["x1"]) * (b2["y2"] - b2["y1"])
            iou = inter / (a1 + a2 - inter + 1e-6)
            if iou > iou_thr and d["class_name"].lower() == k["class_name"].lower():
                suppress = True
                break
        if not suppress:
            kept.append(d)
    return kept


def _draw_boxes(img_rgb: np.ndarray, dets: List[Dict[str, Any]]) -> np.ndarray:
    """Compatibility helper returning annotated RGB NumPy array."""
    annotated_bgr = _draw_bounding_boxes(img_rgb, dets)
    return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)


def detect(
    image: Image.Image,
    model_key: str = DEFAULT_MODEL_KEY,
    conf: float = 0.25,
    preprocess_mode: str = "none",
) -> Dict[str, Any]:
    """
    Run object / weapon detection using explicit model selection.
    Fails clearly if the selected model checkpoint is missing rather than falling back silently.
    """
    img_enhanced = enhance_image(image, preprocess_mode)
    img_rgb = np.array(img_enhanced.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    key = model_key.lower()
    if key == "ensemble":
        m_custom = _get_or_load("custom")
        m8 = _get_or_load("yolov8")
        m11 = _get_or_load("yolo11")
        if m_custom is None and m8 is None and m11 is None:
            raise FileNotFoundError("No YOLO model checkpoints are available for ensemble inference.")
        dets: List[Dict[str, Any]] = []
        used_parts: List[str] = []
        if m_custom is not None:
            dets += _infer(m_custom, img_bgr, conf)
            used_parts.append("Custom Weapon (best.pt)")
        if m8 is not None:
            dets += _infer(m8, img_bgr, conf)
            used_parts.append("YOLOv8n")
        if m11 is not None:
            dets += _infer(m11, img_bgr, conf)
            used_parts.append("YOLO11n")
        dets = _nms_merge(dets)
        model_used = " + ".join(used_parts) + " Ensemble"
        model_path = "ensemble"
    else:
        weight_path, path_err = _weight_path_for_key(key)
        if path_err:
            raise FileNotFoundError(path_err)
        model = _get_or_load(key)
        if model is None:
            raise FileNotFoundError(f"Could not load model '{key}' at '{weight_path}'.")
        dets = _infer(model, img_bgr, conf)
        model_used = {
            "custom": "Custom Trained Weapon Model (best.pt)",
            "yolov8": "YOLOv8n",
            "yolo11": "YOLO11n",
        }.get(key, key)
        model_path = str(weight_path)

    ann_rgb = _draw_boxes(img_rgb.copy(), dets)
    ann_b64 = _to_base64(ann_rgb)
    h, w = img_rgb.shape[:2]
    heatmap_b64 = _heatmap_b64(dets, ann_rgb, w, h)
    overall_threat = compute_overall_threat(dets)
    weapon_dets = [d for d in dets if d["is_weapon"]]

    return {
        "success": True,
        "model_key": key,
        "model_used": model_used,
        "model_path": model_path,
        "total_detections": len(dets),
        "detections": dets,
        "weapon_detected": len(weapon_dets) > 0,
        "weapon_count": len(weapon_dets),
        "weapon_detections": weapon_dets,
        "overall_threat": overall_threat,
        "annotated_image": f"data:image/jpeg;base64,{ann_b64}",
        "heatmap_image": f"data:image/png;base64,{heatmap_b64}",
        "preprocess_mode": preprocess_mode,
    }


def _to_base64(img_rgb: np.ndarray) -> str:
    pil = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def _heatmap_b64(dets: List[Dict[str, Any]], base_rgb: np.ndarray, w: int, h: int) -> str:
    if not dets:
        pil = Image.fromarray(base_rgb)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    heat_bgra = build_heatmap(dets, w, h)
    base_bgra = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGRA)
    alpha = heat_bgra[:, :, 3:4].astype(float) / 255.0
    blended = (base_bgra[:, :, :3] * (1 - alpha) + heat_bgra[:, :, :3] * alpha).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
