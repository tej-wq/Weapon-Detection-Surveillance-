"""
Model Engine for Real-Time Weapon Detection Surveillance System.
Manages custom trained weapon checkpoints (`best.pt` via WEAPON_MODEL_PATH),
YOLOv8/YOLO11 architectures, BGR/RGB channel fidelity, threat scoring, and visualization.
"""

import base64
import io
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
(ROOT_DIR / ".ultralytics" / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT_DIR / ".ultralytics"))

from ultralytics import YOLO

from utils.preprocessor import compute_overall_threat, enhance_image, get_threat, is_weapon_class, pil_to_cv2

logger = logging.getLogger(__name__)

EXPECTED_WEAPON_CLASSES = {"rifle", "knife", "pistol", "shot-gun", "submachine-gun"}
DEFAULT_WEAPON_MODEL_REL = Path("runs") / "weapon_model" / "weights" / "best.pt"
DEFAULT_KNIFE_SPECIALIST_REL = Path("runs") / "weapon_model_v9" / "weights" / "best.pt"
DEFAULT_MODEL_KEY = os.getenv("DEFAULT_MODEL", "custom").strip().lower() or "custom"
EXECUTION_DEVICE = os.getenv("EXECUTION_DEVICE", "").strip()
DEFAULT_IOU = float(os.getenv("IOU_THRESHOLD", "0.45"))
CUSTOM_INFER_IMGSZ = int(os.getenv("WEAPON_MODEL_IMGSZ", "416"))

_LOADED_MODELS: Dict[str, Tuple[str, float, YOLO]] = {}
_MODEL_LOCK = threading.RLock()


def _resolve_candidate_path(raw: str) -> Path:
    p = Path(raw.strip())
    return (p if p.is_absolute() else ROOT_DIR / p).resolve()


def discover_weapon_checkpoints() -> List[Dict[str, Any]]:
    """
    Search runs/, models/, backup/, and WEAPON_MODEL_PATH for candidate best.pt checkpoints.
    """
    candidates: List[Path] = []
    seen = set()

    env_path = os.getenv("WEAPON_MODEL_PATH", "").strip()
    if env_path:
        p = _resolve_candidate_path(env_path)
        candidates.append(p)
        seen.add(str(p))

    default_best = (ROOT_DIR / DEFAULT_WEAPON_MODEL_REL).resolve()
    if str(default_best) not in seen:
        candidates.append(default_best)
        seen.add(str(default_best))

    for search_dir in (ROOT_DIR / "runs", ROOT_DIR / "models", ROOT_DIR / "backup"):
        if search_dir.is_dir():
            for pt in sorted(search_dir.rglob("best.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
                rp = pt.resolve()
                if str(rp) not in seen:
                    candidates.append(rp)
                    seen.add(str(rp))

    found: List[Dict[str, Any]] = []
    for cand in candidates:
        if cand.is_file():
            found.append({
                "path": str(cand),
                "size_mb": round(cand.stat().st_size / (1024 * 1024), 2),
                "modified_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(cand.stat().st_mtime)),
            })
    return found


def resolve_custom_model_path() -> Tuple[Path, bool]:
    """
    Return (resolved_path, configured_via_env).
    Never silently substitutes generic yolov8n.pt / yolo11n.pt checkpoints.
    """
    env_path = os.getenv("WEAPON_MODEL_PATH", "").strip()
    if env_path:
        return _resolve_candidate_path(env_path), True

    default_best = (ROOT_DIR / DEFAULT_WEAPON_MODEL_REL).resolve()
    if default_best.is_file():
        return default_best, False

    for search_dir in (ROOT_DIR / "runs", ROOT_DIR / "models", ROOT_DIR / "backup"):
        if search_dir.is_dir():
            pts = sorted(search_dir.rglob("best.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
            if pts:
                return pts[0].resolve(), False

    return default_best, False


MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "custom": {
        "display_name": "Custom Trained Weapon Model (best.pt)",
        "version": "YOLOv8 Custom Weapon Checkpoint",
        "file": str(DEFAULT_WEAPON_MODEL_REL).replace("\\", "/"),
        "description": "Custom trained weapon detection model targeting Rifle, knife, pistol, shot-gun, and submachine-gun.",
        "default_imgsz": CUSTOM_INFER_IMGSZ,
        "input_resolution": f"{CUSTOM_INFER_IMGSZ}x{CUSTOM_INFER_IMGSZ}",
        "backbone": "CSPDarknet53 with C2f (Fine-Tuned)",
        "head": "Decoupled 5-Class Weapon Detection Head",
        "params": "~3.0M (Nano)",
        "target_objects": "5 Weapon Classes: Rifle, knife, pistol, shot-gun, submachine-gun",
    },
    "yolov8": {
        "display_name": "Ultralytics YOLOv8 Nano (Baseline)",
        "version": "YOLOv8.2 (COCO Baseline)",
        "file": "yolov8n.pt",
        "description": "Pretrained COCO baseline model featuring C2f modules and decoupled head (80 general classes).",
        "default_imgsz": 640,
        "input_resolution": "640x640",
        "backbone": "Modified CSPDarknet53 with C2f",
        "head": "Decoupled Anchor-Free Detection Head",
        "params": "3.2 Million",
        "target_objects": "80 COCO Classes (baseline comparison only)",
    },
    "yolo11": {
        "display_name": "Ultralytics YOLO11 Nano (Baseline)",
        "version": "YOLO11.0 (COCO Baseline)",
        "file": "yolo11n.pt",
        "description": "Pretrained COCO baseline featuring C3k2 blocks and C2PSA self-attention (80 general classes).",
        "default_imgsz": 640,
        "input_resolution": "640x640",
        "backbone": "Optimized CSP with C3k2 & C2PSA Attention",
        "head": "High-Efficiency Decoupled Head",
        "params": "2.6 Million",
        "target_objects": "80 COCO Classes (baseline comparison only)",
    },
}


def reload_models() -> None:
    """Clear the cached YOLO weights so updated checkpoints reload immediately."""
    with _MODEL_LOCK:
        _LOADED_MODELS.clear()


def available_models() -> Dict[str, bool]:
    """Return boolean availability flags for each model key."""
    custom_path, custom_err = _weight_path_for_key("custom")
    v8_path, v8_err = _weight_path_for_key("yolov8")
    v11_path, v11_err = _weight_path_for_key("yolo11")
    v8_ok = bool(v8_path and v8_path.is_file() and v8_err is None)
    v11_ok = bool(v11_path and v11_path.is_file() and v11_err is None)
    custom_ok = bool(custom_path and custom_path.is_file() and custom_err is None)
    return {
        "custom": custom_ok,
        "yolov8": v8_ok,
        "yolo11": v11_ok,
        "ensemble": custom_ok or (v8_ok and v11_ok),
    }


def _weight_path_for_key(model_key: str) -> Tuple[Optional[Path], Optional[str]]:
    key = model_key.lower()
    if key == "custom":
        path, via_env = resolve_custom_model_path()
        if not path.is_file():
            hint = (
                f"WEAPON_MODEL_PATH='{path}'" if via_env
                else f"'{path}' (or set WEAPON_MODEL_PATH in .env)"
            )
            return path, (
                f"Trained custom weapon checkpoint best.pt was not found at {hint}. "
                "Please place your trained best.pt at runs/weapon_model/weights/best.pt, "
                "set WEAPON_MODEL_PATH, or run training (`python train.py --data dataset/data.yaml --model yolov8`)."
            )
        return path, None
    if key in MODEL_CONFIGS:
        p = _resolve_candidate_path(MODEL_CONFIGS[key]["file"])
        if not p.is_file():
            return p, f"Baseline weights '{p}' for model '{key}' could not be located."
        return p, None
    return None, f"Unsupported model key: '{model_key}'."


def verify_weapon_classes(model: YOLO) -> Tuple[bool, List[str], List[str]]:
    """Verify loaded model class names against the 5 weapon categories."""
    raw_names = getattr(model, "names", {})
    if isinstance(raw_names, dict):
        names_list = [str(raw_names[k]) for k in sorted(raw_names.keys())]
    elif isinstance(raw_names, (list, tuple)):
        names_list = [str(n) for n in raw_names]
    else:
        names_list = []

    norm_loaded = {n.strip().lower() for n in names_list}
    missing = sorted(EXPECTED_WEAPON_CLASSES - norm_loaded)
    return len(missing) == 0, names_list, missing


def get_model_status() -> List[Dict[str, Any]]:
    """Return path, version, verification state, class names, and availability for every model."""
    status_list: List[Dict[str, Any]] = []
    for key, cfg in MODEL_CONFIGS.items():
        weight_path, path_error = _weight_path_for_key(key)
        exists = bool(weight_path and weight_path.is_file())
        classes_count = 0
        class_names: List[str] = []
        weapon_verified = False
        missing_weapon_classes: List[str] = []
        load_error = path_error

        if exists and weight_path is not None:
            try:
                m = _get_or_load(key)
                if m is not None and hasattr(m, "names"):
                    weapon_verified, class_names, missing_weapon_classes = verify_weapon_classes(m)
                    classes_count = len(class_names)
                    if key == "custom" and not weapon_verified:
                        load_error = (
                            f"Checkpoint at '{weight_path}' loaded with classes {class_names}, "
                            f"missing expected weapon classes: {missing_weapon_classes}."
                        )
            except Exception as exc:
                load_error = str(exc)

        status_list.append({
            "key": key,
            "is_default": key == DEFAULT_MODEL_KEY,
            "display_name": cfg["display_name"],
            "version": cfg["version"],
            "file": str(weight_path) if weight_path else cfg["file"],
            "available": exists and (load_error is None or (key == "custom" and weapon_verified)),
            "weights_found": exists,
            "status": "READY" if (exists and load_error is None) else ("WARNING" if exists else "MISSING"),
            "load_error": load_error,
            "classes_count": classes_count,
            "class_names": class_names,
            "weapon_classes_verified": weapon_verified,
            "missing_weapon_classes": missing_weapon_classes,
            "description": cfg["description"],
            "backbone": cfg["backbone"],
            "head": cfg["head"],
            "params": cfg["params"],
            "target_objects": cfg["target_objects"],
        })
    return status_list


def _get_or_load(model_key: str) -> Optional[YOLO]:
    """Load an explicitly selected checkpoint without silently substituting another."""
    key = model_key.lower()
    if key not in MODEL_CONFIGS:
        return None

    weight_path, path_error = _weight_path_for_key(key)
    if path_error or weight_path is None or not weight_path.is_file():
        return None

    mtime = weight_path.stat().st_mtime
    with _MODEL_LOCK:
        cached = _LOADED_MODELS.get(key)
        if cached is not None:
            cached_path, cached_mtime, cached_model = cached
            if cached_path == str(weight_path) and cached_mtime == mtime:
                return cached_model
        model = YOLO(str(weight_path))
        _LOADED_MODELS[key] = (str(weight_path), mtime, model)
        return model


def _get_closeup_knife_model() -> Optional[YOLO]:
    """Load the fine-tuned close-up handheld knife specialist checkpoint if available."""
    env_knife = os.getenv("KNIFE_SPECIALIST_MODEL_PATH", "").strip()
    path = _resolve_candidate_path(env_knife) if env_knife else (ROOT_DIR / DEFAULT_KNIFE_SPECIALIST_REL).resolve()
    if not path.is_file():
        return None
    mtime = path.stat().st_mtime
    with _MODEL_LOCK:
        cached = _LOADED_MODELS.get("knife_specialist")
        if cached is not None:
            cached_path, cached_mtime, cached_model = cached
            if cached_path == str(path) and cached_mtime == mtime:
                return cached_model
        model = YOLO(str(path))
        _LOADED_MODELS["knife_specialist"] = (str(path), mtime, model)
        return model


def _extract_closeup_knife_detections(
    img_bgr: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
) -> List[Dict[str, Any]]:
    """Run close-up handheld knife detection anywhere in frame without overriding primary gun classes."""
    knife_model = _get_closeup_knife_model()
    if knife_model is None:
        return []
    opts: Dict[str, Any] = {
        "conf": max(0.45, float(conf_threshold)),
        "iou": min(0.40, float(iou_threshold)),
        "imgsz": CUSTOM_INFER_IMGSZ,
        "verbose": False,
    }
    if EXECUTION_DEVICE and EXECUTION_DEVICE.lower() != "auto":
        opts["device"] = EXECUTION_DEVICE
    knife_res = knife_model(img_bgr, **opts)[0]
    knives: List[Dict[str, Any]] = []
    for det in _extract_detections(knife_res):
        if det["class_name"].strip().lower() == "knife":
            det["is_weapon"] = True
            knives.append(det)
    return knives


WEAPON_BOX_COLORS = {
    "rifle":          (0, 0, 235),    # Crimson Red (BGR)
    "shot-gun":       (0, 0, 235),
    "submachine-gun": (0, 0, 200),
    "pistol":         (0, 90, 255),   # Bright Red-Orange (BGR)
    "knife":          (0, 165, 255),  # Amber-Orange (BGR)
}
NON_WEAPON_COLORS = [
    (52, 152, 219),
    (46, 204, 113),
    (155, 89, 182),
    (26, 188, 156),
    (255, 107, 129),
]


def _extract_detections(results: Any) -> List[Dict[str, Any]]:
    detections: List[Dict[str, Any]] = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = str(results.names.get(cls_id, f"class_{cls_id}"))
        conf = float(box.conf[0])
        x1, y1, x2, y2 = [round(float(coord), 1) for coord in box.xyxy[0].tolist()]
        bw = round(abs(x2 - x1), 1)
        bh = round(abs(y2 - y1), 1)

        threat = get_threat(cls_name, conf)
        weapon_flag = is_weapon_class(cls_name)
        detections.append({
            "class_id": cls_id,
            "class_name": cls_name,
            "confidence": round(conf, 4),
            "confidence_pct": round(conf * 100.0, 1),
            "is_weapon": weapon_flag,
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
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def _resolve_infer_imgsz(model_key: str, model: YOLO) -> int:
    """Resolve inference image size; custom checkpoints run at least CUSTOM_INFER_IMGSZ (416) for finer localization."""
    key = model_key.lower()
    if key == "custom":
        ckpt = getattr(model, "ckpt", None)
        if isinstance(ckpt, dict):
            train_args = ckpt.get("train_args")
            if isinstance(train_args, dict) and train_args.get("imgsz"):
                try:
                    val = int(train_args["imgsz"])
                    if val >= 160:
                        return max(CUSTOM_INFER_IMGSZ, val)
                except (TypeError, ValueError):
                    pass
    return int(MODEL_CONFIGS.get(key, {}).get("default_imgsz", 640))


def _bbox_iou(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    ix1 = max(float(a["x1"]), float(b["x1"]))
    iy1 = max(float(a["y1"]), float(b["y1"]))
    ix2 = min(float(a["x2"]), float(b["x2"]))
    iy2 = min(float(a["y2"]), float(b["y2"]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (float(a["x2"]) - float(a["x1"])) * (float(a["y2"]) - float(a["y1"])))
    area_b = max(1e-6, (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"])))
    return inter / (area_a + area_b - inter)


HARMLESS_LOOKALIKE_CLASSES = {
    "cell phone",
    "remote",
    "bottle",
    "cup",
    "book",
    "laptop",
    "keyboard",
    "mouse",
    "handbag",
    "backpack",
    "suitcase",
    "umbrella",
}


def _extract_coco_context(
    img_bgr: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Detect SAFE person bounding boxes, harmless everyday lookalike objects
    (e.g. mobile phones, bottles, remotes), and complementary COCO knife objects (class 43)
    using the baseline YOLOv8 COCO weights when running custom weapon surveillance.
    """
    coco_model = _get_or_load("yolov8")
    if coco_model is None:
        return [], [], []

    opts: Dict[str, Any] = {
        "conf": min(0.20, conf_threshold),
        "iou": iou_threshold,
        "imgsz": 416,
        "verbose": False,
    }
    if EXECUTION_DEVICE and EXECUTION_DEVICE.lower() != "auto":
        opts["device"] = EXECUTION_DEVICE
    coco_res = coco_model(img_bgr, **opts)[0]
    persons: List[Dict[str, Any]] = []
    coco_knives: List[Dict[str, Any]] = []
    harmless_objects: List[Dict[str, Any]] = []
    for det in _extract_detections(coco_res):
        cname = det["class_name"].strip().lower()
        if cname == "person" and det["confidence"] >= max(0.35, conf_threshold * 0.9):
            det["is_weapon"] = False
            persons.append(det)
        elif cname == "knife" and det["confidence"] >= max(0.24, conf_threshold * 0.78):
            det["is_weapon"] = True
            coco_knives.append(det)
        elif cname in HARMLESS_LOOKALIKE_CLASSES and det["confidence"] >= (0.20 if cname == "cell phone" else 0.30):
            det["is_weapon"] = False
            harmless_objects.append(det)
    return persons, coco_knives, harmless_objects


def _filter_false_positive_weapons(
    weapon_dets: List[Dict[str, Any]],
    persons: List[Dict[str, Any]],
    harmless_objects: List[Dict[str, Any]],
    frame_w: int,
    frame_h: int,
) -> List[Dict[str, Any]]:
    """
    Suppress full-frame, person-wrapping, and harmless-lookalike (e.g. cell phone / bottle)
    false positives when running weapon detection in real-world rooms.
    """
    frame_area = max(1.0, float(frame_w * frame_h))
    filtered: List[Dict[str, Any]] = []
    for det in weapon_dets:
        bw = max(0.0, float(det["x2"]) - float(det["x1"]))
        bh = max(0.0, float(det["y2"]) - float(det["y1"]))
        area_ratio = (bw * bh) / frame_area
        conf = float(det["confidence"])

        if area_ratio > 0.78 and conf < 0.50:
            continue
        if harmless_objects:
            det_area = max(1e-6, bw * bh)
            suppressed_by_harmless = False
            for ho in harmless_objects:
                ho_name = str(ho.get("class_name", "")).strip().lower()
                ho_conf = float(ho["confidence"])
                ix1 = max(float(det["x1"]), float(ho["x1"]))
                iy1 = max(float(det["y1"]), float(ho["y1"]))
                ix2 = min(float(det["x2"]), float(ho["x2"]))
                iy2 = min(float(det["y2"]), float(ho["y2"]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                ho_area = max(1e-6, (float(ho["x2"]) - float(ho["x1"])) * (float(ho["y2"]) - float(ho["y1"])))
                iou = inter / (det_area + ho_area - inter)
                det_in_ho = inter / det_area
                ho_in_det = inter / ho_area
                if ho_name == "cell phone":
                    same_object = (
                        iou >= 0.30
                        or (det_in_ho >= 0.55 and ho_in_det >= 0.25)
                        or (ho_in_det >= 0.70 and det_in_ho >= 0.30)
                    )
                    if same_object and conf < 0.90 and conf <= (ho_conf + 0.50):
                        suppressed_by_harmless = True
                        break
                elif conf < 0.70 and iou >= 0.55 and conf <= (ho_conf + 0.10):
                    suppressed_by_harmless = True
                    break
            if suppressed_by_harmless:
                continue
        filtered.append(det)
    return filtered


def _associate_weapons_with_persons(
    detections: List[Dict[str, Any]],
    img_bgr: Optional[np.ndarray] = None,
) -> bool:
    """
    Spatially associate detected weapons with nearby/carrying people using pure
    bounding-box geometry so weapons remain marked even in the presence of humans.
    """
    persons = [d for d in detections if str(d.get("class_name", "")).strip().lower() == "person"]
    weapons = [d for d in detections if d.get("is_weapon")]

    for p in persons:
        p["carrying_weapon"] = False
        p["spatial_relationship"] = "person_no_visible_weapon"
        p["person_association"] = {
            "relationship": "person_no_visible_weapon",
            "label": "NO VISIBLE WEAPON DETECTED",
        }

    for w in weapons:
        w["person_with_weapon"] = False
        w["spatial_relationship"] = "weapon_without_reliable_person_association"
        w["person_association"] = {
            "relationship": "weapon_without_reliable_person_association",
            "label": "Weapon detected without reliable person association",
        }
        wx1, wy1, wx2, wy2 = float(w["x1"]), float(w["y1"]), float(w["x2"]), float(w["y2"])
        w_cx = 0.5 * (wx1 + wx2)
        w_cy = 0.5 * (wy1 + wy2)
        best_match = None
        best_score = -1.0
        best_rel = "weapon_without_reliable_person_association"
        for idx, p in enumerate(persons):
            px1, py1, px2, py2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
            pw = max(1.0, px2 - px1)
            ph = max(1.0, py2 - py1)
            margin = 0.18 * max(pw, ph)
            strictly_inside = px1 <= w_cx <= px2 and py1 <= w_cy <= py2
            in_expanded = (px1 - margin) <= w_cx <= (px2 + margin) and (py1 - margin) <= w_cy <= (py2 + margin)
            iou = _bbox_iou(w, p)
            p_cx, p_cy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
            dist = float(np.hypot(w_cx - p_cx, w_cy - p_cy))
            diag = float(np.hypot(pw, ph))

            if in_expanded or iou > 0.0 or dist <= 0.75 * diag:
                score = iou + (1.0 if in_expanded else 0.0) - (dist / max(1.0, diag))
                if score > best_score:
                    best_score = score
                    best_match = (idx, p)
                    best_rel = "weapon_within_person_box" if strictly_inside else "weapon_near_body"
            elif dist <= 0.92 * diag and best_match is None:
                best_rel = "uncertain_association"

        if best_match is not None:
            idx, p = best_match
            p["carrying_weapon"] = True
            p["spatial_relationship"] = best_rel
            p["person_association"] = {
                "relationship": best_rel,
                "label": best_rel.replace("_", " ").title(),
            }
            w["person_with_weapon"] = True
            w["spatial_relationship"] = best_rel
            w["associated_person"] = {
                "person_index": idx,
                "confidence": p["confidence"],
                "bbox": p["bbox"],
                "relationship": best_rel,
            }
            w["person_association"] = {
                "relationship": best_rel,
                "label": best_rel.replace("_", " ").title(),
                "person_index": idx,
                "person_confidence": p["confidence"],
                "person_bbox": p["bbox"],
            }
        elif best_rel == "uncertain_association":
            w["spatial_relationship"] = "uncertain_association"
            w["person_association"] = {
                "relationship": "uncertain_association",
                "label": "Uncertain association",
            }
    return False


def infer_bgr_detections(
    img_bgr: np.ndarray,
    model_key: str = DEFAULT_MODEL_KEY,
    confidence_threshold: float = 0.35,
    iou_threshold: float = DEFAULT_IOU,
    auto_enhance: bool = True,
    include_person_context: bool = True,
) -> Tuple[List[Dict[str, Any]], int, str]:
    """
    Shared BGR inference entry point for image, live webcam, recorded video, and stream routes.
    Returns (detections, infer_imgsz, preprocess_mode).
    """
    model = _get_or_load(model_key)
    if model is None:
        raise RuntimeError(f"Model weights for '{model_key}' could not be loaded.")

    infer_imgsz = _resolve_infer_imgsz(model_key, model)
    h, w = img_bgr.shape[:2]

    inference_options: Dict[str, Any] = {
        "conf": confidence_threshold,
        "iou": iou_threshold,
        "imgsz": infer_imgsz,
        "verbose": False,
    }
    if EXECUTION_DEVICE and EXECUTION_DEVICE.lower() != "auto":
        inference_options["device"] = EXECUTION_DEVICE

    results = model(img_bgr, **inference_options)[0]
    raw_dets = _extract_detections(results)
    preprocess_mode = "none"

    persons: List[Dict[str, Any]] = []
    coco_knives: List[Dict[str, Any]] = []
    harmless_objects: List[Dict[str, Any]] = []
    if model_key.lower() == "custom" and include_person_context:
        persons, coco_knives, harmless_objects = _extract_coco_context(
            img_bgr, confidence_threshold, iou_threshold
        )
        custom_weapons = _filter_false_positive_weapons(
            raw_dets, persons, harmless_objects, w, h
        )
    else:
        custom_weapons = raw_dets

    # If a person is present and 416px found 0 weapons, check 640px for smaller/held pistols or rifles first.
    if model_key.lower() == "custom" and not custom_weapons and persons and infer_imgsz < 640:
        hi_opts = dict(inference_options)
        hi_opts["imgsz"] = 640
        hi_raw = _extract_detections(model(img_bgr, **hi_opts)[0])
        hi_weapons = (
            _filter_false_positive_weapons(hi_raw, persons, harmless_objects, w, h)
            if include_person_context
            else hi_raw
        )
        if hi_weapons:
            custom_weapons = hi_weapons
            infer_imgsz = 640
            preprocess_mode = "highres_640"

    # Merge multi-orientation handheld knife detections without overriding primary gun detections.
    if model_key.lower() == "custom":
        knife_cands = _extract_closeup_knife_detections(img_bgr, confidence_threshold, iou_threshold)
        if include_person_context:
            knife_cands = _filter_false_positive_weapons(knife_cands, persons, harmless_objects, w, h)
        for k_det in knife_cands:
            if not any(_bbox_iou(k_det, wd) > 0.25 for wd in custom_weapons):
                custom_weapons.append(k_det)

    # Apply CLAHE fallback ONLY on dark/underexposed frames (< 95 mean luma) with 0 weapons.
    if not custom_weapons and auto_enhance:
        mean_luma = float(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).mean())
        if mean_luma < 95.0:
            clahe_pil = enhance_image(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)), "clahe")
            clahe_bgr = pil_to_cv2(clahe_pil)
            clahe_results = model(clahe_bgr, **inference_options)[0]
            clahe_raw = _extract_detections(clahe_results)
            if model_key.lower() == "custom":
                for k_det in _extract_closeup_knife_detections(clahe_bgr, confidence_threshold, iou_threshold):
                    if not any(_bbox_iou(k_det, cd) > 0.25 for cd in clahe_raw):
                        clahe_raw.append(k_det)
            clahe_weapons = (
                _filter_false_positive_weapons(clahe_raw, persons, harmless_objects, w, h)
                if model_key.lower() == "custom" and include_person_context
                else clahe_raw
            )
            if clahe_weapons:
                custom_weapons = clahe_weapons
                preprocess_mode = "auto_clahe"

    detections = list(custom_weapons)
    if model_key.lower() == "custom" and include_person_context:
        for knife_det in _filter_false_positive_weapons(coco_knives, persons, harmless_objects, w, h):
            if not any(_bbox_iou(knife_det, wd) > 0.35 for wd in custom_weapons):
                detections.append(knife_det)
        for ho in harmless_objects:
            if float(ho.get("confidence", 0.0)) >= 0.30:
                if not any(_bbox_iou(ho, wd) > 0.35 for wd in detections):
                    detections.append(ho)
        detections.extend(persons)
        _associate_weapons_with_persons(detections, img_bgr=img_bgr)
        detections.sort(key=lambda d: (0 if d.get("is_weapon") else 1, -float(d.get("confidence", 0.0))))

    return detections, infer_imgsz, preprocess_mode


def run_inference(
    image: Image.Image,
    model_key: str = DEFAULT_MODEL_KEY,
    confidence_threshold: float = 0.25,
    iou_threshold: float = DEFAULT_IOU,
    auto_enhance: bool = True,
) -> Dict[str, Any]:
    """
    Execute YOLO inference on a PIL image (properly converted to OpenCV BGR),
    with person-aware false-positive suppression and dark-frame CLAHE fallback,
    returning structured detections, threat assessment, and annotated JPEG base64.
    """
    t_start = time.perf_counter()
    weight_path, path_error = _weight_path_for_key(model_key)
    if path_error:
        return {
            "success": False,
            "error": path_error,
            "model_key": model_key,
            "model_path": str(weight_path) if weight_path else None,
            "detections": [],
        }

    try:
        model = _get_or_load(model_key)
    except Exception as exc:
        logger.exception("Failed to load model %s", model_key)
        return {
            "success": False,
            "error": f"Model '{model_key}' failed to load from '{weight_path}': {exc}",
            "model_key": model_key,
            "model_path": str(weight_path),
            "detections": [],
        }
    if model is None:
        return {
            "success": False,
            "error": f"Model weights for '{model_key}' could not be located at '{weight_path}'.",
            "model_key": model_key,
            "model_path": str(weight_path),
            "detections": [],
        }

    # IMPORTANT: Ultralytics expects OpenCV BGR order for np.ndarray inputs!
    img_rgb = np.array(image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    try:
        detections, infer_imgsz, preprocess_mode = infer_bgr_detections(
            img_bgr,
            model_key=model_key,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            auto_enhance=auto_enhance,
            include_person_context=True,
        )
    except Exception as exc:
        logger.exception("Inference failed for model %s", model_key)
        return {
            "success": False,
            "error": f"Inference failed for model '{model_key}': {exc}",
            "model_key": model_key,
            "model_path": str(weight_path),
            "detections": [],
        }

    inference_time_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    weapon_detections = [d for d in detections if d["is_weapon"]]
    person_detections = [
        d for d in detections if str(d.get("class_name", "")).strip().lower() == "person"
    ]
    person_with_weapon = any(bool(d.get("person_with_weapon")) for d in weapon_detections)
    top_weapon = max(weapon_detections, key=lambda d: float(d.get("confidence", 0.0))) if weapon_detections else None
    top_obj = top_weapon or (max(detections, key=lambda d: float(d.get("confidence", 0.0))) if detections else None)
    if person_with_weapon:
        surveillance_status_label = "PERSON DETECTED WITH WEAPON"
    elif weapon_detections:
        surveillance_status_label = "WEAPON DETECTED"
    elif person_detections:
        surveillance_status_label = "NO VISIBLE WEAPON DETECTED (PERSON SAFE)"
    else:
        surveillance_status_label = "NO VISIBLE WEAPON DETECTED"

    top_person_assoc = (
        top_weapon.get("person_association")
        if top_weapon and top_weapon.get("person_association")
        else (
            {"relationship": "person_no_visible_weapon", "label": "NO VISIBLE WEAPON DETECTED"}
            if person_detections
            else {"relationship": "none", "label": "NO VISIBLE WEAPON DETECTED"}
        )
    )

    overall_threat = compute_overall_threat(detections)
    classes_detected = sorted({d["class_name"] for d in detections})

    annotated_bgr = _draw_bounding_boxes(img_rgb.copy(), detections)
    original_b64 = _pil_to_base64(image.convert("RGB"))
    annotated_b64 = _cv2_to_base64(annotated_bgr)

    avg_conf = (
        sum(d["confidence"] for d in detections) / len(detections)
        if detections else 0.0
    )
    _, class_names_list, _ = verify_weapon_classes(model)

    return {
        "success": True,
        "model_key": model_key,
        "model_name": MODEL_CONFIGS.get(model_key, {}).get("display_name", model_key),
        "model_version": MODEL_CONFIGS.get(model_key, {}).get("version", model_key),
        "model_path": str(weight_path),
        "model_classes": class_names_list,
        "inference_imgsz": infer_imgsz,
        "preprocess_mode": preprocess_mode,
        "inference_time_ms": inference_time_ms,
        "total_detections": len(detections),
        "detected_classes": classes_detected,
        "detected_class": top_obj["class_name"] if top_obj else "NONE",
        "confidence": float(top_obj["confidence"]) if top_obj else 0.0,
        "bounding_box": top_obj["bbox"] if top_obj else None,
        "person_association": top_person_assoc,
        "weapon_detected": len(weapon_detections) > 0,
        "weapon_count": len(weapon_detections),
        "weapon_detections": weapon_detections,
        "person_detected": len(person_detections) > 0,
        "person_count": len(person_detections),
        "person_with_weapon": person_with_weapon,
        "surveillance_status_label": surveillance_status_label,
        "overall_threat": overall_threat,
        "avg_confidence": round(avg_conf, 4),
        "detections": detections,
        "original_image_base64": original_b64,
        "annotated_image_base64": annotated_b64,
        "annotated_image": annotated_b64,
    }


def _draw_bounding_boxes(img_rgb: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    """Draws bounding boxes (person/context first, weapon boxes prominently on top) and returns BGR."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ordered = sorted(
        detections,
        key=lambda d: (1 if bool(d.get("is_weapon", is_weapon_class(str(d.get("class_name", ""))))) else 0),
    )

    for det in ordered:
        b = det["bbox"]
        cid = int(det.get("class_id", 0))
        cname = str(det.get("class_name", "object"))
        conf_pct = det.get("confidence_pct", round(float(det.get("confidence", 0)) * 100, 1))
        weapon_flag = bool(det.get("is_weapon", is_weapon_class(cname)))
        carrying_weapon = bool(det.get("carrying_weapon"))

        if weapon_flag:
            color = WEAPON_BOX_COLORS.get(cname.lower(), (0, 0, 235))
            thickness = 3
        elif carrying_weapon:
            color = (0, 140, 255)
            thickness = 2
        else:
            color = NON_WEAPON_COLORS[cid % len(NON_WEAPON_COLORS)]
            thickness = 2

        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, thickness)
        if weapon_flag:
            pad_len = max(10, min(28, int(0.22 * min(max(1, x2 - x1), max(1, y2 - y1)))))
            for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                cv2.line(img_bgr, (cx, cy), (cx + sx * pad_len, cy), (255, 255, 255), 3)
                cv2.line(img_bgr, (cx, cy), (cx, cy + sy * pad_len), (255, 255, 255), 3)

        if weapon_flag:
            label_text = f"[WEAPON] {cname} | {conf_pct}%"
        elif carrying_weapon:
            label_text = f"{cname} (WITH WEAPON) | {conf_pct}%"
        else:
            label_text = f"{cname} | {conf_pct}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.58 if weapon_flag else 0.52
        text_thick = 2 if weapon_flag else 1

        (text_w, text_h), _ = cv2.getTextSize(label_text, font, font_scale, text_thick)
        banner_y1 = max(0, y1 - text_h - 10)
        banner_y2 = max(text_h + 10, y1) if banner_y1 == 0 else y1

        cv2.rectangle(img_bgr, (x1, banner_y1), (x1 + text_w + 10, banner_y2), color, -1)
        cv2.putText(
            img_bgr,
            label_text,
            (x1 + 5, banner_y2 - 5),
            font,
            font_scale,
            (255, 255, 255),
            text_thick,
            cv2.LINE_AA,
        )

    return img_bgr


def _pil_to_base64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _cv2_to_base64(cv2_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", cv2_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
