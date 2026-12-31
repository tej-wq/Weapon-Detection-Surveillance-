"""
OpenCV-based image preprocessing utilities and weapon threat assessment helpers.
"""

from typing import Any, Dict, List
import cv2
import numpy as np
from PIL import Image


# Standard 5-class weapon dataset + common weapon label aliases
WEAPON_CLASSES = {
    "rifle",
    "knife",
    "pistol",
    "shot-gun",
    "shotgun",
    "submachine-gun",
    "submachinegun",
    "gun",
    "handgun",
    "firearm",
    "weapon",
}

THREAT_LEVELS = {
    "submachine-gun": {"level": "CRITICAL", "score": 98, "color": "#dc2626"},
    "rifle":          {"level": "CRITICAL", "score": 95, "color": "#dc2626"},
    "shot-gun":       {"level": "CRITICAL", "score": 92, "color": "#dc2626"},
    "shotgun":        {"level": "CRITICAL", "score": 92, "color": "#dc2626"},
    "pistol":         {"level": "HIGH",     "score": 85, "color": "#ea580c"},
    "handgun":        {"level": "HIGH",     "score": 85, "color": "#ea580c"},
    "gun":            {"level": "HIGH",     "score": 85, "color": "#ea580c"},
    "firearm":        {"level": "CRITICAL", "score": 90, "color": "#dc2626"},
    "knife":          {"level": "HIGH",     "score": 78, "color": "#f59e0b"},
    "weapon":         {"level": "HIGH",     "score": 82, "color": "#ea580c"},
    "person":         {"level": "SAFE",     "score": 0,  "color": "#22c55e"},
    "car":            {"level": "SAFE",     "score": 0,  "color": "#22c55e"},
}

DEFAULT_SAFE_THREAT = {"level": "SAFE", "score": 5, "color": "#22c55e"}


def is_weapon_class(class_name: str) -> bool:
    """Return True if the normalized class name corresponds to a weapon category."""
    norm = str(class_name or "").strip().lower()
    return norm in WEAPON_CLASSES


def get_threat(class_name: str, confidence: float) -> Dict[str, Any]:
    """Calculate severity and threat score for a detected object class."""
    norm = str(class_name or "").strip().lower()
    base = THREAT_LEVELS.get(norm, DEFAULT_SAFE_THREAT)
    adjusted = round(base["score"] * max(0.0, min(1.0, float(confidence))))
    return {
        "level": base["level"],
        "score": adjusted,
        "color": base["color"],
        "is_weapon": is_weapon_class(norm),
    }


def compute_overall_threat(detections: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute overall scene threat from weapon detections (requiring human verification)."""
    weapon_dets = [d for d in detections if d.get("is_weapon") or is_weapon_class(d.get("class_name", ""))]
    if not weapon_dets:
        return {
            "level": "SAFE",
            "score": 0,
            "color": "#22c55e",
            "weapon_detected": False,
            "requires_verification": False,
            "note": "No weapons detected above confidence threshold.",
        }

    scores = []
    for d in weapon_dets:
        t = d.get("threat") or get_threat(d.get("class_name", ""), d.get("confidence", 0.0))
        scores.append(t.get("score", 70))
    max_score = max(scores) if scores else 70

    if any(str(d.get("class_name", "")).lower() in {"rifle", "shot-gun", "submachine-gun", "firearm"} for d in weapon_dets) or max_score >= 70:
        level, color = "CRITICAL", "#dc2626"
    elif max_score >= 40:
        level, color = "HIGH", "#ea580c"
    else:
        level, color = "MEDIUM", "#f59e0b"

    return {
        "level": level,
        "score": max_score,
        "color": color,
        "weapon_detected": True,
        "requires_verification": True,
        "note": "Potential weapon security event detected; human operator verification required.",
    }


# ── OpenCV preprocessing pipeline ─────────────────────────────────────────────

def pil_to_cv2(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def cv2_to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def enhance_image(img: Image.Image, mode: str = "auto") -> Image.Image:
    """
    Pre-inference image enhancement via OpenCV.
    Modes: none | auto | sharpen | denoise | clahe
    """
    if mode == "none":
        return img.convert("RGB")

    cv_img = pil_to_cv2(img)

    if mode in ("auto", "clahe"):
        lab = cv2.cvtColor(cv_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        cv_img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    if mode in ("auto", "sharpen"):
        blur = cv2.GaussianBlur(cv_img, (0, 0), 3)
        cv_img = cv2.addWeighted(cv_img, 1.35, blur, -0.35, 0)

    if mode == "denoise":
        cv_img = cv2.fastNlMeansDenoisingColored(cv_img, None, 10, 10, 7, 21)

    return cv2_to_pil(cv_img)


def build_heatmap(detections: list, img_w: int, img_h: int) -> np.ndarray:
    """
    Generate a detection heatmap showing where objects appear in the image.
    Returns a BGRA numpy array for alpha blending.
    """
    heat = np.zeros((img_h, img_w), dtype=np.float32)
    for d in detections:
        b = d["bbox"]
        x1, y1 = max(0, int(b["x1"])), max(0, int(b["y1"]))
        x2, y2 = min(img_w, int(b["x2"])), min(img_h, int(b["y2"]))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        rw, rh = max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)
        Y, X = np.ogrid[:img_h, :img_w]
        mask = ((X - cx) ** 2 / rw ** 2 + (Y - cy) ** 2 / rh ** 2) <= 1
        heat[mask] += float(d.get("confidence", 0.5))

    if heat.max() > 0:
        heat = heat / heat.max()

    heatmap_color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (heat * 180).astype(np.uint8)
    b_ch, g_ch, r_ch = cv2.split(heatmap_color)
    return cv2.merge([b_ch, g_ch, r_ch, alpha])
