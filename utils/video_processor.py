"""
Video & CCTV Processing Module for AI-Powered Weapon Detection.
Reads video files or streams frame-by-frame via OpenCV, runs YOLO inference directly on BGR frames,
draws bounding boxes, captures weapon evidence snapshots, and exports annotated MP4 videos.
"""

import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from utils.models_engine import (
    DEFAULT_MODEL_KEY,
    _bbox_iou,
    _draw_bounding_boxes,
    _get_or_load,
    _weight_path_for_key,
    infer_bgr_detections,
)

OUTPUTS_DIR = Path(os.getenv("PROCESSED_VIDEOS_DIR", "processed_videos"))
EVIDENCE_DIR = Path(os.getenv("PROCESSED_IMAGES_DIR", "processed_images"))
OUTPUTS_DIR.mkdir(exist_ok=True)
EVIDENCE_DIR.mkdir(exist_ok=True)
EXECUTION_DEVICE = os.getenv("EXECUTION_DEVICE", "").strip()


def process_video_file(
    input_path: str,
    model_key: str = DEFAULT_MODEL_KEY,
    conf_threshold: float = 0.25,
    max_frames: int = 150,
    frame_stride: int = 2,
    iou_threshold: float = 0.45,
) -> Dict[str, Any]:
    """
    Processes video frames, produces an annotated MP4 file, captures weapon evidence frames,
    and returns full detection telemetry.
    """
    t_start = time.perf_counter()

    weight_path, path_error = _weight_path_for_key(model_key)
    if path_error:
        return {"success": False, "error": path_error}

    model = _get_or_load(model_key)
    if model is None:
        return {"success": False, "error": f"Model '{model_key}' could not be loaded from '{weight_path}'."}

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return {"success": False, "error": "Failed to open input video stream or corrupted video file."}

    if max_frames < 1 or frame_stride < 1:
        cap.release()
        return {"success": False, "error": "max_frames and frame_stride must be positive."}

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if width < 1 or height < 1:
        cap.release()
        return {"success": False, "error": "Input video has invalid frame dimensions."}

    out_filename = f"annotated_{uuid.uuid4().hex}.mp4"
    out_path = OUTPUTS_DIR / out_filename

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, max(1.0, fps / frame_stride), (width, height))
    if not out.isOpened():
        cap.release()
        out.release()
        return {"success": False, "error": "Could not initialize MP4 VideoWriter. Check video codecs."}

    frame_count = 0
    processed_count = 0
    total_detections = 0
    weapon_detections_count = 0
    detected_classes_set = set()
    weapon_classes_set = set()
    all_detections: List[Dict[str, Any]] = []
    evidence_snapshots: List[Dict[str, Any]] = []
    last_evidence_second = -10.0
    prev_weapon_tracks: List[Dict[str, Any]] = []
    temporally_verified_frames = 0

    try:
        while cap.isOpened() and processed_count < max_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % frame_stride != 0:
                continue

            processed_count += 1

            frame_dets, _, _ = infer_bgr_detections(
                frame_bgr,
                model_key=model_key,
                confidence_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                auto_enhance=True,
                include_person_context=True,
            )
            video_time_s = round((frame_count - 1) / fps, 3)

            cur_tracks: List[Dict[str, Any]] = []
            frame_verified = False
            for det in frame_dets:
                det["frame_index"] = frame_count
                det["video_time_seconds"] = video_time_s
                detected_classes_set.add(det["class_name"])
                total_detections += 1
                if det.get("is_weapon"):
                    weapon_detections_count += 1
                    weapon_classes_set.add(det["class_name"])
                    matched_streak = 1
                    for pt in prev_weapon_tracks:
                        if str(pt.get("class_name", "")).lower() == str(det.get("class_name", "")).lower():
                            if _bbox_iou(pt, det) >= 0.12:
                                matched_streak = max(matched_streak, int(pt.get("streak", 1)) + 1)
                    t_status = "TEMPORALLY_VERIFIED" if matched_streak >= 3 else "PROVISIONAL"
                    det["temporal_streak"] = matched_streak
                    det["temporal_status"] = t_status
                    if matched_streak >= 3:
                        frame_verified = True
                    cur_tracks.append({
                        "class_name": det["class_name"],
                        "x1": det["x1"], "y1": det["y1"], "x2": det["x2"], "y2": det["y2"],
                        "streak": matched_streak,
                    })
            prev_weapon_tracks = cur_tracks
            if frame_verified:
                temporally_verified_frames += 1

            all_detections.extend(frame_dets)

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            annotated_bgr = _draw_bounding_boxes(frame_rgb, frame_dets)
            out.write(annotated_bgr)

            frame_weapons = [d for d in frame_dets if d.get("is_weapon")]
            if frame_weapons and (video_time_s - last_evidence_second >= 2.0) and len(evidence_snapshots) < 10:
                snap_name = f"video_evidence_{uuid.uuid4().hex[:10]}.jpg"
                snap_path = EVIDENCE_DIR / snap_name
                if cv2.imwrite(str(snap_path), annotated_bgr):
                    top_weapon = max(frame_weapons, key=lambda x: x["confidence"])
                    evidence_snapshots.append({
                        "filename": snap_name,
                        "path": str(snap_path),
                        "url": f"/processed_images/{snap_name}",
                        "weapon_class": top_weapon["class_name"],
                        "confidence": top_weapon["confidence"],
                        "frame_index": frame_count,
                        "video_time_seconds": video_time_s,
                    })
                    last_evidence_second = video_time_s

    finally:
        cap.release()
        out.release()

    if processed_count == 0:
        out_path.unlink(missing_ok=True)
        return {"success": False, "error": "No video frames could be decoded from the uploaded file."}

    duration_s = round(time.perf_counter() - t_start, 2)
    avg_fps = round(processed_count / duration_s, 1) if duration_s > 0 else 0.0

    return {
        "success": True,
        "output_video_path": str(out_path),
        "output_filename": out_filename,
        "model_path": str(weight_path),
        "frames_processed": processed_count,
        "total_detections": total_detections,
        "weapon_detected": weapon_detections_count > 0,
        "weapon_detections_count": weapon_detections_count,
        "temporally_verified_frames": temporally_verified_frames,
        "weapon_classes": sorted(weapon_classes_set),
        "evidence_snapshots": evidence_snapshots,
        "detections": all_detections,
        "unique_classes": sorted(detected_classes_set),
        "processing_time_seconds": duration_s,
        "average_fps": avg_fps,
    }
