"""Run local OpenCV webcam weapon detection; press Q to stop and release the camera."""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics"))

import cv2

from utils.models_engine import (
    _draw_bounding_boxes,
    _weight_path_for_key,
    infer_bgr_detections,
)

ROOT_DIR = Path(__file__).resolve().parent
os.chdir(ROOT_DIR)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("custom", "yolov8"), default="custom")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--confirm-frames", type=int, default=2, help="Consecutive weapon frames required for alert")
    args = parser.parse_args()
    if not 0.01 <= args.confidence <= 0.99:
        parser.error("confidence must be between 0.01 and 0.99")

    weights, path_err = _weight_path_for_key(args.model)
    if path_err or weights is None or not weights.is_file():
        parser.error(path_err or f"Model checkpoint not found: {weights}")

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        parser.error(f"Could not open webcam {args.camera}. Check camera connection and permissions.")

    streak = 0
    try:
        print(f"Loaded checkpoint: {weights}")
        print("Webcam started. Press Q to stop.")
        while True:
            t0 = time.perf_counter()
            success, frame_bgr = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")
            dets, _, _ = infer_bgr_detections(
                frame_bgr,
                model_key=args.model,
                confidence_threshold=args.confidence,
                auto_enhance=True,
                include_person_context=True,
            )
            weapon_dets = [d for d in dets if d.get("is_weapon")]
            person_with_weapon = any(bool(d.get("person_with_weapon")) for d in weapon_dets)
            streak = (streak + 1) if weapon_dets else 0
            confirmed = bool(weapon_dets) and (streak >= args.confirm_frames or float(weapon_dets[0]["confidence"]) >= 0.85)

            annotated_bgr = _draw_bounding_boxes(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), dets)
            fps = 1.0 / max(1e-4, time.perf_counter() - t0)
            if confirmed:
                banner = (
                    f"ALERT: PERSON WITH WEAPON ({weapon_dets[0]['class_name']} {weapon_dets[0]['confidence_pct']}%)"
                    if person_with_weapon
                    else f"ALERT: WEAPON DETECTED ({weapon_dets[0]['class_name']} {weapon_dets[0]['confidence_pct']}%)"
                )
                color = (0, 0, 255)
            elif weapon_dets:
                banner = f"VERIFYING ({streak}/{args.confirm_frames}) | FPS: {fps:.1f}"
                color = (0, 215, 255)
            else:
                banner = f"NO WEAPON | FPS: {fps:.1f} | Objects: {len(dets)}"
                color = (0, 235, 120)

            cv2.putText(
                annotated_bgr,
                banner,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Real-Time Weapon Detection Surveillance", annotated_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
