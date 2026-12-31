"""Run YOLO weapon/object detection inference on a local test image."""

import argparse
import base64
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics"))

from PIL import Image

from utils.models_engine import run_inference

ROOT_DIR = Path(__file__).resolve().parent
os.chdir(ROOT_DIR)

SUPPORTED_MODELS = ("custom", "yolov8")


def run_detection(
    source: str,
    model_key: str = "custom",
    confidence: float = 0.35,
    output: Optional[str] = None,
) -> Tuple[Dict[str, Any], Path]:
    image_path = Path(source).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_key}")
    if not 0.01 <= confidence <= 0.99:
        raise ValueError("confidence must be between 0.01 and 0.99")

    image = Image.open(image_path).convert("RGB")
    result = run_inference(image, model_key=model_key, confidence_threshold=confidence)
    if not result.get("success"):
        raise RuntimeError(result.get("error", "Detection failed"))

    output_path = Path(output).expanduser().resolve() if output else (
        ROOT_DIR / "processed_images"
        / f"{image_path.stem}_{model_key}_{uuid.uuid4().hex[:8]}_detected.jpg"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    b64 = result["annotated_image_base64"].split(",", 1)[-1]
    output_path.write_bytes(base64.b64decode(b64))
    return result, output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Local image path")
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default="custom")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--output", help="Output annotated image path")
    args = parser.parse_args()

    try:
        result, output_path = run_detection(
            args.source, args.model, args.confidence, args.output
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(f"Model: {args.model}")
    print(f"Classes: {result.get('model_classes')}")
    print(f"Status: {result.get('surveillance_status_label')}")
    print(f"Saved annotated image: {output_path}")
    print(f"Total detections: {result.get('total_detections', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
