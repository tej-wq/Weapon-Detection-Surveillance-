
"""Print YOLO weapon/object names, confidence scores, and bounding-box coordinates."""

import argparse

from first_detection import SUPPORTED_MODELS, run_detection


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

    detections = result.get("detections", [])
    print(f"Annotated image: {output_path}")
    print(f"Status: {result.get('surveillance_status_label')}")
    print(f"Detections: {len(detections)}")
    for det in detections:
        tag = "[WEAPON]" if det.get("is_weapon") else ("[WITH WEAPON]" if det.get("carrying_weapon") else "[SAFE]")
        print(
            f"{tag} {det['class_name']}: {det['confidence']:.3f} "
            f"bbox=({det['x1']:.1f}, {det['y1']:.1f}, {det['x2']:.1f}, {det['y2']:.1f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
