"""Train and validate a YOLOv8/YOLO11 custom weapon detector on the structural-validated dataset."""

import argparse
import os
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_GIT_EXECUTABLE", "")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics"))

import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent
os.chdir(ROOT_DIR)

import database
from utils.dataset_manager import inspect_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", choices=("yolov8", "yolo11"), default="yolov8")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto", help="auto, cpu, or CUDA index e.g. 0")
    parser.add_argument("--name", default="weapon_model", help="Run output folder name under runs/")
    parser.add_argument("--weights", default="", help="Optional starting checkpoint (e.g. runs/weapon_model/weights/best.pt)")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 avoids Windows subprocess RAM overhead)")
    parser.add_argument("--degrees", type=float, default=0.0, help="Rotation augmentation degrees")
    parser.add_argument("--flipud", type=float, default=0.0, help="Vertical flip probability")
    parser.add_argument("--mosaic", type=float, default=0.8, help="Mosaic augmentation probability")
    parser.add_argument("--close-mosaic", type=int, default=2, help="Disable mosaic for final N epochs")
    parser.add_argument("--warmup-epochs", type=float, default=0.5, help="Learning rate warmup epochs")
    parser.add_argument("--lr0", type=float, default=0.002, help="Initial learning rate")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32:
        parser.error("epochs and batch must be positive, and imgsz must be at least 32.")

    data_yaml = Path(args.data)
    if not data_yaml.is_absolute():
        data_yaml = ROOT_DIR / data_yaml
    data_yaml = data_yaml.resolve()

    print(f"[1/4] Auditing dataset: {data_yaml}")
    audit = inspect_dataset(str(data_yaml.parent), yaml_file=str(data_yaml))
    if not audit["training_allowed"]:
        print("Training blocked due to structural dataset errors:", file=sys.stderr)
        for warning in audit["warnings"]:
            print(f" - {warning}", file=sys.stderr)
        return 2

    print(
        f"Dataset valid: {audit['total_images']} images across train/valid/test | "
        f"Classes ({audit['classes_count']}): {audit['classes']}"
    )

    if args.weights.strip():
        weights = Path(args.weights.strip())
        if not weights.is_absolute():
            weights = (ROOT_DIR / weights).resolve()
    else:
        weights = ROOT_DIR / ("yolov8n.pt" if args.model == "yolov8" else "yolo11n.pt")
    if not weights.is_file():
        print(f"Required base checkpoint missing: {weights}", file=sys.stderr)
        return 2

    selected_device = args.device
    if selected_device.lower() == "auto":
        selected_device = "0" if torch.cuda.is_available() else "cpu"

    if selected_device == "cpu":
        cpu_threads = min(6, os.cpu_count() or 4)
        torch.set_num_threads(cpu_threads)

    print(f"[2/4] Starting {args.model.upper()} training from {weights.name} on device={selected_device} for {args.epochs} epochs...")
    model = YOLO(str(weights))
    run_dir = ROOT_DIR / "runs" / args.name

    train_results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=selected_device,
        workers=args.workers,
        degrees=args.degrees,
        flipud=args.flipud,
        fliplr=0.5,
        hsv_v=0.45,
        hsv_s=0.7,
        scale=0.6,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        warmup_epochs=args.warmup_epochs,
        lr0=args.lr0,
        project=str((ROOT_DIR / "runs").resolve()),
        name=args.name,
        exist_ok=True,
        plots=True,
    )

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    print(f"best.pt saved: {best_pt.is_file()} ({best_pt})")
    print(f"last.pt saved: {last_pt.is_file()} ({last_pt})")

    eval_weights = best_pt if best_pt.is_file() else last_pt
    if not eval_weights.is_file():
        print("ERROR: Neither best.pt nor last.pt was produced.", file=sys.stderr)
        return 1

    canonical_best = ROOT_DIR / "runs" / "weapon_model" / "weights" / "best.pt"
    if eval_weights.resolve() != canonical_best.resolve() and best_pt.is_file():
        canonical_best.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, canonical_best)

    print(f"[3/4] Running validation & test evaluation on {eval_weights}...")
    trained_model = YOLO(str(eval_weights))
    val_metrics = trained_model.val(data=str(data_yaml), split="val", imgsz=args.imgsz, device=selected_device)

    test_metrics = None
    if audit["splits"]["test"]["images"] > 0:
        test_metrics = trained_model.val(data=str(data_yaml), split="test", imgsz=args.imgsz, device=selected_device)

    metrics_src = test_metrics if test_metrics is not None else val_metrics
    rd = getattr(metrics_src, "results_dict", {}) or {}
    precision = float(rd.get("metrics/precision(B)", 0.0))
    recall = float(rd.get("metrics/recall(B)", 0.0))
    map50 = float(rd.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(rd.get("metrics/mAP50-95(B)", 0.0))
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0

    print("[4/4] Training & Evaluation Summary:")
    print(f"  Classes Verified: {trained_model.names}")
    print(f"  Precision:        {precision:.4f}")
    print(f"  Recall:           {recall:.4f}")
    print(f"  F1-Score:         {f1:.4f}")
    print(f"  mAP50:            {map50:.4f}")
    print(f"  mAP50-95:         {map50_95:.4f}")
    cm_path = run_dir / "confusion_matrix.png"
    print(f"  Confusion Matrix: {cm_path} (exists={cm_path.is_file()})")

    database.init_db()
    conn = database.get_db_connection()
    conn.execute(
        """
        INSERT INTO model_evaluation (
            evaluation_date, model_name, dataset_tested, test_images_count,
            precision, recall, f1_score, map50, map50_95, avg_inference_time_ms, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            f"Custom {args.model.upper()} ({eval_weights.name})",
            str(data_yaml.name),
            int(audit["splits"]["test"]["images"] or audit["splits"]["valid"]["images"]),
            round(precision, 4),
            round(recall, 4),
            f1,
            round(map50, 4),
            round(map50_95, 4),
            0.0,
            f"CLI training run {args.name}; weights={eval_weights}",
        ),
    )
    conn.commit()
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
