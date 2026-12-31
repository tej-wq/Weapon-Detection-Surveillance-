"""
Model Evaluation and Benchmark Engine.
Measures real-world inference latency across Custom Weapon best.pt, YOLOv8n, and YOLO11n,
and executes validation/test dataset evaluation for Precision, Recall, F1, mAP50, and mAP50-95.
"""

import datetime
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import database
from utils.models_engine import MODEL_CONFIGS, _get_or_load, _weight_path_for_key

EXECUTION_DEVICE = os.getenv("EXECUTION_DEVICE", "").strip()


def _predict(model, image):
    options: Dict[str, Any] = {"verbose": False}
    if EXECUTION_DEVICE and EXECUTION_DEVICE.lower() != "auto":
        options["device"] = EXECUTION_DEVICE
    return model(image, **options)


def get_evaluation_metrics() -> List[Dict[str, Any]]:
    """Return all recorded model evaluations from SQLite (excluding legacy mock seeds)."""
    conn = database.get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT * FROM model_evaluation
    WHERE COALESCE(notes, '') NOT LIKE 'Official Ultralytics YOLOv8 nano benchmark%'
      AND COALESCE(notes, '') NOT LIKE 'Official Ultralytics YOLO11 nano benchmark%'
    ORDER BY id DESC
    """)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def evaluate_model_on_dataset(
    model_key: str = "custom",
    dataset_yaml: str = "dataset/data.yaml",
    split: str = "val",
) -> Dict[str, Any]:
    """Run real Ultralytics val() evaluation and store verified Precision/Recall/mAP metrics."""
    weight_path, path_err = _weight_path_for_key(model_key)
    if path_err:
        return {"success": False, "error": path_err}

    model = _get_or_load(model_key)
    if model is None:
        return {"success": False, "error": f"Model '{model_key}' failed to load from '{weight_path}'."}

    yaml_p = Path(dataset_yaml).resolve()
    if not yaml_p.is_file():
        return {"success": False, "error": f"Dataset YAML not found: {yaml_p}"}

    val_options: Dict[str, Any] = {"data": str(yaml_p), "split": split, "verbose": False}
    if EXECUTION_DEVICE and EXECUTION_DEVICE.lower() != "auto":
        val_options["device"] = EXECUTION_DEVICE

    results = model.val(**val_options)
    rd = getattr(results, "results_dict", {}) or {}
    precision = float(rd.get("metrics/precision(B)", 0.0))
    recall = float(rd.get("metrics/recall(B)", 0.0))
    map50 = float(rd.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(rd.get("metrics/mAP50-95(B)", 0.0))
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    speed_dict = getattr(results, "speed", {}) or {}
    infer_ms = float(speed_dict.get("inference", 0.0))
    cm_matrix = getattr(getattr(results, "confusion_matrix", None), "matrix", None)
    cm_json = json.dumps(cm_matrix.tolist()) if cm_matrix is not None else None

    per_class: List[Dict[str, Any]] = []
    names_map = getattr(results, "names", None) or getattr(model, "names", {}) or {}
    box_res = getattr(results, "box", None)
    if box_res is not None and hasattr(box_res, "ap_class_index"):
        ap_indices = list(getattr(box_res, "ap_class_index", []) or [])
        ap50_arr = list(getattr(box_res, "ap50", []) or [])
        p_arr = list(getattr(box_res, "p", []) or [])
        r_arr = list(getattr(box_res, "r", []) or [])
        for idx_pos, cls_idx in enumerate(ap_indices):
            cname = names_map.get(int(cls_idx), f"class_{cls_idx}") if isinstance(names_map, dict) else str(cls_idx)
            per_class.append({
                "class_id": int(cls_idx),
                "class_name": str(cname),
                "precision": round(float(p_arr[idx_pos]), 4) if idx_pos < len(p_arr) else 0.0,
                "recall": round(float(r_arr[idx_pos]), 4) if idx_pos < len(r_arr) else 0.0,
                "ap50": round(float(ap50_arr[idx_pos]), 4) if idx_pos < len(ap50_arr) else 0.0,
            })

    display_name = MODEL_CONFIGS.get(model_key, {}).get("display_name", model_key)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = database.get_db_connection()
    conn.execute(
        """
        INSERT INTO model_evaluation (
            evaluation_date, model_name, dataset_tested, test_images_count,
            precision, recall, f1_score, map50, map50_95, avg_inference_time_ms,
            confusion_matrix_json, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_str,
            display_name,
            f"{yaml_p.parent.name} ({split})",
            0,
            round(precision, 4),
            round(recall, 4),
            f1,
            round(map50, 4),
            round(map50_95, 4),
            round(infer_ms, 2),
            cm_json,
            f"Real Ultralytics {split} evaluation on {weight_path}",
        ),
    )
    conn.commit()
    conn.close()

    return {
        "success": True,
        "model_key": model_key,
        "model_name": display_name,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": f1,
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "avg_inference_time_ms": round(infer_ms, 2),
        "per_class_metrics": per_class,
        "confusion_matrix": cm_matrix.tolist() if cm_matrix is not None else None,
        "class_names": [str(names_map[k]) for k in sorted(names_map.keys())] if isinstance(names_map, dict) else [],
    }


def get_evaluation_artifacts() -> Dict[str, Any]:
    """Read real Ultralytics training plots and epoch loss CSVs from runs/ on disk."""
    import csv

    runs_dir = Path("runs").resolve()
    candidates = [
        p for p in sorted(runs_dir.glob("*"), key=lambda x: x.stat().st_mtime, reverse=True)
        if p.is_dir() and ((p / "results.csv").is_file() or (p / "confusion_matrix.png").is_file())
    ]
    if not candidates:
        detect_dir = runs_dir / "detect"
        if detect_dir.is_dir():
            candidates = [
                p for p in sorted(detect_dir.glob("*"), key=lambda x: x.stat().st_mtime, reverse=True)
                if p.is_dir() and (p / "confusion_matrix.png").is_file()
            ]
    if not candidates:
        return {"run_dir": None, "plots": {}, "loss_history": []}

    preferred = runs_dir / "weapon_model_v3"
    active_dir = preferred if preferred.is_dir() else candidates[0]
    plot_files = {
        "confusion_matrix": "confusion_matrix.png",
        "confusion_matrix_normalized": "confusion_matrix_normalized.png",
        "pr_curve": "BoxPR_curve.png",
        "f1_curve": "BoxF1_curve.png",
        "results": "results.png",
    }
    plots: Dict[str, str] = {}
    for key, fname in plot_files.items():
        fp = active_dir / fname
        if fp.is_file():
            rel = fp.relative_to(runs_dir).as_posix()
            plots[key] = f"/runs/{rel}"

    loss_history: List[Dict[str, Any]] = []
    csv_path = active_dir / "results.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                clean = {k.strip(): v.strip() for k, v in row.items() if k}
                epoch_val = int(float(clean.get("epoch", 0)))
                train_box = float(clean.get("train/box_loss", 0) or 0)
                train_cls = float(clean.get("train/cls_loss", 0) or 0)
                val_box = float(clean.get("val/box_loss", 0) or 0)
                val_cls = float(clean.get("val/cls_loss", 0) or 0)
                loss_history.append({
                    "epoch": epoch_val,
                    "train_loss": round(train_box + train_cls, 4),
                    "val_loss": round(val_box + val_cls, 4),
                    "precision": round(float(clean.get("metrics/precision(B)", 0) or 0), 4),
                    "recall": round(float(clean.get("metrics/recall(B)", 0) or 0), 4),
                    "map50": round(float(clean.get("metrics/mAP50(B)", 0) or 0), 4),
                    "map50_95": round(float(clean.get("metrics/mAP50-95(B)", 0) or 0), 4),
                })

    return {
        "run_dir": active_dir.name,
        "plots": plots,
        "loss_history": loss_history,
    }


def run_benchmark_comparison(iterations: int = 5) -> Dict[str, Any]:
    """
    Execute real-time inference latency benchmarks across available models
    (Custom Weapon best.pt, YOLOv8n, YOLO11n) on identical 640x640 BGR frames.
    """
    test_img = _get_sample_image()
    benchmarks: Dict[str, Dict[str, Any]] = {}

    for model_key in ["custom", "yolov8", "yolo11"]:
        model = _get_or_load(model_key)
        if not model:
            continue

        _ = _predict(model, test_img)

        latencies: List[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = _predict(model, test_img)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

        avg_latency = round(sum(latencies) / len(latencies), 2)
        min_latency = round(min(latencies), 2)
        max_latency = round(max(latencies), 2)
        fps = round(1000.0 / avg_latency, 1) if avg_latency > 0 else 0.0

        cfg = MODEL_CONFIGS.get(model_key, {})
        benchmarks[model_key] = {
            "model_name": cfg.get("display_name", model_key),
            "version": cfg.get("version", ""),
            "avg_latency_ms": avg_latency,
            "min_latency_ms": min_latency,
            "max_latency_ms": max_latency,
            "fps": fps,
            "backbone": cfg.get("backbone", ""),
            "attention": "C2PSA Self-Attention" if model_key == "yolo11" else "CSP/C2f",
            "parameters": cfg.get("params", ""),
        }

    db_metrics = get_evaluation_metrics()

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "iterations_per_model": iterations,
        "benchmark_input": "synthetic 640x640 BGR frame; latency only",
        "measured_benchmarks": benchmarks,
        "empirical_metrics": db_metrics,
    }


def _get_sample_image() -> np.ndarray:
    """Create a deterministic neutral BGR frame for latency timing."""
    return np.full((640, 640, 3), 127, dtype=np.uint8)
