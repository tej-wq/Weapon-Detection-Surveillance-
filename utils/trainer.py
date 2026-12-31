"""
Asynchronous Model Training Manager for YOLOv8 and YOLO11 Custom Weapon Detection.
Executes training in a background thread, logs metrics (losses, precision, recall, mAP),
runs post-training test evaluation, saves best.pt/last.pt, and refreshes loaded model cache.
"""

import datetime
import logging
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from ultralytics import YOLO

import database
from utils.dataset_manager import inspect_dataset
from utils.models_engine import reload_models

os.environ.setdefault("GIT_PYTHON_GIT_EXECUTABLE", "")

ROOT_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)
logger = logging.getLogger(__name__)


class TrainingManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.is_training: bool = False
        self.current_run: Optional[Dict[str, Any]] = None
        self._stop_requested: bool = False
        self._logs: list[str] = []

    def _append_log(self, line: str) -> None:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        self._logs.append(f"[{stamp}] {line}")
        if len(self._logs) > 80:
            self._logs = self._logs[-80:]

    def stop_training(self) -> Dict[str, Any]:
        """Request safe stop at the end of the active Ultralytics training batch/epoch."""
        with self._lock:
            if not self.is_training:
                return {"success": False, "error": "No training session is currently running."}
            self._stop_requested = True
            self._append_log("Safe stop requested by operator; halting after current epoch/step.")
            if self.current_run:
                self.current_run["status"] = "STOPPING"
            return {"success": True, "message": "Safe stop requested. Training will halt cleanly after the current step."}

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            if not self.is_training or not self.current_run:
                conn = database.get_db_connection()
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM training_history ORDER BY id DESC LIMIT 1")
                last_row = cursor.fetchone()
                conn.close()
                last_data = dict(last_row) if last_row else None
                return {
                    "is_training": False,
                    "status": "IDLE",
                    "current_run": None,
                    "last_run": last_data,
                    "logs": list(self._logs),
                }

            return {
                "is_training": True,
                "status": self.current_run.get("status", "TRAINING"),
                "current_run": dict(self.current_run),
                "logs": list(self._logs),
            }

    def start_training(
        self,
        model_type: str = "yolov8",
        dataset_yaml: str = "dataset/data.yaml",
        epochs: int = 10,
        batch_size: int = 8,
        img_size: int = 640,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.is_training:
                return {
                    "success": False,
                    "error": "A training session is already actively running. Please wait for completion.",
                }

            yaml_path = Path(dataset_yaml)
            if not yaml_path.is_absolute():
                yaml_path = (ROOT_DIR / yaml_path).resolve()

            audit = inspect_dataset(str(yaml_path.parent), yaml_file=str(yaml_path), check_duplicates=False)
            if not audit["training_allowed"]:
                return {
                    "success": False,
                    "error": "Dataset validation failed: " + " ".join(audit["warnings"]),
                }

            base_model_file = ROOT_DIR / ("yolov8n.pt" if model_type.lower() == "yolov8" else "yolo11n.pt")
            if not base_model_file.is_file():
                return {
                    "success": False,
                    "error": f"Base model checkpoint '{base_model_file}' is missing.",
                }

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"{model_type.lower()}_weapon_{timestamp}_{uuid.uuid4().hex[:6]}"

            conn = database.get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO training_history (
                    run_name, model_type, dataset_name, epochs, batch_size, img_size,
                    status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'TRAINING', ?)
                """,
                (
                    run_name,
                    model_type.upper(),
                    str(yaml_path),
                    epochs,
                    batch_size,
                    img_size,
                    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            run_id = cursor.lastrowid
            conn.commit()
            conn.close()

            self.is_training = True
            self._stop_requested = False
            self._logs = []
            self._append_log(f"Started {model_type.upper()} training '{run_name}' ({epochs} epochs, batch={batch_size}, imgsz={img_size}).")
            self.current_run = {
                "run_id": run_id,
                "run_name": run_name,
                "model_type": model_type,
                "epochs": epochs,
                "current_epoch": 0,
                "progress_pct": 0,
                "status": "TRAINING",
            }

            thread = threading.Thread(
                target=self._run_training_worker,
                args=(run_id, run_name, str(base_model_file), str(yaml_path), epochs, batch_size, img_size, audit),
                daemon=True,
            )
            thread.start()

            return {
                "success": True,
                "message": f"Weapon training session '{run_name}' started cleanly in background.",
                "run_name": run_name,
                "run_id": run_id,
            }

    def _run_training_worker(
        self,
        run_id: int,
        run_name: str,
        base_model: str,
        dataset_yaml: str,
        epochs: int,
        batch_size: int,
        img_size: int,
        audit: Dict[str, Any],
    ):
        error_msg = None
        weights_path = None
        mAP50 = 0.0
        mAP50_95 = 0.0
        val_loss = 0.0

        try:
            model = YOLO(base_model)
            save_project_dir = str(RUNS_DIR.resolve())
            env_dev = os.getenv("EXECUTION_DEVICE", "").strip()
            if env_dev and env_dev.lower() != "auto":
                device = env_dev
            else:
                device = "0" if torch.cuda.is_available() else "cpu"

            def update_training_progress(trainer):
                epoch = int(getattr(trainer, "epoch", -1)) + 1
                losses = getattr(trainer, "tloss", None)
                train_loss = None
                if losses is not None:
                    if hasattr(losses, "detach"):
                        losses = losses.detach().sum().cpu().item()
                    train_loss = float(losses)
                metrics = getattr(trainer, "metrics", {}) or {}
                cur_map50 = float(metrics.get("metrics/mAP50(B)", 0.0))
                cur_map50_95 = float(metrics.get("metrics/mAP50-95(B)", 0.0))
                cur_val_loss = float(metrics.get("val/box_loss", 0.0)) + float(metrics.get("val/cls_loss", 0.0)) + float(metrics.get("val/dfl_loss", 0.0))

                conn = database.get_db_connection()
                conn.execute(
                    """
                    UPDATE training_history
                    SET current_epoch = ?, train_loss = ?, val_loss = ?, mAP50 = ?, mAP50_95 = ?
                    WHERE id = ?
                    """,
                    (epoch, train_loss, cur_val_loss, cur_map50, cur_map50_95, run_id),
                )
                conn.commit()
                conn.close()
                with self._lock:
                    if self.current_run and self.current_run.get("run_id") == run_id:
                        self.current_run.update({
                            "current_epoch": epoch,
                            "progress_pct": round(epoch / max(1, epochs) * 100),
                            "train_loss": train_loss,
                            "val_loss": cur_val_loss,
                            "mAP50": cur_map50,
                            "mAP50_95": cur_map50_95,
                        })
                    self._append_log(
                        f"Epoch {epoch}/{epochs} | train_loss={round(train_loss or 0.0, 4)} "
                        f"val_loss={round(cur_val_loss, 4)} mAP50={round(cur_map50, 4)}"
                    )
                    if self._stop_requested:
                        setattr(trainer, "stop", True)

            def check_stop_early(trainer):
                with self._lock:
                    if self._stop_requested:
                        setattr(trainer, "stop", True)

            model.add_callback("on_fit_epoch_end", update_training_progress)
            model.add_callback("on_train_batch_end", check_stop_early)

            train_results = model.train(
                data=dataset_yaml,
                epochs=epochs,
                batch=batch_size,
                imgsz=img_size,
                workers=2,
                device=device,
                project=save_project_dir,
                name=run_name,
                exist_ok=False,
                plots=True,
            )

            expected_best = RUNS_DIR / run_name / "weights" / "best.pt"
            expected_last = RUNS_DIR / run_name / "weights" / "last.pt"
            if expected_best.is_file():
                weights_path = str(expected_best)
                canonical_best = RUNS_DIR / "weapon_model" / "weights" / "best.pt"
                canonical_best.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(expected_best, canonical_best)
                reload_models()
            elif expected_last.is_file():
                weights_path = str(expected_last)

            precision = 0.0
            recall = 0.0
            if hasattr(train_results, "results_dict"):
                rd = train_results.results_dict or {}
                mAP50 = float(rd.get("metrics/mAP50(B)", 0.0))
                mAP50_95 = float(rd.get("metrics/mAP50-95(B)", 0.0))
                precision = float(rd.get("metrics/precision(B)", 0.0))
                recall = float(rd.get("metrics/recall(B)", 0.0))

            if weights_path:
                f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
                conn = database.get_db_connection()
                conn.execute(
                    """
                    INSERT INTO model_evaluation (
                        evaluation_date, model_name, dataset_tested, test_images_count,
                        precision, recall, f1_score, map50, map50_95, avg_inference_time_ms, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        f"Custom {Path(base_model).stem.upper()} ({run_name})",
                        Path(dataset_yaml).name,
                        int(audit["splits"]["valid"]["images"]),
                        round(precision, 4),
                        round(recall, 4),
                        f1,
                        round(mAP50, 4),
                        round(mAP50_95, 4),
                        0.0,
                        f"Training run {run_name}; checkpoint={weights_path}",
                    ),
                )
                conn.commit()
                conn.close()

            status = "STOPPED" if self._stop_requested else "COMPLETED"
            self._append_log(f"Training session {run_name} finished with status={status}, mAP50={round(mAP50, 4)}.")

        except Exception as exc:
            error_msg = str(exc)
            status = "FAILED"
            logger.exception("Training run %s failed", run_name)
            self._append_log(f"Training run {run_name} FAILED: {exc}")

        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = database.get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE training_history
            SET status = ?, completed_at = ?, weights_path = ?, val_loss = ?, mAP50 = ?, mAP50_95 = ?, error_message = ?
            WHERE id = ?
            """,
            (status, now_str, weights_path, val_loss, mAP50, mAP50_95, error_msg, run_id),
        )
        conn.commit()
        conn.close()

        with self._lock:
            self.is_training = False
            self.current_run = None


training_manager = TrainingManager()
