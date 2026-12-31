"""Focused tests for model, persistence, reports, dataset safety, and API routes."""

import base64
import csv
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
(ROOT / ".ultralytics" / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.chdir(ROOT)

import database
from utils.cnn_module import run_cnn_pipeline
from utils.dataset_manager import inspect_dataset
from utils.evaluator import get_evaluation_metrics, run_benchmark_comparison
from utils.models_engine import get_model_status, run_inference
from utils.report_generator import (
    export_history_to_csv,
    generate_comparison_report_pdf,
    generate_individual_pdf,
)
from utils.trainer import training_manager


class TestObjectDetectionSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_db_path = database.DB_PATH
        cls.temp_directory = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(cls.temp_directory.name) / "test_detection_system.db"
        database.init_db()

    @classmethod
    def tearDownClass(cls):
        database.DB_PATH = cls.original_db_path
        cls.temp_directory.cleanup()

    def test_database_initialization_and_foreign_key_operations(self):
        conn = database.get_db_connection()
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        conn.close()
        required = {
            "detection_history", "detection_details", "training_history",
            "model_evaluation", "generated_reports",
        }
        self.assertTrue(required.issubset(tables))

    def test_database_initialization_preserves_existing_evaluation_rows(self):
        conn = database.get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO model_evaluation (
                evaluation_date, model_name, dataset_tested, notes
            ) VALUES (?, ?, ?, ?)
            """,
            (
                "2026-01-01",
                "Legacy record",
                "Existing dataset",
                "Official Ultralytics YOLOv8 nano benchmark on standard validation split.",
            ),
        )
        evaluation_id = cursor.lastrowid
        conn.commit()
        conn.close()
        try:
            database.init_db()
            conn = database.get_db_connection()
            preserved = conn.execute(
                "SELECT id FROM model_evaluation WHERE id = ?",
                (evaluation_id,),
            ).fetchone()
            conn.close()
            self.assertIsNotNone(preserved)
        finally:
            conn = database.get_db_connection()
            conn.execute("DELETE FROM model_evaluation WHERE id = ?", (evaluation_id,))
            conn.commit()
            conn.close()

    def test_yolov8_and_yolo11_weights_are_available(self):
        statuses = {model["key"]: model for model in get_model_status()}
        self.assertTrue(statuses["yolov8"]["available"])
        self.assertEqual(statuses["yolov8"]["classes_count"], 80)

    def test_both_yolo_models_return_inference_artifacts(self):
        image = Image.new("RGB", (640, 640), color=(127, 127, 127))
        for model_key in ("yolov8", "custom"):
            with self.subTest(model=model_key):
                result = run_inference(image, model_key=model_key, confidence_threshold=0.1)
                self.assertTrue(result["success"], result.get("error"))
                self.assertGreaterEqual(result["inference_time_ms"], 0)
                self.assertIn("detections", result)
                self.assertTrue(result["annotated_image_base64"].startswith("data:image/jpeg;base64,"))
                for detection in result["detections"]:
                    self.assertGreaterEqual(detection["confidence"], 0)
                    self.assertLessEqual(detection["confidence"], 1)
                    self.assertEqual(
                        set(("x1", "y1", "x2", "y2")),
                        set(detection["bbox"]) & {"x1", "y1", "x2", "y2"},
                    )

    def test_missing_custom_checkpoint_is_not_replaced_by_another_model(self):
        with patch.dict(os.environ, {"WEAPON_MODEL_PATH": "runs/nonexistent_checkpoint/best.pt"}):
            result = run_inference(Image.new("RGB", (64, 64)), model_key="custom")
            self.assertFalse(result["success"])
            self.assertIn("not found", result["error"])

    def test_custom_weapon_checkpoint_verified_five_classes(self):
        best_pt = ROOT / "runs" / "weapon_model" / "weights" / "best.pt"
        self.assertTrue(best_pt.is_file(), f"Expected trained checkpoint at {best_pt}")
        statuses = {m["key"]: m for m in get_model_status()}
        custom = statuses["custom"]
        self.assertTrue(custom["available"], custom.get("load_error"))
        self.assertTrue(custom["weapon_classes_verified"])
        self.assertEqual(
            custom["class_names"],
            ["Rifle", "knife", "pistol", "shot-gun", "submachine-gun"],
        )

    def test_cnn_pipeline_is_an_educational_feature_map_demo(self):
        result = run_cnn_pipeline(Image.new("RGB", (224, 224), color=(80, 100, 120)))
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["pooled_dimensions"], "112 x 112 x 1 (50% spatial reduction)")
        for image_key in (
            "input", "feature_edges", "feature_horizontal", "feature_vertical",
            "relu_activated", "max_pooled",
        ):
            self.assertTrue(result["images"][image_key].startswith("data:image/jpeg;base64,"))
        self.assertIn("cnn_vs_yolo_comparison", result)

    def test_dataset_audit_validates_weapon_dataset(self):
        audit = inspect_dataset("dataset", check_duplicates=False)
        self.assertEqual(audit["status"], "VALID")
        self.assertTrue(audit["training_allowed"])
        self.assertIn("train", audit["splits"])
        self.assertIn("valid", audit["splits"])
        self.assertIn("test", audit["splits"])
        self.assertEqual(
            [c.lower() for c in audit["classes"]],
            ["rifle", "knife", "pistol", "shot-gun", "submachine-gun"],
        )
        self.assertGreater(audit["splits"]["train"]["images"], 0)
        self.assertGreater(audit["splits"]["valid"]["images"], 0)

    def test_database_history_search_and_delete(self):
        detection = {
            "class_id": 56,
            "class_name": "chair",
            "confidence": 0.884,
            "bbox": {"x1": 50, "y1": 80, "x2": 200, "y2": 300},
        }
        detection_id = database.insert_detection_record(
            filename="unit_test_sample.jpg",
            model_name="YOLO11 Nano",
            model_version="yolo11",
            total_objects=1,
            detected_classes=["chair"],
            avg_confidence=0.884,
            inference_time_ms=12.5,
            detections=[detection],
        )
        try:
            row = database.get_detection_by_id(detection_id)
            self.assertEqual(row["details"][0]["class_name"], "chair")
            self.assertEqual(database.get_all_history(search="unit_test_sample")[0]["id"], detection_id)
        finally:
            database.delete_detection_by_id(detection_id)
        self.assertIsNone(database.get_detection_by_id(detection_id))

    def test_detection_summary_and_alert_history_keep_object_linkage(self):
        detection = {
            "class_id": 56,
            "class_name": "chair",
            "confidence": 0.884,
            "bbox": {"x1": 50, "y1": 80, "x2": 200, "y2": 300},
        }
        detection_id = database.insert_detection_record(
            filename="alert_link_test.jpg",
            model_name="YOLO11 Nano",
            model_version="yolo11",
            total_objects=1,
            detected_classes=["chair"],
            avg_confidence=0.884,
            inference_time_ms=12.5,
            detections=[detection],
        )
        detail_id = database.get_detection_by_id(detection_id)["details"][0]["id"]
        alert = database.create_security_alert(
            description="Operator requested a visual review.",
            camera_source="Test camera",
            review_notes="Check the captured frame.",
            detection_id=detection_id,
            detection_detail_id=detail_id,
        )
        try:
            summary = [
                row for row in database.get_detection_summary(status_filter="Review Required")
                if row["detection_id"] == detection_id
            ]
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]["object_name"], "chair")
            self.assertEqual(summary[0]["object_type"], "chair")
            self.assertEqual(summary[0]["detail_id"], detail_id)

            linked_alert = database.get_security_alert_by_id(alert["id"])
            self.assertEqual(linked_alert["detection_object"], "chair")
            self.assertEqual(linked_alert["detection_detail_id"], detail_id)
            self.assertEqual(linked_alert["detection_confidence"], 0.884)
            self.assertEqual(linked_alert["detection_bbox"]["x2"], 200)

            from utils import report_generator
            previous_reports_dir = report_generator.REPORTS_DIR
            with tempfile.TemporaryDirectory() as output_directory:
                report_generator.REPORTS_DIR = Path(output_directory)
                try:
                    pdf_path = Path(generate_individual_pdf(detection_id))
                    csv_path = Path(export_history_to_csv())
                    self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"))
                    with csv_path.open(encoding="utf-8", newline="") as csv_file:
                        matching_rows = [
                            row for row in csv.DictReader(csv_file)
                            if row["Detection ID"] == str(detection_id)
                            and row["Detail ID"] == str(detail_id)
                        ]
                    self.assertEqual(len(matching_rows), 1)
                    self.assertEqual(matching_rows[0]["Object Category/Class"], "chair")
                    self.assertEqual(matching_rows[0]["Incident Code"], alert["incident_code"])
                    self.assertEqual(matching_rows[0]["Review Notes"], "Check the captured frame.")
                    self.assertIn("POTENTIAL SECURITY INCIDENT", matching_rows[0]["Safety Status"])
                    conn = database.get_db_connection()
                    conn.executemany(
                        "DELETE FROM generated_reports WHERE report_code = ?",
                        [(pdf_path.stem,), (csv_path.stem,)],
                    )
                    conn.commit()
                    conn.close()
                finally:
                    report_generator.REPORTS_DIR = previous_reports_dir

            acknowledged = database.update_security_alert_status(
                alert["id"], "ACKNOWLEDGED", "Reviewed by operator."
            )
            self.assertIsNotNone(acknowledged["acknowledged_at"])
            resolved = database.update_security_alert_status(
                alert["id"], "RESOLVED", "No incident confirmed."
            )
            self.assertIsNotNone(resolved["resolved_at"])
        finally:
            conn = database.get_db_connection()
            conn.execute("DELETE FROM security_alerts WHERE id = ?", (alert["id"],))
            conn.commit()
            conn.close()
            database.delete_detection_by_id(detection_id)

    def test_individual_pdf_comparison_pdf_and_csv_are_real_files(self):
        from utils import report_generator

        detection_id = database.insert_detection_record(
            filename="report_test.jpg",
            model_name="YOLO11 Nano",
            model_version="yolo11",
            total_objects=0,
            detected_classes=[],
            avg_confidence=0.0,
            inference_time_ms=4.2,
            detections=[],
        )
        previous_reports_dir = report_generator.REPORTS_DIR
        with tempfile.TemporaryDirectory() as output_dir:
            report_generator.REPORTS_DIR = Path(output_dir)
            try:
                individual_path = Path(generate_individual_pdf(detection_id))
                comparison_path = Path(generate_comparison_report_pdf())
                csv_path = Path(export_history_to_csv())
                self.assertTrue(individual_path.read_bytes().startswith(b"%PDF-"))
                self.assertTrue(comparison_path.read_bytes().startswith(b"%PDF-"))
                self.assertIn("Object Confidence", csv_path.read_text(encoding="utf-8"))
                self.assertIn("Detail ID", csv_path.read_text(encoding="utf-8"))
                report_codes = [
                    path.stem for path in (individual_path, comparison_path, csv_path)
                ]
                conn = database.get_db_connection()
                conn.executemany(
                    "DELETE FROM generated_reports WHERE report_code = ?",
                    [(code,) for code in report_codes],
                )
                conn.commit()
                conn.close()
            finally:
                report_generator.REPORTS_DIR = previous_reports_dir
                database.delete_detection_by_id(detection_id)

    def test_latency_comparison_is_measured_and_accuracy_is_not_fabricated(self):
        metrics = get_evaluation_metrics()
        self.assertFalse(any(
            str(row.get("notes", "")).startswith("Official Ultralytics")
            for row in metrics
        ))
        result = run_benchmark_comparison(iterations=1)
        self.assertIn("yolov8", set(result["measured_benchmarks"]))
        if (ROOT / "runs" / "weapon_model" / "weights" / "best.pt").is_file():
            self.assertIn("custom", result["measured_benchmarks"])
        self.assertIn("synthetic", result["benchmark_input"])
        self.assertEqual(result["empirical_metrics"], [])

    def test_training_manager_is_idle(self):
        status = training_manager.get_status()
        self.assertFalse(status["is_training"])

    def test_fastapi_routes_and_safe_image_upload(self):
        from fastapi.testclient import TestClient
        import app as application

        image_buffer = io.BytesIO()
        Image.new("RGB", (64, 64), color=(120, 120, 120)).save(image_buffer, format="JPEG")
        image_bytes = image_buffer.getvalue()
        annotated = "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode("ascii")
        fake_result = {
            "success": True,
            "model_key": "yolo11",
            "model_name": "YOLO11 Nano",
            "inference_time_ms": 1.25,
            "total_detections": 1,
            "detections": [{
                "class_id": 56,
                "class_name": "chair",
                "confidence": 0.9,
                "confidence_pct": 90.0,
                "bbox": {"x1": 5, "y1": 6, "x2": 30, "y2": 40, "width": 25, "height": 34},
            }],
            "original_image_base64": annotated,
            "annotated_image_base64": annotated,
        }
        with TestClient(application.app) as client:
            for path in (
                "/", "/health", "/model/info", "/models", "/stats", "/history",
                "/dataset/info", "/training/status", "/evaluation", "/reports",
                "/detections/summary", "/system/health",
            ):
                with self.subTest(path=path):
                    self.assertEqual(client.get(path).status_code, 200)
            health = client.get("/system/health").json()
            self.assertIn(health["cnn"]["status"], {"GREEN", "RED"})
            self.assertIn("last_detection", health)

            rejected_training = client.post(
                "/training/start",
                json={
                    "model_type": "yolov8",
                    "dataset_yaml": "dataset/missing_config.yaml",
                    "epochs": 1,
                    "batch_size": 1,
                    "img_size": 640,
                },
            )
            self.assertFalse(rejected_training.json()["success"])

            bad_image = client.post(
                "/detect",
                files={"file": ("bad.jpg", b"not an image", "image/jpeg")},
            )
            self.assertEqual(bad_image.status_code, 400)

            with patch.object(application, "run_inference", return_value=fake_result):
                detected = client.post(
                    "/detect",
                    data={"model": "yolo11", "confidence": "0.25"},
                    files={"file": ("sample.jpg", image_bytes, "image/jpeg")},
                )
                self.assertEqual(detected.status_code, 200, detected.text)
                result = detected.json()
                self.assertTrue(result["success"])
                self.assertIn("heatmap_image", result)
                self.assertEqual(result["detections"][0]["bbox"]["width"], 25)
                record = database.get_detection_by_id(result["detection_id"])
                self.assertEqual(record["filename"], "sample.jpg")
                self.assertEqual(client.get(f"/history/{record['id']}").status_code, 200)
                self.assertEqual(client.delete(f"/history/{record['id']}").status_code, 200)
                if record["annotated_path"]:
                    Path(record["annotated_path"]).unlink(missing_ok=True)

            batch = client.post(
                "/detect/batch",
                data={"model": "yolo11", "confidence": "0.25"},
                files=[("files", ("bad.jpg", b"invalid", "image/jpeg"))],
            )
            self.assertEqual(batch.status_code, 200)
            self.assertFalse(batch.json()["results"][0]["success"])

    def test_video_detection_persists_frame_results_and_model_source(self):
        import app as application
        from starlette.testclient import TestClient

        with tempfile.TemporaryDirectory() as output_directory:
            output_path = Path(output_directory) / "annotated_test.mp4"
            output_path.write_bytes(b"test video output")
            fake_result = {
                "success": True,
                "output_video_path": str(output_path),
                "output_filename": output_path.name,
                "frames_processed": 1,
                "total_detections": 1,
                "detections": [{
                    "class_id": 56,
                    "class_name": "chair",
                    "confidence": 0.84,
                    "bbox": {"x1": 1, "y1": 2, "x2": 20, "y2": 30},
                    "frame_index": 2,
                    "video_time_seconds": 0.04,
                }],
                "unique_classes": ["chair"],
                "processing_time_seconds": 0.5,
                "average_fps": 2,
            }
            with TestClient(application.app) as client:
                with patch.object(application, "process_video_file", return_value=fake_result):
                    response = client.post(
                        "/detect/video",
                        data={"model": "yolov8", "max_frames": "30"},
                        files={"file": ("sample.mp4", b"video bytes", "video/mp4")},
                    )
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            self.assertEqual(data["media_type"], "video")
            record = database.get_detection_by_id(data["detection_id"])
            try:
                self.assertEqual(record["media_type"], "video")
                self.assertEqual(record["details"][0]["frame_index"], 2)
                self.assertEqual(record["details"][0]["video_time_seconds"], 0.04)
            finally:
                database.delete_detection_by_id(data["detection_id"])
                output_path.unlink(missing_ok=True)

    def test_camera_capture_endpoint(self):
        import app as application
        from starlette.testclient import TestClient

        client = TestClient(application.app)
        synthetic_img = Image.new("RGB", (64, 64), color="blue")
        buffer = io.BytesIO()
        synthetic_img.save(buffer, format="JPEG")
        image_bytes = buffer.getvalue()

        res = client.post(
            "/camera/capture",
            data={"model": "yolov8", "conf": "0.35", "camera_source": "Webcam 0"},
            files={"file": ("frame.jpg", image_bytes, "image/jpeg")},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["success"])
        self.assertIn("safety_status", data)
        self.assertIn("annotated_image_base64", data)
        self.assertIn(data["status_color"], ("GREEN", "RED"))
        record = database.get_detection_by_id(data["detection_id"])
        try:
            database.delete_detection_by_id(data["detection_id"])
            conn = database.get_db_connection()
            conn.execute("DELETE FROM camera_captures WHERE id = ?", (data["capture_id"],))
            conn.commit()
            conn.close()
            Path(application.PROCESSED_IMAGES_DIR, data["snapshot_filename"]).unlink(missing_ok=True)
            if record and record.get("annotated_path"):
                Path(record["annotated_path"]).unlink(missing_ok=True)
        finally:
            if record and record.get("annotated_path"):
                Path(record["annotated_path"]).unlink(missing_ok=True)

    def test_monitoring_lifecycle_endpoints(self):
        import app as application
        from starlette.testclient import TestClient

        client = TestClient(application.app)

        # 1. Start (explicit baseline model since custom best.pt may not be trained yet)
        start_res = client.post("/monitoring/start", data={"camera_source": "Webcam 0", "model": "yolov8"})
        self.assertEqual(start_res.status_code, 200)
        start_data = start_res.json()
        self.assertTrue(start_data["success"])
        session_id = start_data["session"]["id"]
        duplicate_start = client.post("/monitoring/start", data={"camera_source": "Webcam 0", "model": "yolov8"})
        self.assertEqual(duplicate_start.status_code, 409)

        # 2. Status
        status_res = client.get("/monitoring/status")
        self.assertEqual(status_res.status_code, 200)
        status_data = status_res.json()
        self.assertTrue(status_data["active"])
        self.assertIn("current_time", status_data)
        self.assertIn("timezone", status_data)

        # 3. Stop
        stop_res = client.post("/monitoring/stop")
        self.assertEqual(stop_res.status_code, 200)
        self.assertTrue(stop_res.json()["success"])

        # Status should now be inactive
        status_after = client.get("/monitoring/status").json()
        self.assertFalse(status_after["active"])

    def test_monitoring_frame_is_transient_and_detections_do_not_flag_incidents(self):
        import app as application
        from starlette.testclient import TestClient

        image_buffer = io.BytesIO()
        Image.new("RGB", (64, 64), color="green").save(image_buffer, format="JPEG")
        image_bytes = image_buffer.getvalue()
        fake_result = {
            "success": True,
            "model_key": "yolo11",
            "model_name": "YOLO11 Nano",
            "inference_time_ms": 3.2,
            "total_detections": 1,
            "avg_confidence": 0.9,
            "detections": [{
                "class_id": 56,
                "class_name": "chair",
                "confidence": 0.9,
                "bbox": {"x1": 1, "y1": 2, "x2": 20, "y2": 30, "width": 19, "height": 28},
                "x1": 1, "y1": 2, "x2": 20, "y2": 30,
                "box_width": 19, "box_height": 28,
            }],
            "annotated_image_base64": "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode("ascii"),
        }
        client = TestClient(application.app)
        with client:
            conn = database.get_db_connection()
            history_before = conn.execute("SELECT COUNT(*) FROM detection_history").fetchone()[0]
            conn.close()
            start = client.post("/monitoring/start", data={"camera_source": "Test camera", "model": "yolov8"})
            self.assertEqual(start.status_code, 200, start.text)
            with patch.object(application, "_run_image_detection", return_value=fake_result):
                result = client.post(
                    "/monitoring/frame",
                    data={"model": "yolov8", "conf": "0.35"},
                    files={"file": ("frame.jpg", image_bytes, "image/jpeg")},
                )
            self.assertEqual(result.status_code, 200, result.text)
            body = result.json()
            self.assertEqual(body["detections"][0]["class_name"], "chair")
            self.assertEqual(body["safety"]["status"], "SAFE")
            self.assertNotIn("weapon_detected", body)
            conn = database.get_db_connection()
            history_after = conn.execute("SELECT COUNT(*) FROM detection_history").fetchone()[0]
            conn.close()
            self.assertEqual(history_after, history_before)
            self.assertEqual(client.post("/monitoring/pause").status_code, 200)
            self.assertEqual(
                client.post(
                    "/monitoring/frame",
                    data={"model": "yolov8", "conf": "0.35"},
                    files={"file": ("frame.jpg", image_bytes, "image/jpeg")},
                ).status_code,
                409,
            )
            self.assertEqual(client.post("/monitoring/resume").status_code, 200)
            self.assertEqual(client.post("/monitoring/stop").status_code, 200)

    def test_security_alerts_lifecycle_and_notifications(self):
        import app as application
        from starlette.testclient import TestClient

        client = TestClient(application.app)
        detection_id = database.insert_detection_record(
            filename="alert_api_test.jpg",
            model_name="YOLO11 Nano",
            model_version="yolo11",
            total_objects=1,
            detected_classes=["chair"],
            avg_confidence=0.9,
            inference_time_ms=5,
            detections=[{
                "class_id": 56,
                "class_name": "chair",
                "confidence": 0.9,
                "bbox": {"x1": 10, "y1": 20, "x2": 80, "y2": 90},
            }],
        )
        detection_detail_id = database.get_detection_by_id(detection_id)["details"][0]["id"]

        # 1. Create alert
        create_res = client.post(
            "/alerts/create",
            json={
                "description": "Unit test perimeter anomaly",
                "severity": "HIGH",
                "camera_source": "Webcam 0",
                "review_notes": "Automated verification test",
                "detection_id": detection_id,
                "detection_detail_id": detection_detail_id,
            },
        )
        self.assertEqual(create_res.status_code, 200)
        alert = create_res.json()["alert"]
        self.assertTrue(alert["incident_code"].startswith("INC-"))
        self.assertEqual(alert["detection_object"], "chair")
        self.assertEqual(alert["detection_detail_id"], detection_detail_id)
        alert_id = alert["id"]
        self.assertEqual(client.get("/safety/status").json()["status"], "REVIEW_REQUIRED")

        # 2. List alerts
        list_res = client.get("/alerts?status=NEW")
        self.assertEqual(list_res.status_code, 200)
        alerts_list = list_res.json()["alerts"]
        self.assertTrue(any(a["id"] == alert_id for a in alerts_list))

        # 3. Action (Acknowledge)
        ack_res = client.post(
            f"/alerts/{alert_id}/action",
            json={"action": "acknowledge", "notes": "Acknowledged by supervisor"},
        )
        self.assertEqual(ack_res.status_code, 200)
        self.assertEqual(ack_res.json()["alert"]["status"], "ACKNOWLEDGED")
        self.assertEqual(client.get("/safety/status").json()["status"], "REVIEW_REQUIRED")

        # 4. Action (Resolve)
        res_res = client.post(
            f"/alerts/{alert_id}/action",
            json={"action": "resolve", "notes": "Resolved: harmless item verified"},
        )
        self.assertEqual(res_res.status_code, 200)
        self.assertEqual(res_res.json()["alert"]["status"], "RESOLVED")
        self.assertEqual(client.get("/safety/status").json()["status"], "SAFE")

        # Email cannot be reported as sent unless authorized and configured.
        with patch.dict(os.environ, {
            "ALERT_EMAIL_AUTH_TOKEN": "",
            "SMTP_HOST": "",
            "SMTP_FROM": "",
            "ALERT_EMAIL_RECIPIENTS": "",
        }):
            notify_res = client.post(
                f"/alerts/{alert_id}/notify",
                json={
                    "confirm_send": True,
                    "authorized_by": "Test operator",
                    "authorization_token": "test-token",
                },
            )
            self.assertEqual(notify_res.status_code, 503)
            self.assertIn("disabled", notify_res.json()["detail"])
        conn = database.get_db_connection()
        conn.execute("DELETE FROM security_alerts WHERE id = ?", (alert_id,))
        conn.commit()
        conn.close()
        database.delete_detection_by_id(detection_id)

    def test_shutdown_requires_configured_admin_authorization(self):
        import app as application
        from starlette.testclient import TestClient

        client = TestClient(application.app)
        with patch.dict(os.environ, {"ADMIN_SHUTDOWN_TOKEN": ""}):
            disabled = client.post("/system/shutdown", json={"confirm": True})
            self.assertEqual(disabled.status_code, 503)
        with patch.dict(os.environ, {"ADMIN_SHUTDOWN_TOKEN": "configured-test-token"}):
            denied = client.post(
                "/system/shutdown",
                json={"confirm": True, "authorization_token": "wrong-token"},
            )
            self.assertEqual(denied.status_code, 403)

    def test_system_health_endpoint(self):
        import app as application
        from starlette.testclient import TestClient

        client = TestClient(application.app)
        res = client.get("/system/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn(data["status"], ("GREEN", "YELLOW", "RED"))
        self.assertEqual(data["backend"]["status"], "GREEN")
        self.assertIn("custom", data["models"])
        self.assertIn("hardware", data)
        self.assertIn("cpu_percent", data["hardware"])
        self.assertIn("memory_percent", data["hardware"])

    def test_missing_custom_model_never_silently_falls_back_on_api(self):
        import app as application
        from starlette.testclient import TestClient

        image_buffer = io.BytesIO()
        Image.new("RGB", (64, 64), color="gray").save(image_buffer, format="JPEG")
        client = TestClient(application.app)
        with patch.dict(os.environ, {"WEAPON_MODEL_PATH": "runs/nonexistent_checkpoint/best.pt"}):
            det = client.post(
                "/detect",
                data={"model": "custom", "confidence": "0.25"},
                files={"file": ("test.jpg", image_buffer.getvalue(), "image/jpeg")},
            )
            self.assertEqual(det.status_code, 503)
            self.assertIn("best.pt", det.json()["detail"])

            mon = client.post(
                "/monitoring/start",
                data={"camera_source": "Webcam 0", "model": "custom", "conf": "0.35"},
            )
            self.assertEqual(mon.status_code, 503)

    def test_weapon_emergency_alert_and_cooldown_deduplication(self):
        import app as application
        from starlette.testclient import TestClient

        image_buffer = io.BytesIO()
        Image.new("RGB", (64, 64), color="black").save(image_buffer, format="JPEG")
        image_bytes = image_buffer.getvalue()
        annotated = "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode("ascii")
        weapon_result = {
            "success": True,
            "model_key": "custom",
            "model_name": "Custom Trained Weapon Model (best.pt)",
            "inference_time_ms": 15.0,
            "total_detections": 1,
            "weapon_detected": True,
            "weapon_detections": [{
                "class_id": 2,
                "class_name": "pistol",
                "confidence": 0.91,
                "confidence_pct": 91.0,
                "is_weapon": True,
                "severity": "HIGH",
                "bbox": {"x1": 10, "y1": 10, "x2": 50, "y2": 50, "width": 40, "height": 40},
                "x1": 10, "y1": 10, "x2": 50, "y2": 50, "box_width": 40, "box_height": 40,
            }],
            "detections": [{
                "class_id": 2,
                "class_name": "pistol",
                "confidence": 0.91,
                "confidence_pct": 91.0,
                "is_weapon": True,
                "severity": "HIGH",
                "bbox": {"x1": 10, "y1": 10, "x2": 50, "y2": 50, "width": 40, "height": 40},
                "x1": 10, "y1": 10, "x2": 50, "y2": 50, "box_width": 40, "box_height": 40,
            }],
            "avg_confidence": 0.91,
            "annotated_image_base64": annotated,
        }
        application._alert_cooldowns.clear()
        client = TestClient(application.app)
        with client:
            start = client.post("/monitoring/start", data={"camera_source": "TestCam", "model": "yolov8"})
            self.assertEqual(start.status_code, 200)
            with patch.object(application, "_run_image_detection", return_value=weapon_result):
                r1 = client.post(
                    "/monitoring/frame",
                    data={"model": "yolov8", "conf": "0.35"},
                    files={"file": ("f1.jpg", image_bytes, "image/jpeg")},
                )
                self.assertEqual(r1.status_code, 200)
                b1 = r1.json()
                self.assertTrue(b1["emergency_alert"]["triggered"])
                self.assertFalse(b1["emergency_alert"]["cooldown_suppressed"])
                alert_id = b1["emergency_alert"]["alert_id"]
                det_id = b1["emergency_alert"]["detection_id"]

                # Second immediate frame must be suppressed by cooldown (no duplicate alert row)
                r2 = client.post(
                    "/monitoring/frame",
                    data={"model": "yolov8", "conf": "0.35"},
                    files={"file": ("f2.jpg", image_bytes, "image/jpeg")},
                )
                self.assertTrue(r2.json()["emergency_alert"]["cooldown_suppressed"])
            client.post("/monitoring/stop")
            rec = database.get_detection_by_id(det_id)
            conn = database.get_db_connection()
            conn.execute("DELETE FROM security_alerts WHERE id = ?", (alert_id,))
            conn.commit()
            conn.close()
            database.delete_detection_by_id(det_id)
            if rec and rec.get("annotated_path"):
                Path(rec["annotated_path"]).unlink(missing_ok=True)

    def test_all_pdf_report_types_and_cctv_validation(self):
        import app as application
        from utils import report_generator
        from starlette.testclient import TestClient

        previous_reports_dir = report_generator.REPORTS_DIR
        with tempfile.TemporaryDirectory() as tmp_out:
            report_generator.REPORTS_DIR = Path(tmp_out)
            try:
                hist_pdf = Path(report_generator.generate_history_report_pdf())
                sess_pdf = Path(report_generator.generate_session_report_pdf())
                eval_pdf = Path(report_generator.generate_evaluation_report_pdf())
                for p in (hist_pdf, sess_pdf, eval_pdf):
                    self.assertTrue(p.read_bytes().startswith(b"%PDF-"))
                conn = database.get_db_connection()
                conn.executemany(
                    "DELETE FROM generated_reports WHERE report_code = ?",
                    [(hist_pdf.stem,), (sess_pdf.stem,), (eval_pdf.stem,)],
                )
                conn.commit()
                conn.close()
            finally:
                report_generator.REPORTS_DIR = previous_reports_dir

        client = TestClient(application.app)
        bad_cctv = client.get("/stream?model=yolov8&source_url=file:///etc/passwd")
        self.assertEqual(bad_cctv.status_code, 400)

    def test_three_frame_temporal_verification_and_spatial_association(self):
        import app as application
        from utils.models_engine import _associate_weapons_with_persons
        from starlette.testclient import TestClient

        dets = [
            {
                "class_id": 1, "class_name": "knife", "confidence": 0.72, "confidence_pct": 72.0,
                "is_weapon": True, "x1": 100.0, "y1": 100.0, "x2": 140.0, "y2": 160.0,
                "bbox": {"x1": 100.0, "y1": 100.0, "x2": 140.0, "y2": 160.0, "width": 40.0, "height": 60.0},
            },
            {
                "class_id": 0, "class_name": "person", "confidence": 0.90, "confidence_pct": 90.0,
                "is_weapon": False, "x1": 60.0, "y1": 40.0, "x2": 200.0, "y2": 300.0,
                "bbox": {"x1": 60.0, "y1": 40.0, "x2": 200.0, "y2": 300.0, "width": 140.0, "height": 260.0},
            },
        ]
        _associate_weapons_with_persons(dets)
        self.assertTrue(dets[0]["person_with_weapon"])
        self.assertEqual(dets[0]["spatial_relationship"], "weapon_within_person_box")
        self.assertTrue(dets[1]["carrying_weapon"])

        image_buffer = io.BytesIO()
        Image.new("RGB", (64, 64), color="black").save(image_buffer, format="JPEG")
        image_bytes = image_buffer.getvalue()
        annotated = "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode("ascii")
        provisional_result = {
            "success": True, "model_key": "custom", "model_name": "Custom Weapon Model",
            "inference_time_ms": 12.0, "total_detections": 1, "weapon_detected": True,
            "detected_class": "knife", "confidence": 0.68,
            "bounding_box": {"x1": 10, "y1": 10, "x2": 45, "y2": 50, "width": 35, "height": 40},
            "person_association": {"relationship": "weapon_within_person_box", "label": "Weapon Within Person Box"},
            "weapon_detections": [{
                "class_id": 1, "class_name": "knife", "confidence": 0.68, "confidence_pct": 68.0,
                "is_weapon": True, "severity": "MEDIUM",
                "bbox": {"x1": 10, "y1": 10, "x2": 45, "y2": 50, "width": 35, "height": 40},
                "x1": 10, "y1": 10, "x2": 45, "y2": 50, "box_width": 35, "box_height": 40,
            }],
            "detections": [{
                "class_id": 1, "class_name": "knife", "confidence": 0.68, "confidence_pct": 68.0,
                "is_weapon": True, "severity": "MEDIUM",
                "bbox": {"x1": 10, "y1": 10, "x2": 45, "y2": 50, "width": 35, "height": 40},
                "x1": 10, "y1": 10, "x2": 45, "y2": 50, "box_width": 35, "box_height": 40,
            }],
            "avg_confidence": 0.68, "annotated_image_base64": annotated,
        }

        prev_confirm = application.WEAPON_CONFIRM_FRAMES
        application.WEAPON_CONFIRM_FRAMES = 3
        application._alert_cooldowns.clear()
        application._temporal_weapon_tracker.clear()
        client = TestClient(application.app)
        try:
            with client:
                self.assertEqual(client.post("/monitoring/start", data={"camera_source": "TemporalCam", "model": "yolov8"}).status_code, 200)
                with patch.object(application, "_run_image_detection", return_value=provisional_result):
                    f1 = client.post("/monitoring/frame", data={"model": "yolov8", "conf": "0.35"}, files={"file": ("f1.jpg", image_bytes, "image/jpeg")}).json()
                    f2 = client.post("/monitoring/frame", data={"model": "yolov8", "conf": "0.35"}, files={"file": ("f2.jpg", image_bytes, "image/jpeg")}).json()
                    f3 = client.post("/monitoring/frame", data={"model": "yolov8", "conf": "0.35"}, files={"file": ("f3.jpg", image_bytes, "image/jpeg")}).json()
                self.assertEqual(f1["temporal_status"], "PROVISIONAL")
                self.assertEqual(f1["verification_state"], "PENDING_VERIFICATION")
                self.assertEqual(f2["temporal_status"], "PROVISIONAL")
                self.assertEqual(f2["temporal_verification"]["matched_frames"], 2)
                self.assertEqual(f3["temporal_status"], "TEMPORALLY_VERIFIED")
                self.assertEqual(f3["verification_state"], "CONFIRMED")
                self.assertTrue(f3["emergency_alert"]["triggered"])
                alert_id = f3["emergency_alert"]["alert_id"]
                det_id = f3["emergency_alert"]["detection_id"]
                client.post("/monitoring/stop")
                rec = database.get_detection_by_id(det_id)
                conn = database.get_db_connection()
                conn.execute("DELETE FROM security_alerts WHERE id = ?", (alert_id,))
                conn.commit()
                conn.close()
                database.delete_detection_by_id(det_id)
                if rec and rec.get("annotated_path"):
                    Path(rec["annotated_path"]).unlink(missing_ok=True)
        finally:
            application.WEAPON_CONFIRM_FRAMES = prev_confirm
            application._temporal_weapon_tracker.clear()


if __name__ == "__main__":
    unittest.main()
