"""
Comprehensive Report Generation Module for Real-Time Weapon Detection Surveillance System.
Generates:
  1. Individual Detection PDF Report
  2. Complete Detection History PDF Report
  3. Monitoring Session PDF Report
  4. Model Evaluation & Benchmark PDF Report
  5. YOLOv8 vs YOLO11 Comparison PDF Report
  6. CSV Audit Export
Saves generated PDFs into generated_reports_files/ and registers them in SQLite.
"""

import csv
import datetime
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fpdf import FPDF
from fpdf.enums import XPos, YPos

import database

REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "generated_reports_files"))
REPORTS_DIR.mkdir(exist_ok=True)


def _safe_ascii(val: Any) -> str:
    """Keep text strictly compatible with core Helvetica latin-1 PDF font."""
    return str(val or "").encode("latin-1", "replace").decode("latin-1")


class AcademicPDF(FPDF):
    """Custom surveillance & academic report style with header and footer."""

    def __init__(self, report_title: str, report_code: str):
        super().__init__()
        self.report_title = _safe_ascii(report_title)
        self.report_code = _safe_ascii(report_code)

    def header(self):
        self.set_fill_color(15, 23, 42)
        self.rect(0, 0, 210, 24, "F")

        self.set_font("Helvetica", "B", 11)
        self.set_text_color(255, 255, 255)
        self.set_xy(10, 5)
        self.cell(125, 7, "REAL-TIME WEAPON DETECTION SURVEILLANCE SYSTEM", align="L")

        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(148, 163, 184)
        self.set_xy(10, 13)
        self.cell(125, 6, self.report_title, align="L")

        self.set_font("Helvetica", "B", 8.5)
        self.set_text_color(56, 189, 248)
        self.set_xy(135, 9)
        self.cell(65, 6, f"Report ID: {self.report_code}", align="R")

        self.ln(18)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(140, 140, 150)
        self.cell(
            0,
            10,
            f"Page {self.page_no()}/{{nb}}  |  Generated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            align="C",
        )


def generate_individual_pdf(detection_id: int) -> Optional[str]:
    """Generate an individual weapon/object detection incident PDF report."""
    data = database.get_detection_by_id(detection_id)
    if not data:
        return None

    code = f"DET-{detection_id:04d}-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
    pdf = AcademicPDF("Individual Detection Report", code)
    pdf.alias_nb_pages()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(30, 41, 67)
    pdf.cell(0, 9, "Individual Weapon Detection & Evidence Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(100, 100, 110)
    pdf.cell(
        0,
        6,
        f"Report ID: {code}  |  Detection ID: #{data['id']}  |  Timestamp (UTC): {data['detection_date']} {data['detection_time']}",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(3)

    alerts = database.get_security_alerts_for_detection(detection_id)
    linked_alert = alerts[0] if alerts else None

    pdf.set_fill_color(245, 247, 250)
    pdf.rect(10, pdf.get_y(), 190, 56, "F")

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(30, 30, 30)
    pdf.set_xy(14, pdf.get_y() + 3)
    pdf.cell(65, 6.5, _safe_ascii(f"File / Stream: {data['filename'][:28]}"))
    pdf.cell(65, 6.5, _safe_ascii(f"Model: {data['model_name'][:32]}"))
    pdf.cell(55, 6.5, f"Latency: {data['inference_time_ms']} ms", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(14)
    pdf.cell(65, 6.5, _safe_ascii(f"Camera Source: {data.get('camera_source') or data.get('media_type', 'image')}"))
    pdf.cell(65, 6.5, f"Total Detections: {data['total_objects']}")
    pdf.cell(55, 6.5, f"Avg Confidence: {round((data['avg_confidence'] or 0) * 100, 1)}%", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    alert_status_str = (
        f"{linked_alert['incident_code']} ({linked_alert['status']} / {linked_alert['severity']})"
        if linked_alert
        else (data.get("alert_status") or "SAFE / NO ALERT")
    )
    pdf.set_x(14)
    pdf.cell(180, 6.5, _safe_ascii(f"Alert Status: {alert_status_str}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(14)
    pdf.cell(180, 6.5, _safe_ascii(f"Detected Classes: {data['detected_classes'] or 'None'}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    if linked_alert:
        pdf.set_x(14)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.multi_cell(
            182,
            5,
            _safe_ascii(
                f"Alert Details: {linked_alert.get('description', '')} | "
                f"Review Notes: {linked_alert.get('review_notes') or 'Pending operator review'}"
            ),
        )
    pdf.ln(10)

    # Bounding boxes table
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.set_text_color(30, 41, 67)
    pdf.cell(0, 8, "Detected Objects, Bounding Boxes & Confidence Scores", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    details = data.get("details", [])
    if details:
        pdf.set_fill_color(41, 128, 185)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 8.5)
        col_w = [18, 18, 34, 26, 56, 38]
        headers = ["Detail ID", "Class ID", "Weapon / Class", "Confidence", "Bounding Box (X1,Y1->X2,Y2)", "Dimensions"]
        for i, h in enumerate(headers):
            pdf.cell(col_w[i], 7, h, border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=True)
        pdf.ln(7)

        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(30, 30, 30)
        fill = False
        for det in details:
            pdf.set_fill_color(248, 249, 252) if fill else pdf.set_fill_color(255, 255, 255)
            bbox_str = f"({det['x1']}, {det['y1']}) -> ({det['x2']}, {det['y2']})"
            dim_str = f"{det['box_width']} x {det['box_height']} px"
            pdf.cell(col_w[0], 6.5, str(det["id"]), border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
            pdf.cell(col_w[1], 6.5, str(det["class_id"]), border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
            pdf.cell(col_w[2], 6.5, _safe_ascii(det["class_name"]), border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=fill)
            pdf.cell(col_w[3], 6.5, f"{round(det['confidence']*100, 1)}%", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
            pdf.cell(col_w[4], 6.5, bbox_str, border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
            pdf.cell(col_w[5], 6.5, dim_str, border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C", fill=fill)
            fill = not fill
    else:
        pdf.set_font("Helvetica", "I", 9.5)
        pdf.cell(0, 8, "No objects exceeded the confidence threshold.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    evidence_img = data.get("annotated_path") or (linked_alert.get("snapshot_path") if linked_alert else None)
    if evidence_img and Path(evidence_img).is_file():
        if pdf.get_y() > 165:
            pdf.add_page()
        pdf.ln(5)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(30, 41, 67)
        pdf.cell(0, 7, "Evidence Screenshot (Annotated Frame)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.image(str(evidence_img), w=175)

    out_file = REPORTS_DIR / f"{code}.pdf"
    pdf.output(str(out_file))
    _record_report_in_db(code, "INDIVIDUAL", f"Detection Report #{detection_id}", "PDF", str(out_file))
    return str(out_file)


def generate_history_report_pdf(limit: int = 100) -> str:
    """Generate a Complete Detection History PDF report covering all logged detections and alerts."""
    records = database.get_all_history(limit=limit)
    alerts = database.get_security_alerts(limit=limit)
    stats = database.get_dashboard_stats()

    code = f"HIST-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    pdf = AcademicPDF("Complete Detection History Report", code)
    pdf.alias_nb_pages()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(30, 41, 67)
    pdf.cell(0, 9, "Complete Detection History & Alert Summary Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(80, 90, 105)
    pdf.cell(
        0,
        6,
        f"Total Scans: {stats['total_scans']}  |  Total Objects: {stats['total_objects']}  |  "
        f"Avg Latency: {stats['avg_inference_time_ms']} ms  |  Logged Alerts: {len(alerts)}",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(4)

    pdf.set_fill_color(30, 41, 67)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8)
    col_w = [12, 38, 34, 34, 16, 36, 20]
    headers = ["ID", "Date / Time (UTC)", "Source / File", "Model", "Objs", "Detected Classes", "Avg Conf"]
    for i, h in enumerate(headers):
        pdf.cell(col_w[i], 7, h, border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=True)
    pdf.ln(7)

    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(30, 30, 30)
    fill = False
    for r in records[:60]:
        pdf.set_fill_color(248, 249, 252) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.cell(col_w[0], 6, str(r["id"]), border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
        pdf.cell(col_w[1], 6, f"{r['detection_date']} {r['detection_time']}", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
        pdf.cell(col_w[2], 6, _safe_ascii(r["filename"])[:20], border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=fill)
        pdf.cell(col_w[3], 6, _safe_ascii(r["model_name"])[:19], border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=fill)
        pdf.cell(col_w[4], 6, str(r["total_objects"]), border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
        pdf.cell(col_w[5], 6, _safe_ascii(r["detected_classes"] or "None")[:20], border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=fill)
        pdf.cell(col_w[6], 6, f"{round((r['avg_confidence'] or 0)*100, 1)}%", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C", fill=fill)
        fill = not fill

    if not records:
        pdf.cell(190, 8, "No detection history records found.", border=1, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    out_file = REPORTS_DIR / f"{code}.pdf"
    pdf.output(str(out_file))
    _record_report_in_db(code, "HISTORY", "Complete Detection History Report", "PDF", str(out_file))
    return str(out_file)


def generate_session_report_pdf(session_id: Optional[int] = None) -> str:
    """Generate a Monitoring Session PDF Report for a specific session or all recent sessions."""
    sessions = [database.get_monitoring_session_by_id(session_id)] if session_id else database.get_monitoring_sessions(limit=25)
    sessions = [s for s in sessions if s]
    alerts = database.get_security_alerts(limit=50)

    code = f"SESSRPT-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    pdf = AcademicPDF("Monitoring Session Report", code)
    pdf.alias_nb_pages()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(30, 41, 67)
    pdf.cell(0, 9, "Live Surveillance Monitoring Session Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    pdf.set_fill_color(30, 41, 67)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8)
    col_w = [40, 32, 34, 34, 18, 16, 16]
    headers = ["Session Code", "Camera Source", "Start Time (UTC)", "End Time (UTC)", "Dur (s)", "Frames", "Status"]
    for i, h in enumerate(headers):
        pdf.cell(col_w[i], 7, h, border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=True)
    pdf.ln(7)

    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(30, 30, 30)
    fill = False
    for s in sessions:
        pdf.set_fill_color(248, 249, 252) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.cell(col_w[0], 6, _safe_ascii(s.get("session_code", ""))[:22], border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=fill)
        pdf.cell(col_w[1], 6, _safe_ascii(s.get("camera_source", ""))[:18], border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=fill)
        pdf.cell(col_w[2], 6, _safe_ascii(str(s.get("start_time", ""))[:19]), border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
        pdf.cell(col_w[3], 6, _safe_ascii(str(s.get("end_time") or "Active")[:19]), border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
        pdf.cell(col_w[4], 6, str(s.get("duration_seconds", 0)), border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
        pdf.cell(col_w[5], 6, str(s.get("total_frames_analyzed", 0)), border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=fill)
        pdf.cell(col_w[6], 6, _safe_ascii(s.get("status", "")), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C", fill=fill)
        fill = not fill

    if not sessions:
        pdf.cell(190, 8, "No monitoring sessions recorded yet.", border=1, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(30, 41, 67)
    pdf.cell(0, 7, f"Recent Security Alerts ({len(alerts)} logged)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8)
    for a in alerts[:15]:
        pdf.multi_cell(
            190,
            5,
            _safe_ascii(
                f"- {a['incident_code']} [{a['severity']}/{a['status']}] "
                f"{a['incident_date']} {a['incident_time']} ({a['camera_source']}): {a['description']}"
            ),
        )

    out_file = REPORTS_DIR / f"{code}.pdf"
    pdf.output(str(out_file))
    _record_report_in_db(code, "SESSION", "Monitoring Session Report", "PDF", str(out_file))
    return str(out_file)


def generate_evaluation_report_pdf() -> str:
    """Generate a Model Evaluation PDF Report combining real validation metrics & latency benchmarks."""
    from utils.evaluator import get_evaluation_metrics, run_benchmark_comparison

    evals = get_evaluation_metrics()
    bench = run_benchmark_comparison(iterations=2)

    code = f"EVAL-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    pdf = AcademicPDF("Model Evaluation Report", code)
    pdf.alias_nb_pages()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(30, 41, 67)
    pdf.cell(0, 9, "Weapon Detection Model Evaluation & Benchmark Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "1. Measured Inference Latency Benchmarks", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_fill_color(41, 128, 185)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8.5)
    for w, label in [(62, "Model"), (38, "Version"), (32, "Avg Latency"), (26, "FPS"), (32, "Parameters")]:
        pdf.cell(w, 7, label, border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=True)
    pdf.ln(7)

    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(30, 30, 30)
    for mkey, info in bench.get("measured_benchmarks", {}).items():
        pdf.cell(62, 6, _safe_ascii(info["model_name"])[:34], border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L")
        pdf.cell(38, 6, _safe_ascii(info["version"])[:20], border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C")
        pdf.cell(32, 6, f"{info['avg_latency_ms']} ms", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C")
        pdf.cell(26, 6, f"{info['fps']}", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C")
        pdf.cell(32, 6, _safe_ascii(info["parameters"])[:18], border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(30, 41, 67)
    pdf.cell(0, 7, "2. Recorded Accuracy Metrics (Precision, Recall, F1, mAP)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    if evals:
        pdf.set_fill_color(30, 41, 67)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 8)
        for w, label in [(48, "Model"), (32, "Dataset"), (22, "Precision"), (22, "Recall"), (22, "F1"), (22, "mAP50"), (22, "mAP50-95")]:
            pdf.cell(w, 7, label, border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C", fill=True)
        pdf.ln(7)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(30, 30, 30)
        for ev in evals:
            pdf.cell(48, 6, _safe_ascii(ev["model_name"])[:25], border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L")
            pdf.cell(32, 6, _safe_ascii(ev["dataset_tested"])[:18], border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C")
            pdf.cell(22, 6, f"{round(ev['precision']*100, 1)}%", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C")
            pdf.cell(22, 6, f"{round(ev['recall']*100, 1)}%", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C")
            pdf.cell(22, 6, f"{round(ev['f1_score']*100, 1)}%", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C")
            pdf.cell(22, 6, f"{round(ev['map50']*100, 1)}%", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="C")
            pdf.cell(22, 6, f"{round(ev['map50_95']*100, 1)}%", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    else:
        pdf.set_font("Helvetica", "I", 9.5)
        pdf.multi_cell(
            0,
            6,
            "No verified weapon dataset evaluation runs recorded yet. Train the custom weapon model (train.py) or run validation to populate Precision, Recall, F1, and mAP metrics.",
        )

    out_file = REPORTS_DIR / f"{code}.pdf"
    pdf.output(str(out_file))
    _record_report_in_db(code, "EVALUATION", "Model Evaluation Report", "PDF", str(out_file))
    return str(out_file)


def generate_comparison_report_pdf() -> str:
    """Generate an architecture and measured-latency comparison report across YOLOv8, YOLO11, and Custom Weapon."""
    from utils.evaluator import run_benchmark_comparison

    comparison = run_benchmark_comparison(iterations=2)
    benchmarks = comparison["measured_benchmarks"]
    metrics = comparison["empirical_metrics"]

    code = f"CMP-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    pdf = AcademicPDF("YOLOv8 vs YOLO11 Comparison Report", code)
    pdf.alias_nb_pages()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(30, 41, 67)
    pdf.cell(0, 10, "YOLOv8 vs YOLO11 Comparative Architectural Analysis", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(100, 100, 110)
    pdf.cell(0, 6, "Architecture and locally measured inference latency comparison", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_fill_color(41, 128, 185)
    pdf.set_text_color(255, 255, 255)
    col_w = [45, 70, 75]
    pdf.cell(col_w[0], 8, "Dimension / Metric", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=True)
    pdf.cell(col_w[1], 8, "YOLOv8 Nano (yolov8n)", border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=True)
    pdf.cell(col_w[2], 8, "YOLO11 Nano (yolo11n)", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="L", fill=True)

    metric_by_model = {
        row["model_name"].lower().replace("-", "").replace(" ", ""): row
        for row in metrics
    }

    def metric_value(model_key: str, field: str, suffix: str = "") -> str:
        aliases = {"yolov8": ("yolov8", "yolov8n"), "yolo11": ("yolo11", "yolo11n")}
        row = next(
            (metric_by_model[name] for name in aliases[model_key] if name in metric_by_model),
            None,
        )
        return f"{row[field]}{suffix}" if row else "Not measured"

    rows = [
        ("Backbone block", "C2f", "C3k2"),
        ("Attention block", "None", "C2PSA"),
        (
            "Mean latency (CPU/GPU)",
            f"{benchmarks['yolov8']['avg_latency_ms']} ms" if "yolov8" in benchmarks else "Unavailable",
            f"{benchmarks['yolo11']['avg_latency_ms']} ms" if "yolo11" in benchmarks else "Unavailable",
        ),
        (
            "Measured throughput",
            f"{benchmarks['yolov8']['fps']} FPS" if "yolov8" in benchmarks else "Unavailable",
            f"{benchmarks['yolo11']['fps']} FPS" if "yolo11" in benchmarks else "Unavailable",
        ),
        ("Precision", metric_value("yolov8", "precision"), metric_value("yolo11", "precision")),
        ("Recall", metric_value("yolov8", "recall"), metric_value("yolo11", "recall")),
        ("mAP50", metric_value("yolov8", "map50"), metric_value("yolo11", "map50")),
        ("mAP50-95", metric_value("yolov8", "map50_95"), metric_value("yolo11", "map50_95")),
    ]

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 30, 30)
    fill = False
    for metric, v8_val, v11_val in rows:
        pdf.set_fill_color(248, 249, 252) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.cell(col_w[0], 7, metric, border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=fill)
        pdf.cell(col_w[1], 7, v8_val, border=1, new_x=XPos.RIGHT, new_y=YPos.TOP, align="L", fill=fill)
        pdf.cell(col_w[2], 7, v11_val, border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="L", fill=fill)
        fill = not fill

    out_file = REPORTS_DIR / f"{code}.pdf"
    pdf.output(str(out_file))
    _record_report_in_db(code, "COMPARISON", "YOLOv8 vs YOLO11 Comparison Report", "PDF", str(out_file))
    return str(out_file)


def export_history_to_csv() -> str:
    """Exports all detection records, localized box coordinates, and incident status to CSV."""
    code = f"EXPORT-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_file = REPORTS_DIR / f"{code}.csv"

    conn = database.get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT
        h.id, d.id, h.detection_date, h.detection_time, h.media_type, h.filename, h.model_name,
        h.total_objects, h.avg_confidence, h.inference_time_ms,
        CASE
        WHEN a.id IS NOT NULL AND a.status IN ('NEW', 'ACKNOWLEDGED')
            THEN 'POTENTIAL SECURITY INCIDENT - HUMAN VERIFICATION REQUIRED'
        ELSE 'SAFE / NO INCIDENT REPORTED'
        END as safety_status,
    d.class_id, d.class_name, d.confidence, d.x1, d.y1, d.x2, d.y2,
    d.frame_index, d.video_time_seconds,
        COALESCE(a.incident_code, 'N/A') as incident_code,
        COALESCE(a.status, 'NO_INCIDENT') as alert_status,
        a.review_notes, a.acknowledged_at, a.resolved_at,
        a.incident_date, a.incident_time, a.snapshot_path
    FROM detection_history h
    LEFT JOIN detection_details d ON h.id = d.detection_id
    LEFT JOIN security_alerts a ON h.id = a.detection_id
        AND (a.detection_detail_id IS NULL OR a.detection_detail_id = d.id)
    ORDER BY h.id DESC
    """)
    rows = cursor.fetchall()
    conn.close()

    with open(out_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Detection ID", "Detail ID", "Date UTC", "Time UTC", "Source", "Filename", "Model Name",
            "Total Objects in Image", "Average Confidence", "Inference Time (ms)", "Safety Status",
            "Class ID", "Object Category/Class", "Object Confidence",
            "Bbox X1", "Bbox Y1", "Bbox X2", "Bbox Y2", "Video Frame Index", "Video Time (seconds)",
            "Incident Code", "Alert Status", "Review Notes", "Acknowledged At UTC",
            "Resolved At UTC", "Incident Date UTC", "Incident Time UTC", "Snapshot Path"
        ])
        for r in rows:
            writer.writerow(list(r))

    _record_report_in_db(code, "CSV_EXPORT", "Full Detection History Export", "CSV", str(out_file))
    return str(out_file)


def _record_report_in_db(code: str, rtype: str, title: str, fmt: str, path_str: str) -> None:
    conn = database.get_db_connection()
    cursor = conn.cursor()
    size_kb = round(os.path.getsize(path_str) / 1024.0, 1) if os.path.exists(path_str) else 0.0
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        """
        INSERT OR REPLACE INTO generated_reports (
            report_code, report_type, title, format, file_path, generated_at, file_size_kb
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (code, rtype, title, fmt, path_str, now, size_kb),
    )
    conn.commit()
    conn.close()


def get_all_reports() -> List[Dict[str, Any]]:
    conn = database.get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM generated_reports ORDER BY id DESC")
    reports = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return reports
