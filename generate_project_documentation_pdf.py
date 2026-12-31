"""
Script to generate the complete Master Technical Documentation PDF for the
AI-Powered Object Detection System (YOLOv8, YOLO11, CNN, FastAPI, SQLite3).
"""

import os
import sys
from pathlib import Path
from fpdf import FPDF
from fpdf.enums import XPos, YPos

class ProjectDocumentationPDF(FPDF):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(15, 15, 15)

    def header(self):
        if self.page_no() == 1:
            return
        self.set_fill_color(26, 32, 53)
        self.rect(0, 0, 210, 14, "F")
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(255, 255, 255)
        self.set_xy(15, 3)
        self.cell(100, 8, "AI-POWERED OBJECT DETECTION SYSTEM - TECHNICAL SPECIFICATION", align="L")
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(200, 210, 230)
        self.set_xy(120, 3)
        self.cell(75, 8, "FastAPI | YOLOv8 | YOLO11 | CNN | SQLite", align="R")
        self.ln(12)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 130, 145)
        self.cell(90, 8, "Project Technical Defense & Architecture Guide", align="L")
        self.cell(90, 8, f"Page {self.page_no()}/{{nb}}", align="R")

    def chapter_title(self, num_str, title_str):
        self.ln(3)
        self.set_fill_color(235, 243, 255)
        self.rect(15, self.get_y(), 180, 8.5, "F")
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(26, 54, 93)
        self.set_x(18)
        self.cell(0, 8.5, f"{num_str}. {title_str.upper()}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(2)

    def section_subtitle(self, title_str):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(30, 64, 175)
        self.cell(0, 6, title_str, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(0.5)

    def body_text(self, text):
        self.set_font("Helvetica", "", 8)
        self.set_text_color(40, 45, 55)
        self.multi_cell(180, 4.2, text)
        self.ln(1.5)

    def bullet_point(self, bold_prefix, text):
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(20, 30, 45)
        self.set_x(18)
        self.cell(4, 4.2, "-")
        self.set_x(23)
        prefix_w = self.get_string_width(bold_prefix) + 1
        self.cell(prefix_w, 4.2, bold_prefix)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(50, 55, 65)
        self.multi_cell(180 - 8 - prefix_w, 4.2, text)
        self.ln(1)

    def draw_table(self, headers, rows, col_widths, align_list=None):
        if align_list is None:
            align_list = ["L"] * len(headers)
        
        self.set_fill_color(30, 58, 138)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 8)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 6.5, h, border=1, align="C", fill=True)
        self.ln()

        self.set_font("Helvetica", "", 7.5)
        fill = False
        for row in rows:
            if self.get_y() > 270:
                self.add_page()
                self.set_fill_color(30, 58, 138)
                self.set_text_color(255, 255, 255)
                self.set_font("Helvetica", "B", 8)
                for i, h in enumerate(headers):
                    self.cell(col_widths[i], 6.5, h, border=1, align="C", fill=True)
                self.ln()
                self.set_font("Helvetica", "", 7.5)

            self.set_fill_color(248, 250, 252) if fill else self.set_fill_color(255, 255, 255)
            self.set_text_color(30, 40, 50)
            
            max_lines = 1
            for i, val in enumerate(row):
                lines = len(self.multi_cell(col_widths[i], 4, str(val), dry_run=True, output="LINES"))
                if lines > max_lines:
                    max_lines = lines
            row_h = max(5.5, max_lines * 4)

            x_start = self.get_x()
            y_start = self.get_y()

            for i, val in enumerate(row):
                self.set_xy(x_start + sum(col_widths[:i]), y_start)
                self.rect(x_start + sum(col_widths[:i]), y_start, col_widths[i], row_h, "DF")
                self.multi_cell(col_widths[i], 4, str(val), align=align_list[i])

            self.set_xy(x_start, y_start + row_h)
            fill = not fill
        self.ln(2)

def generate_pdf(out_file="Project_Documentation_AI_Object_Detection.pdf"):
    pdf = ProjectDocumentationPDF()
    pdf.alias_nb_pages()
    pdf.add_page()

    # COVER / HEADER BANNER
    pdf.set_fill_color(26, 32, 53)
    pdf.rect(15, 15, 180, 36, "F")

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(20, 19)
    pdf.cell(170, 7, "AI-POWERED OBJECT DETECTION SYSTEM", align="L")

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(245, 158, 11)
    pdf.set_xy(20, 27)
    pdf.cell(170, 5, "Computer Vision, Deep Learning, CNN, YOLOv8, YOLO11 and FastAPI", align="L")

    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(200, 215, 235)
    pdf.set_xy(20, 34)
    pdf.cell(170, 5, "Complete Master Technical Architecture, Implementation and Defense Guide", align="L")

    pdf.set_xy(15, 45)
    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(100, 110, 125)
    pdf.cell(90, 6, "Platform Version: 3.0.0 | Academic Presentation Edition", align="L")
    pdf.cell(90, 6, "Backend: FastAPI ASGI | Engine: PyTorch / Ultralytics", align="R")
    pdf.ln(7)

    # 1. EXECUTIVE SUMMARY
    pdf.chapter_title("1", "Executive Summary and Architectural Overview")
    pdf.body_text(
        "This project represents an end-to-end, production-grade Artificial Intelligence and Computer Vision system designed "
        "to deliver real-time multi-scale object detection, empirical architecture comparison, educational CNN feature-map "
        "decomposition, and human-in-the-loop security incident auditing. Built with a decoupled modular architecture, the system "
        "integrates high-throughput inference engines with an asynchronous FastAPI backend and a responsive operator dashboard."
    )
    pdf.bullet_point("Primary Goal:", "Simultaneous multi-scale spatial localization and class categorization across live camera streams, recorded video files, and uploaded high-resolution imagery.")
    pdf.bullet_point("Core Engine:", "Ultralytics YOLOv8 Nano (yolov8n.pt) and YOLO11 Nano (yolo11n.pt) combined with an educational 6-stage CNN feature extraction pipeline.")
    pdf.bullet_point("Ethical AI Principle:", "Everyday detected objects (persons, chairs, bottles, laptops) remain classified as SAFE by default. Security incident escalations occur strictly upon explicit human operator review and authorization.")

    # 2. COMPLETE PIPELINE ARCHITECTURE
    pdf.chapter_title("2", "Deep Learning Neural Network Pipeline")
    pdf.body_text(
        "The object detection backbone, neck, and head operate as a synchronized multi-stage pipeline processing input tensors "
        "at 640x640x3 resolution through hierarchical spatial reductions:"
    )

    pipe_headers = ["Stage", "Network Module", "Key Mathematical Operations", "Output Tensor Size", "Functional Role"]
    pipe_cols = [22, 38, 55, 30, 35]
    pipe_rows = [
        ["Input", "Image Preprocessor", "Resize, BGR->RGB, Normalization [0,1]", "640 x 640 x 3", "Raw visual acquisition"],
        ["Backbone P1", "CBS Conv (Stem)", "Conv2D (k=3, s=2), BatchNorm, SiLU", "320 x 320 x 16", "Low-level edges and textures"],
        ["Backbone P2", "C2f / C3k2 Stage 1", "Split, Bottleneck residual flow, Concat", "160 x 160 x 32", "Corner and contour extraction"],
        ["Backbone P3", "C2f / C3k2 Stage 2", "Cross-stage partial feature hierarchy", "80 x 80 x 64", "Fine spatial details (Small objects)"],
        ["Backbone P4", "C2f / C3k2 Stage 3", "Hierarchical bottleneck downsampling", "40 x 40 x 128", "Mid-level semantic representations"],
        ["Backbone P5", "C2PSA + SPPF", "Spatial Pyramid Pooling + Pointwise Attention", "20 x 20 x 256", "Global context (Large objects)"],
        ["Neck (FPN)", "Top-Down Pathway", "Bilinear Upsampling (2x) + Feature Concat", "P5->P4->P3", "Transfers semantics to shallow layers"],
        ["Neck (PAN)", "Bottom-Up Pathway", "Strided Conv2D (s=2) + Feature Concat", "P3->P4->P5", "Transfers spatial boundaries to deep layers"],
        ["Head (P3/8)", "Decoupled Head 1", "Conv2D Cls (BCE) + Conv2D Reg (CIoU/DFL)", "80 x 80 x (C+4)", "Small object predictions"],
        ["Head (P4/16)", "Decoupled Head 2", "Conv2D Cls (BCE) + Conv2D Reg (CIoU/DFL)", "40 x 40 x (C+4)", "Medium object predictions"],
        ["Head (P5/32)", "Decoupled Head 3", "Conv2D Cls (BCE) + Conv2D Reg (CIoU/DFL)", "20 x 20 x (C+4)", "Large object predictions"],
        ["Output", "NMS Filter", "Non-Maximum Suppression (IoU thresh = 0.45)", "BBoxes [x1,y1,x2,y2]", "Final localized detections"]
    ]
    pdf.draw_table(pipe_headers, pipe_rows, pipe_cols)

    # 3. FRONTEND ARCHITECTURE
    pdf.chapter_title("3", "Frontend Architecture and Operator Dashboard")
    pdf.body_text(
        "The frontend is implemented in templates/index.html as a responsive, modern Single-Page Application (SPA). "
        "It eliminates heavy client-side framework bloat while providing real-time hardware telemetry and camera streaming."
    )
    pdf.bullet_point("HTML5 and Bootstrap 5:", "Provides semantic containers, dark-mode CSS theme (#090d16 background), responsive CSS grid columns, modal dialogues, badge pills, and cards.")
    pdf.bullet_point("Vanilla JavaScript (ES6+):", "Executes asynchronous Fetch API calls, real-time DOM updates, dynamic table rendering, and section switching without page reloads.")
    pdf.bullet_point("MediaDevices API:", "Invokes navigator.mediaDevices.getUserMedia() to bind directly to user webcams at 640x480 resolution, passing live video streams into canvas renderers.")
    pdf.bullet_point("Web Audio API:", "Programmatically synthesizes dual-frequency alarm chimes (880 Hz -> 440 Hz) using the browser native AudioContext synthesizer, eliminating external audio files.")
    pdf.bullet_point("Chart.js Integration:", "Renders live, interactive charts including Daily Detection Volume, Object Class Distribution, and Model Inference Latency comparisons.")

    # 4. BACKEND ARCHITECTURE & WHY FASTAPI
    pdf.chapter_title("4", "Backend Architecture and Why FastAPI Was Chosen")
    pdf.body_text(
        "The core server is orchestrated via FastAPI and Uvicorn in app.py. FastAPI was selected over traditional frameworks "
        "(such as Flask or Django) due to several fundamental architectural advantages:"
    )
    pdf.bullet_point("Asynchronous Concurrency (ASGI):", "Unlike WSGI servers (Flask/Django) that bind one thread per HTTP connection, FastAPI runs on Starlette ASGI, processing multiple concurrent WebSocket/MJPEG stream connections seamlessly.")
    pdf.bullet_point("Automatic Threadpool Delegation:", "Synchronous, computationally intensive operations (such as PyTorch model inference and PDF report generation) declared as standard def functions are automatically offloaded to an AnyIO background worker threadpool, preventing server event-loop stalls.")
    pdf.bullet_point("Data Validation with Pydantic:", "All incoming request payloads, query filters, and multipart form uploads undergo strict runtime schema validation, preventing unhandled exceptions and security vulnerabilities.")
    pdf.bullet_point("Standardized OpenAPI Documentation:", "Automatically publishes categorized REST documentation at /docs with 9 clean tags (Object Detection, Security Alerts, Diagnostics, etc.) and zero unclassified routes.")

    # 5. DATABASE ARCHITECTURE
    pdf.chapter_title("5", "Database Architecture and SQLite3 Schema")
    pdf.body_text(
        "The persistence layer is managed in database.py using SQLite3 (detection_system.db). It adheres to strict third normal form "
        "(3NF) relational design with foreign key constraints, indexation, and ACID compliance:"
    )

    db_headers = ["Table Name", "Primary Key", "Foreign Keys", "Key Attributes Stored", "Functional Purpose"]
    db_cols = [32, 20, 26, 52, 50]
    db_rows = [
        ["detection_history", "id (INTEGER)", "None", "filename, model_name, total_objects, avg_confidence, inference_time_ms, annotated_path, detection_date, detection_time", "Master audit header of every scanned image, video frame, or batch."],
        ["detection_details", "id (INTEGER)", "detection_id -> detection_history(id)", "class_id, class_name, confidence, x1, y1, x2, y2, box_width, box_height", "Granular spatial bounding box coordinates and classification metrics per object."],
        ["security_alerts", "id (INTEGER)", "detection_id -> detection_history(id)", "incident_code, severity, description, status (NEW/ACK/RESOLVED), review_notes, snapshot_path", "Human-in-the-loop incident audit trail for operator-flagged events."],
        ["generated_reports", "id (INTEGER)", "None", "report_code, report_type, title, format (PDF/CSV), file_path, generated_at, file_size_kb", "Catalog of downloadable formal PDF inspection certificates and CSV exports."],
        ["monitoring_sessions", "id (INTEGER)", "None", "session_code, start_time, end_time, camera_source, frames_analyzed, incidents_count, status", "Telemetry tracking live webcam monitoring session durations and activity."],
        ["system_health_events", "id (INTEGER)", "None", "component, event_type, status, message, created_at", "System logs recording hardware, camera, and database status transitions."]
    ]
    pdf.draw_table(db_headers, db_rows, db_cols)

    # 6. PYTHON LIBRARIES & ROLES
    pdf.chapter_title("6", "Python Libraries and Dependency Stack")
    pdf.body_text("Every library in the project environment (weapon_env) serves a targeted engineering purpose:")

    lib_headers = ["Library", "Module Import", "Exact Purpose in Project", "Primary File Location"]
    lib_cols = [28, 38, 80, 34]
    lib_rows = [
        ["FastAPI", "fastapi (FastAPI, UploadFile, Form)", "Declares the 33 REST endpoints, routing, and multipart parsing.", "app.py"],
        ["Uvicorn", "uvicorn", "High-performance ASGI web server hosting the application on 0.0.0.0:8000.", "start_system.bat / app.py"],
        ["PyTorch", "torch, torch.nn", "Core tensor computing framework executing GPU/CPU neural network graph operations.", "utils/detector.py"],
        ["Ultralytics", "from ultralytics import YOLO", "Loads YOLOv8 and YOLO11 pre-trained model weights, manages inference and NMS.", "utils/detector.py / train.py"],
        ["OpenCV", "cv2", "Decodes images, color-converts BGR->RGB, draws bounding boxes, streams MJPEG.", "utils/detector.py / cnn_module.py"],
        ["Pillow", "PIL (Image, ImageDraw)", "Cross-platform image loading, format conversions, and canvas rendering.", "utils/detector.py"],
        ["NumPy", "numpy (np)", "Vectorized matrix operations, coordinate math, IoU calculation, heatmap arrays.", "utils/detector.py / cnn_module.py"],
        ["Pandas", "pandas (pd)", "Structures historical detection data and compiles analytical summary tables.", "utils/evaluator.py"],
        ["FPDF2", "from fpdf import FPDF", "Programmatically generates formal academic PDF inspection reports and certificates.", "utils/report_generator.py"],
        ["Psutil", "psutil", "Probes hardware telemetry: CPU utilization percentage, RAM usage, and disk space.", "app.py (/system/health)"],
        ["Jinja2", "Jinja2Templates", "Template engine rendering index.html with server-side context variables.", "app.py"]
    ]
    pdf.draw_table(lib_headers, lib_rows, lib_cols)

    # 7. CLASSIFICATION VS. OBJECT DETECTION
    pdf.chapter_title("7", "Classification vs. Object Detection: Theoretical Distinction")
    pdf.body_text(
        "A critical distinction examiners look for is understanding the mathematical and architectural divergence between "
        "simple Image Classification and Multi-Scale Object Detection:"
    )

    diff_headers = ["Dimension", "Image Classification", "Object Detection (Used in This Project)"]
    diff_cols = [38, 70, 72]
    diff_rows = [
        ["Core Objective", "Answers 'What is in this entire image?' (1 global class).", "Answers 'What is it, AND where is it located?' (Localization + Classification)."],
        ["Mathematical Output", "A 1D probability distribution vector: P = Softmax(z) in R^C.", "Multi-dimensional tensor of bounding boxes [x1, y1, x2, y2] + class vectors."],
        ["Spatial Information", "Discarded in final layers via Global Average Pooling / Flatten.", "Explicitly preserved and enhanced via PAN-FPN multi-scale feature pyramids."],
        ["Architecture Type", "Fully Convolutional + Fully Connected (Dense) MLP head.", "Fully Convolutional with Decoupled Anchor-Free Regression/Classification heads."],
        ["Loss Function", "Standard Categorical Cross-Entropy: L = -sum(y_i * log(p_i)).", "Compound Multi-Task Loss: L_total = L_BCE (Class) + L_CIoU (Box) + L_DFL (Focal)."],
        ["Real-World Utility", "Tags an entire image as 'Room' or 'Street'.", "Detects 3 individual persons, 2 chairs, and 1 laptop with spatial pixel bounds."]
    ]
    pdf.draw_table(diff_headers, diff_rows, diff_cols)

    # 8. YOLOV8 VS. YOLO11
    pdf.chapter_title("8", "YOLOv8 vs. YOLO11: Deep Architectural Comparison")
    pdf.body_text(
        "This project integrates and compares two distinct generations of Ultralytics object detectors under identical runtime conditions:"
    )

    yolo_headers = ["Metric / Architectural Feature", "Ultralytics YOLOv8 Nano (yolov8n.pt)", "Ultralytics YOLO11 Nano (yolo11n.pt)", "Engineering Implication"]
    yolo_cols = [42, 44, 46, 48]
    yolo_rows = [
        ["Release Timeline", "Early 2023", "Late 2024 / 2025", "Next-generation structural optimizations"],
        ["Parameter Count", "3.2 Million Parameters", "2.6 Million Parameters (-19%)", "Reduced memory footprint and faster edge deployment"],
        ["Computational Complexity", "8.7 GFLOPs", "6.5 GFLOPs (-25%)", "Substantially reduced floating-point compute load"],
        ["Backbone Block", "C2f (CSP with 2 Convolutions)", "C3k2 (Lightweight CSP Block)", "Faster gradient propagation with lower parameter overhead"],
        ["Attention Mechanism", "None in standard backbone", "C2PSA (Self-Attention) at Stage P5", "Enhanced spatial feature focus on occluded targets"],
        ["Measured Latency (CPU)", "~124.97 ms per frame", "~145.20 ms per frame", "C2PSA attention introduces minor compute for higher mAP"],
        ["Anchor Mechanism", "Anchor-Free Task-Aligned Assigner", "Anchor-Free Task-Aligned Assigner", "Direct coordinate regression from grid cell centers"]
    ]
    pdf.draw_table(yolo_headers, yolo_rows, yolo_cols)

    pdf.section_subtitle("Understanding the C2f Module (YOLOv8):")
    pdf.body_text(
        "C2f stands for 'Cross Stage Partial with 2 Convolutions'. It evolved from YOLOv5 C3 module by eliminating redundant "
        "convolutional operations and adding split-and-merge bottleneck skip connections inspired by ELAN (Efficient Layer Aggregation "
        "Networks). The input feature map is split; one branch traverses a series of bottleneck blocks whose intermediate outputs are "
        "stacked and concatenated before a final 1x1 convolution fuses the gradient streams."
    )

    pdf.section_subtitle("Understanding the C3k2 and C2PSA Modules (YOLO11):")
    pdf.body_text(
        "YOLO11 introduces C3k2, which optimizes C2f with lighter kernel parameters, and injects C2PSA (Cross-Stage Partial with "
        "Pointwise Spatial Attention) directly at the deepest backbone stage (P5). C2PSA captures long-range inter-pixel spatial "
        "dependencies through multi-head self-attention, significantly reducing false negatives in dense or overlapping scenes."
    )

    # 9. COMPUTER VISION & CNN FEATURE DECOMPOSITION
    pdf.chapter_title("9", "Computer Vision and Educational CNN Feature Decomposition")
    pdf.body_text(
        "In addition to real-time YOLO detection, the project implements an educational Convolutional Neural Network module "
        "in utils/cnn_module.py. This visually demonstrates the mathematical mechanics of classical feature extraction layers:"
    )
    pdf.bullet_point("Stage 1 - Input Matrix (224x224x3):", "Raw normalized RGB tensor representing the visual input space.")
    pdf.bullet_point("Stage 2 - Laplacian Edge Filter:", "Applies spatial convolution with kernel [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]] to compute the second spatial derivative, isolating high-frequency intensity gradients and structural boundaries.")
    pdf.bullet_point("Stage 3 - Horizontal Sobel Filter:", "Convolves with kernel [[-1,0,1],[-2,0,2],[-1,0,1]] to compute the partial derivative along the x-axis (df/dx), extracting vertical structural features.")
    pdf.bullet_point("Stage 4 - Vertical Sobel Filter:", "Convolves with kernel [[-1,-2,-1],[0,0,0],[1,2,1]] to compute df/dy, extracting horizontal alignment features.")
    pdf.bullet_point("Stage 5 - ReLU Non-Linearity:", "Applies the activation function f(x) = max(0, x), setting negative gradient responses to zero to enable non-linear pattern representation.")
    pdf.bullet_point("Stage 6 - 2x2 Max-Pooling:", "Slides a 2x2 window with stride 2 across the feature map, extracting the maximum activation and reducing spatial dimensions by 50% (to 112x112) for spatial translation invariance.")

    # 10. SYSTEM SUMMARY MATRIX
    pdf.chapter_title("10", "System Summary Matrix and Codebase Map")
    pdf.body_text("Complete mapping connecting software modules to their exact functional execution paths:")

    map_headers = ["Project Component", "Primary File", "Core Function / Class", "Operating Responsibility"]
    map_cols = [35, 42, 45, 58]
    map_rows = [
        ["Web Application Gateway", "app.py", "FastAPI(title=...), uvicorn", "Serves 33 REST endpoints, Jinja2 template, static directories."],
        ["Database Layer", "database.py", "insert_detection_record(), get_detection_summary()", "Maintains SQLite relational schema, executes queries, logs events."],
        ["YOLO Inference Engine", "utils/detector.py", "detect(), run_inference(), ensemble_detect()", "Loads weights, normalizes frames, runs forward pass, parses boxes."],
        ["Educational CNN", "utils/cnn_module.py", "run_cnn_pipeline(), _apply_filter()", "Visualizes 6-stage convolutional filtering and feature maps."],
        ["Model Evaluator", "utils/evaluator.py", "run_benchmark_comparison()", "Executes real-time CPU latency benchmarking on YOLOv8 and YOLO11."],
        ["Report Generator", "utils/report_generator.py", "generate_individual_pdf(), export_history_to_csv()", "Compiles academic inspection PDFs and CSV data exports."],
        ["Frontend UI", "templates/index.html", "navigate(), startLiveMonitoring(), executeImageDetection()", "Single-page responsive dashboard, Web Audio alarm, Chart.js."],
        ["Automated Test Suite", "tests/test_system.py", "SystemVerificationTests (20 test cases)", "Validates DB, YOLO, CNN, PDF/CSV, APIs, and health endpoints."],
        ["Server Launcher", "start_system.bat", "uvicorn app:app --host 0.0.0.0 --port 8000 --reload", "Detects python environment and boots the presentation server."],
        ["Test Runner", "run_tests.bat", "python -m unittest discover -s tests -p 'test_*.py'", "Executes full automated regression suite in terminal."]
    ]
    pdf.draw_table(map_headers, map_rows, map_cols)

    # 11. VIVA DEFENSE QUESTIONS & ANSWERS
    pdf.chapter_title("11", "College Presentation and Viva Defense Questions")
    pdf.body_text("Authoritative answers to core technical questions typically posed by academic examination committees:")

    pdf.section_subtitle("Q1: Why did you choose YOLO instead of two-stage detectors like Faster R-CNN?")
    pdf.body_text(
        "A: Two-stage detectors first generate Region Proposals (RPN) and then classify each proposal, making them computationally "
        "expensive (~5-7 FPS on GPU; <1 FPS on CPU). YOLO (You Only Look Once) frames detection as a single unified regression "
        "problem, predicting bounding boxes and class probabilities simultaneously in one forward pass, achieving real-time speeds "
        "(30+ FPS on GPU; 8-15 FPS on CPU) suitable for practical surveillance and edge monitoring."
    )

    pdf.section_subtitle("Q2: What is Non-Maximum Suppression (NMS) and why is it mandatory?")
    pdf.body_text(
        "A: During inference, a single physical object may trigger high detection scores across multiple neighboring grid cells and "
        "feature pyramid scales. NMS sorts all candidate boxes by confidence, selects the highest-scoring box, and suppresses all other "
        "candidate boxes whose Intersection-over-Union (IoU) exceeds a set threshold (typically 0.45). This guarantees exactly one "
        "bounding box per detected object."
    )

    pdf.section_subtitle("Q3: What loss functions govern YOLOv8 and YOLO11 training?")
    pdf.body_text(
        "A: Both models employ a compound multi-task loss without objectness branch conflict: (1) Binary Cross-Entropy (BCE) Loss "
        "for multi-label classification; (2) Complete IoU (CIoU) Loss for bounding box regression, factoring in overlap area, center "
        "distance, and aspect ratio consistency; and (3) Distribution Focal Loss (DFL), which models box edge boundaries as general "
        "probability distributions rather than single Dirac delta values, improving localization accuracy on ambiguous boundaries."
    )

    # Output file
    out_path = Path(out_file).resolve()
    pdf.output(str(out_path))
    print(f"Master Documentation PDF successfully generated: {out_path}")
    print(f"File size: {round(os.path.getsize(str(out_path)) / 1024, 1)} KB")

    # Also register in database generated_reports so it shows up in UI
    try:
        import database
        code = f"DOCS-{Path(out_file).stem}"
        database.get_db_connection()
        conn = database.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM generated_reports WHERE report_code = ?", (code,))
        if not cursor.fetchone():
            cursor.execute("""
            INSERT INTO generated_reports (report_code, report_type, title, format, file_path, generated_at, file_size_kb)
            VALUES (?, 'SYSTEM_DOCS', 'Master Technical Architecture & Defense Specification', 'PDF', ?, datetime('now'), ?)
            """, (code, str(out_path), round(os.path.getsize(str(out_path)) / 1024, 1)))
            conn.commit()
        conn.close()
        print("Registered in SQLite generated_reports table.")
    except Exception as exc:
        print(f"Database registration note: {exc}")

if __name__ == "__main__":
    generate_pdf()
