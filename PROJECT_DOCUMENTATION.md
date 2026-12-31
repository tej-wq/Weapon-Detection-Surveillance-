# PROJECT DOCUMENTATION: AI-POWERED OBJECT DETECTION SYSTEM

**Academic Project Report: Computer Vision, Deep Learning, CNN, YOLOv8, YOLO11 and FastAPI**

---

## 1. ABSTRACT
Object detection combines spatial localization with category classification. This project integrates local Ultralytics YOLOv8 and YOLO11 checkpoints, a CNN feature-map teaching demonstration, a FastAPI backend, SQLite detection history, PDF/CSV reporting, and a Bootstrap dashboard. The pretrained checkpoints use COCO classes. The CNN page illustrates convolution, ReLU, and max-pooling; it does not contain a trained CNN classifier.

---

## 2. INTRODUCTION
Computer Vision systems have evolved from traditional handcrafted feature descriptors (SIFT, HOG) to deep representation learning via CNNs, and ultimately to single-stage regression models like YOLO. This application bridges theoretical deep learning fundamentals with production-grade engineering, allowing users to interactively analyze convolutional feature maps, execute image/video/webcam inference, benchmark architectural performance, and maintain persistent audit logs.

---

## 3. PROBLEM STATEMENT
Traditional object detection workflows often remain isolated within command-line scripts or Jupyter Notebooks, lacking user-friendly interfaces, persistent tracking, architectural transparency, and empirical benchmarking tools. This project addresses these shortcomings by delivering a fully integrated, accessible web system with relational audit trails, real-time performance metrics, and automated reporting.

---

## 4. OBJECTIVES
1. Provide separate inference pipelines for **YOLOv8** and **YOLO11**.
2. Construct an interactive **CNN feature-map demonstration** visualizing Convolution, ReLU, and Max-Pooling.
3. Design a **FastAPI backend** supporting single image, batch, video, and live webcam streams.
4. Establish a **relational SQLite database** tracking detection metadata, bounding coordinates, and training runs.
5. Provide automated **PDF and CSV academic report generation** with verification metadata.
6. Build a responsive, multi-page **Bootstrap 5 dashboard** with live Chart.js visualizations.

---

## 5. EXISTING VS. PROPOSED SYSTEM

| Feature | Existing Systems | Proposed Solution |
| :--- | :--- | :--- |
| **User Interface** | Terminal scripts / Notebooks | Responsive 14-section Bootstrap 5 Dashboard |
| **Model Diversity** | Single static model | YOLOv8 + YOLO11 + Custom Checkpoint selection |
| **Architectural Insight**| Black-box inference | Visual step-by-step CNN feature map decomposition |
| **Data Persistence** | Ephemeral / non-persistent | SQLite Relational Schema with cascade integrity |
| **Reporting** | Manual data collection | One-click academic PDF and CSV generation |
| **Training Pipeline** | Blocking command-line commands | Non-blocking asynchronous background thread execution |
| **Incident Review** | Detection labels treated as alerts | Explicit operator flagging, review, acknowledgement, and resolution |

---

## 6. SYSTEM SPECIFICATIONS
- **Operating System:** Windows 10/11 / Linux / macOS
- **Language:** Python 3.12 / 3.13
- **Deep Learning Framework:** PyTorch & Ultralytics
- **Web Backend:** FastAPI & Uvicorn
- **Database:** SQLite3
- **Frontend:** HTML5, CSS3, JavaScript, Bootstrap 5, Chart.js
- **Document Generation:** FPDF2
- **Hardware Requirement:** 4-Core CPU, 8GB RAM minimum (NVIDIA GPU optional)

---

## 7. SYSTEM ARCHITECTURE
The system follows a modular client-server architecture:
```
[ Browser / Dashboard Client ]
             │  (HTTP / REST / MJPEG Stream)
             ▼
[ FastAPI Application Server (app.py) ]
  ├── utils/models_engine.py  <-- YOLOv8 / YOLO11 Inference & Bounding Boxes
  ├── utils/cnn_module.py     <-- Convolution, ReLU, Max-Pool Visualizer
  ├── utils/video_processor.py<-- Frame-by-frame OpenCV Video Processing
  ├── utils/trainer.py        <-- Asynchronous Model Fine-Tuning Manager
  ├── utils/evaluator.py      <-- Empirical Benchmarks & Latency Profiling
  ├── utils/dataset_manager.py<-- Split Auditor & YAML Schema Validator
  ├── utils/report_generator.py<-- PDF & CSV Document Engine
  ├── utils/detector.py      <-- General object detection and annotations
  └── database.py             <-- SQLite Relational Data Layer
```

---

## 8. MACHINE LEARNING & DEEP LEARNING FOUNDATIONS
- **Data Preprocessing:** Normalization to $[0, 1]$, bilinear resizing to canonical $640 \times 640$, batch tensor formatting.
- **Evaluation Metrics:**
  $$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
  $$\text{mAP@50} = \frac{1}{N} \sum_{i=1}^N \text{AP}_i^{(0.50)}$$

---

## 9. CNN VS. YOLO DETECTION ARCHITECTURE
- **CNN Classification:** Computes spatial feature maps through sequential convolution and pooling layers, terminating in dense fully connected layers with a Softmax output over class probabilities. Assumes a single dominant subject.
- **YOLO Object Detection:** Fully convolutional backbone-neck-head structure that predicts multi-scale spatial bounding boxes and class logits across anchor-free feature grids simultaneously.

### End-to-end project workflow

This workflow diagram shows how input media moves through the selected detector and appears in the application.

![YOLO project detection workflow](docs/architecture/yolo_project_pipeline.svg)

### YOLOv8 and YOLO11 architecture diagrams

These are conceptual diagrams of the Nano model families used by the project. They show the main backbone, feature-fusion neck, and multi-scale detection head; the exact layer graph depends on the Ultralytics model configuration.

![YOLOv8 Nano architecture](docs/architecture/yolov8_architecture.svg)

![YOLO11 Nano architecture](docs/architecture/yolo11_architecture.svg)

---

## 10. YOLOV8 VS. YOLO11 COMPARISON
- The dashboard can measure inference latency for both loaded checkpoints on the same local synthetic frame.
- The latency comparison is hardware- and runtime-dependent and is not an accuracy evaluation.
- Precision, recall, F1, mAP50, and mAP50-95 are displayed only when recorded from an actual labeled evaluation.
- No harmless labeled validation dataset is currently configured, so accuracy metrics are unavailable.

---

## 11. DATABASE RELATIONAL SCHEMA
1. `detection_history`: Primary scan metadata, timestamp, model version, total objects, inference time.
2. `detection_details`: Foreign-key linked table storing class IDs, class names, confidence scores, bounding box coordinates $[X_1, Y_1, X_2, Y_2, W, H]$, and optional video frame/time offsets.
3. `training_history`: Training runs, epochs, loss trajectories, and checkpoint paths.
4. `model_evaluation`: Empirical validation benchmark records (Precision, Recall, mAP50, mAP50-95).
5. `generated_reports`: Catalog of produced PDF and CSV files with download paths and file sizes.
6. `security_alerts`: Operator-flagged incidents with review status, notes, optional snapshot, and links to a detection record and selected object detail.
7. `monitoring_sessions`: Start/end time, camera source, analyzed frame count, and incident count.
8. `camera_captures`: Saved camera snapshot metadata associated with a monitoring session.
9. `system_health_events`: UTC operational and camera status events.

---

## 12. LIVE MONITORING AND INCIDENT REVIEW
Browser camera access is requested only after an operator selects Start Monitoring
or Start Camera. Live monitoring frames are inferred without saving every frame;
explicit captures are persisted with their detection history. YOLO class names
and confidence scores are not security judgments. The safety banner becomes red
only while an operator-flagged alert is unresolved, and returns to green after
the alert is resolved or dismissed.

Audible and browser notifications require operator action. External email is
disabled until SMTP, authorized recipients, and `ALERT_EMAIL_AUTH_TOKEN` are
configured; each message additionally requires an acknowledged/resolved alert,
an operator name, a valid authorization token, and explicit confirmation.
`ADMIN_SHUTDOWN_TOKEN` separately protects application-process shutdown. Neither
control contacts emergency services or shuts down the host computer.
Application timestamps are stored in UTC; monitoring clock and duration display
use the system's local timezone.
Video processing stores its sampled per-frame detections in history with actual
frame numbers and video-relative offsets. Alert History can search/filter incidents
and shows linked object confidence, bounding box, notes, snapshot, and lifecycle
timestamps. Schema upgrades are additive; application startup does not remove
existing evaluation or detection records.

## 13. WEAPON DATASET & CHECKPOINT CONFIGURATION
The bundled weapon detection dataset (`dataset/data.yaml`) declares 5 classes: `Rifle`, `knife`, `pistol`, `shot-gun`, and `submachine-gun` (`2,112` images across `train=1478`, `valid=316`, `test=318`). `utils/dataset_manager.py` resolves paths relative to `data.yaml` and validates image/label integrity, class IDs, coordinates, and duplicate leakage. Custom model weights are configured via `WEAPON_MODEL_PATH` (defaulting to `runs/weapon_model/weights/best.pt`), and missing custom weights fail explicitly without falling back silently to generic COCO weights.

## 14. CONCLUSION
The project delivers an integrated Real-Time Weapon Detection Surveillance System combining custom YOLOv8 checkpoint loading, live browser/OpenCV/CCTV streaming, real-time weapon alerting with cooldown deduplication and evidence snapshots, SQLite persistence, educational CNN feature visualization, and multi-format PDF/CSV reporting.

