"""
Generates the Comprehensive Viva Defense & Guide Questions PDF.
Includes detailed, deep, and expected questions asked by academic project guides and examination panels.
"""

import os
from pathlib import Path
from fpdf import FPDF
from fpdf.enums import XPos, YPos

class VivaDefenseMasterPDF(FPDF):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(16, 15, 16)

    def header(self):
        if self.page_no() == 1:
            return
        self.set_fill_color(15, 23, 42)
        self.rect(0, 0, 210, 12, "F")
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(255, 255, 255)
        self.set_xy(16, 2.5)
        self.cell(110, 7, "AI OBJECT DETECTION SYSTEM - COMPREHENSIVE VIVA & DEFENSE Q&A", align="L")
        self.set_font("Helvetica", "", 8)
        self.set_text_color(203, 213, 225)
        self.set_xy(130, 2.5)
        self.cell(64, 7, "Examiner Questions & Model Answers", align="R")
        self.ln(10)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(148, 163, 184)
        self.cell(90, 8, "AI Object Detection System - Comprehensive Defense Q&A", align="L")
        self.cell(88, 8, f"Page {self.page_no()}/{{nb}}", align="R")

    def category_banner(self, cat_num, cat_title):
        self.ln(3)
        self.set_fill_color(30, 58, 138)  # Deep Navy Blue
        self.rect(16, self.get_y(), 178, 8.5, "F")
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(255, 255, 255)
        self.set_x(19)
        self.cell(0, 8.5, f"SECTION {cat_num}: {cat_title.upper()}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(2.5)

    def question_block(self, q_num, question, answer, key_point=None):
        # Check page break
        if self.get_y() > 240:
            self.add_page()

        # Question Title
        self.set_fill_color(241, 245, 249)
        self.rect(16, self.get_y(), 178, 7, "F")
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(15, 23, 42)
        self.set_x(18)
        self.cell(0, 7, f"Q{q_num}: {question}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

        # Answer text
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(30, 41, 59)
        self.multi_cell(178, 4.3, answer)
        self.ln(1)

        # Optional Key Takeaway box
        if key_point:
            self.set_fill_color(240, 253, 244)  # Light mint
            self.rect(18, self.get_y(), 174, 6, "F")
            self.set_font("Helvetica", "B", 8)
            self.set_text_color(22, 101, 52)
            self.set_xy(21, self.get_y() + 1)
            self.cell(0, 4, f"Core Formula / Examiner Keyword: {key_point}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(2)
        else:
            self.ln(1.5)

def build_pdf(out_file="Comprehensive_Viva_Defense_QA_Guide.pdf"):
    pdf = VivaDefenseMasterPDF()
    pdf.alias_nb_pages()
    pdf.add_page()

    # COVER HEADER
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(16, 15, 178, 36, "F")

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(21, 19)
    pdf.cell(168, 7, "AI OBJECT DETECTION SYSTEM", align="L")

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(251, 191, 36)
    pdf.set_xy(21, 27)
    pdf.cell(168, 5, "PROJECT DEFENSE & VIVA EXAMINATION MASTER QUESTION BANK", align="L")

    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(203, 213, 225)
    pdf.set_xy(21, 34)
    pdf.cell(168, 5, "Comprehensive Technical Answers to Exhaustive Questions Expected from Project Guides & Examiners", align="L")

    pdf.set_xy(16, 46)
    pdf.ln(7)

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 1: PROBLEM STATEMENT, OBJECTIVES & SCOPE
    # ──────────────────────────────────────────────────────────────────────────
    pdf.category_banner("1", "Project Objective, Novelty & Architecture Overview")

    pdf.question_block(
        1,
        "What is the exact problem statement and motivation behind this project?",
        "Traditional surveillance relies on human operators continuously watching multiple camera monitors, which leads to cognitive fatigue and missed detections. Furthermore, classical computer vision methods (like Haar cascades or HOG+SVM) fail under variable lighting, occlusion, and background clutter. Our project implements a real-time, deep-learning-powered computer vision system capable of autonomous multi-scale object localization, high-throughput inference on commodity CPUs, and human-in-the-loop security incident auditing.",
        "Solves operator fatigue via automated multi-scale localization with safe-by-default everyday classification."
    )

    pdf.question_block(
        2,
        "What is the novelty of your project compared to standard object detection tutorials?",
        "Unlike standard tutorials that simply run a Python detection script in a terminal, our system implements an end-to-end production architecture: (1) Decoupled FastAPI ASGI server with 33 categorized endpoints; (2) Side-by-side empirical CPU benchmarking between YOLOv8 and the latest YOLO11; (3) An educational 6-stage CNN feature decomposition pipeline; (4) An ACID-compliant relational SQLite database tracking granular coordinates [x1, y1, x2, y2]; (5) A human-reviewed incident audit lifecycle with in-browser Web Audio synthesis; and (6) Automated formal PDF and CSV inspection reporting.",
        "Full-stack integration: Real-time inference + Relational persistence + Human-in-the-loop security audit."
    )

    pdf.question_block(
        3,
        "Why use Deep Learning (CNN/YOLO) instead of Traditional Computer Vision (HOG, SIFT, Haar Cascades)?",
        "Traditional methods rely on hand-crafted features (e.g. edge gradients in HOG, intensity differences in Haar). Hand-crafted features fail when objects rotate, scale, or suffer from occlusion. Deep Learning models automatically learn hierarchical, translation-invariant representations directly from raw pixels: shallow layers learn edges and textures, mid layers learn shapes, and deep layers learn semantic category representations.",
        "Deep Learning automatically learns robust hierarchical features; Traditional CV relies on fragile hand-crafted rules."
    )

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 2: DEEP LEARNING & YOLO ARCHITECTURE (TOUGH QUESTIONS)
    # ──────────────────────────────────────────────────────────────────────────
    pdf.category_banner("2", "Deep Learning & YOLO Architecture (Backbone, Neck, Head)")

    pdf.question_block(
        4,
        "Explain the complete flow of an image from raw input to final bounding box.",
        "The flow follows 5 structured steps: (1) Preprocessing: The image is resized to 640x640, converted from BGR to RGB, normalized to [0.0, 1.0], and tensorized to shape [1, 3, 640, 640]. (2) Backbone: Features are extracted across 5 spatial downsampling stages (P1 to P5) halving resolution to 20x20. (3) Neck (PAN-FPN): Merges high-level semantic data with shallow spatial detail using top-down and bottom-up pathways. (4) Decoupled Heads: Three heads (at strides 8, 16, 32) predict class probabilities and bounding box boundary offsets (l, t, r, b). (5) Post-Processing: Offsets are converted to pixels and Non-Maximum Suppression (NMS) removes duplicate overlapping boxes.",
        "Input (640x640x3) -> Backbone (Feature Extraction) -> Neck (PAN-FPN Fusion) -> Decoupled Heads -> NMS -> Output."
    )

    pdf.question_block(
        5,
        "What is the difference between Anchor-Based and Anchor-Free detection? Which one is used here?",
        "Older models (YOLOv3, YOLOv4, YOLOv5) are Anchor-Based: they place predefined boxes of set aspect ratios at each grid cell and predict offsets from those boxes. This requires manual k-means tuning and introduces hyperparameter sensitivity. YOLOv8 and YOLO11 are ANCHOR-FREE: they predict distances (l, t, r, b) directly from the center of each grid cell to the 4 edges of the target. This simplifies training, eliminates anchor hyperparameters, and improves localization on objects with unusual aspect ratios.",
        "Anchor-Free directly regresses distances (l, t, r, b) from cell centers without manual preset box templates."
    )

    pdf.question_block(
        6,
        "What does C2f stand for in YOLOv8, and how does it differ from C3 in YOLOv5?",
        "C2f stands for 'Cross Stage Partial with 2 Convolutions'. In YOLOv5, the C3 module used 3 standard convolutions per block. YOLOv8 replaced it with C2f, inspired by ELAN (Efficient Layer Aggregation Networks). C2f splits the input tensor into two branches: one branch passes through multiple bottleneck residual blocks, and all intermediate outputs are concatenated and fused with a final 1x1 convolution. This enriches gradient flow, prevents vanishing gradients, and captures fine-grained features with lower computational cost.",
        "C2f = Cross Stage Partial with 2 Convolutions; adds split-and-merge multi-branch bottleneck concatenation."
    )

    pdf.question_block(
        7,
        "What are C3k2 and C2PSA in YOLO11? Why is C2PSA placed only at Stage P5?",
        "YOLO11 introduces C3k2, an optimized Cross Stage block using smaller, customizable kxk kernels for lighter parameter overhead. In addition, YOLO11 introduces C2PSA (Cross-Stage Partial with Pointwise Spatial Attention) at Stage P5. C2PSA uses multi-head self-attention across spatial dimensions. It is placed exclusively at P5 (20x20 resolution) because self-attention has quadratic complexity O(N^2); applying it at 20x20 is computationally lightweight (only 400 spatial tokens) while providing global contextual attention to distinguish overlapping or occluded objects.",
        "C2PSA provides spatial self-attention; placed at P5 (20x20) where token count (400) keeps O(N^2) complexity cheap."
    )

    pdf.question_block(
        8,
        "Why does YOLO use a PAN-FPN Neck instead of just feeding the backbone directly to the head?",
        "Backbones naturally face a dilemma: shallow layers have high spatial resolution (great for localization) but weak semantics; deep layers have rich semantic context (great for categorization) but low spatial resolution (small objects vanish). FPN (Feature Pyramid Network) brings semantic data down via top-down upsampling. PAN (Path Aggregation Network) brings precise spatial boundaries back up via bottom-up downsampling. Fusing them ensures all 3 prediction heads (small, medium, large) have both rich semantics and precise pixel boundaries.",
        "FPN brings semantics down; PAN brings spatial geometry up. Multi-scale objects require both."
    )

    pdf.question_block(
        9,
        "What are Decoupled Heads and why are they superior to Coupled Heads?",
        "In older YOLO versions, a single convolutional layer predicted both class probabilities and bounding box coordinates simultaneously (coupled head). However, classification requires invariant feature representations (an object is a 'person' regardless of exact pixel shift), while localization requires covariant representations (coordinates must shift precisely with pixel movement). Decoupled Heads separate the network into two independent branches: one optimized for classification and one for bounding box regression, eliminating feature conflict.",
        "Decoupled Heads separate classification (invariant) from localization (covariant), eliminating task conflict."
    )

    pdf.question_block(
        10,
        "Explain the loss functions: BCE Loss, CIoU Loss, and Distribution Focal Loss (DFL).",
        "The total training loss is a compound multi-task loss: L_total = L_BCE + L_CIoU + L_DFL. (1) Binary Cross-Entropy (BCE) Loss optimizes classification independently per class. (2) Complete IoU (CIoU) Loss optimizes bounding box overlap, center-point distance, and aspect ratio consistency simultaneously. (3) Distribution Focal Loss (DFL) models the 4 box edge locations as continuous probability distributions rather than a single fixed number, allowing the network to handle uncertain, blurry, or occluded object boundaries.",
        "L_total = BCE (Classification) + CIoU (Geometric Box Overlap & Aspect Ratio) + DFL (Boundary Probability)."
    )

    pdf.question_block(
        11,
        "How does Non-Maximum Suppression (NMS) work mathematically?",
        "When an object is detected, multiple adjacent grid cells predict overlapping candidate boxes. NMS prunes duplicates: (1) Sort all candidate boxes by confidence score; (2) Pick the box with the highest confidence and add it to the final output; (3) Compute Intersection-over-Union (IoU = Area_Overlap / Area_Union) between this selected box and all remaining candidate boxes; (4) Suppress/delete any candidate box with IoU > 0.45; (5) Repeat until no overlapping candidate boxes remain.",
        "IoU = Area(Box_A intersect Box_B) / Area(Box_A union Box_B). If IoU > 0.45, duplicate box is discarded."
    )

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 3: BOUNDING BOX COORDINATES & MATHEMATICAL DERIVATION
    # ──────────────────────────────────────────────────────────────────────────
    pdf.category_banner("3", "Bounding Box Coordinates & Spatial Math ([x1, y1, x2, y2])")

    pdf.question_block(
        12,
        "How do the coordinates [x1, y1, x2, y2] arise? Give the exact mathematical derivation.",
        "At each feature pyramid level, the model operates on grid cells with downsampling stride s (s=8 for P3, s=16 for P4, s=32 for P5). For a grid cell located at (x_grid, y_grid), the anchor-free regression head outputs 4 normalized distance offsets (l, t, r, b) representing distances to the Left, Top, Right, and Bottom edges. The coordinates are derived as: x1 = (x_grid - l) * s; y1 = (y_grid - t) * s; x2 = (x_grid + r) * s; y2 = (y_grid + b) * s. Box width is W = x2 - x1, and height is H = y2 - y1. These are absolute pixel values measured from the top-left (0, 0) origin.",
        "x1 = (x_grid - l)*s, y1 = (y_grid - t)*s, x2 = (x_grid + r)*s, y2 = (y_grid + b)*s."
    )

    pdf.question_block(
        13,
        "What is the difference between Normalized Coordinates and Absolute Pixel Coordinates?",
        "Normalized coordinates are scale-independent decimal values between 0.0 and 1.0, calculated by dividing pixel coordinates by the image width and height (e.g. x_norm = x_pixel / 640). They are used during neural network training so the loss is independent of image resolution. Absolute pixel coordinates are integer values (e.g. x1 = 120 px, y1 = 45 px). In our system, the API converts normalized outputs into absolute pixels for OpenCV bounding box rendering and SQLite persistence.",
        "Normalized in [0.0, 1.0] for scale-independent training; Absolute pixels (0..640) for OpenCV rendering."
    )

    pdf.question_block(
        14,
        "What is Letterboxing and how does it prevent coordinate distortion?",
        "Images come in arbitrary aspect ratios (e.g. 1920x1080 is 16:9). Directly resizing to 640x640 would stretch and distort the objects, ruining aspect ratios. Letterboxing resizes the image while maintaining its original aspect ratio, placing gray padding (color 114) along the shorter borders. When coordinates are predicted on the padded 640x640 frame, the system reverses the padding offset to map the coordinates accurately back onto the user's original unpadded image.",
        "Letterboxing preserves true aspect ratio with gray padding; coordinate un-padding restores original scale."
    )

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 4: COMPUTER VISION & CNN FEATURE DECOMPOSITION
    # ──────────────────────────────────────────────────────────────────────────
    pdf.category_banner("4", "Computer Vision & Educational CNN Module Mechanics")

    pdf.question_block(
        15,
        "Explain the mathematical operations in your educational CNN module (utils/cnn_module.py).",
        "The CNN module demonstrates the fundamental building blocks of convolutional layers on a 224x224 RGB image: (1) Input Matrix: Raw RGB pixel intensities [0..255]. (2) Laplacian Filter: Computes the 2nd spatial derivative using kernel [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]] to detect omnidirectional edges. (3) Sobel X: Kernel [[-1,0,1],[-2,0,2],[-1,0,1]] calculates df/dx (vertical edges). (4) Sobel Y: Kernel [[-1,-2,-1],[0,0,0],[1,2,1]] calculates df/dy (horizontal edges). (5) ReLU: Applies f(x)=max(0, x) setting negative activations to zero. (6) 2x2 Max-Pooling: Selects the maximum value in 2x2 windows with stride 2, reducing spatial dimension to 112x112.",
        "Demonstrates spatial convolution dot products, second derivatives, Sobel gradients, ReLU, and Max-Pooling."
    )

    pdf.question_block(
        16,
        "Why is an activation function like ReLU necessary? What happens without it?",
        "Convolution is purely a linear matrix multiplication: Y = W * X + b. A stack of multiple linear layers is mathematically equivalent to just one single linear layer! Without a non-linear activation function, a 100-layer deep neural network can only learn simple linear functions and cannot learn complex visual boundaries. ReLU (Rectified Linear Unit), defined as f(x) = max(0, x), introduces non-linearity while preventing vanishing gradients during backpropagation because its derivative for positive values is constant (1.0).",
        "Without non-linear activation (ReLU), any deep network collapses mathematically into a single linear regression."
    )

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 5: BACKEND, SYSTEM DESIGN & FASTAPI
    # ──────────────────────────────────────────────────────────────────────────
    pdf.category_banner("5", "Backend Engineering, FastAPI & System Design")

    pdf.question_block(
        17,
        "Why is FastAPI faster than Flask or Django? What is ASGI?",
        "Flask and Django use WSGI (Web Server Gateway Interface), which is synchronous and allocates one thread per client connection. When handling long-lived connections (like live MJPEG video streams), WSGI exhausts threads quickly. FastAPI is built on ASGI (Asynchronous Server Gateway Interface) using Starlette and Uvicorn. ASGI uses an event loop (asyncio) that can handle thousands of concurrent requests on a single thread by switching tasks whenever I/O waiting occurs.",
        "ASGI event-loop handles high-concurrency non-blocking I/O; WSGI binds 1 synchronous thread per connection."
    )

    pdf.question_block(
        18,
        "How do you execute heavy CPU-bound PyTorch model inference without freezing the FastAPI event loop?",
        "If a synchronous CPU-bound function (like PyTorch inference or PDF generation) runs directly inside an 'async def' route, it blocks the main asyncio event loop, causing all other user requests to freeze. In our project, CPU-bound endpoints (like /evaluation/compare) are declared as standard synchronous 'def' functions. Starlette/FastAPI automatically detects this and offloads the function to an AnyIO background worker threadpool, keeping the main event loop completely responsive.",
        "Declaring CPU-bound routes as synchronous 'def' offloads execution to an AnyIO worker threadpool."
    )

    pdf.question_block(
        19,
        "How does the MJPEG video stream (/stream) work over HTTP?",
        "The /stream endpoint uses HTTP multipart streaming: response Content-Type is set to 'multipart/x-mixed-replace; boundary=frame'. The server runs an asynchronous generator: OpenCV captures a video frame, YOLO annotates it, cv2.imencode('.jpg') compresses it to JPEG bytes, and the generator yields the bytes wrapped in a boundary delimiter. The browser's <img> tag natively understands this protocol, continuously replacing the current image with the next frame without JavaScript polling.",
        "Uses 'multipart/x-mixed-replace; boundary=frame' yielding continuous JPEG byte frames over a single HTTP connection."
    )

    pdf.question_block(
        20,
        "Explain your SQLite database schema and foreign key relationships.",
        "The database (detection_system.db in database.py) follows a relational structure: (1) detection_history is the parent table recording image filename, model used, latency, total objects, and timestamp. (2) detection_details is the child table linked via Foreign Key (detection_id -> detection_history.id); it stores individual bounding box coordinates [x1, y1, x2, y2], confidence, and class names. (3) security_alerts links to detection_id to record operator reviews and incident status. Separating detection_history from detection_details eliminates redundancy (1:N normalization).",
        "detection_history (Parent 1) to detection_details (Child N) via Foreign Key; prevents redundant metadata storage."
    )

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 6: ETHICAL AI & PERFORMANCE BENCHMARKING
    # ──────────────────────────────────────────────────────────────────────────
    pdf.category_banner("6", "Ethical AI, Security Audit & Benchmark Evaluation")

    pdf.question_block(
        21,
        "Why do you have a Human-in-the-Loop Security Alert system instead of automated alarming?",
        "Automated alarming based solely on AI object detection causes dangerous false alarms: an ordinary object (like a tool, chair, or bottle) could trigger security responses. Our system enforces an ethical AI design: everyday objects are marked SAFE by default. When an object is localized, it is logged in the Detection Summary table. Only when a trained human operator reviews the snapshot and clicks 'Flag Review' is an incident created (NEW -> ACKNOWLEDGED -> RESOLVED), ensuring human accountability.",
        "Prevents autonomous false alarms; enforces ethical AI compliance with human verification before escalation."
    )

    pdf.question_block(
        22,
        "How are YOLO models evaluated? Explain Precision, Recall, IoU, and mAP50.",
        "(1) Precision = TP / (TP + FP): Measures what fraction of detected objects were correct. (2) Recall = TP / (TP + FN): Measures what fraction of real objects were successfully found. (3) IoU (Intersection-over-Union): Measures box overlap with ground truth. A detection is a True Positive (TP) if IoU >= 0.50. (4) mAP50 (Mean Average Precision at 0.50 IoU): The area under the Precision-Recall curve averaged across all classes at 50% overlap threshold. mAP50-95 averages across thresholds from 0.50 to 0.95 in 0.05 steps.",
        "Precision = TP/(TP+FP); Recall = TP/(TP+FN); mAP = Area under Precision-Recall curve across classes."
    )

    pdf.question_block(
        23,
        "What are the empirical benchmark results between YOLOv8 and YOLO11 on CPU in your project?",
        "When benchmarked on identical synthetic test inputs under identical CPU conditions via GET /evaluation/compare: YOLOv8 Nano achieved ~124.97 ms per frame (~8.0 FPS) with 3.2 Million parameters. YOLO11 Nano achieved ~145.20 ms per frame (~6.9 FPS) with 2.6 Million parameters (19% fewer parameters). YOLO11's slight latency difference on CPU is due to the C2PSA spatial self-attention calculation at Stage P5, which trades a few milliseconds of CPU compute for significantly higher accuracy on occluded and complex objects.",
        "YOLOv8: ~124.97 ms (3.2M params); YOLO11: ~145.20 ms (2.6M params with C2PSA self-attention)."
    )

    pdf.question_block(
        24,
        "What are the current limitations of your system and how can it be enhanced for future production?",
        "Current limitations: (1) CPU inference operates at ~7-8 FPS; running on an NVIDIA GPU with TensorRT would accelerate inference to 60+ FPS. (2) Camera streaming uses local USB/webcam capture; enterprise scaling would require RTSP/HLS stream ingestion via an asynchronous message broker (like RabbitMQ or Redis). Future enhancements: (1) Edge deployment on NVIDIA Jetson or Raspberry Pi with ONNX runtime; (2) Multi-camera tracking using DeepSORT or ByteTrack algorithms.",
        "Current: Single-node CPU (~8 FPS). Future: TensorRT GPU acceleration (60+ FPS) + Multi-camera ByteTrack."
    )

    # Save to file
    out_path = Path(out_file).resolve()
    pdf.output(str(out_path))
    print(f"Master Viva Defense Q&A PDF generated: {out_path}")

    # Copy to Desktop
    desktop = Path(os.environ.get("USERPROFILE", "")) / "Desktop"
    if desktop.is_dir():
        dt_copy = desktop / Path(out_file).name
        pdf.output(str(dt_copy))
        print(f"Copied to Desktop: {dt_copy}")

    # Copy to generated_reports_files
    rep_dir = Path("generated_reports_files")
    rep_dir.mkdir(exist_ok=True)
    rep_copy = rep_dir / Path(out_file).name
    pdf.output(str(rep_copy))

if __name__ == "__main__":
    build_pdf()
