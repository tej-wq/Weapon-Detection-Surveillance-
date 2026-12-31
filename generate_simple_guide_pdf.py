"""
Script to generate a Simple, Easy-to-Read Project Explanation PDF Guide.
Formatted in simple, plain English with large text and clear bullet points
for quick reading, presentation slides, and college viva defense.
"""

import os
from pathlib import Path
from fpdf import FPDF
from fpdf.enums import XPos, YPos

class SimpleGuidePDF(FPDF):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(18, 15, 18)

    def header(self):
        if self.page_no() == 1:
            return
        self.set_fill_color(30, 41, 59)
        self.rect(0, 0, 210, 12, "F")
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(255, 255, 255)
        self.set_xy(18, 2.5)
        self.cell(100, 7, "SIMPLE PROJECT EXPLANATION GUIDE - AI OBJECT DETECTION", align="L")
        self.set_font("Helvetica", "", 8)
        self.set_text_color(203, 213, 225)
        self.set_xy(120, 2.5)
        self.cell(72, 7, "Easy Reading for Presentation & Viva", align="R")
        self.ln(10)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(148, 163, 184)
        self.cell(90, 8, "AI Object Detection System - Student Viva Guide", align="L")
        self.cell(84, 8, f"Page {self.page_no()}/{{nb}}", align="R")

    def big_title(self, text):
        self.ln(3)
        self.set_fill_color(238, 242, 255)  # Light indigo tint
        self.rect(18, self.get_y(), 174, 9, "F")
        self.set_font("Helvetica", "B", 11.5)
        self.set_text_color(30, 58, 138)  # Deep Indigo
        self.set_x(21)
        self.cell(0, 9, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(2)

    def sub_title(self, text):
        self.ln(1)
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(2, 132, 199)  # Light Blue
        self.cell(0, 6, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(0.5)

    def text_line(self, text):
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 41, 59)
        self.multi_cell(174, 5.2, text)
        self.ln(1)

    def bullet(self, title, description):
        self.set_x(20)
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(15, 23, 42)
        self.cell(4, 5.2, "-")
        self.set_x(25)
        prefix_w = self.get_string_width(title) + 1.5
        self.cell(prefix_w, 5.2, title)
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(51, 65, 85)
        self.multi_cell(174 - 7 - prefix_w, 5.2, description)
        self.ln(1.2)

    def box_note(self, title, content):
        self.ln(1)
        self.set_fill_color(241, 245, 249)
        self.rect(18, self.get_y(), 174, 18, "F")
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(15, 23, 42)
        self.set_xy(22, self.get_y() + 2)
        self.cell(0, 5, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(71, 85, 105)
        self.set_x(22)
        self.multi_cell(166, 4.5, content)
        self.ln(3)

def generate_simple_pdf(out_file="Simple_Project_Explanation_Guide.pdf"):
    pdf = SimpleGuidePDF()
    pdf.alias_nb_pages()
    pdf.add_page()

    # ──────────────────────────────────────────────────────────────────────────
    # TITLE BANNER
    # ──────────────────────────────────────────────────────────────────────────
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(18, 15, 174, 34, "F")

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(23, 19)
    pdf.cell(164, 7, "AI OBJECT DETECTION SYSTEM", align="L")

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(251, 191, 36)  # Warm Gold
    pdf.set_xy(23, 27)
    pdf.cell(164, 5, "SIMPLE EASY-TO-READ PROJECT EXPLANATION GUIDE", align="L")

    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(203, 213, 225)
    pdf.set_xy(23, 34)
    pdf.cell(164, 5, "Quick Reference Guide for College Presentation and Viva Questions", align="L")

    pdf.set_xy(18, 44)
    pdf.ln(8)

    # ──────────────────────────────────────────────────────────────────────────
    # 1. WHAT IS THIS PROJECT?
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("1. What is this Project in Simple Words?")
    pdf.text_line(
        "This project is a complete AI-powered Computer Vision web application. It takes an image, video, "
        "or live webcam feed and automatically finds objects (like persons, laptops, bottles, chairs) in real time. "
        "It draws colored bounding boxes around each object, shows how confident the AI is, and saves the results in a database."
    )
    pdf.box_note(
        "Simple Summary to tell Lecturers:",
        "Our project takes an image or live camera feed, uses YOLOv8 and YOLO11 deep learning models to find where objects are, and displays the results on a modern web dashboard."
    )

    # ──────────────────────────────────────────────────────────────────────────
    # 2. FRONTEND EXPLANATION
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("2. Frontend: What Did We Use and What Does It Do?")
    pdf.text_line("The frontend is the website interface that users see in their web browser (templates/index.html).")
    pdf.bullet("HTML5:", "Creates the layout, sections, file upload drop-zone, and camera view.")
    pdf.bullet("Bootstrap 5:", "Makes the design look professional with a dark theme, cards, and buttons.")
    pdf.bullet("JavaScript (JS):", "Sends images to the backend using fetch() without reloading the page.")
    pdf.bullet("Webcam API:", "Connects directly to the user's laptop camera for live video monitoring.")
    pdf.bullet("Web Audio API:", "Plays a security alert alarm sound directly inside the browser.")
    pdf.bullet("Chart.js:", "Draws graphs showing daily detection activity and model speed comparisons.")

    # ──────────────────────────────────────────────────────────────────────────
    # 3. BACKEND EXPLANATION
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("3. Backend: What Did We Use and Why FastAPI?")
    pdf.text_line("The backend is the Python server (app.py) that receives requests and runs the AI models.")
    pdf.bullet("FastAPI:", "The modern Python web framework that handles all 33 API routes.")
    pdf.bullet("Why FastAPI over Flask?", "1) It is super fast; 2) It supports asynchronous requests so camera video feeds do not freeze; 3) It automatically creates the Swagger documentation at /docs.")
    pdf.bullet("Uvicorn:", "The fast ASGI server that runs our FastAPI application on port 8000.")
    pdf.bullet("Endpoints:", "Examples include /detect (detect image), /stream (live video), and /system/health (CPU usage).")

    # ──────────────────────────────────────────────────────────────────────────
    # 4. DATABASE EXPLANATION
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("4. Database: What Did We Use and What is Stored?")
    pdf.text_line("We use SQLite3 (detection_system.db). It requires no complex server setup and stores everything locally.")
    pdf.bullet("detection_history:", "Stores each scan (image name, model used, latency, total objects).")
    pdf.bullet("detection_details:", "Stores each exact bounding box coordinate [x1, y1, x2, y2] and confidence score.")
    pdf.bullet("security_alerts:", "Stores incidents flagged by the operator for human security review.")
    pdf.bullet("generated_reports:", "Maintains a list of all downloaded PDF reports and CSV files.")

    # ──────────────────────────────────────────────────────────────────────────
    # 5. PYTHON LIBRARIES
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("5. Python Libraries Used and Their Roles")
    pdf.bullet("PyTorch (torch):", "The deep learning library that does the heavy matrix math for neural networks.")
    pdf.bullet("Ultralytics:", "The official library that loads YOLOv8 and YOLO11 models and runs inference.")
    pdf.bullet("OpenCV (cv2):", "Reads image files, handles camera video frames, and draws bounding boxes.")
    pdf.bullet("NumPy:", "Calculates coordinate numbers and creates the detection heatmap.")
    pdf.bullet("FPDF2:", "Generates the downloadable PDF reports and audit certificates.")
    pdf.bullet("Psutil:", "Measures actual CPU percentage, RAM percentage, and disk space for system health.")

    # ──────────────────────────────────────────────────────────────────────────
    # 6. CLASSIFICATION VS OBJECT DETECTION
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("6. Classification vs. Object Detection: What Did We Use?")
    pdf.text_line(
        "Examiners often ask this question. Make sure you understand this simple difference:"
    )
    pdf.bullet("Image Classification:", "Answers only 'What is in the picture?'. It gives only 1 word for the whole picture (e.g. 'Person'). It DOES NOT tell you where the object is located.")
    pdf.bullet("Object Detection (Used Here):", "Answers 'What is it, AND WHERE is it?'. It draws boxes [x1, y1, x2, y2] around multiple objects at the same time.")
    pdf.text_line("In our project, we use OBJECT DETECTION (YOLOv8 and YOLO11).")

    # ──────────────────────────────────────────────────────────────────────────
    # 7. YOLOV8 FUNCTION AND ROLE
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("7. What Does YOLOv8 Do in Your Project?")
    pdf.bullet("Model File:", "yolov8n.pt (YOLOv8 Nano, 3.2 Million parameters).")
    pdf.bullet("Function:", "Acts as our baseline fast object detector. It takes an image, processes it in ~125 ms on CPU, and returns the bounding boxes.")
    pdf.bullet("C2f Module:", "Stands for 'Cross Stage Partial with 2 Convolutions'. It speeds up feature extraction and helps the model detect small objects accurately.")
    pdf.bullet("Anchor-Free:", "Unlike older YOLOv4 or YOLOv5, it does not use predefined box anchors. It predicts box edges directly from the center of each grid cell.")

    # ──────────────────────────────────────────────────────────────────────────
    # 8. YOLO11 FUNCTION AND ROLE
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("8. What Does YOLO11 Do and Why is It Better?")
    pdf.bullet("Model File:", "yolo11n.pt (YOLO11 Nano, 2.6 Million parameters - 19% smaller than YOLOv8).")
    pdf.bullet("Function:", "The newest, state-of-the-art model. It detects objects with higher accuracy using fewer parameters.")
    pdf.bullet("C3k2 Blocks:", "Replaces C2f with even lighter convolution blocks to save memory.")
    pdf.bullet("C2PSA Attention:", "Adds Spatial Self-Attention at the deepest stage. This allows the model to 'pay attention' to important objects even if they are partially hidden or overlapping.")

    # ──────────────────────────────────────────────────────────────────────────
    # 9. HOW DOES CNN WORK IN THE PROJECT?
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("9. How Does the CNN Feature Module Work?")
    pdf.text_line(
        "In utils/cnn_module.py, we have an educational visual demonstration of how Convolutional Neural Networks see images:"
    )
    pdf.bullet("1. Input Matrix:", "The 224x224 RGB image pixels.")
    pdf.bullet("2. Convolution (Edge Filter):", "Uses a mathematical filter to highlight borders and edges.")
    pdf.bullet("3. Sobel Filters:", "Finds horizontal and vertical lines in the image.")
    pdf.bullet("4. ReLU Activation:", "Removes negative values (f(x) = max(0, x)) so the AI learns non-linear patterns.")
    pdf.bullet("5. Max-Pooling (2x2):", "Reduces image size by 50% by keeping only the strongest features.")

    # ──────────────────────────────────────────────────────────────────────────
    # 10. TOP 5 VIVA QUESTIONS & SIMPLE ANSWERS
    # ──────────────────────────────────────────────────────────────────────────
    pdf.big_title("10. Top 5 Questions Examiners Will Ask and What to Say")
    
    pdf.sub_title("Q1: What is the full form of YOLO and how does it work?")
    pdf.text_line("Answer: YOLO stands for 'You Only Look Once'. It looks at the whole image in a single forward pass and predicts bounding boxes and class names at the same time, making it fast enough for real-time video.")

    pdf.sub_title("Q2: Why did you choose YOLOv8 and YOLO11?")
    pdf.text_line("Answer: YOLOv8 is our proven baseline, and YOLO11 is the newest model with C2PSA self-attention. We compare both models side-by-side to test latency and accuracy.")

    pdf.sub_title("Q3: What is Non-Maximum Suppression (NMS)?")
    pdf.text_line("Answer: When the AI detects the same object multiple times with overlapping boxes, NMS keeps the box with the highest confidence and deletes the duplicates.")

    pdf.sub_title("Q4: Why do you have a Human-in-the-Loop Security Alert system?")
    pdf.text_line("Answer: To prevent false alarms. Everyday objects like chairs or bottles are marked Safe by default. Only when an operator clicks 'Flag Review' is an alert logged and an alarm triggered.")

    pdf.sub_title("Q5: Where are the detection results saved?")
    pdf.text_line("Answer: In an SQLite database file called detection_system.db, which saves detection ID, date, time, model, and bounding box coordinates [x1, y1, x2, y2].")

    # Output
    out_path = Path(out_file).resolve()
    pdf.output(str(out_path))
    print(f"Simple Guide PDF successfully generated at: {out_path}")
    print(f"File size: {round(os.path.getsize(str(out_path)) / 1024, 1)} KB")

    # Copy to generated_reports_files as well
    rep_dir = Path("generated_reports_files")
    rep_dir.mkdir(exist_ok=True)
    rep_copy = rep_dir / Path(out_file).name
    pdf.output(str(rep_copy))

if __name__ == "__main__":
    generate_simple_pdf()
