"""
Generates the Presentation & Viva Defense PDF Guide:
How Coordinates Arise in the AI Object Detection System.
"""

import os
from pathlib import Path
from fpdf import FPDF
from fpdf.enums import XPos, YPos

class CoordinatesDefensePDF(FPDF):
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
        self.cell(100, 7, "VIVA DEFENSE GUIDE: HOW BOUNDING BOX COORDINATES ARISE", align="L")
        self.set_font("Helvetica", "", 8)
        self.set_text_color(203, 213, 225)
        self.set_xy(120, 2.5)
        self.cell(72, 7, "AI Object Detection System", align="R")
        self.ln(10)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(148, 163, 184)
        self.cell(90, 8, "How Coordinates Arise - Viva Defense Guide", align="L")
        self.cell(84, 8, f"Page {self.page_no()}/{{nb}}", align="R")

    def big_title(self, text):
        self.ln(2.5)
        self.set_fill_color(238, 242, 255)
        self.rect(18, self.get_y(), 174, 8.5, "F")
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(30, 58, 138)
        self.set_x(21)
        self.cell(0, 8.5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1.5)

    def sub_title(self, text):
        self.ln(1)
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(2, 132, 199)
        self.cell(0, 5.5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(0.5)

    def text_line(self, text):
        self.set_font("Helvetica", "", 9)
        self.set_text_color(30, 41, 59)
        self.multi_cell(174, 4.8, text)
        self.ln(1)

    def bullet(self, title, description):
        self.set_x(20)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(15, 23, 42)
        self.cell(4, 4.8, "-")
        self.set_x(25)
        prefix_w = self.get_string_width(title) + 1.5
        self.cell(prefix_w, 4.8, title)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(51, 65, 85)
        self.multi_cell(174 - 7 - prefix_w, 4.8, description)
        self.ln(1)

    def speech_box(self, title, speech_text):
        self.ln(1)
        self.set_fill_color(240, 253, 244)  # Light mint green
        self.rect(18, self.get_y(), 174, 20, "F")
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(22, 101, 52)
        self.set_xy(22, self.get_y() + 2)
        self.cell(0, 5, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(20, 83, 45)
        self.set_x(22)
        self.multi_cell(166, 4.5, speech_text)
        self.ln(3)

def generate_pdf(out_file="How_Coordinates_Work_Viva_Defense.pdf"):
    pdf = CoordinatesDefensePDF()
    pdf.alias_nb_pages()
    pdf.add_page()

    # HEADER BANNER
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(18, 15, 174, 34, "F")

    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(23, 19)
    pdf.cell(164, 7, "HOW DO BOUNDING BOX COORDINATES ARISE?", align="L")

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(251, 191, 36)
    pdf.set_xy(23, 27)
    pdf.cell(164, 5, "EXACT ANSWERS & MATHEMATICAL DEFENSE FOR PROJECT LECTURERS", align="L")

    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(203, 213, 225)
    pdf.set_xy(23, 34)
    pdf.cell(164, 5, "YOLOv8 / YOLO11 Anchor-Free Regression | Normalization | Code Implementation", align="L")

    pdf.set_xy(18, 44)
    pdf.ln(8)

    # 1. 30-SECOND ELEVATOR PITCH
    pdf.big_title("1. The 30-Second Answer to Speak in Front of Lecturers")
    pdf.speech_box(
        "Speak this exact sentence when asked: 'How did coordinates arise?'",
        "\"Respected examiners, our YOLO model divides the input image into grid cells at 3 feature scales. For every detected object, the anchor-free regression head predicts 4 distance offsets (left, top, right, bottom) from the grid cell center. These offsets are multiplied by the layer stride and mapped to pixel coordinates [x1, y1, x2, y2]. Finally, Non-Maximum Suppression eliminates duplicate overlapping boxes.\""
    )

    # 2. WHAT DO THE 4 NUMBERS MEAN?
    pdf.big_title("2. What Do the Coordinates [x1, y1, x2, y2] Mean?")
    pdf.text_line(
        "Every detected object in our Detection Summary table has 4 coordinate numbers [x1, y1, x2, y2]. "
        "These represent pixel positions measured from the TOP-LEFT corner (0, 0) of the image:"
    )
    pdf.bullet("x1 (X-Minimum):", "The horizontal distance (in pixels) from the left image edge to the LEFT border of the box.")
    pdf.bullet("y1 (Y-Minimum):", "The vertical distance (in pixels) from the top image edge to the TOP border of the box.")
    pdf.bullet("x2 (X-Maximum):", "The horizontal distance (in pixels) from the left image edge to the RIGHT border of the box.")
    pdf.bullet("y2 (Y-Maximum):", "The vertical distance (in pixels) from the top image edge to the BOTTOM border of the box.")
    pdf.bullet("Box Width:", "Calculated as Width = x2 - x1.")
    pdf.bullet("Box Height:", "Calculated as Height = y2 - y1.")

    # 3. HOW DOES THE NEURAL NETWORK COMPUTE THEM?
    pdf.big_title("3. Step-by-Step: How the Neural Network Calculates Coordinates")
    pdf.text_line("The YOLO architecture derives coordinates through a 4-step mathematical process:")
    pdf.bullet("Step 1: Multi-Scale Grid Dividing:", "The 640x640 image is downsampled into 3 grid scales: P3/8 (80x80 grid for small objects), P4/16 (40x40 grid for medium objects), and P5/32 (20x20 grid for large objects).")
    pdf.bullet("Step 2: Anchor-Free Offset Prediction:", "Older YOLOv3/v4 used preset anchor box shapes. YOLOv8 and YOLO11 are ANCHOR-FREE. The model directly predicts 4 distance values (l, t, r, b) from the center point (x_grid, y_grid) of the responsible cell.")
    pdf.bullet("Step 3: Coordinate Conversion Formula:", "The pixel coordinates are calculated using the cell stride 's':")
    pdf.text_line("      x1 = (x_grid - l) * s")
    pdf.text_line("      y1 = (y_grid - t) * s")
    pdf.text_line("      x2 = (x_grid + r) * s")
    pdf.text_line("      y2 = (y_grid + b) * s")
    pdf.bullet("Step 4: Non-Maximum Suppression (NMS):", "If multiple neighboring cells predict boxes for the same object, NMS calculates Intersection-over-Union (IoU). It keeps the box with the highest confidence score and removes duplicate boxes with IoU > 0.45.")

    # 4. LOSS FUNCTIONS THAT TRAINED THE COORDINATES
    pdf.big_title("4. What Loss Functions Trained the Coordinates?")
    pdf.text_line("If examiners ask: 'How does the model learn to predict accurate coordinates?'")
    pdf.bullet("1. CIoU Loss (Complete IoU):", "Penalizes errors in overlap area, distance between box center points, and aspect ratio (width vs height consistency).")
    pdf.bullet("2. DFL (Distribution Focal Loss):", "Instead of predicting a single fixed number, DFL models coordinates as a probability distribution around the true boundary. This helps the AI handle blurry or occluded edges.")

    # 5. WHERE COORDINATES ARE USED IN OUR CODE
    pdf.big_title("5. Where are Coordinates Handled in the Code?")
    pdf.bullet("1. Inference (utils/detector.py):", "Ultralytics extracts tensor 'boxes.xyxy' containing raw float pixel coordinates.")
    pdf.bullet("2. API Layer (app.py):", "_run_image_detection() converts coordinates to floats and calculates width and height.")
    pdf.bullet("3. Drawing (OpenCV cv2):", "cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2) draws the visual bounding box.")
    pdf.bullet("4. Database (database.py):", "insert_detection_record() saves x1, y1, x2, y2, box_width, box_height into SQLite table 'detection_details'.")
    pdf.bullet("5. Frontend (templates/index.html):", "loadDetectionSummary() fetches GET /detections/summary and renders [x1, y1, x2, y2] in the Detection Summary table.")

    # 6. TOP 5 VIVA QUESTIONS ON COORDINATES
    pdf.big_title("6. Top 5 Viva Questions on Coordinates & Exact Answers")

    pdf.sub_title("Q1: What is the coordinate system origin (0, 0)?")
    pdf.text_line("Answer: In computer vision and digital images, the origin (0, 0) is at the TOP-LEFT corner of the image. X increases to the right, and Y increases downwards.")

    pdf.sub_title("Q2: Why are coordinates stored as [x1, y1, x2, y2] instead of [x, y, w, h]?")
    pdf.text_line("Answer: [x, y, w, h] represents center point and dimensions (often used during training). In our application, we convert them to [x1, y1, x2, y2] (xyxy format) because it is much faster for OpenCV to draw rectangles and for spatial clipping.")

    pdf.sub_title("Q3: What are normalized coordinates vs pixel coordinates?")
    pdf.text_line("Answer: Normalized coordinates are fractions between 0.0 and 1.0 (divided by image width and height) so they are independent of image size. Pixel coordinates are the actual integer pixel values on the screen (e.g. x1 = 120 pixels). Our system converts normalized predictions to absolute pixels for display.")

    pdf.sub_title("Q4: What happens if an object is partially cut off at the edge?")
    pdf.text_line("Answer: The bounding box coordinates are clipped so x1 cannot be less than 0 and x2 cannot exceed the maximum image width (640).")

    pdf.sub_title("Q5: How does your system link coordinates to security incident alerts?")
    pdf.text_line("Answer: In the Detection Summary table, each row displays the object's coordinates. When an operator clicks 'Flag Review', that specific detection ID and its bounding box coordinates are permanently linked to a security incident audit record in the database.")

    # Output file
    out_path = Path(out_file).resolve()
    pdf.output(str(out_path))
    print(f"Coordinates Defense PDF generated: {out_path}")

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
    generate_pdf()
