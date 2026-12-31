"""
Generate a clean, professional Viva Defense PDF for Dataset, Weapon Classes, and Hardware Architecture.
Strict ASCII encoding to ensure full compatibility with fpdf2 core fonts.
"""

import sys
from pathlib import Path
from fpdf import FPDF

class VivaGuidePDF(FPDF):
    def header(self):
        self.set_fill_color(26, 54, 93)  # Dark navy
        self.rect(0, 0, 210, 16, "F")
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(255, 255, 255)
        self.set_xy(12, 4)
        self.cell(0, 8, "VIVA DEFENSE GUIDE: DATASET, WEAPON SPECS & HARDWARE ARCHITECTURE", ln=0, align="L")
        self.ln(16)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 8, f"Academic Project Defense Reference  |  Page {self.page_no()}", align="C")

def build_pdf():
    pdf = VivaGuidePDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title Banner
    pdf.set_fill_color(235, 248, 255)
    pdf.set_draw_color(49, 130, 206)
    pdf.rect(12, 18, 186, 26, "DF")

    pdf.set_xy(15, 20)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(26, 54, 93)
    pdf.cell(180, 7, "AI Object & Weapon Detection System - Viva Defense", ln=True, align="L")

    pdf.set_xy(15, 28)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(44, 82, 130)
    pdf.cell(180, 5, "Complete Examiner Q&A: Dataset Source, Weapon Classes, Coordinates, and Edge Hardware", ln=True, align="L")
    pdf.set_xy(15, 34)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(74, 85, 104)
    pdf.cell(180, 5, "Department of Computer Science & Engineering | Academic Viva & Project Presentation", ln=True, align="L")

    pdf.set_y(48)

    def add_section_header(title):
        pdf.ln(3)
        pdf.set_fill_color(43, 108, 176)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(186, 7, f"   {title}", ln=True, fill=True)
        pdf.ln(3)

    def add_qa(q_num, question, intent, answer):
        # Question bar
        pdf.set_fill_color(237, 242, 247)
        pdf.set_draw_color(203, 213, 225)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(26, 54, 93)
        pdf.cell(186, 6, f" {q_num}. {question}", ln=True, fill=True, border=1)

        # Intent
        pdf.set_font("Helvetica", "BI", 8)
        pdf.set_text_color(197, 48, 48)
        pdf.cell(186, 5, f"   Examiner's Focus: {intent}", ln=True)

        # Answer
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(45, 55, 72)
        pdf.multi_cell(186, 4.3, f"{answer}\n")
        pdf.ln(1.5)

    # ==================== SECTION 1 ====================
    add_section_header("SECTION 1: DATASET SOURCE, WEAPON CLASSES & ANNOTATIONS")

    add_qa("Q1", "Which dataset did you use for weapon detection, and what is its source?",
           "To verify whether you used a standard, benchmarked dataset or arbitrary images.",
           'Answer: We used the official Roboflow YOLO Weapon Detection Benchmark Dataset (workspace: weapon-detect-qbsiw / project: yolo-weapon-detection / v1). It is an open-access computer vision dataset licensed under Creative Commons (CC BY 4.0), specifically structured for YOLO architectures with standard 640x640 pixel normalized bounding-box text annotations.')

    add_qa("Q2", "Exactly which weapon classes does your model detect? Can it detect both firearms and edged weapons?",
           "To verify if you know the exact classification capacity of your network.",
           'Answer: Yes. The dataset contains 5 specialized weapon classes:\n'
           '  1. Rifle (Long-barrel military/hunting firearm)\n'
           '  2. knife (Edged/bladed cold weapon)\n'
           '  3. pistol (Handgun / compact firearm)\n'
           '  4. shot-gun (Heavy firearm)\n'
           '  5. submachine-gun (Rapid-fire automatic firearm)\n'
           'Additionally, our baseline pre-trained models (yolov8n.pt and yolo11n.pt) natively detect edged dangerous objects from MS COCO: knife (class 43) and scissors (class 76). Fine-tuning on our dataset unifies both cold weapons and firearms into one system.')

    add_qa("Q3", "What is the purpose of the data.yaml file in YOLO? Why is it mandatory?",
           "To check practical knowledge of the YOLO training and inference pipeline.",
           'Answer: The data.yaml file is the master configuration file connecting the model to the dataset. It defines three critical parameters:\n'
           '  - train, val, and test: Relative/absolute filesystem paths to image partitions.\n'
           '  - nc: 5: Total number of target classes (Number of Classes).\n'
           '  - names: Human-readable class names [Rifle, knife, pistol, shot-gun, submachine-gun] mapped to integer IDs 0 to 4.\n'
           'During model initialization, YOLO reads nc to automatically size the output classification head filters: filters = (nc + 4 + reg_max) * heads.')

    add_qa("Q4", "How did you split your dataset, and why is a validation split needed if you have a test split?",
           "To test machine learning rigor, avoiding data leakage and overfitting.",
           'Answer: The 2,112 images are divided into three standard non-overlapping partitions:\n'
           '  - train (~70%-80%): Used by SGD/AdamW backpropagation to adjust neural network weights and minimize loss.\n'
           '  - val (~10%-15%): Evaluated at the end of every training epoch to monitor validation loss and mAP, driving learning-rate decay and Early Stopping to prevent overfitting.\n'
           '  - test (~10%): Completely withheld until after training completes to calculate final, unbiased performance metrics.\n'
           'Validation is active during training to tune hyperparameters; the test set is used only post-training.')

    add_qa("Q5", "What format are YOLO annotations in, and how are bounding box coordinates stored?",
           "To test understanding of bounding-box spatial mathematics.",
           'Answer: YOLO uses normalized text files (.txt) with one corresponding text file per image.\n'
           'Each detection is a single line with 5 floating-point numbers: [class_id  x_center  y_center  width  height].\n'
           'All four spatial parameters are normalized between 0.0 and 1.0 by dividing by image width W and height H:\n'
           '  x_center = (xmin + xmax) / (2 * W),   y_center = (ymin + ymax) / (2 * H)\n'
           '  width = (xmax - xmin) / W,             height = (ymax - ymin) / H\n'
           'This normalization makes bounding boxes resolution-independent, allowing the model to train across arbitrary scales (e.g. 640x640 or 320x320) without modifying label files.')

    # ==================== SECTION 2 ====================
    add_section_header("SECTION 2: DEEP LEARNING ARCHITECTURE & MODEL SELECTION")

    add_qa("Q6", "Why did you use Transfer Learning with pre-trained weights instead of training from scratch?",
           "To test knowledge of deep feature reuse, training speed, and sample efficiency.",
           'Answer: Training deep neural networks from scratch requires hundreds of thousands of images, weeks of high-end GPU compute, and random weight initialization which frequently suffers from vanishing gradients.\n'
           'With Transfer Learning, we start from weights pre-trained on MS COCO (1.5M instances). The early backbone layers already have learned general visual features (edges, contours, metallic reflections, cylinders, grips). We freeze or warm-up the backbone and fine-tune only the intermediate neck and detection head on our weapon dataset, achieving higher mAP in just 20-50 epochs while preventing overfitting.')

    add_qa("Q7", "Why choose YOLOv8 / YOLO11 over two-stage detectors like Faster R-CNN?",
           "To verify understanding of real-time operational trade-offs.",
           'Answer: Faster R-CNN is a two-stage detector: it first proposes candidate regions via a Region Proposal Network (RPN), then classifies each crop. This achieves high accuracy but runs at only 5 to 10 FPS, making it too slow for live CCTV security.\n'
           'YOLO (You Only Look Once) is a single-stage anchor-free detector that predicts bounding boxes and class logits simultaneously in one forward pass. YOLOv8 and YOLO11 achieve 40 to 80+ FPS on GPU and 15 to 25 FPS on CPU, providing true real-time weapon detection with low latency.')

    add_qa("Q8", "How does your system prevent False Positives (e.g. mistaking a phone or wallet for a gun)?",
           "To test real-world surveillance reliability.",
           'Answer: We utilize a three-stage defense:\n'
           '  1. Confidence Threshold: Discarding weak predictions below threshold (conf < 0.40).\n'
           '  2. Multi-Model Ensemble: Running YOLOv8 and YOLO11 simultaneously and applying Non-Maximum Suppression (IoU = 0.45) to filter out single-model false triggers.\n'
           '  3. Secondary CNN Verification: Cropped candidate boxes can be passed to our auxiliary CNN module to verify feature activations before sounding an emergency alarm.')

    add_qa("Q9", "How do you evaluate weapon detection performance? Which metric is most critical?",
           "To check mastery of computer vision benchmark metrics.",
           'Answer: We measure Precision, Recall, mAP@50, and mAP@50:95.\n'
           '  - Precision = TP / (TP + FP): Fraction of detected weapons that are truly weapons (low false alarm rate).\n'
           '  - Recall = TP / (TP + FN): Fraction of actual weapons detected (low missed threat rate).\n'
           '  - mAP@50: Mean Average Precision at IoU threshold 0.50.\n'
           'In weapon detection and public safety, RECALL is the most critical metric. A False Negative (a missed gun or knife) causes catastrophic physical danger, whereas a False Positive can simply be verified by security personnel.')

    # ==================== SECTION 3 ====================
    add_section_header("SECTION 3: HARDWARE ARCHITECTURE - PC WORKSTATION VS RASPBERRY PI")

    add_qa("Q10", "Did you deploy this on a physical Raspberry Pi hardware?",
           "To verify whether hardware integration is part of the current prototype or future scope.",
           'Answer: Direct Answer: NO. The current live system is hosted and executed on a PC Workstation / Laptop (Windows 10/11, x86_64 CPU/GPU) with our integrated FastAPI web server and standard webcam / USB camera feed.\n'
           'However, our choice of models (YOLOv8n and YOLO11n Nano variants) was specifically made to ensure edge feasibility. With only 2.6M to 3.2M parameters and a ~6 MB file size, these models can be exported to ONNX, NCNN, or OpenVINO and deployed directly onto a Raspberry Pi 4 / 5 or NVIDIA Jetson Nano as an embedded smart CCTV camera node in our Future Scope roadmap.')

    # Comparison Table
    pdf.ln(2)
    pdf.set_fill_color(26, 54, 93)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(40, 6, " Parameter", border=1, fill=True)
    pdf.cell(73, 6, " Current Live Project Setup", border=1, fill=True)
    pdf.cell(73, 6, " Edge IoT Hardware (Future Scope)", border=1, fill=True)
    pdf.ln(6)

    table_data = [
        ("Host Platform", "PC / Laptop (Intel / AMD x86_64)", "Raspberry Pi 4 / 5 (ARM64 Cortex-A76)"),
        ("Operating System", "Windows 10 / Windows 11", "Raspberry Pi OS (Linux Debian ARM64)"),
        ("Camera Sensor", "Built-in Laptop Webcam / USB HD Camera", "Raspberry Pi Camera Module v3 (CSI) / USB"),
        ("Deep Learning Model", "YOLOv8n / YOLO11n PyTorch (.pt)", "Quantized INT8 / FP16 (NCNN / ONNX / TFLite)"),
        ("System Architecture", "Central High-Throughput Server & Dashboard", "Distributed Remote Edge Detection Node"),
        ("Power Requirement", "Standard AC Wall Power / Laptop Battery", "Low Power 5V / 3A USB-C (Solar / Battery capable)")
    ]

    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(45, 55, 72)
    fill_row = False
    for param, curr, edge in table_data:
        fill_color = 247 if fill_row else 255
        pdf.set_fill_color(fill_color, fill_color, fill_color)
        pdf.cell(40, 5, f" {param}", border=1, fill=True)
        pdf.cell(73, 5, f" {curr}", border=1, fill=True)
        pdf.cell(73, 5, f" {edge}", border=1, fill=True)
        pdf.ln(5)
        fill_row = not fill_row

    # ==================== SUMMARY BOX ====================
    pdf.ln(3)
    pdf.set_fill_color(254, 243, 199)
    pdf.set_draw_color(217, 119, 6)
    pdf.rect(12, pdf.get_y(), 186, 18, "DF")
    pdf.set_xy(15, pdf.get_y() + 2)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(146, 64, 14)
    pdf.cell(180, 4, "MASTER SUMMARY TO SPEAK TO YOUR EXAMINERS:", ln=True)
    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(120, 53, 15)
    pdf.multi_cell(180, 3.6,
        'Our project uses the Roboflow Weapon Detection Dataset (2,112 images, 5 classes: Rifle, knife, pistol, shot-gun, submachine-gun) in 640x640 YOLO format with MS COCO transfer learning. The live system runs as a FastAPI ASGI web application on PC/Laptop, with lightweight Nano models (YOLOv8n/YOLO11n) specifically selected to enable future deployment onto Raspberry Pi 4/5 edge devices.')

    output_path = Path("D:/weapon detecton system yolo/Dataset_Hardware_and_Viva_QA_Guide.pdf")
    pdf.output(str(output_path))
    print(f"Dataset & Hardware Viva PDF generated: {output_path}")

if __name__ == "__main__":
    build_pdf()
