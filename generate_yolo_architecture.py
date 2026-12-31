"""
Generate publication-quality YOLOv8 / YOLO11 Deep Learning Architecture Diagram.
Matching the exact structure of:
Input Image -> Backbone (Feature Extraction) -> Neck (Feature Fusion PAN-FPN) -> Detection Head (Decoupled) -> Output.
"""

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon
from PIL import Image, ImageDraw

def create_isometric_cube(ax, x, y, w, h, depth_x=0.018, depth_y=0.015,
                          face_color="#3b82f6", top_color="#93c5fd", side_color="#1d4ed8",
                          edge_color="#1e3a8a", alpha=0.95, lw=1.2):
    """Draws an isometric 3D feature map slab."""
    # Front face
    front = patches.Rectangle((x, y), w, h, facecolor=face_color, edgecolor=edge_color,
                              linewidth=lw, alpha=alpha, zorder=5)
    ax.add_patch(front)
    
    # Top face
    top_poly = np.array([
        [x, y + h],
        [x + depth_x, y + h + depth_y],
        [x + w + depth_x, y + h + depth_y],
        [x + w, y + h]
    ])
    top = Polygon(top_poly, facecolor=top_color, edgecolor=edge_color,
                  linewidth=lw, alpha=alpha, zorder=6)
    ax.add_patch(top)
    
    # Right side face
    side_poly = np.array([
        [x + w, y],
        [x + w, y + h],
        [x + w + depth_x, y + h + depth_y],
        [x + w + depth_x, y + depth_y]
    ])
    side = Polygon(side_poly, facecolor=side_color, edgecolor=edge_color,
                   linewidth=lw, alpha=alpha, zorder=5)
    ax.add_patch(side)

def draw_pill_box(ax, x, y, w, h, text, facecolor="#bbf7d0", edgecolor="#16a34a", textcolor="#14532d", fontsize=8.5, lw=1.2):
    """Draws a rounded capsule/pill operation box."""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                         facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=7)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, color=textcolor, fontsize=fontsize,
            fontweight="bold", ha="center", va="center", zorder=8)

def draw_arrow(ax, x1, y1, x2, y2, color="#1e293b", lw=1.6, style="-|>", mutation_scale=13):
    """Draws a clean directional vector arrow."""
    arrow = patches.FancyArrowPatch((x1, y1), (x2, y2),
                                    arrowstyle=style,
                                    mutation_scale=mutation_scale,
                                    color=color,
                                    linewidth=lw,
                                    zorder=4)
    ax.add_patch(arrow)

def build_diagram(output_path="static/yolo_architecture_diagram.png"):
    fig = plt.figure(figsize=(18, 9.5), dpi=300)
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION CONTAINERS (Backdrop Cards)
    # ──────────────────────────────────────────────────────────────────────────

    # 1. Backbone Box (Light Blue)
    backbone_bg = FancyBboxPatch((0.115, 0.08), 0.20, 0.84, boxstyle="round,pad=0.01,rounding_size=0.015",
                                 facecolor="#eff6ff", edgecolor="#60a5fa", linewidth=1.8, linestyle="--", zorder=1)
    ax.add_patch(backbone_bg)
    # Header Banner
    backbone_hdr = FancyBboxPatch((0.115, 0.85), 0.20, 0.07, boxstyle="round,pad=0.005,rounding_size=0.012",
                                  facecolor="#dbeafe", edgecolor="#3b82f6", linewidth=1.5, zorder=2)
    ax.add_patch(backbone_hdr)
    ax.text(0.215, 0.895, "Backbone", color="#1e3a8a", fontsize=13, fontweight="bold", ha="center", va="center", zorder=3)
    ax.text(0.215, 0.865, "(Feature Extraction)", color="#1e40af", fontsize=10, fontweight="medium", ha="center", va="center", zorder=3)

    # 2. Neck Box (Light Green)
    neck_bg = FancyBboxPatch((0.325, 0.08), 0.24, 0.84, boxstyle="round,pad=0.01,rounding_size=0.015",
                             facecolor="#f0fdf4", edgecolor="#4ade80", linewidth=1.8, linestyle="--", zorder=1)
    ax.add_patch(neck_bg)
    neck_hdr = FancyBboxPatch((0.325, 0.85), 0.24, 0.07, boxstyle="round,pad=0.005,rounding_size=0.012",
                              facecolor="#dcfce7", edgecolor="#22c55e", linewidth=1.5, zorder=2)
    ax.add_patch(neck_hdr)
    ax.text(0.445, 0.895, "Neck", color="#14532d", fontsize=13, fontweight="bold", ha="center", va="center", zorder=3)
    ax.text(0.445, 0.865, "(Feature Fusion / PAN-FPN)", color="#166534", fontsize=9.5, fontweight="medium", ha="center", va="center", zorder=3)

    # 3. Detection Head Box (Light Orange)
    head_bg = FancyBboxPatch((0.575, 0.08), 0.265, 0.84, boxstyle="round,pad=0.01,rounding_size=0.015",
                             facecolor="#fff7ed", edgecolor="#fb923c", linewidth=1.8, linestyle="--", zorder=1)
    ax.add_patch(head_bg)
    head_hdr = FancyBboxPatch((0.575, 0.85), 0.265, 0.07, boxstyle="round,pad=0.005,rounding_size=0.012",
                              facecolor="#ffedd5", edgecolor="#f97316", linewidth=1.5, zorder=2)
    ax.add_patch(head_hdr)
    ax.text(0.707, 0.895, "Detection Head", color="#7c2d12", fontsize=13, fontweight="bold", ha="center", va="center", zorder=3)
    ax.text(0.707, 0.865, "(Decoupled Multi-Scale Prediction)", color="#9a3412", fontsize=9.5, fontweight="medium", ha="center", va="center", zorder=3)

    # 4. Output Box (Light Purple)
    output_bg = FancyBboxPatch((0.850, 0.20), 0.14, 0.60, boxstyle="round,pad=0.01,rounding_size=0.015",
                               facecolor="#faf5ff", edgecolor="#c084fc", linewidth=1.8, zorder=1)
    ax.add_patch(output_bg)
    output_hdr = FancyBboxPatch((0.850, 0.74), 0.14, 0.06, boxstyle="round,pad=0.005,rounding_size=0.012",
                                facecolor="#f3e8ff", edgecolor="#a855f7", linewidth=1.5, zorder=2)
    ax.add_patch(output_hdr)
    ax.text(0.92, 0.77, "Output", color="#581c87", fontsize=12.5, fontweight="bold", ha="center", va="center", zorder=3)

    # ──────────────────────────────────────────────────────────────────────────
    # 0. INPUT IMAGE (Leftmost)
    # ──────────────────────────────────────────────────────────────────────────
    # Outer frame
    input_frame = FancyBboxPatch((0.008, 0.35), 0.09, 0.26, boxstyle="round,pad=0.005,rounding_size=0.008",
                                facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=1.5, zorder=3)
    ax.add_patch(input_frame)
    
    # Try loading a sample real image if exists, else draw a clean camera/frame graphic
    sample_img_path = Path("processed_images/4abf6483af62428c8814dfaf8ce11192.jpg")
    if sample_img_path.is_file():
        try:
            s_img = Image.open(sample_img_path).convert("RGB")
            s_img = s_img.resize((140, 140))
            ax.imshow(s_img, extent=[0.014, 0.092, 0.40, 0.58], zorder=4)
        except Exception:
            pass
    else:
        # Placeholder schematic matrix
        rect_img = patches.Rectangle((0.015, 0.40), 0.076, 0.18, facecolor="#334155", edgecolor="#475569", zorder=4)
        ax.add_patch(rect_img)
        ax.text(0.053, 0.49, "RGB Frame\n[H×W×C]", color="#f8fafc", fontsize=8.5, ha="center", va="center", zorder=5)

    ax.text(0.053, 0.37, "Input Image\n(640 × 640 × 3)", color="#0f172a", fontsize=9, fontweight="bold", ha="center", va="center", zorder=5)

    # Arrow Input -> Backbone
    draw_arrow(ax, 0.10, 0.48, 0.138, 0.48, color="#0f172a", lw=2)

    # ──────────────────────────────────────────────────────────────────────────
    # 1. BACKBONE (P1 .. P5 Feature Slabs)
    # ──────────────────────────────────────────────────────────────────────────
    bb_x = 0.14
    bb_layers = [
        {"name": "P1", "dim": "(320 × 320)", "y": 0.72, "w": 0.075, "h": 0.072},
        {"name": "P2", "dim": "(160 × 160)", "y": 0.58, "w": 0.070, "h": 0.065},
        {"name": "P3", "dim": "(80 × 80)",   "y": 0.44, "w": 0.065, "h": 0.058},
        {"name": "P4", "dim": "(40 × 40)",   "y": 0.30, "w": 0.060, "h": 0.052},
        {"name": "P5", "dim": "(20 × 20)",   "y": 0.16, "w": 0.055, "h": 0.046},
    ]

    for i, layer in enumerate(bb_layers):
        # Isometric 3D Cube
        create_isometric_cube(ax, bb_x, layer["y"], layer["w"], layer["h"],
                              depth_x=0.014, depth_y=0.012,
                              face_color="#3b82f6", top_color="#93c5fd", side_color="#1d4ed8",
                              edge_color="#1e3a8a", alpha=0.92)
        # Text label to right of cube
        tx = bb_x + layer["w"] + 0.024
        ty = layer["y"] + layer["h"] / 2
        ax.text(tx, ty + 0.012, layer["name"], color="#1e3a8a", fontsize=10, fontweight="bold", ha="left", va="center", zorder=6)
        ax.text(tx, ty - 0.012, layer["dim"], color="#475569", fontsize=8, fontweight="medium", ha="left", va="center", zorder=6)

        # Downward arrows between backbone layers
        if i < len(bb_layers) - 1:
            next_top = bb_layers[i+1]["y"] + bb_layers[i+1]["h"] + 0.012
            curr_bot = layer["y"]
            draw_arrow(ax, bb_x + layer["w"]/2, curr_bot, bb_x + layer["w"]/2, next_top, color="#2563eb", lw=1.6)

    # Arrows from Backbone to Neck (From P3, P4, P5)
    # P3 -> Neck Top
    draw_arrow(ax, 0.285, 0.47, 0.345, 0.68, color="#0f172a", lw=1.8)
    # P4 -> Neck Mid
    draw_arrow(ax, 0.285, 0.33, 0.345, 0.44, color="#0f172a", lw=1.8)
    # P5 -> Neck Bottom
    draw_arrow(ax, 0.285, 0.19, 0.345, 0.20, color="#0f172a", lw=1.8)

    # ──────────────────────────────────────────────────────────────────────────
    # 2. NECK (PAN-FPN Feature Fusion)
    # ──────────────────────────────────────────────────────────────────────────
    # Column A: Neck Left Nodes (Input nodes from P3, P4, P5)
    # P3 input
    create_isometric_cube(ax, 0.35, 0.65, 0.045, 0.045, face_color="#38bdf8", top_color="#bae6fd", side_color="#0284c7")
    ax.text(0.35, 0.625, "P3", color="#0369a1", fontsize=8.5, fontweight="bold", ha="center", va="center")

    # P4 input
    create_isometric_cube(ax, 0.35, 0.41, 0.045, 0.045, face_color="#2dd4bf", top_color="#99f6e4", side_color="#0d9488")
    ax.text(0.35, 0.385, "P4", color="#0f766e", fontsize=8.5, fontweight="bold", ha="center", va="center")

    # P5 input
    create_isometric_cube(ax, 0.35, 0.17, 0.045, 0.045, face_color="#a855f7", top_color="#e9d5ff", side_color="#7e22ce")
    ax.text(0.35, 0.145, "P5", color="#6b21a8", fontsize=8.5, fontweight="bold", ha="center", va="center")

    # Flow Down in Neck Left
    draw_arrow(ax, 0.372, 0.65, 0.372, 0.465, color="#0284c7", lw=1.5)
    draw_arrow(ax, 0.372, 0.41, 0.372, 0.225, color="#0d9488", lw=1.5)

    # Column B: Fusion Operation Blocks (Upsample + Concat)
    # Top Operation: Upsample + Concat
    draw_pill_box(ax, 0.415, 0.645, 0.065, 0.048, "Upsample\n+ Concat", facecolor="#dcfce7", edgecolor="#16a34a", textcolor="#14532d", fontsize=7.5)
    # Middle Operation: Upsample + Concat
    draw_pill_box(ax, 0.415, 0.405, 0.065, 0.048, "Upsample\n+ Concat", facecolor="#dcfce7", edgecolor="#16a34a", textcolor="#14532d", fontsize=7.5)
    # Bottom Operation: Concat
    draw_pill_box(ax, 0.415, 0.17, 0.065, 0.042, "Concat", facecolor="#dcfce7", edgecolor="#16a34a", textcolor="#14532d", fontsize=8.5)

    # Arrows from Column A into Column B
    draw_arrow(ax, 0.40, 0.672, 0.415, 0.672, color="#1e293b", lw=1.4)
    draw_arrow(ax, 0.40, 0.432, 0.415, 0.432, color="#1e293b", lw=1.4)
    draw_arrow(ax, 0.40, 0.192, 0.415, 0.192, color="#1e293b", lw=1.4)

    # Column C: Neck Fused Nodes (Output Feature Maps)
    # Fused Top
    create_isometric_cube(ax, 0.50, 0.65, 0.045, 0.045, face_color="#84cc16", top_color="#bef264", side_color="#4d7c0f")
    # Fused Mid
    create_isometric_cube(ax, 0.50, 0.41, 0.045, 0.045, face_color="#06b6d4", top_color="#a5f3fc", side_color="#0e7490")
    # Fused Bottom
    create_isometric_cube(ax, 0.50, 0.17, 0.045, 0.045, face_color="#c084fc", top_color="#f3e8ff", side_color="#9333ea")

    # Arrows from Column B to Column C
    draw_arrow(ax, 0.48, 0.672, 0.50, 0.672, color="#16a34a", lw=1.5)
    draw_arrow(ax, 0.48, 0.432, 0.50, 0.432, color="#16a34a", lw=1.5)
    draw_arrow(ax, 0.48, 0.192, 0.50, 0.192, color="#16a34a", lw=1.5)

    # Bottom-up path (PAN) arrows in Neck (Column C upward flow)
    draw_arrow(ax, 0.522, 0.225, 0.522, 0.41, color="#0e7490", lw=1.5)
    draw_arrow(ax, 0.522, 0.465, 0.522, 0.65, color="#4d7c0f", lw=1.5)

    # ──────────────────────────────────────────────────────────────────────────
    # 3. DETECTION HEAD (Decoupled Multi-Scale Prediction)
    # ──────────────────────────────────────────────────────────────────────────
    head_layers = [
        {"y": 0.645, "name": "Small Objects Head\n(P3/8)", "color": "#3b82f6", "top_color": "#93c5fd", "side": "#1d4ed8"},
        {"y": 0.405, "name": "Medium Objects Head\n(P4/16)", "color": "#10b981", "top_color": "#6ee7b7", "side": "#047857"},
        {"y": 0.165, "name": "Large Objects Head\n(P5/32)", "color": "#a855f7", "top_color": "#d8b4fe", "side": "#7e22ce"},
    ]

    for hl in head_layers:
        hy = hl["y"]
        # Arrow from Neck to Conv Head
        draw_arrow(ax, 0.555, hy + 0.027, 0.595, hy + 0.027, color="#ea580c", lw=1.6)

        # Conv Decoupled Head Box
        conv_box = FancyBboxPatch((0.595, hy), 0.10, 0.054, boxstyle="round,pad=0.005,rounding_size=0.015",
                                  facecolor="#fed7aa", edgecolor="#ea580c", linewidth=1.5, zorder=6)
        ax.add_patch(conv_box)
        ax.text(0.645, hy + 0.035, "Conv", color="#7c2d12", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=7)
        ax.text(0.645, hy + 0.016, "(Decoupled Head)", color="#9a3412", fontsize=7.5, fontweight="medium", ha="center", va="center", zorder=7)

        # Arrow from Conv Box to Head Output Slab
        draw_arrow(ax, 0.695, hy + 0.027, 0.725, hy + 0.027, color="#ea580c", lw=1.6)

        # Head Output 3D Cube (Predictions tensor)
        create_isometric_cube(ax, 0.725, hy - 0.005, 0.050, 0.054,
                              face_color=hl["color"], top_color=hl["top_color"], side_color=hl["side"])
        ax.text(0.795, hy + 0.025, hl["name"], color="#334155", fontsize=8, fontweight="bold", ha="left", va="center")

        # Converging arrows to Output
        draw_arrow(ax, 0.785, hy + 0.027, 0.842, 0.52, color="#6b21a8", lw=1.6)

    # ──────────────────────────────────────────────────────────────────────────
    # 4. OUTPUT (Final Detections & Class Legend)
    # ──────────────────────────────────────────────────────────────────────────
    out_x = 0.855
    out_w = 0.13

    # Output Image Display
    annotated_img_path = Path("processed_images/capture_59809c7aff.jpg")
    if not annotated_img_path.is_file():
        # Fallback to another processed image
        candidates = list(Path("processed_images").glob("*.jpg"))
        if candidates:
            annotated_img_path = candidates[0]

    if annotated_img_path.is_file():
        try:
            o_img = Image.open(annotated_img_path).convert("RGB")
            o_img = o_img.resize((150, 150))
            ax.imshow(o_img, extent=[out_x, out_x + out_w, 0.44, 0.71], zorder=4)
        except Exception:
            pass
    else:
        out_rect = patches.Rectangle((out_x, 0.45), out_w, 0.25, facecolor="#1e293b", edgecolor="#475569", zorder=3)
        ax.add_patch(out_rect)
        ax.text(out_x + out_w/2, 0.575, "Annotated Detections\n[BBoxes + Classes]", color="#f8fafc", fontsize=8, ha="center", va="center", zorder=4)

    # Outline around output image
    out_border = patches.Rectangle((out_x, 0.44), out_w, 0.27, fill=False, edgecolor="#cbd5e1", linewidth=1.2, zorder=5)
    ax.add_patch(out_border)

    # Class / Threat Category Legend Box
    legend_y = 0.22
    categories = [
        {"name": "Safe / Everyday", "color": "#22c55e", "border": "#16a34a"},
        {"name": "Operator Review", "color": "#38bdf8", "border": "#0284c7"},
        {"name": "Flagged Caution",  "color": "#facc15", "border": "#ca8a04"},
        {"name": "High Alert",       "color": "#ef4444", "border": "#b91c1c"}
    ]

    for idx, cat in enumerate(categories):
        cy = legend_y + (3 - idx) * 0.045
        # Legend color indicator box
        sq = FancyBboxPatch((out_x + 0.008, cy), 0.016, 0.026, boxstyle="round,pad=0.002,rounding_size=0.004",
                            facecolor=cat["color"], edgecolor=cat["border"], linewidth=1.2, zorder=6)
        ax.add_patch(sq)
        ax.text(out_x + 0.032, cy + 0.013, cat["name"], color="#1e293b", fontsize=8, fontweight="medium", va="center", zorder=6)

    # ──────────────────────────────────────────────────────────────────────────
    # TITLE BANNER (Top)
    # ──────────────────────────────────────────────────────────────────────────
    title_text = "AI-POWERED OBJECT DETECTION SYSTEM: NEURAL NETWORK ARCHITECTURE"
    subtitle_text = "End-to-End Pipeline: Deep CNN Feature Extraction (Backbone) • PAN-FPN Multi-Scale Feature Fusion (Neck) • Decoupled Anchor-Free Detection Heads"

    ax.text(0.50, 0.975, title_text, color="#0f172a", fontsize=14, fontweight="bold", ha="center", va="center")
    ax.text(0.50, 0.945, subtitle_text, color="#475569", fontsize=9.5, fontweight="medium", ha="center", va="center")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Diagram successfully generated at: {output_path}")

if __name__ == "__main__":
    build_diagram("static/yolo_architecture_diagram.png")
    # Also save a copy for project presentations
    build_diagram("yolo_architecture_diagram.png")
