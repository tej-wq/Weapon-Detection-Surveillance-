"""
CNN Educational Module for AI & Computer Vision Learning.
Demonstrates step-by-step visual transformations:
  1. Input Image Matrix
  2. Convolution Filtering (Kernel / Stride / Feature Maps)
  3. Non-Linear ReLU Activation
  4. Max-Pooling (Spatial Downsampling)
  5. Dense Feature Extraction Representation
  6. Theoretical & Architectural Comparison between CNN Classification and YOLO Object Detection.
"""

import io
import base64
import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any


def run_cnn_pipeline(image: Image.Image) -> Dict[str, Any]:
    """
    Executes actual convolution, ReLU, and pooling operations on the input image
    and returns base64 encoded visual artifacts for educational visualization.
    """
    # 1. Input Image: resize to standard 224x224 for CNN canonical representation
    img_rgb = np.array(image.convert("RGB").resize((224, 224)))
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # 2. Convolution Kernels (Demonstrating spatial feature extraction)
    # Edge detection, horizontal features, vertical features, sharpening
    kernel_edge = np.array([[-1, -1, -1],
                            [-1,  8, -1],
                            [-1, -1, -1]], dtype=np.float32)

    kernel_horizontal = np.array([[-1, -2, -1],
                                  [ 0,  0,  0],
                                  [ 1,  2,  1]], dtype=np.float32)

    kernel_vertical = np.array([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=np.float32)

    # Convolve
    feat_edge = cv2.filter2D(img_gray, -1, kernel_edge)
    feat_horiz = cv2.filter2D(img_gray, -1, kernel_horizontal)
    feat_vert = cv2.filter2D(img_gray, -1, kernel_vertical)

    # 3. Non-Linear ReLU Activation: f(x) = max(0, x)
    relu_edge = np.maximum(0, feat_edge)

    
    # 4. Max-Pooling: 2x2 stride 2 downsampling (224x224 -> 112x112)
    h, w = relu_edge.shape
    pooled = relu_edge[:h - h % 2, :w - w % 2].reshape(h // 2, 2, w // 2, 2).max(axis=(1, 3))
    flattened = pooled.reshape(-1)
    l2_norm = float(np.linalg.norm(flattened))
    sparsity_pct = round(float(np.mean(flattened == 0.0) * 100.0), 1)
    mean_act = round(float(np.mean(flattened)), 4)
    max_act = round(float(np.max(flattened)), 4)

    # Helper to encode uint8 image to base64
    def _to_b64(mat: np.ndarray, is_rgb: bool = False) -> str:
        if not is_rgb:
            # Normalize to 0-255 for clean visual contrast
            norm = cv2.normalize(mat, None, 0, 255, cv2.NORM_MINMAX)
            norm = norm.astype(np.uint8)
            # Apply colormap for educational heat rendering
            colored = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
            mat_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        else:
            mat_rgb = mat
        pil = Image.fromarray(mat_rgb)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    input_b64 = _to_b64(img_rgb, is_rgb=True)
    edge_b64 = _to_b64(feat_edge)
    horiz_b64 = _to_b64(feat_horiz)
    vert_b64 = _to_b64(feat_vert)
    relu_b64 = _to_b64(relu_edge)
    pool_b64 = _to_b64(pooled)

    return {
        "status": "success",
        "input_dimensions": "224 x 224 x 3",
        "convolved_dimensions": "224 x 224 x 3 filters",
        "relu_dimensions": "224 x 224 x 1",
        "pooled_dimensions": "112 x 112 x 1 (50% spatial reduction)",
        "flatten_vector": {
            "length": int(flattened.size),
            "mean": mean_act,
            "max": max_act,
            "l2_norm": round(l2_norm, 2),
            "zero_sparsity_pct": sparsity_pct,
        },
        "architecture_layers": [
            {"layer": "Input Image Matrix", "output_shape": "224 x 224 x 3", "params": 0, "detail": "RGB normalized camera/upload frame"},
            {"layer": "Conv2D (3 x 3 Kernels x 3)", "output_shape": "224 x 224 x 3", "params": 27, "detail": "Edge + Horizontal/Vertical Sobel kernels"},
            {"layer": "ReLU Activation", "output_shape": "224 x 224 x 1", "params": 0, "detail": "f(x) = max(0, x) non-linear threshold"},
            {"layer": "MaxPool2D (2 x 2, stride 2)", "output_shape": "112 x 112 x 1", "params": 0, "detail": "50% spatial downsampling"},
            {"layer": "Flatten Layer (Educational)", "output_shape": "12,544 x 1", "params": 0, "detail": f"Real vector norm={round(l2_norm, 2)}, sparsity={sparsity_pct}%"},
            {"layer": "Dense / Output Head (Conceptual)", "output_shape": "5 weapon classes", "params": 62725, "detail": "Conceptual classification head (actual detection uses YOLOv8 best.pt)"},
        ],
        "images": {
            "input": input_b64,
            "feature_edges": edge_b64,
            "feature_horizontal": horiz_b64,
            "feature_vertical": vert_b64,
            "relu_activated": relu_b64,
            "max_pooled": pool_b64,
        },
        "cnn_vs_yolo_comparison": {
            "cnn_classification": {
                "paradigm": "Image-level Categorization",
                "output": "Single class probability distribution vector (Softmax over N classes).",
                "loss_function": "Cross-Entropy Loss (L_CE = -sum(y_i * log(p_i))).",
                "spatial_awareness": "Lacks precise bounding box localization; assumes single dominant subject.",
                "architecture": "Sequential Conv -> ReLU -> Pool -> Flatten -> Dense -> Softmax."
            },
            "yolo_object_detection": {
                "paradigm": "Unified Regression and Multi-Scale Localization",
                "output": "Tens of thousands of anchor-free grid cells predicting [cx, cy, w, h, class_probs].",
                "loss_function": "Compound Loss = Complete IoU (CIoU) / Distribution Focal Loss (DFL) + Binary Cross-Entropy (BCE).",
                "spatial_awareness": "Simultaneously localizes and classifies multiple arbitrary objects across scales.",
                "architecture": "Darknet/CSPDarknet Backbone -> PANet / C3k2 Neck -> Decoupled Detection Head."
            }
        }
    }
