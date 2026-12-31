"""Dataset inspection and structural validation for YOLO weapon detection datasets."""

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from PIL import Image, UnidentifiedImageError

SUPPORTED_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_WEAPON_CLASSES = ["Rifle", "knife", "pistol", "shot-gun", "submachine-gun"]


def _class_names(config: Dict[str, Any]) -> List[str]:
    names = config.get("names", [])
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))]
    if isinstance(names, list):
        return [str(name) for name in names]
    return []


def _resolve_split_path(value: Any, yaml_dir: Path, configured_base: Optional[Path]) -> Optional[Path]:
    """Resolve split path relative to the actual data.yaml location or its `path` key."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = Path(value.strip())
    if raw.is_absolute():
        return raw.resolve()

    base = configured_base or yaml_dir
    candidate = (base / raw).resolve()
    if candidate.exists():
        return candidate

    # Handle Roboflow exports that use `../train/images` when extracted directly into dataset root
    if value.strip().startswith("../") or value.strip().startswith("..\\"):
        trimmed = value.strip()[3:]
        alt_candidate = (yaml_dir / trimmed).resolve()
        if alt_candidate.exists():
            return alt_candidate

    return candidate


def _inspect_yolo_label_file(path: Path, class_count: int) -> Tuple[bool, bool, int, int]:
    """
    Validate a YOLO label file.
    Accepts 5-column bounding box labels (`cls cx cy w h`) and odd-length polygon labels
    (`cls x1 y1 x2 y2 ...`, >= 7 tokens) since Ultralytics supports polygons automatically.
    Returns (is_valid, is_empty, bbox_count, polygon_count).
    """
    try:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            return True, True, 0, 0
        bbox_count = 0
        poly_count = 0
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                return False, False, bbox_count, poly_count
            class_id = int(parts[0])
            if class_id < 0 or (class_count and class_id >= class_count):
                return False, False, bbox_count, poly_count
            coordinates = [float(value) for value in parts[1:]]
            if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coordinates):
                return False, False, bbox_count, poly_count
            if len(parts) == 5:
                bbox_count += 1
            elif len(parts) >= 7 and len(parts) % 2 == 1:
                poly_count += 1
            else:
                return False, False, bbox_count, poly_count
        return True, False, bbox_count, poly_count
    except (OSError, UnicodeError, ValueError):
        return False, False, 0, 0


def inspect_dataset(
    dataset_dir: str = "dataset",
    yaml_file: Optional[str] = None,
    check_duplicates: bool = True,
) -> Dict[str, Any]:
    """Audit the YAML configuration, split paths, image integrity, YOLO labels, and duplicates."""
    yaml_path = Path(yaml_file).resolve() if yaml_file else (Path(dataset_dir).resolve() / "data.yaml")
    yaml_dir = yaml_path.parent if yaml_path.is_file() else Path(dataset_dir).resolve()

    report: Dict[str, Any] = {
        "dataset_path": str(yaml_dir),
        "yaml_path": str(yaml_path),
        "yaml_found": yaml_path.is_file(),
        "status": "VALID",
        "classes_count": 0,
        "declared_nc": None,
        "classes": [],
        "class_distribution": {},
        "expected_weapon_classes": EXPECTED_WEAPON_CLASSES,
        "training_allowed": False,
        "configured_splits": {},
        "splits": {
            "train": {
                "images": 0, "labels": 0, "missing_labels": 0,
                "invalid_images": 0, "invalid_labels": 0, "orphan_labels": 0,
                "empty_labels": 0, "bbox_annotations": 0, "polygon_annotations": 0,
            },
            "valid": {
                "images": 0, "labels": 0, "missing_labels": 0,
                "invalid_images": 0, "invalid_labels": 0, "orphan_labels": 0,
                "empty_labels": 0, "bbox_annotations": 0, "polygon_annotations": 0,
            },
            "test": {
                "images": 0, "labels": 0, "missing_labels": 0,
                "invalid_images": 0, "invalid_labels": 0, "orphan_labels": 0,
                "empty_labels": 0, "bbox_annotations": 0, "polygon_annotations": 0,
            },
        },
        "total_images": 0,
        "total_labels": 0,
        "duplicate_groups": 0,
        "cross_split_leakage": 0,
        "warnings": [],
    }

    if not yaml_path.is_file():
        report["status"] = "MISSING_YAML"
        report["warnings"].append(f"data.yaml was not found at '{yaml_path}'.")
        return report

    try:
        config = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        report["status"] = "CORRUPT_YAML"
        report["warnings"].append(f"Failed to parse data.yaml: {exc}")
        return report

    if not isinstance(config, dict):
        report["status"] = "CORRUPT_YAML"
        report["warnings"].append("data.yaml must contain a YAML mapping.")
        return report

    classes = _class_names(config)
    declared_nc = config.get("nc")
    report["classes"] = classes
    report["classes_count"] = len(classes)
    report["declared_nc"] = declared_nc
    report["class_distribution"] = {cls_name: 0 for cls_name in classes}

    raw_base = config.get("path")
    configured_base = None
    if isinstance(raw_base, str) and raw_base.strip():
        base_p = Path(raw_base.strip())
        configured_base = (base_p if base_p.is_absolute() else (yaml_path.parent / base_p)).resolve()

    split_keys = {
        "train": "train",
        "valid": "val" if "val" in config else "valid",
        "test": "test",
    }
    for split_name, yaml_key in split_keys.items():
        resolved = _resolve_split_path(config.get(yaml_key), yaml_path.parent, configured_base)
        report["configured_splits"][split_name] = {
            "yaml_key": yaml_key,
            "raw_value": config.get(yaml_key),
            "path": str(resolved) if resolved else None,
            "exists": bool(resolved and resolved.exists()),
        }

    hashes: Dict[str, List[str]] = {}

    for split_name in ("train", "valid", "test"):
        split_report = report["splits"][split_name]
        configured_path = report["configured_splits"][split_name]["path"]
        split_path = Path(configured_path) if configured_path else (yaml_dir / split_name)
        if not split_path.is_dir():
            fallback = yaml_dir / split_name
            if fallback.is_dir():
                split_path = fallback
            else:
                continue

        if split_path.name.lower() == "images":
            image_dir = split_path
            label_dir = split_path.parent / "labels"
        else:
            image_dir = split_path / "images" if (split_path / "images").is_dir() else split_path
            label_dir = split_path / "labels" if (split_path / "labels").is_dir() else split_path

        image_files = (
            [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMG_EXTS]
            if image_dir.is_dir()
            else []
        )
        label_files = (
            [p for p in label_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
            if label_dir.is_dir()
            else []
        )
        label_stems = {p.stem for p in label_files}
        image_stems = {p.stem for p in image_files}

        for image_path in image_files:
            try:
                if check_duplicates:
                    digest = hashlib.md5(image_path.read_bytes()).hexdigest()
                    hashes.setdefault(digest, []).append(split_name)
                with Image.open(image_path) as image:
                    image.verify()
            except (OSError, UnidentifiedImageError, ValueError):
                split_report["invalid_images"] += 1

        for label_path in label_files:
            valid, is_empty, bboxes, polys = _inspect_yolo_label_file(label_path, len(classes))
            if not valid:
                split_report["invalid_labels"] += 1
            if is_empty:
                split_report["empty_labels"] += 1
            split_report["bbox_annotations"] += bboxes
            split_report["polygon_annotations"] += polys
            if valid and not is_empty:
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if parts:
                        cid = int(parts[0])
                        if 0 <= cid < len(classes):
                            cname = classes[cid]
                            report["class_distribution"][cname] = report["class_distribution"].get(cname, 0) + 1

        split_report["images"] = len(image_files)
        split_report["labels"] = len(label_files)
        split_report["missing_labels"] = sum(p.stem not in label_stems for p in image_files)
        split_report["orphan_labels"] = sum(stem not in image_stems for stem in label_stems)
        report["total_images"] += len(image_files)
        report["total_labels"] += len(label_files)

    if check_duplicates and hashes:
        dup_groups = [locs for locs in hashes.values() if len(locs) > 1]
        cross_split = [locs for locs in dup_groups if len(set(locs)) > 1]
        report["duplicate_groups"] = len(dup_groups)
        report["cross_split_leakage"] = len(cross_split)
        if cross_split:
            report["warnings"].append(f"Detected {len(cross_split)} duplicate image(s) shared across splits.")

    warnings = report["warnings"]
    missing_configured_splits = [
        name for name, split in report["configured_splits"].items()
        if name in {"train", "valid"} and not split["exists"]
    ]
    if missing_configured_splits:
        warnings.append(
            "Configured training/validation paths do not exist: "
            + ", ".join(missing_configured_splits)
        )
    incomplete_splits = [
        name for name in ("train", "valid")
        if report["splits"][name]["images"] == 0
    ]
    if incomplete_splits:
        warnings.append(
            "No images found in required split(s): " + ", ".join(incomplete_splits)
        )
    invalid_data = any(
        values["missing_labels"] or values["orphan_labels"]
        or values["invalid_images"] or values["invalid_labels"]
        for values in report["splits"].values()
    )
    if invalid_data:
        warnings.append("Dataset contains corrupt images or unpaired/malformed YOLO labels.")
    if not classes:
        warnings.append("No class names are declared in data.yaml.")
    if declared_nc is not None and int(declared_nc) != len(classes):
        warnings.append(f"Declared nc ({declared_nc}) does not match number of class names ({len(classes)}).")

    if report["total_images"] == 0:
        report["status"] = "EMPTY_DATASET"
        warnings.append("No valid image files detected in split directories.")
    elif missing_configured_splits or incomplete_splits or invalid_data or not classes or (declared_nc is not None and int(declared_nc) != len(classes)):
        report["status"] = "INCOMPLETE_DATASET"

    report["training_allowed"] = (
        report["status"] == "VALID"
        and report["splits"]["train"]["images"] > 0
        and report["splits"]["valid"]["images"] > 0
    )
    report["background_images_total"] = sum(
        int(split.get("empty_labels", 0)) for split in report["splits"].values()
    )
    return report


def list_dataset_configs(root_dir: Path) -> List[Dict[str, str]]:
    """Discover available YOLO data.yaml files inside top-level dataset folders."""
    configs: List[Dict[str, str]] = []
    seen = set()
    for candidate in sorted(root_dir.glob("*/data.yaml")):
        rel = str(candidate.relative_to(root_dir)).replace("\\", "/")
        if rel not in seen:
            seen.add(rel)
            configs.append({"name": candidate.parent.name, "yaml_path": rel})
    return configs


def inspect_sample_annotations(
    yaml_file: str,
    split: str = "valid",
    limit: int = 12,
) -> Dict[str, Any]:
    """Read-only inspection of sample images and their YOLO label files for a dataset split."""
    yaml_path = Path(yaml_file).resolve()
    if not yaml_path.is_file():
        return {"success": False, "error": f"Dataset YAML not found: {yaml_path}", "samples": []}

    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    classes = _class_names(config)
    raw_base = config.get("path")
    configured_base = None
    if isinstance(raw_base, str) and raw_base.strip():
        base_p = Path(raw_base.strip())
        configured_base = (base_p if base_p.is_absolute() else (yaml_path.parent / base_p)).resolve()

    yaml_key = "val" if split == "valid" and "val" in config else split
    resolved = _resolve_split_path(config.get(yaml_key), yaml_path.parent, configured_base)
    split_path = resolved if (resolved and resolved.exists()) else (yaml_path.parent / split)
    if split_path.name.lower() == "images":
        image_dir = split_path
        label_dir = split_path.parent / "labels"
    else:
        image_dir = split_path / "images" if (split_path / "images").is_dir() else split_path
        label_dir = split_path / "labels" if (split_path / "labels").is_dir() else split_path

    if not image_dir.is_dir():
        return {"success": False, "error": f"Split directory not found: {image_dir}", "samples": []}

    images = sorted(
        [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMG_EXTS],
        key=lambda p: p.name,
    )[:limit]

    samples: List[Dict[str, Any]] = []
    for img_path in images:
        lbl_path = label_dir / f"{img_path.stem}.txt"
        lbl_exists = lbl_path.is_file()
        valid, is_empty, bboxes, polys = (
            _inspect_yolo_label_file(lbl_path, len(classes))
            if lbl_exists
            else (False, False, 0, 0)
        )
        parsed_labels: List[str] = []
        raw_preview = ""
        if lbl_exists:
            raw_preview = lbl_path.read_text(encoding="utf-8").strip()
            for line in raw_preview.splitlines()[:5]:
                parts = line.split()
                if parts and parts[0].isdigit():
                    cid = int(parts[0])
                    cname = classes[cid] if 0 <= cid < len(classes) else f"class_{cid}"
                    parsed_labels.append(cname)
        samples.append({
            "filename": img_path.name,
            "image_rel_path": str(img_path),
            "label_exists": lbl_exists,
            "label_valid": valid,
            "is_background_negative": lbl_exists and is_empty,
            "bbox_count": bboxes,
            "polygon_count": polys,
            "classes_present": parsed_labels,
            "raw_label_preview": raw_preview[:300],
        })

    return {"success": True, "split": split, "classes": classes, "samples": samples}


def export_quality_report_and_review(
    dataset_dir: str = "dataset",
    yaml_file: Optional[str] = None,
    isolate_unlabeled: bool = False,
) -> Dict[str, Any]:
    """
    Generate a JSON dataset quality report and optionally copy unannotated images
    into `<dataset_dir>/review_unlabeled/` for manual inspection without inventing labels.
    """
    report = inspect_dataset(dataset_dir=dataset_dir, yaml_file=yaml_file, check_duplicates=True)
    ds_root = Path(report["dataset_path"])
    report_file = ds_root / "dataset_quality_report.json"

    isolated_files: List[str] = []
    if isolate_unlabeled and report.get("yaml_found"):
        review_dir = ds_root / "review_unlabeled"
        review_dir.mkdir(parents=True, exist_ok=True)
        for split_name, cfg in (report.get("configured_splits") or {}).items():
            raw_path = cfg.get("path")
            sp = Path(raw_path) if raw_path else (ds_root / split_name)
            if not sp.is_dir():
                continue
            img_dir = sp if sp.name.lower() == "images" else (sp / "images" if (sp / "images").is_dir() else sp)
            lbl_dir = sp.parent / "labels" if sp.name.lower() == "images" else (sp / "labels" if (sp / "labels").is_dir() else sp)
            lbl_stems = {p.stem for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"} if lbl_dir.is_dir() else set()
            if img_dir.is_dir():
                for img_path in img_dir.iterdir():
                    if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_IMG_EXTS and img_path.stem not in lbl_stems:
                        dst = review_dir / f"{split_name}_{img_path.name}"
                        shutil.copy2(img_path, dst)
                        isolated_files.append(str(dst))

    report["isolated_unlabeled_count"] = len(isolated_files)
    report["isolated_unlabeled_files"] = isolated_files[:50]
    report["quality_report_path"] = str(report_file)
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
