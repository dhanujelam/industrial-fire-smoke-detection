"""
detection_utils.py — Reusable Fire & Smoke Two-Stage Detection Pipeline & Utilities
==================================================================================
Provides:
  1. Two-Stage Detection Pipeline (YOLO candidates + HSV color verification)
  2. Same-class-only nested box removal (remove_nested_boxes: overlap > 70%)
  3. Same-class-only box merging (merge_overlapping_boxes: IoU > 30%)
  4. Pre-processing: forced darkening (cut V channel by 50%)
  5. Dual-threshold gating (permissive model threshold + strict color verification)
  6. Reusable class interaction gating (boxes_interact)
"""

import cv2
import torch
import numpy as np
from pathlib import Path

# ==========================================================
# DEFAULT THRESHOLDS & CONFIG
# ==========================================================

DEFAULT_MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.15              # Permissive model confidence to maximize recall
IOU_THRESHOLD = 0.45               # Model NMS IoU threshold
IMGSZ = 640                        # Inference image dimension

# Forced darkening factor (brightness V channel scaled by 0.5)
DARKEN_FACTOR = 0.5

# Nested box suppression threshold (intersection / smaller_area > 0.70)
NESTED_OVERLAP_THRESHOLD = 0.70

# Overlapping box merge threshold (intersection / union > 0.30)
MERGE_IOU_THRESHOLD = 0.30

# Fire HSV color range (Hue: 5-35, Sat: 120-255, Val: 120-255)
HSV_FIRE_LOWER = np.array([5, 120, 120], dtype=np.uint8)
HSV_FIRE_UPPER = np.array([35, 255, 255], dtype=np.uint8)
FIRE_MIN_RATIO = 0.0001            # Any fire-colored pixel (0.01%)

# Smoke HSV color range (Low-saturation, brightness-based)
HSV_SMOKE_LOWER = np.array([0, 0, 40], dtype=np.uint8)
HSV_SMOKE_UPPER = np.array([180, 80, 255], dtype=np.uint8)
SMOKE_MIN_RATIO = 0.30             # 30% of ROI must be smoke-colored

# Visual Theme Colors (BGR)
COLOR_FIRE = (0, 30, 255)          # Flame Red
COLOR_SMOKE = (180, 180, 180)      # Smoke Grey


# ==========================================================
# 4. PRE-PROCESSING: FORCED DARKENING
# ==========================================================

def apply_forced_darkening(frame: np.ndarray, factor: float = DARKEN_FACTOR):
    """
    Cut V (brightness) channel in half before detection.
    Makes fire's HSV signature more distinct and matches lighting scenarios.
    
    Returns:
        darkened_bgr (np.ndarray): BGR image with darkened brightness.
        hsv_frame (np.ndarray): HSV image corresponding to darkened frame.
    """
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hsv_frame[:, :, 2] = np.clip(hsv_frame[:, :, 2] * factor, 0, 255).astype(np.uint8)
    darkened_bgr = cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR)
    return darkened_bgr, hsv_frame


# ==========================================================
# REUSABLE CLASS INTERACTION
# ==========================================================

def boxes_interact(box1, box2) -> bool:
    """
    Core reusable interaction pattern: only compare bounding boxes
    belonging to the same class/label.
    
    Accepts tuples/lists formatted as (x1, y1, x2, y2, conf, cls_id)
    or objects with a .label / .cls_id attribute.
    """
    cls1 = box1[5] if isinstance(box1, (tuple, list)) else getattr(box1, "cls_id", getattr(box1, "label", None))
    cls2 = box2[5] if isinstance(box2, (tuple, list)) else getattr(box2, "cls_id", getattr(box2, "label", None))
    return cls1 == cls2


# ==========================================================
# 1. TWO-STAGE DETECTION: COLOR VERIFICATION
# ==========================================================

def verify_color_roi(hsv_frame: np.ndarray, box, label_name: str):
    """
    Re-checks candidate bounding box ROI in HSV color space before acceptance.
    
    - Fire: [5,120,120]–[35,255,255], min ratio = 0.0001 (any fire-colored pixel)
    - Smoke: [0,0,40]–[180,80,255], min ratio = 0.30 (30% smoke-colored)
    
    Returns:
        (is_valid: bool, ratio: float)
    """
    x1, y1, x2, y2 = box[:4]
    h, w = hsv_frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))

    if x2 <= x1 or y2 <= y1:
        return False, 0.0

    roi_hsv = hsv_frame[y1:y2, x1:x2]
    total_pixels = roi_hsv.shape[0] * roi_hsv.shape[1]
    if total_pixels == 0:
        return False, 0.0

    label_clean = str(label_name).strip().lower()

    if "fire" in label_clean or "flame" in label_clean:
        mask = cv2.inRange(roi_hsv, HSV_FIRE_LOWER, HSV_FIRE_UPPER)
        ratio = cv2.countNonZero(mask) / float(total_pixels)
        return (ratio >= FIRE_MIN_RATIO), ratio

    elif "smoke" in label_clean:
        mask = cv2.inRange(roi_hsv, HSV_SMOKE_LOWER, HSV_SMOKE_UPPER)
        ratio = cv2.countNonZero(mask) / float(total_pixels)
        return (ratio >= SMOKE_MIN_RATIO), ratio

    # Default to accepting unknown classes
    return True, 1.0


# ==========================================================
# 2. SAME-CLASS-ONLY NESTED BOX REMOVAL
# ==========================================================

def remove_nested_boxes(boxes, overlap_threshold: float = NESTED_OVERLAP_THRESHOLD):
    """
    Filter out smaller boxes heavily contained within larger boxes of the same class.
    Overlap is computed as intersection / smaller_area (> 0.70).
    
    Each box is expected to be a tuple: (x1, y1, x2, y2, conf, cls_id)
    """
    if len(boxes) <= 1:
        return boxes

    keep = []
    for i, box1 in enumerate(boxes):
        x1a, y1a, x2a, y2a, conf1, cls_id1 = box1[:6]
        area1 = (x2a - x1a) * (y2a - y1a)
        discard = False

        for j, box2 in enumerate(boxes):
            if i == j:
                continue

            x1b, y1b, x2b, y2b, conf2, cls_id2 = box2[:6]

            # Compare only within same class
            if not boxes_interact(box1, box2):
                continue

            area2 = (x2b - x1b) * (y2b - y1b)

            ix1 = max(x1a, x1b)
            iy1 = max(y1a, y1b)
            ix2 = min(x2a, x2b)
            iy2 = min(y2a, y2b)

            if ix2 <= ix1 or iy2 <= iy1:
                continue

            intersection = (ix2 - ix1) * (iy2 - iy1)
            smaller_area = min(area1, area2)
            overlap_ratio = intersection / smaller_area if smaller_area > 0 else 0

            # If overlap exceeds threshold and box1 is the smaller box, discard it
            if overlap_ratio > overlap_threshold and area1 < area2:
                discard = True
                break

        if not discard:
            keep.append(box1)

    return keep


# ==========================================================
# 3. SAME-CLASS-ONLY BOX MERGING
# ==========================================================

def merge_overlapping_boxes(boxes, iou_threshold: float = MERGE_IOU_THRESHOLD):
    """
    IoU-based box merge (intersection / union > 0.30) gated by same class.
    Grows a new box covering the union (min top-left, max bottom-right)
    keeping the higher confidence score.
    
    Runs in a while loop so it re-merges until stable (handles chains of 3+ boxes).
    """
    if len(boxes) <= 1:
        return boxes

    merged_boxes = list(boxes)
    changed = True

    while changed:
        changed = False
        new_boxes = []
        used = [False] * len(merged_boxes)

        for i in range(len(merged_boxes)):
            if used[i]:
                continue

            cur_box = merged_boxes[i]
            x1a, y1a, x2a, y2a, conf1, cls1 = cur_box[:6]
            area1 = (x2a - x1a) * (y2a - y1a)

            for j in range(i + 1, len(merged_boxes)):
                if used[j]:
                    continue

                x1b, y1b, x2b, y2b, conf2, cls2 = merged_boxes[j][:6]

                # Same-class gating
                if not boxes_interact(cur_box, merged_boxes[j]):
                    continue

                area2 = (x2b - x1b) * (y2b - y1b)

                ix1 = max(x1a, x1b)
                iy1 = max(y1a, y1b)
                ix2 = min(x2a, x2b)
                iy2 = min(y2a, y2b)

                if ix2 <= ix1 or iy2 <= iy1:
                    continue

                intersection = (ix2 - ix1) * (iy2 - iy1)
                union = area1 + area2 - intersection
                iou = intersection / union if union > 0 else 0

                if iou > iou_threshold:
                    # Grow unified box
                    x1a = min(x1a, x1b)
                    y1a = min(y1a, y1b)
                    x2a = max(x2a, x2b)
                    y2a = max(y2a, y2b)
                    conf1 = max(conf1, conf2)
                    area1 = (x2a - x1a) * (y2a - y1a)
                    cur_box = (x1a, y1a, x2a, y2a, conf1, cls1)
                    used[j] = True
                    changed = True

            new_boxes.append(cur_box)
            used[i] = True

        merged_boxes = new_boxes

    return merged_boxes


# ==========================================================
# COMPLETE TWO-STAGE PIPELINE RUNNER
# ==========================================================

def run_two_stage_detection(
    model,
    frame: np.ndarray,
    target_ids: list,
    name_map: dict,
    conf_threshold: float = CONF_THRESHOLD,
    iou_threshold: float = IOU_THRESHOLD,
    imgsz: int = IMGSZ,
    darken: bool = True,
    darken_factor: float = DARKEN_FACTOR,
    remove_nested: bool = True,
    nested_threshold: float = NESTED_OVERLAP_THRESHOLD,
    enable_merge: bool = False,
    merge_threshold: float = MERGE_IOU_THRESHOLD,
):
    """
    Executes the full two-stage fire & smoke detection pipeline:
      1. Pre-processing: forced darkening (V channel scaled by 0.5)
      2. Stage 1: Permissive YOLO inference (conf >= 0.15)
      3. Stage 2: Classical CV color verification on HSV ROI
      4. Nested box removal (overlap > 70% within same class)
      5. Optional box merging (IoU > 30% within same class)
    
    Returns:
        final_boxes: List of (x1, y1, x2, y2, conf, cls_id)
        raw_candidates_count: Number of candidates proposed by YOLO
        color_verified_count: Number of candidates passing HSV check
    """
    # 1. Pre-processing: forced darkening
    if darken:
        infer_frame, hsv_frame = apply_forced_darkening(frame, factor=darken_factor)
    else:
        infer_frame = frame
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 2. Stage 1: Permissive YOLO inference
    with torch.inference_mode():
        results = model.predict(
            infer_frame,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            classes=target_ids,
            verbose=False
        )

    candidate_boxes = []
    if len(results) > 0 and results[0].boxes is not None:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id not in name_map:
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            candidate_boxes.append((x1, y1, x2, y2, conf, cls_id))

    raw_candidates_count = len(candidate_boxes)

    # 3. Stage 2: Classical CV color verification
    color_verified_boxes = []
    for box in candidate_boxes:
        cls_id = box[5]
        label_name = name_map.get(cls_id, "Unknown")
        is_valid, _ = verify_color_roi(hsv_frame, box, label_name)
        if is_valid:
            color_verified_boxes.append(box)

    color_verified_count = len(color_verified_boxes)

    # 4. Same-class nested box removal
    if remove_nested:
        boxes = remove_nested_boxes(color_verified_boxes, overlap_threshold=nested_threshold)
    else:
        boxes = color_verified_boxes

    # 5. Same-class box merging (optional / configurable)
    if enable_merge:
        boxes = merge_overlapping_boxes(boxes, iou_threshold=merge_threshold)

    return boxes, raw_candidates_count, color_verified_count


# ==========================================================
# MODEL & CLASS HELPERS
# ==========================================================

def get_available_models():
    """Find available model files, prioritizing best.pt and best2.pt."""
    models = [m for m in ["best.pt", "best2.pt"] if Path(m).exists()]
    if not models:
        models = [p.name for p in Path(".").glob("*.pt")]
    return models if models else [DEFAULT_MODEL_PATH]


def get_fire_smoke_classes(model):
    """
    Identify class IDs corresponding to 'fire' and 'smoke'.
    Returns (target_class_ids, color_map, name_map).
    """
    target_ids = []
    color_map = {}
    name_map = {}

    for cid, raw_name in model.names.items():
        name_clean = str(raw_name).strip().lower()
        if "fire" in name_clean or "flame" in name_clean:
            target_ids.append(cid)
            color_map[cid] = COLOR_FIRE
            name_map[cid] = "Fire"
        elif "smoke" in name_clean:
            target_ids.append(cid)
            color_map[cid] = COLOR_SMOKE
            name_map[cid] = "Smoke"

    if not target_ids:
        target_ids = [0, 1] if len(model.names) > 1 else [0]
        color_map = {0: COLOR_FIRE, 1: COLOR_SMOKE}
        name_map = {0: "Fire", 1: "Smoke"}

    return target_ids, color_map, name_map


def load_fire_smoke_model(model_path):
    """Load YOLO model and resolve target classes."""
    from ultralytics import YOLO
    print(f"[INFO] Loading model: {model_path} …")
    model = YOLO(model_path)
    target_ids, color_map, name_map = get_fire_smoke_classes(model)
    print(f"[INFO] Target Classes: {name_map}")
    return model, target_ids, color_map, name_map


def draw_box_with_label(frame, box, label_name, conf, color):
    """Draw bounding box and crisp text badge on frame."""
    x1, y1, x2, y2 = box[:4]
    label = f"{label_name} {conf:.2f}"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    tag_y1 = max(0, y1 - th - 8)
    tag_y2 = y1
    cv2.rectangle(frame, (x1, tag_y1), (x1 + tw + 8, tag_y2), color, -1)
    cv2.putText(
        frame, label, (x1 + 4, tag_y2 - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
    )
