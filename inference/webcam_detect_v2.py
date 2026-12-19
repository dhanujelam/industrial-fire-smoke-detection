"""
webcam_detect.py — Live Two-Stage Fire & Smoke Detection on Webcam
===================================================================
Full Feature Pipeline:
  1. Two-stage detection (Permissive YOLO CNN + Classical HSV color verification)
  2. Same-class-only nested box removal (overlap > 70% of smaller box)
  3. Same-class-only box merging (IoU > 30%, iterative merge loop — commented/optional)
  4. Pre-processing: forced darkening (V channel scaled by 0.5)
  5. Dual-threshold gating (CONF_THRESHOLD = 0.15 + strict HSV pixel ratio checks)

Usage:
    python webcam_detect.py                       (default webcam, best.pt)
    python webcam_detect.py 0 -m best2.pt         (webcam 0, best2.pt)
    python webcam_detect.py --model best2.pt --enable-merge

Controls:
    M       : Switch model (best.pt <-> best2.pt)
    S       : Save snapshot
    Q / ESC : Quit
"""

import os
import sys
import cv2
import time
import torch
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

from detection_utils import (
    DEFAULT_MODEL_PATH,
    CONF_THRESHOLD,
    IOU_THRESHOLD,
    IMGSZ,
    DARKEN_FACTOR,
    NESTED_OVERLAP_THRESHOLD,
    MERGE_IOU_THRESHOLD,
    COLOR_FIRE,
    COLOR_SMOKE,
    HSV_FIRE_LOWER,
    HSV_FIRE_UPPER,
    FIRE_MIN_RATIO,
    HSV_SMOKE_LOWER,
    HSV_SMOKE_UPPER,
    SMOKE_MIN_RATIO,
    apply_forced_darkening,
    boxes_interact,
    verify_color_roi,
    remove_nested_boxes,
    merge_overlapping_boxes,
    get_available_models,
    get_fire_smoke_classes,
    load_fire_smoke_model
)


def draw_hud(frame, fps_display, fire_count, smoke_count, current_model_name, toast_msg=""):
    """Draw HUD information, active model and alert banner."""
    h, w = frame.shape[:2]

    # Top status bar
    cv2.rectangle(frame, (0, 0), (w, 36), (20, 20, 20), -1)

    # Left: FPS + Active Model
    info_text = f"FPS: {fps_display:.1f}  |  Model: {current_model_name}"
    cv2.putText(frame, info_text, (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 120), 1, cv2.LINE_AA)

    # Fire / Smoke Alert Banners
    if fire_count > 0 or smoke_count > 0:
        alert_parts = []
        if fire_count > 0:
            alert_parts.append(f"FIRE ALERT ({fire_count})")
        if smoke_count > 0:
            alert_parts.append(f"SMOKE ALERT ({smoke_count})")
        alert_text = " | ".join(alert_parts)
        alert_color = COLOR_FIRE if fire_count > 0 else (120, 120, 120)

        (tw, _), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        mid_x = (w - tw) // 2
        cv2.rectangle(frame, (mid_x - 12, 4), (mid_x + tw + 12, 32), alert_color, -1)
        cv2.putText(frame, alert_text, (mid_x, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "MONITORING - ALL CLEAR", (w // 2 - 90, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 120), 1, cv2.LINE_AA)

    # Controls info
    cv2.putText(frame, "[M] Switch Model | [S] Save | [Q] Quit", (w - 290, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)

    # Toast notification overlay if active
    if toast_msg:
        (tw, _), _ = cv2.getTextSize(toast_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (w // 2 - tw // 2 - 16, 46), (w // 2 + tw // 2 + 16, 84), (0, 140, 255), -1)
        cv2.putText(frame, toast_msg, (w // 2 - tw // 2, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def parse_args():
    parser = argparse.ArgumentParser(description="Two-Stage YOLO Fire & Smoke Webcam Detection")
    parser.add_argument("camera", nargs="?", default=0, help="Camera index or stream URL (default: 0)")
    parser.add_argument("-m", "--model", default=None, help="YOLO model path (default: best.pt)")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help=f"Confidence threshold (default: {CONF_THRESHOLD})")
    parser.add_argument("--enable-merge", action="store_true", help="Enable overlapping box merging pass")
    parser.add_argument("--no-darken", action="store_true", help="Disable forced darkening preprocessing")
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine camera source
    camera_index = args.camera
    if isinstance(camera_index, str) and camera_index.isdigit():
        camera_index = int(camera_index)

    available_models = get_available_models()
    selected_model = args.model or DEFAULT_MODEL_PATH
    if selected_model not in available_models and Path(selected_model).exists():
        available_models.insert(0, selected_model)
    elif selected_model not in available_models and available_models:
        selected_model = available_models[0]

    model_idx = available_models.index(selected_model) if selected_model in available_models else 0
    current_model_path = available_models[model_idx]

    print(f"[INFO] Available models: {available_models} (Press 'M' to switch)")
    model, target_class_ids, color_map, name_map = load_fire_smoke_model(current_model_path)

    print(f"[INFO] Opening camera {camera_index} …")
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera_index}.")
        sys.exit(1)

    fps_counter = 0
    fps_display = 0.0
    fps_timer = time.monotonic()
    toast_msg = ""
    toast_timer = 0.0

    print(f"[INFO] Two-stage pipeline active (CONF={args.conf}, HSV Color Verification, Nested Box Removal).")
    print("[INFO] Press 'm' to switch model, 'q' to quit, 's' to save snapshot.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed.")
            break

        # ==========================================================
        # 4. PRE-PROCESSING: FORCED DARKENING
        # ==========================================================
        if not args.no_darken:
            infer_frame, hsv_frame = apply_forced_darkening(frame, factor=DARKEN_FACTOR)
        else:
            infer_frame = frame
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # ==========================================================
        # 1. STAGE 1: PERMISSIVE MODEL INFERENCE
        # ==========================================================
        with torch.inference_mode():
            results = model.predict(
                infer_frame,
                conf=args.conf,
                iou=IOU_THRESHOLD,
                imgsz=IMGSZ,
                classes=target_class_ids,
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

        # ==========================================================
        # 1. STAGE 2: ROI COLOR VERIFICATION (HSV)
        # ==========================================================
        color_verified_boxes = []
        for box in candidate_boxes:
            cls_id = box[5]
            label_name = name_map.get(cls_id, "Unknown")
            is_valid, _ = verify_color_roi(hsv_frame, box, label_name)
            if is_valid:
                color_verified_boxes.append(box)

        # ==========================================================
        # 2. SAME-CLASS-ONLY NESTED BOX REMOVAL
        # ==========================================================
        final_boxes = remove_nested_boxes(color_verified_boxes, overlap_threshold=NESTED_OVERLAP_THRESHOLD)

        # ==========================================================
        # 3. SAME-CLASS-ONLY BOX MERGING (Commented / Configurable)
        # ==========================================================
        if args.enable_merge:
            final_boxes = merge_overlapping_boxes(final_boxes, iou_threshold=MERGE_IOU_THRESHOLD)
        # final_boxes = merge_overlapping_boxes(final_boxes, iou_threshold=0.30)

        # Draw detections and count
        fire_count = 0
        smoke_count = 0
        for x1, y1, x2, y2, conf, cls_id in final_boxes:
            color = color_map.get(cls_id, COLOR_FIRE)
            label_name = name_map.get(cls_id, "Fire")
            if label_name == "Fire":
                fire_count += 1
            elif label_name == "Smoke":
                smoke_count += 1

            label = f"{label_name} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            tag_y1 = max(0, y1 - th - 8)
            cv2.rectangle(frame, (x1, tag_y1), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                frame, label, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
            )

            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] {label_name.upper()} {conf:.2f} bbox=({x1},{y1},{x2},{y2})")

        # FPS counter
        fps_counter += 1
        now = time.monotonic()
        if (now - fps_timer) >= 1.0:
            fps_display = fps_counter / (now - fps_timer)
            fps_counter = 0
            fps_timer = now

        # Active toast check
        active_toast = toast_msg if (time.monotonic() - toast_timer) < 2.0 else ""

        draw_hud(frame, fps_display, fire_count, smoke_count, current_model_path, active_toast)
        cv2.imshow("Two-Stage Fire & Smoke Detection (Webcam)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

        elif key in (ord("m"), ord("M")):  # Switch Model
            if len(available_models) > 1:
                model_idx = (model_idx + 1) % len(available_models)
                current_model_path = available_models[model_idx]
                print(f"\n[INFO] >>> Switching model to: {current_model_path}")
                model, target_class_ids, color_map, name_map = load_fire_smoke_model(current_model_path)
                toast_msg = f"Switched to {current_model_path}"
                toast_timer = time.monotonic()
            else:
                toast_msg = f"Only {current_model_path} available"
                toast_timer = time.monotonic()

        elif key in (ord("s"), ord("S")):
            snap = datetime.now().strftime("snapshot_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(snap, frame)
            print(f"[INFO] Saved snapshot → {snap}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Application closed.")


if __name__ == "__main__":
    main()
