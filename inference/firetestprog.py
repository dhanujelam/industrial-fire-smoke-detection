"""
firetestprog.py — Fire & Smoke Detection with Two-Stage Pipeline & CV Filtering
================================================================================
Full Feature Pipeline:
  1. Two-stage detection (Permissive YOLO CNN + Classical HSV color verification)
  2. Same-class-only nested box removal (overlap > 70% of smaller box)
  3. Same-class-only box merging (IoU > 30%, iterative merge loop — commented/optional)
  4. Pre-processing: forced darkening (V channel scaled by 0.5)
  5. Dual-threshold gating (CONF_THRESHOLD = 0.15 + strict HSV pixel ratio checks)
  6. Time-window seeking support (START_TIME / END_TIME frame jumping)

Usage:
    python firetestprog.py                                    (default video/webcam, best.pt)
    python firetestprog.py "Testvideos/Onlinetest.mp4" -m best2.pt
    python firetestprog.py --model best2.pt --start-time 10.0 --end-time 45.0

Controls:
    M       : Switch model (best.pt <-> best2.pt)
    S       : Save snapshot
    Q / ESC : Quit
"""

import sys
import cv2
import time
import torch
import argparse
import numpy as np
from pathlib import Path
from ultralytics import YOLO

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

# ==========================================================
# SETTINGS
# ==========================================================

DEFAULT_VIDEO_PATH = "Testvideos/FireSmokeTest (1).mp4" if Path("Testvideos/FireSmokeTest (1).mp4").exists() else 0


def parse_args():
    parser = argparse.ArgumentParser(description="Fire & Smoke Detection with Two-Stage Pipeline")
    parser.add_argument("source", nargs="?", default=None, help="Video file or camera index")
    parser.add_argument("-m", "--model", default=None, help="YOLO model path (default: best.pt)")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help=f"Confidence threshold (default: {CONF_THRESHOLD})")
    parser.add_argument("--start-time", type=float, default=None, help="Seek start time in seconds")
    parser.add_argument("--end-time", type=float, default=None, help="End time in seconds")
    parser.add_argument("--enable-merge", action="store_true", help="Enable overlapping box merging pass")
    parser.add_argument("--no-darken", action="store_true", help="Disable forced darkening preprocessing")
    return parser.parse_args()


def main():
    args = parse_args()

    # Source selection
    source = args.source if args.source is not None else DEFAULT_VIDEO_PATH
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    available_models = get_available_models()
    selected_model = args.model or DEFAULT_MODEL_PATH
    if selected_model not in available_models and Path(selected_model).exists():
        available_models.insert(0, selected_model)
    elif selected_model not in available_models and available_models:
        selected_model = available_models[0]

    model_idx = available_models.index(selected_model) if selected_model in available_models else 0
    current_model_path = available_models[model_idx]

    print(f"[INFO] Available models: {available_models} (Press 'M' to switch)")
    model, target_ids, color_map, name_map = load_fire_smoke_model(current_model_path)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ==========================================================
    # 6. TIME-WINDOW SEEKING
    # ==========================================================
    # Time-window seeking pattern: jump into a specific segment using fps
    START_TIME = args.start_time  # e.g., START_TIME = 10.0 (in seconds)
    END_TIME = args.end_time      # e.g., END_TIME = 60.0 (in seconds)

    if START_TIME is not None and START_TIME > 0:
        start_frame = int(START_TIME * video_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        print(f"[INFO] Seeked to {START_TIME:.1f}s (frame #{start_frame}/{total_frames})")

    fps_counter = 0
    fps_display = 0.0
    fps_timer = time.monotonic()
    toast_msg = ""
    toast_timer = 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) if START_TIME else 0

    print(f"[INFO] Two-stage pipeline active: YOLO (conf>={args.conf}) + HSV Color Verification + Nested Box Removal.")
    print("[INFO] Press 'm' to switch model, 'q' to quit, 's' to snapshot.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Video ended or frame grab failed.")
            break

        frame_count += 1
        current_time_sec = frame_count / video_fps if video_fps > 0 else 0.0

        # Time-window seeking stop condition
        if END_TIME is not None and current_time_sec >= END_TIME:
            print(f"[INFO] Reached specified end time: {END_TIME:.1f}s.")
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
        # Standard IoU-based merge gated by same class. Keeps union box and highest conf.
        # Uncomment below or pass --enable-merge to activate:
        if args.enable_merge:
            final_boxes = merge_overlapping_boxes(final_boxes, iou_threshold=MERGE_IOU_THRESHOLD)
        # final_boxes = merge_overlapping_boxes(final_boxes, iou_threshold=0.30)

        # Draw final boxes on original frame
        for x1, y1, x2, y2, conf, cls_id in final_boxes:
            color = color_map.get(cls_id, COLOR_FIRE)
            label_name = name_map.get(cls_id, "Fire")
            label = f"{label_name} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            tag_y1 = max(0, y1 - th - 8)
            cv2.rectangle(frame, (x1, tag_y1), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # FPS calculation
        fps_counter += 1
        now = time.monotonic()
        if (now - fps_timer) >= 1.0:
            fps_display = fps_counter / (now - fps_timer)
            fps_counter = 0
            fps_timer = now

        header_text = f"FPS: {fps_display:.1f} | Model: {current_model_path} | [M] Switch | [Q] Quit"
        cv2.putText(frame, header_text, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 2, cv2.LINE_AA)

        if toast_msg and (time.monotonic() - toast_timer) < 2.0:
            h, w = frame.shape[:2]
            cv2.putText(frame, toast_msg, (w // 2 - 120, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2, cv2.LINE_AA)

        cv2.imshow("Fire & Smoke Detection (Two-Stage)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("m"), ord("M")):
            if len(available_models) > 1:
                model_idx = (model_idx + 1) % len(available_models)
                current_model_path = available_models[model_idx]
                print(f"\n[INFO] >>> Switching model to: {current_model_path}")
                model, target_ids, color_map, name_map = load_fire_smoke_model(current_model_path)
                toast_msg = f"Switched to {current_model_path}"
                toast_timer = time.monotonic()
            else:
                toast_msg = f"Only {current_model_path} available"
                toast_timer = time.monotonic()
        elif key in (ord("s"), ord("S")):
            cv2.imwrite("fire_smoke_snapshot.jpg", frame)
            print("[INFO] Saved fire_smoke_snapshot.jpg")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
