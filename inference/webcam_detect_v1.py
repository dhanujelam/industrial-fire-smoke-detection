"""
webcam_detect.py — Live Fire & Smoke detection using laptop / USB webcam
========================================================================
Uses YOLO model filtered exclusively for Fire and Smoke detection.

Usage:
    python webcam_detect.py                       (default webcam, best.pt)
    python webcam_detect.py 0 -m best2.pt         (webcam 0, best2.pt)
    python webcam_detect.py --model best2.pt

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

# ── Config ─────────────────────────────────────────────────────────
DEFAULT_MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.28
IOU_THRESHOLD = 0.45
IMGSZ = 640

COLOR_FIRE = (0, 30, 255)       # Vibrant Flame Red (BGR)
COLOR_SMOKE = (180, 180, 180)   # Smoke Silver/Grey (BGR)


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
    from ultralytics import YOLO
    print(f"[INFO] Loading model: {model_path} …")
    model = YOLO(model_path)
    target_ids, color_map, name_map = get_fire_smoke_classes(model)
    print(f"[INFO] Target Classes: {name_map}")
    return model, target_ids, color_map, name_map


def draw_detections(frame, results, color_map, name_map):
    """Draw bounding boxes + labels on the frame for Fire and Smoke."""
    fire_count = 0
    smoke_count = 0

    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            continue

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if cls_id not in name_map:
                continue

            label_name = name_map[cls_id]
            if label_name == "Fire":
                fire_count += 1
            elif label_name == "Smoke":
                smoke_count += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            color = color_map.get(cls_id, COLOR_FIRE)
            label = f"{label_name} {conf:.2f}"

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label tag
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            tag_y1 = max(0, y1 - th - 8)
            tag_y2 = y1
            cv2.rectangle(frame, (x1, tag_y1), (x1 + tw + 6, tag_y2), color, -1)
            cv2.putText(
                frame, label, (x1 + 3, tag_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
            )

            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] {label_name.upper()} {conf:.2f} bbox=({x1},{y1},{x2},{y2})")

    return fire_count, smoke_count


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
    parser = argparse.ArgumentParser(description="YOLO Fire & Smoke Webcam Detection")
    parser.add_argument("camera", nargs="?", default=0, help="Camera index or stream URL (default: 0)")
    parser.add_argument("-m", "--model", default=None, help="YOLO model path (default: best.pt)")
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

    print("[INFO] Fire & Smoke Detection running. Press 'm' to switch model, 'q' to quit, 's' to save snapshot.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed.")
            break

        # Run inference strictly on Fire and Smoke classes
        with torch.inference_mode():
            results = model.predict(
                frame,
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                imgsz=IMGSZ,
                classes=target_class_ids,
                verbose=False
            )

        fire_count, smoke_count = draw_detections(frame, results, color_map, name_map)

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
        cv2.imshow("YOLO Fire & Smoke Detection (Webcam)", frame)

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
