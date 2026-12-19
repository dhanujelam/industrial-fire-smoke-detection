"""
video_detect.py — Two-Stage Fire & Smoke Detection on Video Files / Directory
=============================================================================
Full Feature Pipeline:
  1. Two-stage detection (Permissive YOLO CNN + Classical HSV color verification)
  2. Same-class-only nested box removal (overlap > 70% of smaller box)
  3. Same-class-only box merging (IoU > 30%, iterative merge loop — commented/optional)
  4. Pre-processing: forced darkening (V channel scaled by 0.5)
  5. Dual-threshold gating (CONF_THRESHOLD = 0.15 + strict HSV pixel ratio checks)
  6. Time-window seeking (START_TIME / END_TIME frame jumping)

Usage:
    python video_detect.py                            (uses default 'Testvideos' directory & best.pt)
    python video_detect.py --model best2.pt           (uses best2.pt model)
    python video_detect.py "path/to/video.mp4" --start-time 10.0 --end-time 30.0

Controls during playback:
    M               : Switch model (best.pt <-> best2.pt)
    N / Right Arrow : Next video
    P / Left Arrow  : Previous video
    R               : Restart current video
    SPACE           : Pause / Resume playback
    S               : Save snapshot image
    Q / ESC         : Quit application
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

# Ensure stdout/stderr handles Unicode characters (e.g. foreign video titles) safely on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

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

# Supported video file extensions
VIDEO_EXTENSIONS = (
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"
)

# Default folder relative to script or working directory
DEFAULT_VIDEO_DIR = "Testvideos"


def draw_hud(frame, current_idx, total_videos, filename, fps_display, is_paused,
             fire_count, smoke_count, current_model_name, toast_msg=""):
    """Draw modern HUD overlay with active model, counters and controls."""
    h, w = frame.shape[:2]

    # Top header bar (sleek dark semi-transparent)
    header_h = 42
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, header_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    status_str = "[PAUSED]" if is_paused else "[PLAYING]"
    status_color = (0, 180, 255) if is_paused else (0, 255, 120)

    # OpenCV putText only supports basic ASCII characters; replace non-ascii for HUD safety
    hud_filename = filename.encode("ascii", "replace").decode("ascii")
    header_left = f"Video [{current_idx + 1}/{total_videos}]: {hud_filename}  |  Model: {current_model_name}"
    cv2.putText(frame, header_left, (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)

    # Detection status badge in center
    det_badge = []
    if fire_count > 0:
        det_badge.append(f"FIRE: {fire_count}")
    if smoke_count > 0:
        det_badge.append(f"SMOKE: {smoke_count}")

    if det_badge:
        alert_text = " | ".join(det_badge)
        alert_bg = COLOR_FIRE if fire_count > 0 else (120, 120, 120)
        (atw, ath), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        mid_x = (w - atw) // 2
        cv2.rectangle(frame, (mid_x - 10, 6), (mid_x + atw + 10, 36), alert_bg, -1)
        cv2.putText(frame, alert_text, (mid_x, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    header_right = f"{status_str}  FPS: {fps_display:.1f}"
    (rw, _), _ = cv2.getTextSize(header_right, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.putText(frame, header_right, (w - rw - 12, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 1, cv2.LINE_AA)

    # Toast notification overlay if active
    if toast_msg:
        (tw, _), _ = cv2.getTextSize(toast_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (w // 2 - tw // 2 - 16, 50), (w // 2 + tw // 2 + 16, 88), (0, 140, 255), -1)
        cv2.putText(frame, toast_msg, (w // 2 - tw // 2, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    # Bottom control bar
    footer_h = 30
    cv2.rectangle(frame, (0, h - footer_h), (w, h), (15, 15, 15), -1)
    controls_text = "Controls: [M] Switch Model  |  [N]ext Video  |  [P]rev Video  |  [R]estart  |  [SPACE] Pause  |  [S] Save  |  [Q] Quit"
    cv2.putText(frame, controls_text, (12, h - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 190, 190), 1, cv2.LINE_AA)


def get_video_playlist(arg_path=None):
    """Discover video files from input path or default directory."""
    if arg_path is None:
        target = Path.cwd() / DEFAULT_VIDEO_DIR
        if not target.exists():
            target = Path(__file__).parent / DEFAULT_VIDEO_DIR
    else:
        target = Path(arg_path)

    video_files = []
    initial_idx = 0

    if target.is_dir():
        video_files = sorted([
            f for f in target.iterdir()
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        ])
    elif target.is_file():
        if target.suffix.lower() in VIDEO_EXTENSIONS:
            video_files = [target]
            initial_idx = 0
        else:
            print(f"[ERROR] File is not a supported video format: {target}")
            sys.exit(1)
    else:
        print(f"[ERROR] Specified video path does not exist: {target}")
        sys.exit(1)

    return video_files, initial_idx


def parse_args():
    parser = argparse.ArgumentParser(description="Two-Stage YOLO Fire & Smoke Video Detection")
    parser.add_argument("path", nargs="?", default=None, help="Path to video file or folder")
    parser.add_argument("-m", "--model", default=None, help="YOLO model path (default: best.pt)")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help=f"Confidence threshold (default: {CONF_THRESHOLD})")
    parser.add_argument("--start-time", type=float, default=None, help="Start time in seconds")
    parser.add_argument("--end-time", type=float, default=None, help="End time in seconds")
    parser.add_argument("--enable-merge", action="store_true", help="Enable overlapping box merging pass")
    parser.add_argument("--no-darken", action="store_true", help="Disable forced darkening preprocessing")
    return parser.parse_args()


def main():
    args = parse_args()

    available_models = get_available_models()
    selected_model = args.model or DEFAULT_MODEL_PATH
    if selected_model not in available_models and Path(selected_model).exists():
        available_models.insert(0, selected_model)
    elif selected_model not in available_models and available_models:
        selected_model = available_models[0]

    model_idx = available_models.index(selected_model) if selected_model in available_models else 0
    current_model_path = available_models[model_idx]

    video_files, current_idx = get_video_playlist(args.path)

    if not video_files:
        print("[ERROR] No video files found in target location.")
        sys.exit(1)

    print(f"[INFO] Found {len(video_files)} video file(s):")
    for idx, vf in enumerate(video_files):
        prefix = "->" if idx == current_idx else "  "
        print(f"  {prefix} [{idx + 1}/{len(video_files)}] {vf.name}")

    print(f"[INFO] Available models: {available_models} (Press 'M' during playback to toggle)")
    model, target_class_ids, color_map, name_map = load_fire_smoke_model(current_model_path)

    quit_app = False
    toast_msg = ""
    toast_timer = 0.0

    while not quit_app:
        video_path = video_files[current_idx]
        total_videos = len(video_files)
        print(f"\n[INFO] --------------------------------------------------")
        print(f"[INFO] Playing video [{current_idx + 1}/{total_videos}]: {video_path.name} (Model: {current_model_path})")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video file: {video_path}")
            current_idx = (current_idx + 1) % total_videos
            time.sleep(1)
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Resolution: {width}x{height} @ {video_fps:.1f} FPS, total frames: {total_frames}")

        # ==========================================================
        # 6. TIME-WINDOW SEEKING
        # ==========================================================
        # Time-window seeking: jump into specific segment using fps
        START_TIME = args.start_time  # e.g., START_TIME = 10.0 (in seconds)
        END_TIME = args.end_time      # e.g., END_TIME = 60.0 (in seconds)

        if START_TIME is not None and START_TIME > 0:
            start_frame = int(START_TIME * video_fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            print(f"[INFO] Seeked to {START_TIME:.1f}s (frame #{start_frame}/{total_frames})")

        fps_counter = 0
        fps_display = 0.0
        fps_timer = time.monotonic()
        frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) if START_TIME else 0
        is_paused = False
        fire_count = 0
        smoke_count = 0

        while True:
            if not is_paused:
                ret, frame = cap.read()
                if not ret:
                    print(f"[INFO] Finished video: {video_path.name} ({frame_num} frames processed).")
                    current_idx = (current_idx + 1) % total_videos
                    break
                frame_num += 1

                current_time_sec = frame_num / video_fps if video_fps > 0 else 0.0
                if END_TIME is not None and current_time_sec >= END_TIME:
                    print(f"[INFO] Reached end time {END_TIME:.1f}s for video {video_path.name}.")
                    current_idx = (current_idx + 1) % total_videos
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

                fire_count = 0
                smoke_count = 0
                for x1, y1, x2, y2, conf, cls_id in final_boxes:
                    label_name = name_map.get(cls_id, "Fire")
                    color = color_map.get(cls_id, COLOR_FIRE)
                    if label_name == "Fire":
                        fire_count += 1
                    elif label_name == "Smoke":
                        smoke_count += 1

                    # Draw outer box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{label_name} {conf:.2f}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                    tag_y1 = max(0, y1 - th - 8)
                    tag_y2 = y1
                    cv2.rectangle(frame, (x1, tag_y1), (x1 + tw + 8, tag_y2), color, -1)
                    cv2.putText(
                        frame, label, (x1 + 4, tag_y2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
                    )

                    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(f"[{stamp}] [{video_path.name}] [{current_model_path}] {label_name.upper()} {conf:.2f} bbox=({x1},{y1},{x2},{y2})")

                # FPS calculation
                fps_counter += 1
                now = time.monotonic()
                if (now - fps_timer) >= 1.0:
                    fps_display = fps_counter / (now - fps_timer)
                    fps_counter = 0
                    fps_timer = now

            # Check toast timeout
            active_toast = toast_msg if (time.monotonic() - toast_timer) < 2.0 else ""

            # Draw UI overlay
            draw_hud(frame, current_idx, total_videos, video_path.name, fps_display, is_paused,
                     fire_count, smoke_count, current_model_path, active_toast)
            cv2.imshow("Two-Stage Fire & Smoke Video Detection", frame)

            # Wait key handling
            wait_time = 0 if is_paused else 1
            key = cv2.waitKey(wait_time) & 0xFF

            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                print("[INFO] User requested quit.")
                quit_app = True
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

            elif key in (ord("n"), ord("N")):  # Next video
                print("[INFO] User requested NEXT video.")
                current_idx = (current_idx + 1) % total_videos
                break

            elif key in (ord("p"), ord("P")):  # Previous video
                print("[INFO] User requested PREVIOUS video.")
                current_idx = (current_idx - 1) % total_videos
                break

            elif key in (ord("r"), ord("R")):  # Restart video
                print("[INFO] User requested RESTART current video.")
                if START_TIME is not None and START_TIME > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(START_TIME * video_fps))
                    frame_num = int(START_TIME * video_fps)
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_num = 0
                is_paused = False

            elif key == ord(" "):  # Space to pause/resume
                is_paused = not is_paused
                status_str = "PAUSED" if is_paused else "RESUMED"
                print(f"[INFO] Video {status_str}.")

            elif key in (ord("s"), ord("S")):  # Save snapshot
                snap_name = f"snapshot_{video_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(snap_name, frame)
                print(f"[INFO] Saved snapshot → {snap_name}")

        cap.release()

    cv2.destroyAllWindows()
    print("[INFO] Application closed.")


if __name__ == "__main__":
    main()
