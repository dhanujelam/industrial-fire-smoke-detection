"""
diagnose_model.py — Debug and Diagnose Two-Stage Fire & Smoke Pipeline
======================================================================
Usage:
    python diagnose_model.py                         (captures from webcam, tests all models)
    python diagnose_model.py path/to/image_or_video  (tests on specific image/video)
    python diagnose_model.py -m best.pt "Testvideos/Onlinetest.mp4"

Runs inference across Fire & Smoke classes, prints both Stage 1 (YOLO proposals)
and Stage 2 (Classical CV HSV color ratios + Nested Box Removal) breakdown.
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


def diagnose_frame(model, frame, frame_name="frame", conf_threshold=0.01, darken=True):
    target_ids, color_map, name_map = get_fire_smoke_classes(model)

    print("=" * 75)
    print(f"  DIAGNOSING [{frame_name}] — TWO-STAGE PIPELINE BREAKDOWN")
    print(f"  Model conf_thresh: {conf_threshold} | Darkening: {darken}")
    print("=" * 75)

    # 4. Preprocessing: forced darkening
    if darken:
        infer_frame, hsv_frame = apply_forced_darkening(frame, factor=DARKEN_FACTOR)
    else:
        infer_frame = frame
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Stage 1: Permissive inference
    with torch.inference_mode():
        results = model.predict(
            infer_frame,
            conf=conf_threshold,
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

    print(f"\n[STAGE 1: YOLO PROPOSALS] Found {len(candidate_boxes)} candidate boxes:")
    print(f"  {'Class':<8} {'Conf':<8} {'BBox (x1,y1,x2,y2)':<24} {'HSV Ratio':<12} {'Req Ratio':<12} {'Color Pass?'}")
    print("  " + "-" * 72)

    color_verified_boxes = []
    annotated = frame.copy()

    for box in candidate_boxes:
        cls_id = box[5]
        conf = box[4]
        x1, y1, x2, y2 = box[:4]
        label_name = name_map.get(cls_id, "Unknown")
        is_valid, ratio = verify_color_roi(hsv_frame, box, label_name)

        req_ratio = FIRE_MIN_RATIO if "fire" in label_name.lower() else (SMOKE_MIN_RATIO if "smoke" in label_name.lower() else 0.0)
        pass_str = "PASS [OK]" if is_valid else "REJECTED [FP]"
        bbox_str = f"({x1},{y1},{x2},{y2})"

        print(f"  {label_name:<8} {conf:<8.4f} {bbox_str:<24} {ratio:<12.5f} {req_ratio:<12.4f} {pass_str}")

        if is_valid and conf >= CONF_THRESHOLD:
            color_verified_boxes.append(box)

    print(f"\n[STAGE 2: HSV COLOR VERIFICATION] Passed: {len(color_verified_boxes)} / {len(candidate_boxes)} (conf >= {CONF_THRESHOLD})")

    # Nested box removal pass
    final_boxes = remove_nested_boxes(color_verified_boxes, overlap_threshold=NESTED_OVERLAP_THRESHOLD)
    nested_removed = len(color_verified_boxes) - len(final_boxes)
    print(f"[NESTED BOX SUPPRESSION] Overlap > {NESTED_OVERLAP_THRESHOLD*100:.0f}%: Removed {nested_removed} redundant nested boxes.")
    print(f"[FINAL ACCEPTED DETECTIONS] Total: {len(final_boxes)}")

    for x1, y1, x2, y2, conf, cls_id in final_boxes:
        label_name = name_map.get(cls_id, "Fire")
        color = color_map.get(cls_id, COLOR_FIRE)
        label = f"{label_name} {conf:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        tag_y1 = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, tag_y1), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated, label, (x1 + 4, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )

    out_file = f"debug_annotated_{Path(frame_name).stem}.jpg"
    cv2.imwrite(out_file, annotated)
    print(f"  Saved annotated diagnosis image → {out_file}\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Fire & Smoke Model & Pipeline Diagnosis")
    parser.add_argument("source", nargs="?", default=None, help="Image or video file path (default: webcam capture)")
    parser.add_argument("-m", "--model", default=None, help="Specific model to test (e.g. best.pt or best2.pt)")
    parser.add_argument("--conf", type=float, default=0.01, help="Permissive confidence for diagnosis (default: 0.01)")
    parser.add_argument("--no-darken", action="store_true", help="Disable forced darkening")
    return parser.parse_args()


def main():
    args = parse_args()

    available = get_available_models()
    if args.model:
        models_to_test = [args.model]
    else:
        models_to_test = available

    if not models_to_test:
        print("[ERROR] No valid model found.")
        sys.exit(1)

    input_path = args.source

    # Load test frame
    if input_path is not None:
        p = Path(input_path)
        if not p.exists():
            print(f"[ERROR] Specified path does not exist: {input_path}")
            sys.exit(1)

        # Check if video or image
        if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
            cap = cv2.VideoCapture(str(p))
            for _ in range(25):
                cap.grab()
            ret, frame = cap.retrieve()
            cap.release()
            if not ret:
                print(f"[ERROR] Could not read frame from video {input_path}")
                sys.exit(1)
        else:
            frame = cv2.imread(str(p))
            if frame is None:
                print(f"[ERROR] Could not load image {input_path}")
                sys.exit(1)
        frame_name = p.name
    else:
        print("[INFO] Opening webcam for diagnostic capture...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam.")
            sys.exit(1)
        for _ in range(30):
            cap.read()
        ret, frame = cap.read()
        cap.release()
        if not ret:
            print("[ERROR] Failed to capture frame from webcam.")
            sys.exit(1)
        frame_name = "webcam_capture"

    # Run diagnostics
    for mpath in models_to_test:
        print(f"\n[INFO] Initializing model {mpath}...")
        model, _, _, _ = load_fire_smoke_model(mpath)
        diagnose_frame(
            model,
            frame,
            f"{Path(mpath).stem}_{frame_name}",
            conf_threshold=args.conf,
            darken=not args.no_darken
        )


if __name__ == "__main__":
    main()
