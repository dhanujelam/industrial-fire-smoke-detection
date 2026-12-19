"""
rtsp_detect.py — Live RTSP + YOLO Fire & Smoke Detection
=========================================================
Reads an IP camera stream via RTSP (e.g. Dahua / Hikvision / Generic RTSP),
runs YOLO model optimized specifically for Fire & Smoke detection,
and displays annotated frames with real-time alert overlay and debounced logging.

Usage:
    python rtsp_detect.py                         (uses best.pt)
    python rtsp_detect.py --model best2.pt        (uses best2.pt)
    python rtsp_detect.py -m best.pt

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
import threading
import logging
import numpy as np
from pathlib import Path
from datetime import datetime
from logging.handlers import RotatingFileHandler
from urllib.parse import quote as url_quote

# ──────────────────────────────────────────────────────────────────────
# CONFIG — all tunables in one place
# ──────────────────────────────────────────────────────────────────────

# RTSP camera configuration — prefer environment variables or CLI arguments
_CAM_USER = os.environ.get("CAM_USER", "admin")
_CAM_PASS = os.environ.get("CAM_PASSWORD", "")
_CAM_PASS_ENC = url_quote(_CAM_PASS, safe="")
_CAM_IP = os.environ.get("CAM_IP", "192.168.1.100")
_CAM_PORT = os.environ.get("CAM_PORT", "554")
_CAM_CHANNEL = os.environ.get("CAM_CHANNEL", "1")
_CAM_SUBTYPE = os.environ.get("CAM_SUBTYPE", "1")  # 1 = Sub-stream (faster), 0 = Main-stream

# Full RTSP URL from environment or constructed from parameters
DEFAULT_RTSP_URL = os.environ.get(
    "RTSP_URL",
    f"rtsp://admin:YOUR_PASSWORD@192.168.1.100:{_CAM_PORT}/cam/realmonitor?channel={_CAM_CHANNEL}&subtype={_CAM_SUBTYPE}"
)

DEFAULT_MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.28                 # minimum detection confidence
IOU_THRESHOLD = 0.45                  # NMS IoU threshold
IMGSZ = 640                           # inference resolution

ALERT_COOLDOWN_SECONDS = 3.0          # debounce: suppress repeated logs for same class
SHOW_WINDOW = True                    # set False for headless / SSH usage
SAVE_ALERTS = True                    # save annotated snapshot on first detection per event
ALERTS_DIR = "alerts"                 # folder for snapshot JPEGs

RECONNECT_BASE_DELAY = 1.0            # initial reconnect wait (seconds)
RECONNECT_MAX_DELAY = 15.0            # cap for exponential backoff
FRAME_TIMEOUT = 5.0                   # seconds with no new frame → reconnect

# Colors for Fire and Smoke (BGR)
COLOR_FIRE = (0, 30, 255)             # Vibrant Flame Red
COLOR_SMOKE = (180, 180, 180)         # Smoke Silver/Grey

# ──────────────────────────────────────────────────────────────────────
# LOGGING SETUP — console + rotating file
# ──────────────────────────────────────────────────────────────────────

log = logging.getLogger("rtsp_detect")
log.setLevel(logging.INFO)

_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setFormatter(logging.Formatter("%(message)s"))
log.addHandler(_console_handler)

_file_handler = RotatingFileHandler(
    "detections.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
)
_file_handler.setFormatter(logging.Formatter("%(message)s"))
log.addHandler(_file_handler)


# ──────────────────────────────────────────────────────────────────────
# THREADED FRAME GRABBER
# ──────────────────────────────────────────────────────────────────────

class RTSPGrabber:
    """
    Continuously grabs RTSP frames in a daemon thread and keeps ONLY the
    latest frame in a 1-slot buffer. The main loop calls .read() which
    returns the most recent frame instantly — no queue buildup, no lag.
    """

    def __init__(self, url: str):
        self.url = url
        self._cap = None
        self._frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._last_frame_time = time.monotonic()

    def start(self) -> bool:
        """Open the stream and start the grabber thread. Returns True on success."""
        self.stop()

        # Force TCP transport for RTSP stability
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

        self._cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self._cap.isOpened():
            return False

        self._running = True
        self._last_frame_time = time.monotonic()
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()
        return True

    def read(self):
        """Return the latest frame (or None if unavailable)."""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def is_alive(self) -> bool:
        """True if the grabber thread is running AND frames are recent."""
        if not self._running:
            return False
        return (time.monotonic() - self._last_frame_time) < FRAME_TIMEOUT

    def stop(self):
        """Signal the thread to stop and release the capture."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._frame = None

    def _grab_loop(self):
        while self._running:
            ok = self._cap.grab()
            if not ok:
                break
            ok, frame = self._cap.retrieve()
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
                self._last_frame_time = time.monotonic()
        self._running = False


# ──────────────────────────────────────────────────────────────────────
# DETECTION HELPERS & MODEL LOADER
# ──────────────────────────────────────────────────────────────────────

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


class DetectionDebouncer:
    """
    Suppresses repeated log / alert output for the same class within
    ALERT_COOLDOWN_SECONDS. A class is logged again if:
      • cooldown has elapsed, OR
      • the class disappeared for at least one cycle and came back.
    """

    def __init__(self, cooldown: float = ALERT_COOLDOWN_SECONDS):
        self.cooldown = cooldown
        self._last_logged: dict[str, float] = {}   # label_name → timestamp
        self._prev_classes: set[str] = set()       # classes seen in previous frame

    def should_log(self, label_name: str, now: float) -> bool:
        last = self._last_logged.get(label_name, 0.0)
        was_absent = label_name not in self._prev_classes
        if (now - last) >= self.cooldown or was_absent:
            self._last_logged[label_name] = now
            return True
        return False

    def update_seen(self, seen_labels: set[str]):
        """Call at the end of each frame with the set of class labels detected."""
        self._prev_classes = seen_labels


def draw_detections(frame, results, color_map, name_map):
    """
    Draw bounding boxes + labels on the frame for Fire and Smoke only.
    Returns: (detections_list, fire_count, smoke_count)
    """
    detections = []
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

            # Label badge
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            tag_y1 = max(0, y1 - th - 8)
            tag_y2 = y1
            cv2.rectangle(frame, (x1, tag_y1), (x1 + tw + 6, tag_y2), color, -1)
            cv2.putText(
                frame, label, (x1 + 3, tag_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
            )

            detections.append((label_name, conf, x1, y1, x2, y2))

    return detections, fire_count, smoke_count


def draw_hud(frame, fps_display, fire_count, smoke_count, current_model_name, toast_msg=""):
    """Draw top monitoring HUD bar, active hazard alerts and model info."""
    h, w = frame.shape[:2]

    # Top banner background
    cv2.rectangle(frame, (0, 0), (w, 38), (18, 18, 18), -1)

    # Status, FPS & Active Model
    left_hud = f"LIVE RTSP  |  FPS: {fps_display:.1f}  |  Model: {current_model_name}"
    cv2.putText(frame, left_hud, (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 120), 1, cv2.LINE_AA)

    # Alert condition
    if fire_count > 0 or smoke_count > 0:
        alert_parts = []
        if fire_count > 0:
            alert_parts.append(f"FIRE ALERT ({fire_count})")
        if smoke_count > 0:
            alert_parts.append(f"SMOKE ({smoke_count})")
        alert_text = " | ".join(alert_parts)
        alert_color = COLOR_FIRE if fire_count > 0 else (120, 120, 120)

        (tw, _), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        mid_x = (w - tw) // 2
        cv2.rectangle(frame, (mid_x - 12, 4), (mid_x + tw + 12, 34), alert_color, -1)
        cv2.putText(frame, alert_text, (mid_x, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "STATUS: NORMAL", (w // 2 - 60, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 120), 1, cv2.LINE_AA)

    # Time overlay + controls
    time_str = datetime.now().strftime("%H:%M:%S") + " | [M] Switch | [Q] Quit"
    (tw, _), _ = cv2.getTextSize(time_str, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.putText(frame, time_str, (w - tw - 12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

    # Toast notification overlay if active
    if toast_msg:
        (tw, _), _ = cv2.getTextSize(toast_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (w // 2 - tw // 2 - 16, 48), (w // 2 + tw // 2 + 16, 86), (0, 140, 255), -1)
        cv2.putText(frame, toast_msg, (w // 2 - tw // 2, 74),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="YOLO Fire & Smoke RTSP Detection")
    parser.add_argument("url", nargs="?", default=None, help="RTSP Stream URL (default: from env / config)")
    parser.add_argument("-m", "--model", default=None, help="YOLO model path (default: best.pt)")
    return parser.parse_args()


def main():
    args = parse_args()

    rtsp_url = args.url or DEFAULT_RTSP_URL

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

    # Prepare alerts folder
    if SAVE_ALERTS:
        Path(ALERTS_DIR).mkdir(exist_ok=True)

    # Connect to stream
    grabber = RTSPGrabber(rtsp_url)
    debouncer = DetectionDebouncer()
    reconnect_delay = RECONNECT_BASE_DELAY

    def connect():
        nonlocal reconnect_delay
        while True:
            # Mask password in console output if present
            display_url = rtsp_url
            if "@" in display_url and "://" in display_url:
                proto, rest = display_url.split("://", 1)
                creds, host = rest.split("@", 1)
                if ":" in creds:
                    u, _ = creds.split(":", 1)
                    display_url = f"{proto}://{u}:******@{host}"
            print(f"[INFO] Connecting to RTSP stream ({display_url}) …")
            if grabber.start():
                print("[INFO] Stream connected.")
                reconnect_delay = RECONNECT_BASE_DELAY
                return
            print(f"[WARN] Connection failed. Retrying in {reconnect_delay:.0f}s …")
            time.sleep(reconnect_delay)
            reconnect_delay = min(reconnect_delay * 2, RECONNECT_MAX_DELAY)

    connect()

    fps_counter = 0
    fps_display = 0.0
    fps_timer = time.monotonic()
    toast_msg = ""
    toast_timer = 0.0

    print("[INFO] Fire & Smoke Detection loop running. Press 'm' to switch model, 'q' to quit, 's' to save snapshot.")

    try:
        while True:
            # Check stream health
            if not grabber.is_alive():
                print("[WARN] Stream stalled — reconnecting …")
                grabber.stop()
                connect()

            # Grab latest frame
            frame = grabber.read()
            if frame is None:
                time.sleep(0.005)
                continue

            # Run inference strictly for Fire and Smoke
            with torch.inference_mode():
                results = model.predict(
                    frame,
                    conf=CONF_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    imgsz=IMGSZ,
                    classes=target_class_ids,
                    verbose=False,
                )

            # Draw + collect detections
            detections, fire_count, smoke_count = draw_detections(
                frame, results, color_map, name_map
            )

            # Debounced logging + alert snapshots
            now_ts = time.time()
            now_mono = time.monotonic()
            seen_labels = set()

            for label_name, conf, x1, y1, x2, y2 in detections:
                seen_labels.add(label_name)
                if debouncer.should_log(label_name, now_mono):
                    stamp = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S")
                    msg = f"[{stamp}] [ALERT] [{current_model_path}] {label_name.upper()} {conf:.2f} bbox=({x1},{y1},{x2},{y2})"
                    log.info(msg)

                    # Save alert snapshot
                    if SAVE_ALERTS:
                        fname = (
                            datetime.fromtimestamp(now_ts).strftime("%Y%m%d_%H%M%S")
                            + f"_{label_name.lower()}.jpg"
                        )
                        fpath = Path(ALERTS_DIR) / fname
                        cv2.imwrite(str(fpath), frame)

            debouncer.update_seen(seen_labels)

            # FPS calculation
            fps_counter += 1
            elapsed = now_mono - fps_timer
            if elapsed >= 1.0:
                fps_display = fps_counter / elapsed
                fps_counter = 0
                fps_timer = now_mono

            # Check toast timeout
            active_toast = toast_msg if (time.monotonic() - toast_timer) < 2.0 else ""

            # Display
            if SHOW_WINDOW:
                draw_hud(frame, fps_display, fire_count, smoke_count, current_model_path, active_toast)
                cv2.imshow("YOLO Fire & Smoke RTSP Monitor", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("[INFO] Quit requested.")
                    break
                elif key in (ord("m"), ord("M")):  # Switch model
                    if len(available_models) > 1:
                        model_idx = (model_idx + 1) % len(available_models)
                        current_model_path = available_models[model_idx]
                        print(f"\n[INFO] >>> Switching RTSP model to: {current_model_path}")
                        model, target_class_ids, color_map, name_map = load_fire_smoke_model(current_model_path)
                        toast_msg = f"Switched to {current_model_path}"
                        toast_timer = time.monotonic()
                    else:
                        toast_msg = f"Only {current_model_path} available"
                        toast_timer = time.monotonic()
                elif key in (ord("s"), ord("S")):
                    snap_name = datetime.now().strftime("snapshot_%Y%m%d_%H%M%S.jpg")
                    cv2.imwrite(snap_name, frame)
                    print(f"[INFO] Snapshot saved → {snap_name}")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        grabber.stop()
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete.")


if __name__ == "__main__":
    main()
