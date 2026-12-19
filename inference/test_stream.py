"""
test_stream.py — Bare RTSP stream viewer (no model)
=====================================================
Opens an RTSP stream over TCP and shows raw frames with an FPS
counter. Use this to verify the camera feed independently of YOLO.

Usage:
    python test_stream.py
    python test_stream.py "rtsp://admin:YOUR_PASSWORD@192.168.1.100:554/..."

Controls:
    q — quit
    s — save a snapshot JPEG
"""

import os
import cv2
import sys
import time
import argparse
from datetime import datetime
from urllib.parse import quote as url_quote

# ── Config ─────────────────────────────────────────────────────────
_CAM_USER = os.environ.get("CAM_USER", "admin")
_CAM_PASS = os.environ.get("CAM_PASSWORD", "")
_CAM_PASS_ENC = url_quote(_CAM_PASS, safe="")
_CAM_IP = os.environ.get("CAM_IP", "192.168.1.100")
_CAM_PORT = os.environ.get("CAM_PORT", "554")
_CAM_CHANNEL = os.environ.get("CAM_CHANNEL", "1")
_CAM_SUBTYPE = os.environ.get("CAM_SUBTYPE", "1")

DEFAULT_RTSP_URL = os.environ.get(
    "RTSP_URL",
    f"rtsp://admin:YOUR_PASSWORD@192.168.1.100:{_CAM_PORT}/cam/realmonitor?channel={_CAM_CHANNEL}&subtype={_CAM_SUBTYPE}"
)

# Force TCP transport (must be set BEFORE cv2.VideoCapture)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


def parse_args():
    parser = argparse.ArgumentParser(description="Bare RTSP Stream Tester")
    parser.add_argument("url", nargs="?", default=None, help="RTSP URL (default: from env / config)")
    return parser.parse_args()


def main():
    args = parse_args()
    rtsp_url = args.url or DEFAULT_RTSP_URL

    display_url = rtsp_url
    if "@" in display_url and "://" in display_url:
        proto, rest = display_url.split("://", 1)
        creds, host = rest.split("@", 1)
        if ":" in creds:
            u, _ = creds.split(":", 1)
            display_url = f"{proto}://{u}:******@{host}"

    print(f"[INFO] Opening stream: {display_url}")
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("[ERROR] Cannot open RTSP stream.")
        print(f"  • Check if camera is powered on and reachable at {_CAM_IP}")
        print("  • Does the stream work in VLC media player?")
        print(f"  • Check firewall / antivirus blocking port {_CAM_PORT}")
        sys.exit(1)

    print("[INFO] Stream opened.  Press 'q' to quit, 's' to save snapshot.")

    fps_counter = 0
    fps_display = 0.0
    fps_timer = time.monotonic()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed — stream may have dropped.")
            break

        # FPS counter
        fps_counter += 1
        now = time.monotonic()
        elapsed = now - fps_timer
        if elapsed >= 1.0:
            fps_display = fps_counter / elapsed
            fps_counter = 0
            fps_timer = now

        cv2.putText(
            frame, f"FPS: {fps_display:.1f}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA
        )

        cv2.imshow("RTSP Test Stream", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            snap = datetime.now().strftime("snapshot_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(snap, frame)
            print(f"[INFO] Saved → {snap}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
