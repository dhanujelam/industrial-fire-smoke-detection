# Industrial AI Fire & Smoke Hazard Detection System

![Internship](https://img.shields.io/badge/WG_Tech_Solutions-FIRESENSE-10B981)
![Model](https://img.shields.io/badge/Model-YOLOv11%20%2B%20HSV%20Stage%202-red)
![mAP50](https://img.shields.io/badge/mAP%4050-71.7%25-brightgreen)
![Precision](https://img.shields.io/badge/Precision-74.5%25-blue)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Real-time **two-stage fire and smoke detection system (`FIRESENSE`)** developed during my **AI/ML Internship at WG Tech Solutions Pvt. Ltd (Jun 2026 – Aug 2026)** — supporting industrial RTSP IP cameras, live USB webcams, and video playlists, combined with classical HSV color verification, geometric suppression, and a **reference multi-modal edge sensor-fusion module** (vision + ambient temperature, targeting **sub-100 ms** alert latency on Raspberry Pi + Axelera M.2).

> **Internship Scope (`FIRESENSE`):** Contributed to dataset curation & fine-tuning across **15,000+ labelled samples**, edge deployment planning (MobileNet-V2 + temperature sensor fusion), and real-time monitoring dashboards for industrial safety.

---

## Verified Model Performance (`models/Model_Evaluation_Metrics.json`)

| Metric | Value | Details |
|---|---|---|
| **Model** | YOLOv11 Fire & Smoke Detector | `models/yolov11_fire_smoke_best.pt` (5.3 MB) |
| **Input Size** | `640 × 640` | Classes: `0: fire`, `1: smoke` |
| **Precision** | **74.5%** | Low false-alarm rate |
| **Recall** | **63.3%** | Dynamic plume capture |
| **mAP@50** | **71.7%** | |
| **mAP@50–95** | **54.2%** | |

> Dataset provenance and licensing metadata are documented in [`docs/Dataset_Licensing_Inventory.xlsx`](docs/Dataset_Licensing_Inventory.xlsx). Multi-GB raw dataset archives are intentionally excluded from Git.

---

## Two-Stage "Trust but Verify" Pipeline

```mermaid
flowchart TD
    A["Input Frame (RTSP / Webcam / Video)"] --> B["Pre-processing: Forced Darkening<br/>(V channel × 0.5)"]
    B --> C["Stage 1: Permissive YOLOv11 Proposal<br/>(CONF_THRESHOLD = 0.15)"]
    C --> D["Stage 2: ROI HSV Verification"]
    D -->|Fire: H 5–35, S≥120, V≥120| E["Verified Hazard Boxes"]
    D -->|Smoke: S≤80, V≥40, ratio≥0.30| E
    D -->|Fails color check| X["Suppress False Positive"]
    E --> F["Same-Class Nested Removal (>70%)<br/>& Optional Box Merge (IoU > 30%)"]
    F --> G["Debounced Alert + Snapshot Logging"]
```

---

## Repository Structure

| Path | Description |
|---|---|
| `inference/rtsp_detect_v1.py`, `rtsp_detect_v2.py` | Live RTSP IP camera detectors (threaded grabber, debounce, snapshots) |
| `inference/webcam_detect_v1.py`, `webcam_detect_v2.py` | Real-time webcam / USB camera detectors |
| `inference/video_detect.py`, `firetestprog.py` | Video playlist & time-window seeking hazard detectors |
| `inference/detection_utils.py` | Reusable two-stage HSV verification & same-class box operators |
| `inference/diagnose_model.py`, `model_report.py`, `test_stream.py` | Stage 1 vs Stage 2 diagnostics, reporting, and RTSP latency checks |
| `inference/test_pipeline.py` | Unit tests for darkening, HSV gating, and box merging |
| `models/yolov11_fire_smoke_best.pt` | Trained YOLOv11 weights (`640×640`) |
| `models/Model_Evaluation_Metrics.json` | Recorded evaluation metrics |
| `docs/Dataset_Licensing_Inventory.xlsx` | Dataset sources & licensing inventory |
| `edge_fusion_reference/` | **Reference extension:** `sensor_fusion.py` (camera + ambient temp `dT/dt` fusion), `train_mobilenetv2.py` (ONNX export template), and `axelera_rpi_deployment.md` (Raspberry Pi + Axelera Metis M.2 guide) |

---

## Quick Start

```bash
pip install -r requirements.txt

# Run RTSP monitor (pass credentials via environment variables or CLI)
export RTSP_USER=admin
export RTSP_PASS=your_password
export RTSP_IP=192.168.1.100
python inference/rtsp_detect_v2.py

# Run webcam detector
python inference/webcam_detect_v2.py

# Test the reference camera + temperature sensor-fusion engine
python edge_fusion_reference/sensor_fusion.py
```

---

## Related Tooling

- [`yolo-dataset-splitter`](https://github.com/dhanujelam/yolo-dataset-splitter) — Splits 120,000+ fire/smoke images cleanly into multi-annotator batches.

## License

MIT License — see [LICENSE](LICENSE).
