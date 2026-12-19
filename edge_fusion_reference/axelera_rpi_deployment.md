# Edge Deployment Blueprint — Raspberry Pi + Axelera M.2 Accelerator

> **Note:** The verified trained model in [`../models/`](../models/) is **YOLOv11 Fire & Smoke (`yolov11_fire_smoke_best.pt`)** evaluated at **74.5% precision, 63.3% recall, 71.7% mAP50, and 54.2% mAP50-95**. This document outlines the reference edge-hardware architecture for deploying multi-modal hazard detection on Raspberry Pi + Axelera Metis M.2.

## Architecture

```text
2MP–8MP Industrial Camera (RTSP / CSI) ──► Edge Inference (MobileNet-V2 / YOLO ONNX on Axelera M.2)
                                                       │
                                                       ▼
Ambient Temp Sensor (DHT22 / DS18B20 / I2C) ──► HazardSensorFusion (sensor_fusion.py)
                                                       │
                                                       ▼
                                         Debounced Alert (Relay / Siren / API / Log)
```

## Integration Steps

1. Export the trained classifier/detector to ONNX (`train_mobilenetv2.py --export-onnx` or Ultralytics `yolo export format=onnx`).
2. Compile the ONNX artifact with the **Axelera Voyager SDK** on an x86 host targeting the Metis M.2 AIPU, using INT8 calibration images sampled from your factory lighting conditions.
3. Run the inference service on **Raspberry Pi 5** (M.2 HAT / PCIe Gen 3 adapter) reading:
   - RTSP/CSI frames via the threaded reader pattern from `../inference/rtsp_detect_v2.py`
   - Ambient temperature via I2C/1-Wire every 1–2 seconds
4. Pass both signals into `HazardSensorFusion.update(...)` so isolated glare/steam spikes (high visual score, cool ambient air) do not trigger sirens.
