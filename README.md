# Warehouse Vision Analytics

**English** | [Türkçe](README.tr.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)

Modular fixed-camera video analytics for warehouse, industrial OHS (Occupational Health & Safety), and retail environments. Combines 3-class object detection (`person`, `forklift`, `pallet_truck`), identity-preserving multi-object tracking (BoT-SORT / ByteTrack / CPU IoU), configurable Shapely polygon ROI & directed line counting, hysteresis-backed dwell time state machines, homography-aware pedestrian–equipment proximity alerts, and a NumPy/SciPy MOT evaluation & YAML ablation benchmark engine.

---

## Visual Demo

Annotated 3-class inference on `AI City MTMC_Tracking_2026` (`Camera_0002`, `YOLO11m @ 1280px`, BoT-SORT with `per_class=true`), illustrating simultaneous `person` / `forklift` / `pallet_truck` tracking, directed gate counting (`IN/OUT`), dwell timers, active safety ROI alerts, and zero-shot generalization under heavy lighting and texture shift:

| Validation Scene (`Warehouse_020 / Camera_0002`) | Unseen Domain Shift (`Warehouse_021 / Camera_0002`) |
| :---: | :---: |
| ![Warehouse_020 Camera_0002 Demo](docs/assets/demo_wh020_cam0002_violation.jpg) | ![Warehouse_021 Camera_0002 Domain Shift Demo](docs/assets/demo_wh021_cam0002_domain_shift.jpg) |
| *Standard warehouse lighting: 11 active tracks, 3 classes, dual safety ROI violations (`3.4s` & `7.4s`), counting gate.* | *Unseen dark/warm lighting & texture shift: 10 active tracks, all 3 classes and safety ROI alerts preserved.* |

---

## System Architecture

All pipeline components communicate exclusively through immutable Pydantic v2 contracts (`FramePacket`, `Detection`, `Track`, `ZoneConfig`, `ZoneEvent`, `DwellRecord`) and YAML configuration files — no camera sources, polygon coordinates, class filters, or thresholds are hardcoded.

```mermaid
flowchart LR
    A["Video / RTSP / Synthetic Source"] --> B["Detector Layer (YOLO11 / Mock)"]
    B --> C["Tracker Layer (BoT-SORT / ByteTrack / IoU)"]
    C --> D["ROI & Line Geometry (Shapely)"]
    D --> E["Dwell Time State Machine (Grace Period)"]
    C --> F["Proximity OHS Rule (Homography m / Pixel)"]
    E --> G["Event & Report Sinks (JSONL / CSV / Summary / MOT)"]
    F --> G
    C --> H["Optional Overlay & MP4 Writer (Lazy OpenCV)"]
    C --> I["MOT Evaluator (HOTA / IDF1 / MOTA / IDSW)"]
```

### Core Capabilities
- **Decoupled Detection & Tracking:** Lazy-imported Ultralytics YOLO11 detector and BoxMOT 26.x (`ByteTrack` / `BotSort` with `per_class` ID isolation and optional Re-ID) alongside a zero-GPU CPU IoU tracker and deterministic synthetic scenarios for local development.
- **Configurable Polygon ROI & Directed Counting:** Normalized `[0, 1]` or pixel-coordinate polygons (`restricted_safety`, `dwell_zone`, `counting_zone`) and directed `counting_line` gates with boundary hysteresis to suppress edge jitter.
- **Grace-Period Dwell State Machine:** Preserves active dwell timers across transient 1–2 frame occlusions or detector dropouts (`grace_period_sec`), opens fresh sessions upon true re-entry, and distinguishes `normal` exits from `end_of_stream` flushes.
- **Pedestrian–Equipment Proximity OHS Rule:** Measures ground-plane distance in meters via `calibration.json` homography matrices (falling back to scale-normalized pixel ratios when uncalibrated) with duration, grace period, and cooldown filtering (`FORKLIFT_NEAR_MISS`).
- **MOT Evaluation & YAML Ablation Engine:** Self-contained NumPy/SciPy implementation of `HOTA` (`DetA`, `AssA`, `LocA`), `IDF1`, `MOTA`, and `IDSW` (including per-class breakdowns with strict empty-GT handling) plus warmup-adjusted steady-state FPS/latency benchmarking.

---

## 3-Class Training & Mosaic-Free `1280px` Calibration

### Dataset Construction (`AI City MTMC_Tracking_2026`)
Converted to 3-class Ultralytics YOLO format (`0: person`, `1: forklift`, `2: pallet_truck`) with strict scene-level splitting to eliminate frame leakage (`frame_stride=60`, `max_frames_per_video=150`, `min_box_area_px=256.0`, `max_empty_ratio=0.05`):

| Split | Scenes | Images | Total Boxes | `person` | `forklift` | `pallet_truck` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Train** | 11 scenes (`Warehouse_000`–`007`, `017`–`019`; 89 cameras) | `13,350` | `126,267` | `83,219` | `22,974` | `20,074` |
| **Validation** | `Warehouse_020` | `450` | `3,349` | `1,753` | `849` | `747` |
| **Unseen Test** | `Warehouse_021` (strictly held-out lighting/texture shift) | — | — | — | — | — |

### Two-Stage Training & Calibration Summary (`YOLO11m`, 20.06M Params)
1. **Base Training (`configs/training/warehouse_3class.yaml`):** `YOLO11m @ 1280px`, `mosaic=0.8`, `mixup=0.05`, strong HSV/scale jitter (`hsv_h=0.10`, `hsv_s=0.70`, `hsv_v=0.60`, `scale=0.60`). Early stopping halted at epoch 46 (best epoch 21), prior to the scheduled `close_mosaic=10` phase.
2. **Mosaic-Free Calibration (`configs/training/warehouse_3class_calibration.yaml`):** Diagnostic `BoxR_curve` analysis showed `0%` cross-class confusion (`forklift` ↔ `pallet_truck`) and a `78.1%` raw `pallet_truck` detection ceiling at `1280px` suppressed by uncalibrated mosaic-only confidence scores. A 12-epoch calibration fine-tune (`mosaic=0.0`, `mixup=0.0`, `close_mosaic=0`, `scale=0.30`, `optimizer=SGD`, `lr0=0.001`, `lrf=0.05`, `warmup_epochs=1.0`, `patience=0`) sharpened full-frame localization and unlocked `1280px` MOT recall. Exported to both PyTorch (`best.pt`) and ONNX (`best.onnx`, `imgsz=1280`, `opset=17`, `simplify=True`).

| Class (`Warehouse_020` Val) | Pre-Calib P / R | Post-Calib P / R | Pre-Calib mAP50 / mAP50-95 | Post-Calib mAP50 / mAP50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **All** | `0.926` / `0.757` | **`0.956`** / `0.754` | `0.820` / `0.594` | `0.797` / **`0.599`** |
| `person` | `0.929` / `0.871` | **`0.952`** / **`0.872`** | `0.910` / `0.757` | `0.910` / **`0.767`** |
| `forklift` | `0.953` / `0.835` | **`0.969`** / `0.821` | `0.886` / `0.638` | `0.880` / **`0.645`** |
| `pallet_truck` | `0.898` / `0.564` | **`0.947`** / **`0.568`** | `0.663` / `0.387` | `0.601` / `0.384` |

---

## Multi-Camera MOT Benchmark Results

Evaluated headless across 24 runs (`Warehouse_020` validation + unseen `Warehouse_021` lighting/texture shift, `Camera_0000`–`Camera_0002`, 300 frames/camera, `warmup_frames=5`, BoT-SORT with Re-ID off, `track_buffer=45`, `per_class=true`, NVIDIA CUDA GPU):

### Deployment Profiles (`conf=0.15`, `track_high_thresh=0.25`, `new_track_thresh=0.30`)

| Profile | Resolution | 6-Cam Macro HOTA | `WH_020` Mean HOTA | `WH_021` (Unseen) Mean HOTA | 6-Cam IDF1 | 6-Cam MOTA | Steady FPS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Accuracy (Default)** | `1280px` | **`0.6901`** | `0.7224` | **`0.6579`** | **`0.7594`** | **`0.7436`** | `~13.5 FPS` |
| **Real-Time** | `960px` | `0.6809` | **`0.7249`** | `0.6369` | `0.7644` | `0.7417` | **`~22.8 FPS`** |

### Per-Camera Comparison (`1280px` Pre- vs Post-Calibration & `960px` Post-Calibration)

Calibration improved **`1280px` HOTA on 6 out of 6 cameras** across both validation and unseen domain-shift scenes:

| Scene / Camera | `1280px` Pre-Calib HOTA | `1280px` Post-Calib HOTA | Δ HOTA | `1280px` Post IDF1 | `1280px` Post MOTA | `960px` Post HOTA | `960px` Steady FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `WH_020 / Camera_0000` | `0.6788` | **`0.7057`** | `+0.0269` | `0.8076` | `0.7241` | `0.6690` | `23.49` |
| `WH_020 / Camera_0001` | `0.7590` | **`0.7613`** | `+0.0023` | `0.7585` | `0.9350` | **`0.8259`** *(0 IDSW)* | `23.30` |
| `WH_020 / Camera_0002` | `0.6660` | **`0.7001`** | `+0.0341` | `0.8053` | `0.7220` | `0.6798` | `21.24` |
| `WH_021 / Camera_0000` | `0.6202` | **`0.6372`** | `+0.0170` | `0.7443` | `0.6693` | `0.6215` | `23.35` |
| `WH_021 / Camera_0001` | `0.7276` | **`0.7279`** | `+0.0003` | `0.7522` | `0.8977` | `0.7197` | `23.78` |
| `WH_021 / Camera_0002` | `0.5930` | **`0.6085`** | `+0.0155` | `0.6883` | `0.5132` | `0.5696` | `21.91` |
| **6-Camera Macro Mean** | `0.6741` | **`0.6901`** | **`+0.0160`** | **`0.7594`** | **`0.7436`** | `0.6809` | **`22.85`** |

### Notable Per-Class Calibration Gains (`1280px`)
- **`WH_020 / Camera_0002` `pallet_truck` (`1,495` GT):** HOTA `0.5458` → **`0.6181`** (`+7.23`), IDF1 `0.6151` → **`0.7237`** (`+10.86`), Recall `0.4441` → **`0.5686`** (`+12.45`), Precision `0.9953`, `0` IDSW.
- **`WH_021 / Camera_0002` `pallet_truck` (Unseen):** HOTA `0.5356` → **`0.5547`** (`+1.91`), Recall `0.5258` → **`0.5458`**, Precision `0.9189`, `0` IDSW.
- **`WH_020 / Camera_0000` `forklift` (`300` GT):** HOTA `0.4446` → **`0.5857`** (`+14.11`), IDF1 `0.4444` → **`0.7351`** (`+29.07`).
- **`WH_020 / Camera_0002` `forklift` (`1,132` GT):** HOTA `0.7544` → **`0.7686`**, Recall `0.8631` → **`0.8966`**, IDF1 **`0.9056`**.
- **`WH_020 / Camera_0002` `person` (`1,744` GT):** HOTA `0.6897` → **`0.7142`**, Recall `0.7339` → **`0.7706`**, Precision `0.9868`.

---

## Repository Structure

```text
├── configs/
│   ├── default_warehouse.yaml                # Standard warehouse ROI + dwell + gate config
│   ├── safety_factory.yaml                   # Factory hazard zone OHS config
│   ├── retail_dwell.yaml                     # Retail shelf/queue dwell analytics config
│   ├── synthetic_demo.yaml                   # Zero-GPU synthetic smoke-test config
│   ├── warehouse_020_3class.yaml             # 3-class calibrated inference + proximity OHS
│   ├── warehouse_026_3class.yaml             # 3-class inference config for Warehouse_026
│   ├── benchmarks/                           # YAML ablation & multi-camera sweep definitions
│   └── training/                             # 3-class training & mosaic-free calibration configs
├── docs/assets/                              # Annotated demo visuals
├── notebooks/
│   ├── colab_runner.ipynb                    # Thin Colab GPU inference & benchmark runner
│   └── colab_train.ipynb                     # Thin Colab GPU dataset caching & training runner
├── src/
│   ├── cli/                                  # Compatibility `python -m src.cli.*` entrypoints
│   └── warehouse_vision/
│       ├── analytics/                        # Dwell state machine, counting, proximity OHS, engine
│       ├── config/                           # YAML loader with env-var expansion & validation
│       ├── contracts/                        # Immutable Pydantic v2 data models
│       ├── detectors/                        # Base interface, YOLO11 adapter, mock detector
│       ├── evaluation/                       # AI City / MOT GT loader, HOTA/IDF1/MOTA, benchmark
│       ├── geometry/                         # Shapely polygon ROI & directed line geometry
│       ├── io/                               # Video/RTSP/synthetic frame source & MP4 writer
│       ├── pipeline/                         # End-to-end PipelineRunner & runtime overrides
│       ├── presentation/                     # Lazy-OpenCV overlay renderer
│       ├── reporting/                        # JSONL/CSV/MOT/summary.json sinks & steady latency
│       ├── synthetic/                        # Deterministic CPU test scenarios
│       ├── trackers/                         # Base interface, CPU IoU tracker, BoxMOT 26 adapter
│       └── training/                         # AI City -> YOLO builder, downloader, finetune, logs
└── tests/                                    # 105 CPU-runnable unit & integration tests
```

---

## Installation & Quickstart

### 1. Local CPU Environment (Development, Testing & Synthetic Pipeline)
Requires Python `3.11+`:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

Run an end-to-end GPU-free synthetic verification (detection → IoU tracking → polygon ROI violation → grace-period dwell → JSONL/CSV/summary artifacts):

```bash
warehouse-vision validate-config --config configs/synthetic_demo.yaml
warehouse-vision synthetic-check --config configs/synthetic_demo.yaml
```

### 2. GPU Environment (Ultralytics YOLO11 + BoxMOT 26.x)
The `[vision]` optional extra intentionally omits `torch`/`torchvision` pins so pre-installed CUDA PyTorch stacks (e.g., Google Colab or CUDA containers) are never overwritten:

```bash
pip install --upgrade-strategy only-if-needed -e ".[vision]"
```

---

## CLI Reference

Every command is available via `warehouse-vision <command>` (or `python -m warehouse_vision.cli <command>`):

```bash
# Run inference on a video or RTSP stream with optional GT evaluation and annotated MP4 rendering
warehouse-vision run \
  --config configs/warehouse_020_3class.yaml \
  --source data/MTMC_Tracking_2026/val/Warehouse_020/videos/Camera_0002.mp4 \
  --camera-id Camera_0002 \
  --ground-truth data/MTMC_Tracking_2026/val/Warehouse_020/ground_truth.json \
  --device cuda \
  --render-video \
  --out outputs/wh020_cam0002

# Evaluate saved MOTChallenge predictions against AI City JSON or MOTChallenge TXT ground truth
warehouse-vision evaluate \
  --ground-truth data/MTMC_Tracking_2026/val/Warehouse_020/ground_truth.json \
  --pred-path outputs/wh020_cam0002/tracks_mot.txt \
  --camera-id Camera_0002 \
  --out outputs/wh020_cam0002/metrics.json

# Run a headless multi-camera YAML ablation/benchmark sweep
warehouse-vision benchmark \
  --sweep-config configs/benchmarks/warehouse_3class_eval.yaml \
  --data-root data/aicity \
  --device cuda \
  --max-frames 300 \
  --out outputs/benchmarks/warehouse_3class_eval

# Build the 3-class YOLO dataset from AI City scenes
warehouse-vision prepare-dataset \
  --config configs/training/warehouse_3class.yaml \
  --raw-root /content/raw_aicity \
  --out /content/datasets/warehouse_3class

# Run base training or mosaic-free 1280px calibration (supports --resume & --checkpoint-sync-dir)
warehouse-vision train \
  --config configs/training/warehouse_3class_calibration.yaml \
  --dataset-yaml /content/datasets/warehouse_3class/dataset.yaml \
  --device 0 \
  --export-onnx \
  --out outputs/training/calib
```

### Colab GPU Workflows
- **`notebooks/colab_runner.ipynb`:** Remote GPU inference, annotated video rendering, and Section 7 multi-camera benchmark sweeps (`warehouse_3class_eval.yaml` / `warehouse_ablation.yaml`).
- **`notebooks/colab_train.ipynb`:** Crash-resilient dataset caching (`.tar` on Drive), selective 89-camera staging, per-epoch atomic checkpoint synchronization, `--resume` recovery, and selectable `calibration_1280_nomosaic` / `full_1280` training profiles.

---

## Testing & Quality Gates

All 105 unit and integration tests run locally on CPU without requiring GPU drivers, PyTorch, or external video files:

```bash
ruff check .
ruff format --check .
pytest -v
```

---

## Known Limitations & Engineering Scope

- **Sim-to-Real Domain Gap:** Model weights were trained exclusively on synthetic `AI City MTMC_Tracking_2026` warehouse sequences. Deploying on live CCTV cameras (motion blur, real IR/night lighting, varied forklift makes) requires domain-adaptation fine-tuning on a small labeled sample (300–500 frames) from the target facility.
- **Distant Low-Profile Equipment & Heavy Occlusion:** `pallet_truck` recall sits around `55–57%` at `95–99%` precision due to low-profile floor forks far down racking aisles, and heavily occluded far-aisle forklifts under unseen lighting (`Warehouse_021 / Camera_0000`) remain recall-limited (`34%`).
- **Batch / CLI Runtime Scope:** This release focuses on the core analytics engine, training/calibration pipeline, and reproducible evaluation framework. An ONNXRuntime/TensorRT inference adapter, 24/7 RTSP watchdog service, SQLite/Webhook alerting backend, and interactive browser ROI editor are natural next steps for full facility deployment.

---

## License

Released under the [MIT License](LICENSE).
