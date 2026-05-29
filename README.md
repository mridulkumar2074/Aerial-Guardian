# Aerial Guardian — Drone Person Detection & Tracking

A lightweight, real-time pipeline for detecting and tracking pedestrians from a moving drone, built on YOLOv8n + a custom ByteTrack implementation with ego-motion compensation.

---

## Quick Start

```bash
# 1. Clone / download this repo
# 2. Install dependencies (CPU-only PyTorch is sufficient)
pip install -r requirements.txt

# 3. Run on one sequence (weights downloaded automatically on first run)
python run.py --seq uav0000086_00000_v --dataset ../VisDrone2019-MOT-val

# 4. Run on all validation sequences
python run.py --all --dataset ../VisDrone2019-MOT-val

# 5. Quick smoke test (first 100 frames only)
python run.py --seq uav0000086_00000_v --dataset ../VisDrone2019-MOT-val --max_frames 100
```

Output videos are written to `outputs/<sequence_name>_tracked.mp4`.

---

## Project Structure

```
aerial_guardian/
├── kalman_filter.py   # Constant-velocity Kalman filter (pure numpy)
├── ego_motion.py      # ORB + RANSAC ego-motion estimator
├── tracker.py         # ByteTrack with ego-motion compensation hook
├── detector.py        # YOLOv8n + SAHI tiled inference
├── visualizer.py      # Bounding boxes, IDs, trajectory tails
├── pipeline.py        # Orchestrates detection + tracking + video I/O
├── run.py             # CLI entry point
└── requirements.txt
```

---

## Key CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | `../VisDrone2019-MOT-val` | Path to dataset root |
| `--seq` | first seq | Single sequence name |
| `--all` | off | Process all 7 val sequences |
| `--max_frames` | None | Limit frames (for testing) |
| `--conf` | 0.25 | Detection confidence threshold |
| `--tile` | 640 | SAHI tile size (px) |
| `--no_ego` | off | Disable ego-motion compensation |
| `--no_full` | off | Skip full-frame inference pass |
| `--device` | cpu | `cpu` or `cuda:0` |
| `--model` | yolov8n.pt | YOLO weights file |

---

## Architecture & Engineering Decisions

### 1. Detector: YOLOv8n with SAHI Sliced Inference

**Base model: YOLOv8n**

YOLOv8n (nano) was chosen for the following reasons:
- **Weight size: ~6 MB** — well within the 300 MB budget, leaving room for the OS/runtime
- Trained on COCO which includes `person` (class 0) with abundant examples
- Single-pass inference at ~8 FPS CPU / 80+ FPS on Jetson Nano TRT
- The architecture uses a CSP-style backbone with SPPF (Spatial Pyramid Pooling Fast) and a decoupled head, giving a good balance of receptive field and resolution preservation

**How we understand YOLOv8n internally:**
- *Backbone*: C2f blocks (Cross-Stage Partial with 2 bottlenecks) replace the older C3 blocks. Each stage halves spatial resolution and doubles channels. The final SPPF layer pools at 5×5 with three cascaded max-pools, capturing multi-scale context without extra parameters.
- *Neck*: PANet (Path Aggregation Network) with two FPN-style up-sampling paths, so both fine-grained (stride 8) and coarse (stride 32) feature maps feed the detection head.
- *Head*: Decoupled anchor-free head with separate regression (DFL — Distribution Focal Loss) and classification branches. This is more accurate than coupled YOLO heads for small objects because classification and localisation no longer share the same feature map.

**Why small objects are hard (and how SAHI fixes it):**

VisDrone pedestrians often occupy 10–40 px in a 1344×756 frame. When the full frame is resized to 640×640 for inference, these pedestrians shrink to 4–20 px — below the receptive field of the smallest anchor level (stride 8 = 8×8 px grid cells). Many go completely undetected.

SAHI (Sliced Aided Hyper Inference) tiles the frame into overlapping 640×640 crops and runs the detector on each. A pedestrian that occupies 20 px in the full frame occupies ~50 px in a crop at 3× zoom — well within YOLOv8n's detection range.

```
Tile layout for 1344×756, tile=640, overlap=20%:
  stride = 512 px
  X tiles: [0, 512, 704]   →  [0–640, 512–1152, 704–1344]   (3 tiles)
  Y tiles: [0, 116]        →  [0–640,  116–756]             (2 tiles)
  = 6 tiles + 1 full-frame pass = 7 inference calls/frame
```

Cross-tile duplicate detections are removed with greedy NMS (IoU threshold 0.45).

**Additional small-object tuning:**
- Per-tile confidence threshold lowered to 0.25 (vs default 0.5) — small objects produce weaker scores
- Full-frame pass at native aspect ratio provides global context for crowd scenes
- CLAHE pre-processing in ego_motion.py sharpens ORB keypoints; the same contrast enhancement is applied implicitly by the tiling (each crop has better local contrast)

---

### 2. Tracker: ByteTrack with Ego-Motion Compensation

**ByteTrack algorithm (our implementation):**

ByteTrack (Zhang et al., ECCV 2022) extends conventional trackers by exploiting *low-confidence* detections that would normally be discarded:

```
Frame t detections D → split by confidence:
  D_high  (conf ≥ 0.45)
  D_low   (0.10 ≤ conf < 0.45)

Active tracks (Confirmed + Tentative):
  Stage 1: match D_high  ← Hungarian on IoU cost
  Stage 2: match D_low   ← Hungarian on IoU cost  (unmatched active tracks)

Lost tracks (recently unmatched):
  Stage 3: match remaining D_high ← recover re-appearing objects

Unmatched D_high → new tentative tracks
Tracks not matched for > max_age frames → removed
Tentative tracks with ≥ min_hits matches → Confirmed
```

This two-stage approach is key for drone footage where partial occlusions by tree canopies, other pedestrians, or motion blur produce intermittently low-confidence detections.

**Kalman Filter (constant-velocity model):**

State: `[cx, cy, w, h, vx, vy, vw, vh]` — box centre, size, and their velocities.

Noise is *scale-adaptive*: `σ_position = w / 20`, `σ_velocity = w / 160`. This ensures that a 10 px pedestrian gets the same relative uncertainty as a 40 px one, preventing large objects from dominating the association step.

**Ego-motion compensation (our key drone-specific addition):**

A moving drone camera shifts every object's apparent position between frames, even if the object itself is stationary. Without compensation, the Kalman prediction for frame *t* points to where the object was in frame *t-1*, not where it appears in frame *t*. This causes IoU to drop to near zero for all tracks simultaneously after a sharp pan/tilt, leading to mass ID switches.

**Our fix:**

```
1. EgoMotionEstimator extracts ORB keypoints in frame t-1
2. Matches them to frame t via Brute-Force Hamming matcher + Lowe ratio test
3. Estimates 3×3 homography H (RANSAC, reprojection threshold 4 px)
4. Before IoU association:
     predicted_centre_t = H @ predicted_centre_{t-1}
   i.e., each track's Kalman prediction is warped into the coordinate
   system of the current frame before computing IoU with detections
```

CLAHE is applied to each frame before ORB detection to improve keypoint stability on low-contrast aerial textures (rooftops, grass, roads).

Degenerate homographies (scale change > 3×, fewer than 8 matches) fall back to identity — the system degrades gracefully with no crashes.

**ID-switching mitigation summary:**

| Cause | Solution |
|-------|----------|
| Camera pan/tilt | Homography warp of Kalman predictions |
| Partial occlusion | ByteTrack stage-2 low-conf matching |
| Detection gaps | max_age=30 (2 s at 15 FPS) lost-track buffer |
| Crowd overlap | min_hits=3 before confirming new ID |

---

### 3. Optimization & FPS

**Hardware tested:** Intel Core i5 (no GPU), Windows 11

| Component | Time/frame |
|-----------|-----------|
| Ego-motion (ORB 500 pts) | ~8 ms |
| SAHI detection (7 tiles) | ~650 ms |
| ByteTrack association | ~2 ms |
| Drawing + video write | ~5 ms |
| **Total** | **~665 ms → ~1.5 FPS** |

This is for CPU-only. The bottleneck is the 7 YOLO inference calls per frame.

**Speed / accuracy trade-offs:**

To run faster on CPU: `--no_full --tile 416` (4 tiles, smaller network input) → ~2.5 FPS

With CUDA GPU: single YOLO call drops from ~90 ms to ~10 ms → 15–25 FPS total.

---

### 4. Edge Deployment — NVIDIA Jetson

**Jetson Nano (4 GB):**

1. **Export to TensorRT:**
   ```bash
   yolo export model=yolov8n.pt format=engine device=0 half=True
   ```
   YOLOv8n-TRT (FP16) runs at ~80 FPS for a single 640×640 tile on Jetson Nano.

2. **With 6 SAHI tiles:** ~80/6 ≈ 13 FPS pipeline — real-time for drone telemetry.

3. **Further optimisations:**
   - INT8 quantisation via TRT calibration dataset → ~100 FPS single tile
   - Reduce SAHI overlap from 20% → 10% (saves ~1 tile call with minimal recall drop)
   - Switch ORB to FAST+BRIEF (OpenCV built-in, runs natively on Jetson CPU)
   - Use CUDA streams to overlap tile inference with host post-processing

4. **Model size on disk:** YOLOv8n = 6 MB, TRT engine = ~12 MB — easily fits flash storage.

5. **DeepStream integration:** NVIDIA DeepStream SDK provides a GStreamer-based pipeline that can run YOLOv8 + tracker natively on Jetson with hardware video decoding, reducing CPU load further.

**Jetson Orin (recommended for production):**
- Single-tile: ~250 FPS FP16
- 6-tile SAHI: ~40 FPS
- Supports DLA (Deep Learning Accelerator) for offloading backbone inference

---

## Output

Each output video shows:
- **Coloured bounding box** around each detected person
- **Track ID label** (unique across the sequence)
- **Trajectory tail** (last 40 frames, fading with time)
- **HUD** — live person count, FPS, frame number

---

## Limitations & Future Work

- Fine-tuning YOLOv8n on VisDrone pedestrian crops would substantially improve recall for very small objects (< 15 px)
- A lightweight ReID embedding (e.g., OSNet-0.25, 1.2 MB) added to ByteTrack's second stage would further reduce ID switches in crossing scenarios
- Optical-flow–based velocity initialisation for new tracks would improve the first few frames after occlusion recovery
