# Aerial Guardian — Drone Person Detection & Tracking

A lightweight pipeline that detects and tracks **people** from a moving drone camera in real-time.  
Built with **YOLOv8n + SAHI tiled inference** for detection and a custom **ByteTrack** tracker with **ego-motion compensation** for stable IDs.

---

## Output Samples

> Coloured boxes = tracked persons | Label = unique Track ID | Coloured lines = movement trail (last 40 frames)

### Scene 1 — Sports Court (dense crowd, ~32 persons)
![Tracking on sports court frame 81](assets/seq1_frame80.jpg)

### Scene 2 — Sports Court (later in sequence, ~42 persons tracked)
![Tracking on sports court frame 281](assets/seq1_frame280.jpg)

### Scene 3 — Street Intersection (persons + cyclists with trajectory tails)
![Tracking on street intersection with trajectory tails](assets/seq7_frame150.jpg)

### Scene 4 — Urban Crossroads (mixed traffic scene)
![Tracking on urban crossroads](assets/seq3_frame80.jpg)

---

## Quick Start

**Step 1 — Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 2 — Run on a single sequence**
```bash
python run.py --seq uav0000086_00000_v --dataset ../VisDrone2019-MOT-val
```
> The YOLOv8n weights (6 MB) download automatically on the first run.

**Step 3 — Run on all 7 validation sequences**
```bash
python run.py --all --dataset ../VisDrone2019-MOT-val
```

**Quick test (first 100 frames only)**
```bash
python run.py --seq uav0000086_00000_v --dataset ../VisDrone2019-MOT-val --max_frames 100
```

Output videos are saved to `outputs/<sequence_name>_tracked.mp4`

---

## Performance

| Sequence | Scene | FPS (CPU) | Avg Persons Tracked |
|---|---|---|---|
| uav0000086_00000_v | Sports court | 2.65 | 33 |
| uav0000117_02622_v | Mixed outdoor | 0.95 | 19 |
| uav0000137_00458_v | Urban street | 1.02 | 44 |
| uav0000182_00000_v | Road | 3.19 | 3 |
| uav0000305_00000_v | Sparse scene | 2.69 | 0.3 |
| uav0000339_00001_v | Intersection | 2.30 | 11 |
| **Average** | | **~1.9 FPS** | |

**Hardware tested:** Intel Core i5 CPU — no GPU  
**Model weight size:** 6 MB (YOLOv8n) — well within the 300 MB limit

---

## Project Files

```
aerial_guardian/
├── run.py             ← Start here — CLI to run the pipeline
├── pipeline.py        ← Connects detector + tracker + video writer
├── detector.py        ← YOLOv8n with SAHI tiled inference
├── tracker.py         ← ByteTrack with ego-motion compensation
├── kalman_filter.py   ← Kalman filter for smooth trajectory prediction
├── ego_motion.py      ← Camera motion estimator (ORB + RANSAC)
├── visualizer.py      ← Draws boxes, IDs, trajectory tails
├── evaluate.py        ← Optional: compute precision/recall vs. GT
└── requirements.txt
```

---

## CLI Options

| Flag | Default | What it does |
|---|---|---|
| `--dataset` | `../VisDrone2019-MOT-val` | Path to the dataset folder |
| `--seq` | first sequence | Name of the sequence to process |
| `--all` | off | Process all sequences |
| `--max_frames` | all | Limit number of frames (useful for testing) |
| `--conf` | 0.25 | Detection confidence threshold |
| `--tile` | 640 | Tile size for SAHI slicing (px) |
| `--no_ego` | off | Disable camera-motion compensation |
| `--device` | cpu | Use `cuda:0` if a GPU is available |

---

---

# Summary Report

## 1. Architecture Choice & Small Object Detection

### Why YOLOv8n?

I chose **YOLOv8n** (nano variant) as the base detector because:
- It weighs only **6 MB** — fits easily on any edge device
- It is fast: ~8 FPS per tile on a CPU, 80+ FPS on Jetson Nano with TensorRT
- It is pretrained on COCO which includes the `person` class with tens of thousands of examples
- The architecture uses a **decoupled detection head** (separate branches for classification and bounding box regression), which is more accurate for small objects than earlier YOLO versions that shared these branches

**How YOLOv8n works internally (simplified):**
```
Input image (640×640)
       ↓
CSP Backbone — extracts features at 3 scales (stride 8, 16, 32)
       ↓
PANet Neck — combines coarse + fine features (up-sampling + down-sampling paths)
       ↓
Decoupled Head — outputs: class probability + bounding box per grid cell
```
The smallest feature map stride is 8px, meaning the network can theoretically detect objects as small as 8×8 pixels. But in practice, detection quality drops for objects smaller than ~20px.

### The Small Object Problem in Drone Footage

VisDrone frames are **1344×756 pixels**. When we resize the full frame to 640×640 for the network, a pedestrian that is 30px tall in the original becomes only **~12px** — far too small to detect reliably.

### Our Solution: SAHI Sliced Inference

Instead of feeding the full frame, we **tile** it into overlapping 640×640 crops and run the detector on each tile independently.

```
Full frame: 1344 × 756
     ↓  slice into tiles (640×640, 20% overlap)

  [0–640]   [512–1152]   [704–1344]     ← 3 tiles across
  [0–640]   [116–756]                   ← 2 tiles down
  = 6 tiles + 1 full-frame pass = 7 inference calls per frame
```

**Effect:** A pedestrian that is 15px in the full frame appears as **~40px in the crop** — well within the network's reliable detection range. This is the single biggest improvement for drone-specific scenarios.

After collecting detections from all tiles, we convert bounding boxes back to full-frame coordinates and apply **Non-Maximum Suppression (NMS)** to remove duplicates from overlapping regions.

Additional tuning:
- **Confidence threshold lowered to 0.25** (default 0.5 is too strict — small objects have inherently weaker network responses)
- **CLAHE contrast enhancement** before feature extraction — improves detection on low-contrast aerial textures

---

## 2. Addressing ID Switching from Drone Ego-Motion & Occlusions

### Why ID switches happen

A moving drone camera shifts the **entire scene** between frames. Without any correction, the Kalman filter predicts a person will stay roughly where they were in the previous frame — but the camera has panned/tilted, so the person now appears somewhere completely different. The IoU between the prediction and the actual detection drops to near zero, causing the tracker to create a **new ID** instead of matching the old one.

### Our Fix: Homography-Based Ego-Motion Compensation

Before matching detections to existing tracks, we estimate **how much the camera moved** and correct all predictions accordingly.

**Step-by-step:**

```
1. Extract ORB keypoints from frame t-1  (~500 points on static scene elements)
2. Match to ORB keypoints in frame t  (Brute-Force + Lowe's ratio test)
3. Estimate 3×3 homography H via RANSAC  (rejects moving objects as outliers)
4. For every tracked person:
       predicted_position_in_t = H × predicted_position_from_kalman
5. Now compute IoU between corrected predictions and new detections
```

This works because static background features (roads, buildings, court lines) dominate the keypoint matches, giving a clean estimate of camera motion. Moving persons are naturally rejected as RANSAC outliers.

**Fallback:** If fewer than 8 matches are found (camera too fast or textureless scene), H defaults to the identity matrix — the system keeps working, just without compensation for that frame.

### ByteTrack Two-Stage Matching

Even with ego-motion compensation, some detections are **low-confidence** (partially occluded, blurred, near frame edge). Standard trackers discard detections below a threshold, causing ID deaths.

**ByteTrack's key idea:** Use low-confidence detections in a *second* matching pass, specifically for tracks that just failed the first pass:

```
Stage 1: Match high-confidence detections (≥0.45) ← covers clear visible persons
Stage 2: Match low-confidence detections (≥0.10)  ← recovers occluded/blurred ones
Stage 3: Recover lost tracks with remaining detections  ← after re-appearance
```

### Additional ID-Switch Prevention

| Problem | Our Solution |
|---|---|
| Camera pan/tilt | Homography warp of all Kalman predictions |
| Partial occlusion | ByteTrack stage-2 low-confidence matching |
| Person disappears for several frames | `max_age=30` — keep the track "alive" for 2 seconds before removing |
| False new IDs from noisy detections | `min_hits=3` — require 3 detections before confirming a new ID |

---

## 3. Adapting to Edge Hardware (NVIDIA Jetson)

### Step 1 — Export to TensorRT (biggest speedup)

```bash
# On the Jetson, convert the PyTorch model to a TensorRT engine
yolo export model=yolov8n.pt format=engine device=0 half=True
```

| Hardware | Mode | Single-tile FPS | With 6 SAHI tiles |
|---|---|---|---|
| Intel i5 CPU | PyTorch FP32 | ~8 | ~1.9 |
| Jetson Nano (4GB) | TRT FP16 | ~80 | ~13 |
| Jetson Orin | TRT FP16 | ~250 | ~40 |

### Step 2 — Reduce SAHI overhead

On Jetson Nano, 6 tiles at 13 FPS is usable but tight. Options:
- Reduce overlap from 20% → 10% (saves ~1 tile call, minimal recall drop)
- Use 4 tiles instead of 6 for lower-altitude sequences where objects are larger
- Use INT8 quantisation (needs ~500 calibration images, gives ~2× extra speedup)

```bash
yolo export model=yolov8n.pt format=engine device=0 int8=True data=calib_images/
```

### Step 3 — Ego-Motion on Jetson

ORB feature matching (our ego-motion module) runs fully on the CPU and takes only ~33ms per frame. On Jetson Nano, the ARM CPU is slightly slower, but ORB is extremely lightweight. No changes needed.

For even lower CPU usage, switch to optical flow using the Jetson's hardware video processor:
```python
# Replace ORB matching with Lucas-Kanade sparse optical flow
# (built into OpenCV, runs ~5ms on Jetson with CUDA)
```

### Step 4 — NVIDIA DeepStream (production deployment)

For a production drone system, use NVIDIA's **DeepStream SDK** which provides:
- Hardware-accelerated video decoding (no CPU cost for reading frames)
- GStreamer pipeline with YOLO plugin running natively
- Multi-stream support (track several camera feeds simultaneously)

### Complete Jetson Setup Commands

```bash
# 1. Flash Jetson with JetPack (includes CUDA, TensorRT, OpenCV)
# 2. Install ultralytics
pip install ultralytics

# 3. Export model
yolo export model=yolov8n.pt format=engine device=0 half=True

# 4. Run pipeline with TRT engine
python run.py --seq uav0000086_00000_v \
              --dataset ../VisDrone2019-MOT-val \
              --model yolov8n.engine \
              --device cuda:0
```

### Why This Stays Lightweight

- **Model size:** YOLOv8n = 6 MB (TRT FP16 engine ≈ 12 MB)
- **No ReID network:** ByteTrack uses IoU matching only — no heavy embedding model needed
- **Kalman filter:** Pure numpy, runs in <1ms per frame
- **Total footprint:** Under 50 MB including runtime
