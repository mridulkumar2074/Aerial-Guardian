"""
Main pipeline orchestrating detection + tracking + visualisation.

Frame flow
----------
  frame_t
    → EgoMotionEstimator  → H_t  (prev→curr homography)
    → SAHIDetector        → raw detections  [cx,cy,w,h,conf]
    → ByteTracker(H_t)    → confirmed Track objects
    → draw_tracks         → annotated frame
    → VideoWriter         → output.mp4
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import cv2
import numpy as np

# Allow running from this directory without installing
sys.path.insert(0, str(Path(__file__).parent))

from detector    import SAHIDetector
from tracker     import ByteTracker
from ego_motion  import EgoMotionEstimator
from visualizer  import draw_tracks


class Pipeline:
    def __init__(
        self,
        # Detector
        model_path:   str   = "yolov8n.pt",
        conf_thresh:  float = 0.25,
        tile_size:    int   = 640,
        overlap:      float = 0.20,
        full_pass:    bool  = True,
        # Tracker
        high_thresh:  float = 0.45,
        low_thresh:   float = 0.10,
        iou_thresh:   float = 0.30,
        max_age:      int   = 30,
        min_hits:     int   = 3,
        # Ego-motion
        use_ego:      bool  = True,
        n_orb:        int   = 500,
        # Visualisation
        tail_len:     int   = 40,
        device:       str   = "cpu",
    ):
        self.detector = SAHIDetector(
            model_path=model_path,
            tile_size=tile_size,
            overlap=overlap,
            conf_thresh=conf_thresh,
            full_pass=full_pass,
            device=device,
        )
        self.tracker = ByteTracker(
            high_thresh=high_thresh,
            low_thresh=low_thresh,
            iou_thresh=iou_thresh,
            max_age=max_age,
            min_hits=min_hits,
        )
        self.ego = EgoMotionEstimator(n_features=n_orb) if use_ego else None
        self.tail_len = tail_len

    # ------------------------------------------------------------------
    def run_sequence(
        self,
        seq_dir:    str | Path,
        output_path: str | Path,
        max_frames:  int | None = None,
        fps_out:     float = 15.0,
    ) -> dict:
        """
        Process all frames in seq_dir (sorted .jpg/.png) and write a video.

        Returns a dict with timing and detection statistics.
        """
        seq_dir = Path(seq_dir)
        frames  = sorted(seq_dir.glob("*.jpg")) + sorted(seq_dir.glob("*.png"))
        frames  = sorted(set(frames))
        if max_frames:
            frames = frames[:max_frames]

        if not frames:
            raise FileNotFoundError(f"No images found in {seq_dir}")

        # Set up video writer from first frame
        sample = cv2.imread(str(frames[0]))
        H_frame, W_frame = sample.shape[:2]
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps_out, (W_frame, H_frame))

        # ── Main loop ───────────────────────────────────────────────────
        t_det, t_track, t_ego, t_draw = 0., 0., 0., 0.
        total_dets, total_tracks = 0, 0

        self.tracker.reset()
        if self.ego:
            self.ego.reset()

        fps_window = []   # rolling FPS for display

        for fi, fpath in enumerate(frames):
            t_frame_start = time.perf_counter()

            frame = cv2.imread(str(fpath))
            if frame is None:
                continue

            # ── Ego-motion ──────────────────────────────────────────────
            t0 = time.perf_counter()
            H = self.ego.update(frame) if self.ego else None
            t_ego += time.perf_counter() - t0

            # ── Detection ───────────────────────────────────────────────
            t0 = time.perf_counter()
            dets = self.detector.detect(frame)
            t_det += time.perf_counter() - t0
            total_dets += len(dets)

            # ── Tracking ────────────────────────────────────────────────
            t0 = time.perf_counter()
            active = self.tracker.update(dets, H)
            t_track += time.perf_counter() - t0
            total_tracks += len(active)

            # ── Draw ────────────────────────────────────────────────────
            t0 = time.perf_counter()
            elapsed = time.perf_counter() - t_frame_start
            fps_window.append(1.0 / max(elapsed, 1e-6))
            if len(fps_window) > 30:
                fps_window.pop(0)
            fps_display = float(np.mean(fps_window))

            annotated = draw_tracks(
                frame, active,
                tail_len=self.tail_len,
                fps=fps_display,
                frame_idx=fi + 1,
            )
            t_draw += time.perf_counter() - t0

            writer.write(annotated)

            if (fi + 1) % 50 == 0:
                print(f"  [{fi+1:4d}/{len(frames)}]  "
                      f"dets={len(dets):3d}  active={len(active):3d}  "
                      f"fps≈{fps_display:.1f}")

        writer.release()
        n = len(frames)

        stats = {
            "frames":       n,
            "t_ego_ms":     t_ego  / n * 1000,
            "t_det_ms":     t_det  / n * 1000,
            "t_track_ms":   t_track / n * 1000,
            "t_draw_ms":    t_draw / n * 1000,
            "fps":          n / (t_ego + t_det + t_track + t_draw),
            "avg_dets":     total_dets  / n,
            "avg_tracks":   total_tracks / n,
        }
        return stats
