"""
YOLOv8n detector with SAHI-style sliced inference for small objects.

Why SAHI?
---------
VisDrone frames are 1344×756.  Pedestrians shot from altitude often span
only 10-40 pixels — far below the 640×640 anchor resolution YOLOv8 was
trained on.  SAHI (Sliced Aided Hyper Inference) tiles each frame into
overlapping 640×640 crops, runs inference on each tile independently, maps
detections back to full-frame coordinates, and merges with NMS.  This is
functionally equivalent to effective increase of spatial resolution for the
network without any retraining.

Architecture choice: YOLOv8n
-----------------------------
- Weight file: ~6 MB (model.pt)  → well within the 300 MB budget
- Runs at ~8 FPS on a modern CPU for a single 640×640 crop
- With 6 SAHI tiles:  ~1-2 FPS CPU,  15-30 FPS on Jetson Nano w/ TensorRT
- The n (nano) variant has the best speed/accuracy trade-off at this scale

Small-object tuning
--------------------
1. Tile overlap 20 % → objects straddling tile borders appear fully in at
   least one tile.
2. Lower per-tile confidence threshold (0.25) then apply global NMS; small
   objects have weaker network responses.
3. Full-frame pass at native resolution feeds global context (large objects,
   crowds) to complement the detail tiles.
4. NMS IoU threshold 0.45 (default 0.7 is too lenient for dense crowds).
"""

from __future__ import annotations

import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO

# COCO class index for 'person'
PERSON_CLASS = 0


class SAHIDetector:
    """
    YOLOv8n wrapped with SAHI-style tiled inference.

    Parameters
    ----------
    model_path   : path to .pt weights (downloaded automatically if 'yolov8n.pt')
    tile_size    : crop side length fed to YOLO (default 640)
    overlap      : fractional overlap between adjacent tiles (default 0.2)
    conf_thresh  : per-tile detection confidence (lower = recall↑ / precision↓)
    nms_iou      : IoU threshold for final cross-tile NMS deduplication
    device       : 'cpu' or 'cuda:0'
    full_pass    : also run one full-frame inference (provides global context)
    """
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        tile_size:  int   = 640,
        overlap:    float = 0.20,
        conf_thresh: float = 0.25,
        nms_iou:    float = 0.45,
        device:     str   = "cpu",
        full_pass:  bool  = True,
    ):
        self.model = YOLO(model_path)
        self.model.to(device)
        self.tile_size   = tile_size
        self.overlap     = overlap
        self.conf_thresh = conf_thresh
        self.nms_iou     = nms_iou
        self.full_pass   = full_pass
        self.device      = device

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Run SAHI tiled inference on a BGR frame.

        Returns
        -------
        ndarray of shape (N, 5): [cx, cy, w, h, confidence]
        """
        H, W = frame.shape[:2]
        all_boxes = []     # list of [x1, y1, x2, y2, conf]

        # ── Tiled passes ────────────────────────────────────────────────
        stride = int(self.tile_size * (1 - self.overlap))
        xs = self._tile_starts(W, self.tile_size, stride)
        ys = self._tile_starts(H, self.tile_size, stride)

        for y0 in ys:
            y1 = min(y0 + self.tile_size, H)
            for x0 in xs:
                x1 = min(x0 + self.tile_size, W)
                crop = frame[y0:y1, x0:x1]
                boxes = self._infer_crop(crop)
                if len(boxes):
                    # Shift detections back to full-frame coordinates
                    boxes[:, 0] += x0
                    boxes[:, 1] += y0
                    boxes[:, 2] += x0
                    boxes[:, 3] += y0
                    all_boxes.append(boxes)

        # ── Optional full-frame pass (lower resolution = context view) ───
        if self.full_pass:
            scale = self.tile_size / max(H, W)
            small = cv2.resize(frame, (int(W * scale), int(H * scale)))
            boxes = self._infer_crop(small)
            if len(boxes):
                boxes[:, :4] /= scale   # scale back to original coords
                all_boxes.append(boxes)

        if not all_boxes:
            return np.empty((0, 5))

        all_boxes = np.concatenate(all_boxes, axis=0)

        # ── Cross-tile NMS ───────────────────────────────────────────────
        keep = self._nms(all_boxes[:, :4], all_boxes[:, 4], self.nms_iou)
        all_boxes = all_boxes[keep]

        # Convert [x1,y1,x2,y2,conf] → [cx,cy,w,h,conf]
        result = self._tlbr_to_cxywh(all_boxes)
        return result

    # ------------------------------------------------------------------
    def _infer_crop(self, crop: np.ndarray) -> np.ndarray:
        """Run YOLO on a single crop; return [x1,y1,x2,y2,conf] for persons."""
        results = self.model.predict(
            crop,
            conf=self.conf_thresh,
            iou=0.45,
            classes=[PERSON_CLASS],
            verbose=False,
            device=self.device,
        )
        boxes = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            for box, c in zip(xyxy, conf):
                boxes.append([box[0], box[1], box[2], box[3], float(c)])
        return np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 5), dtype=np.float32)

    # ------------------------------------------------------------------
    @staticmethod
    def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
        """Compute tile start positions that cover [0, length) fully."""
        starts = list(range(0, length - tile + 1, stride))
        # Ensure the last tile reaches the end
        if not starts or starts[-1] + tile < length:
            starts.append(max(0, length - tile))
        return starts

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
        """Greedy NMS; returns indices of kept boxes."""
        if len(boxes) == 0:
            return []

        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while len(order):
            i = order[0]
            keep.append(i)

            if len(order) == 1:
                break

            rest = order[1:]
            ix1 = np.maximum(x1[i], x1[rest])
            iy1 = np.maximum(y1[i], y1[rest])
            ix2 = np.minimum(x2[i], x2[rest])
            iy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
            iou   = inter / (areas[i] + areas[rest] - inter + 1e-6)
            order = rest[iou <= iou_thresh]

        return keep

    @staticmethod
    def _tlbr_to_cxywh(boxes: np.ndarray) -> np.ndarray:
        out = boxes.copy()
        out[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2  # cx
        out[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2  # cy
        out[:, 2] =  boxes[:, 2] - boxes[:, 0]        # w
        out[:, 3] =  boxes[:, 3] - boxes[:, 1]        # h
        return out
