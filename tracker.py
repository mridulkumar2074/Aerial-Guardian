"""
ByteTrack-style multi-object tracker with ego-motion compensation.

ByteTrack (Zhang et al. 2022) key idea
---------------------------------------
Instead of discarding low-confidence detections, use them in a *second*
association pass that targets tracks already marked "lost".  This recovers
occluded or dim objects that a naive confidence threshold would miss.

Our drone-specific addition
---------------------------
Before the Hungarian matching step we warp every Kalman-predicted position
by the frame-to-frame homography estimated by EgoMotionEstimator.  This
converts predictions from "where-the-object-was" coordinates to
"where-it-appears-in-the-current-frame" coordinates, dramatically reducing
false IoU mismatches caused by global camera motion.

Association cost
----------------
IoU-based cost matrix; Hungarian algorithm via scipy for zero extra deps.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from enum import IntEnum

from kalman_filter import KalmanFilter


# ── Track states ──────────────────────────────────────────────────────────────
class TrackState(IntEnum):
    Tentative = 1   # new, not yet confirmed
    Confirmed = 2
    Lost      = 3
    Removed   = 4


# ── Single track ──────────────────────────────────────────────────────────────
class Track:
    _id_counter = 0

    def __init__(self, detection: np.ndarray, conf: float):
        Track._id_counter += 1
        self.track_id = Track._id_counter
        self.state = TrackState.Tentative

        self.kf = KalmanFilter()
        self.mean, self.cov = self.kf.initiate(detection)   # [cx,cy,w,h]

        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.score = conf

        # History of centre-points for trajectory tail drawing
        self.history: list[tuple[int, int]] = [
            (int(self.mean[0]), int(self.mean[1]))
        ]

    # ── Kalman helpers ─────────────────────────────────────────────────────
    def predict(self, homography: np.ndarray | None = None):
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)
        if homography is not None:
            self.mean, self.cov = self.kf.apply_homography(
                self.mean, self.cov, homography
            )
        self.age += 1
        self.time_since_update += 1

    def update(self, detection: np.ndarray, conf: float):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, detection)
        self.hits += 1
        self.time_since_update = 0
        self.score = conf
        self.history.append((int(self.mean[0]), int(self.mean[1])))
        if len(self.history) > 60:          # keep last 60 centres (~2 s)
            self.history.pop(0)

    # ── State transitions ──────────────────────────────────────────────────
    def mark_confirmed(self):
        self.state = TrackState.Confirmed

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed

    @property
    def is_confirmed(self):
        return self.state == TrackState.Confirmed

    @property
    def is_lost(self):
        return self.state == TrackState.Lost

    # ── Geometry helpers ───────────────────────────────────────────────────
    def to_tlwh(self) -> np.ndarray:
        """Return [x1, y1, w, h] from Kalman state."""
        cx, cy, w, h = self.mean[:4]
        return np.array([cx - w / 2, cy - h / 2, w, h])

    def to_tlbr(self) -> np.ndarray:
        x, y, w, h = self.to_tlwh()
        return np.array([x, y, x + w, y + h])

    @staticmethod
    def reset_id():
        Track._id_counter = 0


# ── IoU utilities ─────────────────────────────────────────────────────────────
def iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """
    Vectorised IoU between two sets of [x1,y1,x2,y2] boxes.
    Returns (len_a, len_b) matrix.
    """
    a = boxes_a[:, np.newaxis, :]   # (A, 1, 4)
    b = boxes_b[np.newaxis, :, :]   # (1, B, 4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter   = inter_w * inter_h

    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    area_b = area_b[np.newaxis, :]   # (1, B)

    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def hungarian_match(cost_matrix: np.ndarray, threshold: float):
    """
    Run Hungarian algorithm and return matched (row, col) pairs
    whose cost <= threshold.
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matched, unmatched_rows, unmatched_cols = [], [], []
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= threshold:
            matched.append((r, c))
        else:
            unmatched_rows.append(r)
            unmatched_cols.append(c)

    all_rows = set(range(cost_matrix.shape[0]))
    all_cols = set(range(cost_matrix.shape[1]))
    unmatched_rows += list(all_rows - {r for r, _ in matched} - set(unmatched_rows))
    unmatched_cols += list(all_cols - {c for _, c in matched} - set(unmatched_cols))
    return matched, unmatched_rows, unmatched_cols


# ── ByteTracker ───────────────────────────────────────────────────────────────
class ByteTracker:
    """
    Two-stage association tracker (ByteTrack) augmented with ego-motion
    compensation via an externally supplied homography.

    Parameters
    ----------
    high_thresh:  detection confidence for first-stage association
    low_thresh:   minimum confidence for second-stage (catches occluded objs)
    iou_thresh:   IoU cost threshold for matching (both stages)
    max_age:      frames a Lost track is kept before removal
    min_hits:     hits before Tentative → Confirmed
    """
    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh:  float = 0.10,
        iou_thresh:  float = 0.30,
        max_age:     int   = 30,
        min_hits:    int   = 3,
    ):
        self.high_thresh = high_thresh
        self.low_thresh  = low_thresh
        self.iou_thresh  = iou_thresh
        self.max_age     = max_age
        self.min_hits    = min_hits

        self.tracks:       list[Track] = []
        self.lost_tracks:  list[Track] = []
        self.frame_count   = 0

    # ── Public API ─────────────────────────────────────────────────────────
    def update(
        self,
        detections: np.ndarray,      # (N, 5) [cx,cy,w,h, conf]
        homography: np.ndarray | None = None,
    ) -> list[Track]:
        """
        detections: array of shape (N, 5) — [cx, cy, w, h, confidence]
        homography: 3×3 matrix from EgoMotionEstimator (or None)
        Returns list of active Confirmed tracks.
        """
        self.frame_count += 1

        if len(detections) == 0:
            detections = np.empty((0, 5))

        dets_high = detections[detections[:, 4] >= self.high_thresh] if len(detections) else np.empty((0, 5))
        dets_low  = detections[
            (detections[:, 4] >= self.low_thresh) & (detections[:, 4] < self.high_thresh)
        ] if len(detections) else np.empty((0, 5))

        # ── Predict all tracks (with ego-motion warp) ──────────────────────
        all_tracks = self.tracks + self.lost_tracks
        for t in all_tracks:
            t.predict(homography)

        active    = [t for t in self.tracks]
        lost_pool = [t for t in self.lost_tracks]

        # ── Stage 1: active tracks ↔ high-conf detections ─────────────────
        matched1, unmatched_tracks1, unmatched_dets_high = self._associate(
            active, dets_high, self.iou_thresh
        )
        for ti, di in matched1:
            active[ti].update(dets_high[di, :4], float(dets_high[di, 4]))

        # ── Stage 2: unmatched active tracks ↔ low-conf detections ─────────
        unmatched_active = [active[i] for i in unmatched_tracks1]
        matched2, still_unmatched, _ = self._associate(
            unmatched_active, dets_low, self.iou_thresh
        )
        for ti, di in matched2:
            unmatched_active[ti].update(dets_low[di, :4], float(dets_low[di, 4]))
        truly_unmatched_active = [unmatched_active[i] for i in still_unmatched]

        # ── Stage 3: lost tracks ↔ remaining high-conf detections ──────────
        rem_high_idx = list(unmatched_dets_high)
        rem_high = dets_high[rem_high_idx] if rem_high_idx else np.empty((0, 5))
        matched3, unmatched_lost, unmatched_new = self._associate(
            lost_pool, rem_high, self.iou_thresh
        )
        for ti, di in matched3:
            lost_pool[ti].update(rem_high[di, :4], float(rem_high[di, 4]))
            if lost_pool[ti].time_since_update == 0:  # just got matched
                lost_pool[ti].state = TrackState.Confirmed
                self.tracks.append(lost_pool[ti])
                self.lost_tracks.remove(lost_pool[ti])

        # ── Init new tracks from leftover high-conf dets ───────────────────
        new_det_idxs = [unmatched_new[i] for i in range(len(unmatched_new))]
        for i in new_det_idxs:
            d = rem_high[i]
            t = Track(d[:4], float(d[4]))
            self.tracks.append(t)

        # ── Age management ─────────────────────────────────────────────────
        next_tracks = []
        for t in self.tracks:
            if t.time_since_update == 0:
                if t.hits >= self.min_hits:
                    t.state = TrackState.Confirmed
                next_tracks.append(t)
            elif t.time_since_update <= self.max_age:
                t.state = TrackState.Lost
                self.lost_tracks.append(t)
            # else: silently drop (too long lost)

        # Remove expired lost tracks
        self.lost_tracks = [
            t for t in self.lost_tracks
            if t.time_since_update <= self.max_age
        ]
        self.tracks = next_tracks

        return [t for t in self.tracks if t.is_confirmed]

    # ── Internal ──────────────────────────────────────────────────────────
    @staticmethod
    def _to_tlbr(tracks: list[Track]) -> np.ndarray:
        if not tracks:
            return np.empty((0, 4))
        return np.stack([t.to_tlbr() for t in tracks])

    @staticmethod
    def _dets_to_tlbr(dets: np.ndarray) -> np.ndarray:
        if len(dets) == 0:
            return np.empty((0, 4))
        cx, cy, w, h = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
        return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    def _associate(self, tracks, dets, threshold):
        if not tracks or len(dets) == 0:
            return [], list(range(len(tracks))), list(range(len(dets)))

        t_boxes = self._to_tlbr(tracks)
        d_boxes = self._dets_to_tlbr(dets)

        iou = iou_batch(t_boxes, d_boxes)          # (T, D)
        cost = 1.0 - iou                           # minimise → maximise IoU
        return hungarian_match(cost, 1.0 - threshold)

    def reset(self):
        self.tracks.clear()
        self.lost_tracks.clear()
        self.frame_count = 0
        Track.reset_id()
