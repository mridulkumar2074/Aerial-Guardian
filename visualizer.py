"""
Drawing utilities: bounding boxes, track IDs, trajectory tails.
"""

import cv2
import numpy as np
from typing import Sequence


# Deterministic colour per track ID (visually distinct)
def _track_colour(track_id: int) -> tuple[int, int, int]:
    palette = [
        (255,  56,  56), (255, 157,  51), ( 81, 198, 113), ( 58, 134, 255),
        (214,  95, 228), ( 56, 208, 227), (255,  99, 192), (125, 125, 125),
        (255, 213,  99), (152,  87, 255),
    ]
    return palette[track_id % len(palette)]


def draw_tracks(
    frame: np.ndarray,
    tracks,                          # list of Track objects
    tail_len: int = 40,
    box_thickness: int = 2,
    fps: float | None = None,
    frame_idx: int | None = None,
) -> np.ndarray:
    """
    Overlay confirmed tracks on *frame* (in-place) and return it.

    Draws:
      - Filled bounding box with semi-transparent colour
      - Track ID label above the box
      - Fading trajectory tail (polyline of past centres)
    """
    overlay = frame.copy()

    for t in tracks:
        tlbr = t.to_tlbr()
        x1, y1, x2, y2 = int(tlbr[0]), int(tlbr[1]), int(tlbr[2]), int(tlbr[3])
        colour = _track_colour(t.track_id)

        # Semi-transparent fill
        cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, -1)

        # Blend overlay
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        overlay = frame.copy()   # reset for next box

        # Solid border
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, box_thickness)

        # Label: "ID:n  conf"
        label = f"ID:{t.track_id}"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(y1 - 4, lh + 4)
        cv2.rectangle(frame, (x1, ly - lh - baseline), (x1 + lw, ly), colour, -1)
        cv2.putText(
            frame, label, (x1, ly - baseline),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA
        )

        # Trajectory tail (fading alpha)
        hist = t.history[-tail_len:]
        for i in range(1, len(hist)):
            alpha = i / len(hist)
            thickness = max(1, int(box_thickness * alpha))
            faded = tuple(int(c * alpha) for c in colour)
            cv2.line(frame, hist[i - 1], hist[i], faded, thickness, cv2.LINE_AA)

    # HUD: FPS + frame number + person count
    _draw_hud(frame, len(tracks), fps, frame_idx)
    return frame


def _draw_hud(frame, n_persons, fps, frame_idx):
    lines = [f"Persons: {n_persons}"]
    if fps is not None:
        lines.append(f"FPS: {fps:.1f}")
    if frame_idx is not None:
        lines.append(f"Frame: {frame_idx}")

    for i, txt in enumerate(lines):
        y = 22 + i * 20
        cv2.putText(frame, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
