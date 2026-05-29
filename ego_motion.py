"""
Ego-motion compensation using ORB feature matching + RANSAC homography.

Problem: a drone camera's global motion causes every tracked bounding box
to drift between frames, producing false IoU mismatches and ID switches.

Solution:
  1. Extract ORB keypoints in the previous frame.
  2. Match them to the current frame with a brute-force Hamming matcher.
  3. Filter matches with Lowe's ratio test.
  4. Estimate a planar homography H (prev → curr) via RANSAC.
  5. Expose H so the tracker can warp Kalman predictions before matching.

If estimation fails (too few matches, degenerate motion) the module returns
an identity matrix so the pipeline degrades gracefully.
"""

import cv2
import numpy as np


class EgoMotionEstimator:
    def __init__(
        self,
        n_features: int = 500,
        ratio_thresh: float = 0.75,
        min_matches: int = 8,
    ):
        self._orb = cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._ratio = ratio_thresh
        self._min_matches = min_matches
        self._prev_gray: np.ndarray | None = None
        self._prev_kp = None
        self._prev_desc = None

    # ------------------------------------------------------------------
    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def _clahe(self, gray: np.ndarray) -> np.ndarray:
        """Contrast-limited adaptive histogram equalisation for low-contrast
        aerial imagery (sharpens ORB keypoint detection on rooftops/ground)."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray) -> np.ndarray:
        """
        Call once per frame (in order).
        Returns 3×3 homography H mapping previous frame coords → current.
        Returns identity on the first frame or if estimation fails.
        """
        gray = self._clahe(self._to_gray(frame))
        kp, desc = self._orb.detectAndCompute(gray, None)

        H = np.eye(3, dtype=np.float64)

        if self._prev_desc is not None and desc is not None and len(kp) >= self._min_matches:
            H = self._estimate(kp, desc)

        # Save for next frame
        self._prev_gray = gray
        self._prev_kp = kp
        self._prev_desc = desc
        return H

    def _estimate(self, kp, desc) -> np.ndarray:
        try:
            raw = self._matcher.knnMatch(self._prev_desc, desc, k=2)
        except cv2.error:
            return np.eye(3)

        # Lowe's ratio test
        good = []
        for pair in raw:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self._ratio * n.distance:
                    good.append(m)

        if len(good) < self._min_matches:
            return np.eye(3)

        src_pts = np.float32([self._prev_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=4.0)

        if H is None:
            return np.eye(3)

        # Reject wildly non-rigid transforms (scale change > 2×)
        scale = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))
        if not (0.3 < scale < 3.0):
            return np.eye(3)

        return H

    def reset(self):
        self._prev_gray = None
        self._prev_kp = None
        self._prev_desc = None
