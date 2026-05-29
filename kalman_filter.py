"""
Constant-velocity Kalman filter for 2D bounding box tracking.

State vector: [cx, cy, w, h, vx, vy, vw, vh]
  - (cx, cy): bounding box center
  - (w, h):   bounding box width and height
  - (vx,vy,vw,vh): corresponding velocities

Measurement: [cx, cy, w, h]

Scale-adaptive noise: variance grows with bounding-box size so small and
large objects get proportionally consistent uncertainty.
"""

import numpy as np


class KalmanFilter:
    def __init__(self):
        ndim, dt = 4, 1.0

        # State transition (constant velocity)
        self.F = np.eye(2 * ndim)
        for i in range(ndim):
            self.F[i, ndim + i] = dt

        # Measurement matrix (observe position only)
        self.H = np.eye(ndim, 2 * ndim)

        # Weight scalars (tuned for drone / pedestrian scale)
        self._pos_w = 1.0 / 20.0
        self._vel_w = 1.0 / 160.0

    # ------------------------------------------------------------------
    def _process_noise(self, mean):
        w, h = mean[2], mean[3]
        std = np.array([
            self._pos_w * w, self._pos_w * h,
            self._pos_w * w, self._pos_w * h,
            self._vel_w * w, self._vel_w * h,
            self._vel_w * w, self._vel_w * h,
        ])
        return np.diag(std ** 2)

    def _meas_noise(self, mean):
        w, h = mean[2], mean[3]
        std = np.array([
            self._pos_w * w, self._pos_w * h,
            self._pos_w * w, self._pos_w * h,
        ])
        return np.diag(std ** 2)

    # ------------------------------------------------------------------
    def initiate(self, measurement):
        """measurement: ndarray [cx, cy, w, h]  →  (mean, cov)"""
        vel = np.zeros(4)
        mean = np.concatenate([measurement, vel])

        w, h = measurement[2], measurement[3]
        std = np.array([
            2 * self._pos_w * w, 2 * self._pos_w * h,
            2 * self._pos_w * w, 2 * self._pos_w * h,
            10 * self._vel_w * w, 10 * self._vel_w * h,
            10 * self._vel_w * w, 10 * self._vel_w * h,
        ])
        return mean, np.diag(std ** 2)

    def predict(self, mean, cov):
        Q = self._process_noise(mean)
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + Q
        return mean, cov

    def update(self, mean, cov, measurement):
        R = self._meas_noise(mean)
        S = self.H @ cov @ self.H.T + R
        K = cov @ self.H.T @ np.linalg.inv(S)
        innov = measurement - self.H @ mean
        mean = mean + K @ innov
        cov = (np.eye(len(mean)) - K @ self.H) @ cov
        return mean, cov

    def project(self, mean, cov):
        """Project state to measurement space for IoU computation."""
        R = self._meas_noise(mean)
        return self.H @ mean, self.H @ cov @ self.H.T + R

    def apply_homography(self, mean, cov, H):
        """
        Warp the position part of the state by homography H.

        Used for ego-motion compensation: if the camera moved by H between
        frames, a stationary object's *apparent* position shifts by H.  We
        pre-warp the Kalman prediction so the residual only contains the
        object's own motion.

        H: 3×3 homography mapping prev-frame coords → current-frame coords.
        """
        cx, cy, w, h = mean[0], mean[1], mean[2], mean[3]

        # Map center through H
        pt = np.array([cx, cy, 1.0])
        pt2 = H @ pt
        pt2 /= pt2[2]

        mean = mean.copy()
        mean[0] = pt2[0]
        mean[1] = pt2[1]

        # Scale w, h by the local scale of H at this point (det of 2×2 Jacobian)
        J = H[:2, :2] / pt2[2]  # approximate Jacobian
        scale = float(np.sqrt(abs(np.linalg.det(J))))
        scale = np.clip(scale, 0.5, 2.0)   # guard against degenerate H
        mean[2] = w * scale
        mean[3] = h * scale

        return mean, cov
