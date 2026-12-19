"""Constant-velocity Kalman tracker with physics-weighted occlusion handling."""

from __future__ import annotations

import logging
from enum import Enum

import cv2
import numpy as np

from .config import KalmanConfig
from .coords import BBox, bbox_center

logger = logging.getLogger(__name__)


class TrackState(str, Enum):
    """Explicit tracker identity states."""

    TRACKING = "TRACKING"
    COASTING = "COASTING"
    LOST = "LOST"


class KalmanTracker:
    """Wraps `cv2.KalmanFilter` with state `[cx, cy, w, h, vx, vy]`."""

    def __init__(self, cfg: KalmanConfig) -> None:
        self.cfg = cfg
        self._kf = cv2.KalmanFilter(6, 4)
        self._kf.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0],
                [0, 1, 0, 0, 0, 1],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self._kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
            ],
            dtype=np.float32,
        )
        self._kf.processNoiseCov = np.diag(
            [
                cfg.process_noise_pos,
                cfg.process_noise_pos,
                cfg.process_noise_size,
                cfg.process_noise_size,
                cfg.process_noise_vel,
                cfg.process_noise_vel,
            ]
        ).astype(np.float32)
        self._base_meas_cov = np.diag(
            [
                cfg.measurement_noise_pos,
                cfg.measurement_noise_pos,
                cfg.measurement_noise_size,
                cfg.measurement_noise_size,
            ]
        ).astype(np.float32)
        self._kf.measurementNoiseCov = self._base_meas_cov.copy()
        self._kf.errorCovPost = np.eye(6, dtype=np.float32) * cfg.init_error_cov

        self.state = TrackState.LOST
        self.coast_frames = 0
        self.relock_streak = 0
        self._relock_anchor: tuple[float, float, float, float] | None = None
        self.confidence = 0.0
        self.occlusion_active = False
        self.physics_weight = 0.0
        self._motion_damping = float(cfg.coasting_velocity_damping)
        self._initialized = False

    def _set_state_vec(self, cx: float, cy: float, w: float, h: float, vx: float = 0.0, vy: float = 0.0) -> None:
        vec = np.array([[cx], [cy], [max(1.0, w)], [max(1.0, h)], [vx], [vy]], dtype=np.float32)
        self._kf.statePost = vec.copy()
        self._kf.statePre = vec.copy()
        self._kf.errorCovPost = np.eye(6, dtype=np.float32) * self.cfg.init_error_cov
        self._kf.errorCovPre = self._kf.errorCovPost.copy()

    def init_from_bbox(self, bbox: BBox, confidence: float = 1.0) -> None:
        """Initialize or hard-reset the filter from an `(x, y, w, h)` bounding box."""
        cx, cy = bbox_center(bbox)
        self._set_state_vec(cx, cy, float(bbox[2]), float(bbox[3]), 0.0, 0.0)
        self.state = TrackState.TRACKING
        self.coast_frames = 0
        self.relock_streak = 0
        self._relock_anchor = None
        self.confidence = max(0.0, min(1.0, float(confidence)))
        self.occlusion_active = False
        self.physics_weight = 0.0
        self._initialized = True

    def set_motion_prior(self, interaction_hint: str) -> None:
        """Adapt coasting velocity damping from ACP object interaction hint."""
        hint = interaction_hint.strip().lower()
        if hint == "static":
            self._motion_damping = 0.70
        elif hint == "autonomous":
            self._motion_damping = max(self.cfg.coasting_velocity_damping, 0.98)
        else:
            self._motion_damping = float(self.cfg.coasting_velocity_damping)

    def current_state(self) -> tuple[float, float, float, float]:
        """Return current posterior `(cx, cy, w, h)`."""
        s = self._kf.statePost.reshape(-1)
        return (float(s[0]), float(s[1]), max(1.0, float(s[2])), max(1.0, float(s[3])))

    def current_velocity(self) -> tuple[float, float]:
        """Return current velocity estimate `(vx, vy)` in px/step."""
        s = self._kf.statePost.reshape(-1)
        return (float(s[4]), float(s[5]))

    def predict(self, dt: float = 1.0) -> tuple[float, float, float, float]:
        """Run Kalman prediction and return predicted `(cx, cy, w, h)`."""
        if not self._initialized:
            return (0.0, 0.0, 1.0, 1.0)
        if self.state == TrackState.LOST:
            return self.current_state()
        dt_f = max(0.01, float(dt))
        self._kf.transitionMatrix[0, 4] = dt_f
        self._kf.transitionMatrix[1, 5] = dt_f
        if self.state == TrackState.COASTING or self.occlusion_active:
            damp = self._motion_damping
            self._kf.statePost[4, 0] *= damp
            self._kf.statePost[5, 0] *= damp
        pred = self._kf.predict().reshape(-1)
        return (float(pred[0]), float(pred[1]), max(1.0, float(pred[2])), max(1.0, float(pred[3])))

    def innovation_cov_xy(self) -> np.ndarray:
        """Return the 2×2 center innovation covariance `S = H P_pre H^T + R`."""
        p_pre = self._kf.errorCovPre[:2, :2]
        r_xy = self._base_meas_cov[:2, :2]
        return (p_pre + r_xy).astype(np.float64)

    def _adaptive_r_scale(self, score: float, structure_score: float, occluded: bool) -> float:
        """Compute dynamic measurement noise multiplier so physics dominates on occlusion."""
        quality = max(0.05, min(1.0, 0.65 * float(score) + 0.35 * float(structure_score)))
        if quality >= 0.72 and not occluded:
            return 1.0
        scale = 1.0 + self.cfg.low_conf_meas_noise_max * ((1.0 - quality) ** 2)
        if occluded:
            scale = max(scale, self.cfg.occlusion_meas_noise_scale)
        return float(scale)

    def update(
        self,
        measurement: tuple[float, float, float, float] | None,
        score: float = 0.0,
        *,
        occluded: bool = False,
        structure_score: float = 1.0,
    ) -> tuple[float, float, float, float]:
        """Advance the state machine using an optional `(cx, cy, w, h)` measurement."""
        if not self._initialized:
            if measurement is not None:
                self._set_state_vec(*measurement)
                self._initialized = True
                self.state = TrackState.TRACKING
                self.confidence = max(0.0, min(1.0, float(score)))
            return self.current_state()

        if self.state == TrackState.LOST:
            self.occlusion_active = False
            self.physics_weight = 0.0
            if measurement is not None:
                if self._relock_anchor is not None:
                    ax, ay, aw, ah = self._relock_anchor
                    dist = float(np.hypot(measurement[0] - ax, measurement[1] - ay))
                    max_jump = max(40.0, 1.35 * max(aw, ah))
                    self.relock_streak = self.relock_streak + 1 if dist <= max_jump else 1
                else:
                    self.relock_streak = 1
                self._relock_anchor = measurement
                if self.relock_streak >= self.cfg.relock_confirm_frames:
                    self._set_state_vec(*measurement)
                    self.state = TrackState.TRACKING
                    self.coast_frames = 0
                    self.relock_streak = 0
                    self._relock_anchor = None
                    self.confidence = max(0.0, min(1.0, float(score)))
                    logger.info("Re-locked target after %d confirming frames", self.cfg.relock_confirm_frames)
                else:
                    self.confidence = 0.0
            else:
                self.relock_streak = 0
                self._relock_anchor = None
                self.confidence = 0.0
            return self.current_state()

        if measurement is not None:
            r_scale = self._adaptive_r_scale(score, structure_score, occluded)
            p_xy = 0.5 * float(self._kf.errorCovPre[0, 0] + self._kf.errorCovPre[1, 1])
            base_r_xy = 0.5 * float(self._base_meas_cov[0, 0] + self._base_meas_cov[1, 1])
            if occluded:
                # Keep Kalman gain low even after P grows during coasting so physics stays dominant.
                min_r_for_occ = 4.0 * max(base_r_xy, p_xy)
                r_scale = max(r_scale, min_r_for_occ / max(1e-6, base_r_xy))
            r_eff = self._base_meas_cov * r_scale
            r_xy = 0.5 * float(r_eff[0, 0] + r_eff[1, 1])
            self.physics_weight = float(np.clip(r_xy / max(1e-6, p_xy + r_xy), 0.0, 1.0))

            self._kf.measurementNoiseCov = r_eff
            meas = np.array(
                [[measurement[0]], [measurement[1]], [max(1.0, measurement[2])], [max(1.0, measurement[3])]],
                dtype=np.float32,
            )
            self._kf.correct(meas)
            self._kf.measurementNoiseCov = self._base_meas_cov.copy()

            self.occlusion_active = bool(occluded)
            self.relock_streak = 0
            if occluded:
                # Track sustained occlusion so confidence decays and LOST triggers cleanly.
                self.coast_frames += 1
                decay = max(0.0, 1.0 - self.coast_frames / max(1, self.cfg.max_coast_frames + 1))
                self.confidence = max(0.0, min(self.confidence * decay, float(score) * 0.85))
                if self.coast_frames > self.cfg.max_coast_frames:
                    self.state = TrackState.LOST
                    self.confidence = 0.0
                    self.physics_weight = 0.0
                    self._kf.statePost[4, 0] = 0.0
                    self._kf.statePost[5, 0] = 0.0
                    logger.warning("Target LOST after %d occluded coast frames", self.coast_frames)
                else:
                    self.state = TrackState.COASTING
            else:
                self.state = TrackState.TRACKING
                self.coast_frames = 0
                self.confidence = max(0.0, min(1.0, float(score)))
        else:
            self.coast_frames += 1
            self.relock_streak = 0
            self.occlusion_active = True
            self.physics_weight = 1.0
            decay = max(0.0, 1.0 - self.coast_frames / max(1, self.cfg.max_coast_frames + 1))
            self.confidence *= decay
            if self.coast_frames > self.cfg.max_coast_frames:
                self.state = TrackState.LOST
                self.confidence = 0.0
                self.physics_weight = 0.0
                self._kf.statePost[4, 0] = 0.0
                self._kf.statePost[5, 0] = 0.0
                logger.warning("Target LOST after coasting %d frames", self.coast_frames)
            else:
                self.state = TrackState.COASTING
                self._kf.statePost = self._kf.statePre.copy()
                self._kf.errorCovPost = self._kf.errorCovPre.copy()

        return self.current_state()

    def relock_from_full_scene(self, bbox: BBox, confidence: float) -> None:
        """Snap tracker back to a verified full-scene match (prevents runaway false locks)."""
        logger.warning("FULL-SCENE RELOCK: snapping tracker to bbox=%s (conf=%.2f)", bbox, confidence)
        self.init_from_bbox(bbox, confidence=confidence)

    def reinitialize_from_auditor(self, bbox: BBox, confidence: float) -> None:
        """Hard reset tracker state from a slow-auditor SAM 2 mask bbox."""
        logger.warning("CORRECTION: reinitializing KalmanTracker from auditor bbox=%s", bbox)
        self.init_from_bbox(bbox, confidence=confidence)
