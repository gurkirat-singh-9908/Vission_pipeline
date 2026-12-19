"""Synthetic unit tests for KalmanTracker state transitions."""

from __future__ import annotations

from src.config import KalmanConfig
from src.kalman_tracker import KalmanTracker, TrackState


def test_tracking_to_coasting_to_lost_and_relock() -> None:
    cfg = KalmanConfig(max_coast_frames=4, relock_confirm_frames=3)
    tracker = KalmanTracker(cfg)
    assert tracker.state == TrackState.LOST

    tracker.init_from_bbox((100, 100, 40, 40), confidence=0.95)
    assert tracker.state == TrackState.TRACKING

    # Miss 4 frames -> COASTING (not LOST yet).
    for _ in range(4):
        tracker.predict()
        tracker.update(None)
        assert tracker.state == TrackState.COASTING

    # 5th miss (> max_coast_frames=4) -> LOST.
    tracker.predict()
    tracker.update(None)
    assert tracker.state == TrackState.LOST
    assert tracker.confidence == 0.0

    # 2 confirming frames are not enough to re-lock (K=3).
    tracker.update((220.0, 180.0, 40.0, 40.0), score=0.8)
    assert tracker.state == TrackState.LOST
    tracker.update((222.0, 181.0, 40.0, 40.0), score=0.82)
    assert tracker.state == TrackState.LOST

    # A single miss resets the confirmation streak.
    tracker.update(None, score=0.0)
    assert tracker.relock_streak == 0
    assert tracker.state == TrackState.LOST

    # 3 consecutive confirming frames re-lock onto new position.
    for i in range(3):
        tracker.update((230.0 + i, 190.0, 40.0, 40.0), score=0.85)
    assert tracker.state == TrackState.TRACKING
    cx, cy, _, _ = tracker.current_state()
    assert abs(cx - 232.0) < 1e-2
    assert abs(cy - 190.0) < 1e-2


def test_constant_velocity_prediction_moves_forward() -> None:
    cfg = KalmanConfig(max_coast_frames=10)
    tracker = KalmanTracker(cfg)
    tracker.init_from_bbox((50, 50, 30, 30), confidence=1.0)

    # Feed steady horizontal motion dx=+5 px/frame.
    for step in range(1, 10):
        tracker.predict()
        tracker.update((65.0 + step * 5.0, 65.0, 30.0, 30.0), score=0.9)

    pred_cx, pred_cy, _, _ = tracker.predict()
    assert pred_cx > 65.0 + 9 * 5.0 + 2.0
    assert abs(pred_cy - 65.0) < 2.0


def test_auditor_reinitialize_recovers_from_lost() -> None:
    cfg = KalmanConfig(max_coast_frames=2, relock_confirm_frames=5)
    tracker = KalmanTracker(cfg)
    tracker.init_from_bbox((10, 10, 20, 20), confidence=1.0)
    for _ in range(3):
        tracker.predict()
        tracker.update(None)
    assert tracker.state == TrackState.LOST

    tracker.reinitialize_from_auditor((300, 200, 50, 60), confidence=0.9)
    assert tracker.state == TrackState.TRACKING
    assert tracker.coast_frames == 0
    assert tracker.relock_streak == 0
    cx, cy, w, h = tracker.current_state()
    assert (cx, cy, w, h) == (325.0, 230.0, 50.0, 60.0)
