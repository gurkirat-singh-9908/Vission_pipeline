"""Unit tests for geometry/structure, occlusion physics weighting, full-scene recovery, ACP params, and sparse auditor."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from src.auditor import AuditorClient, AuditorRecord, _mask_stats, extract_frames_to_jpeg
from src.config import AuditorConfig, KalmanConfig, MeasurementConfig, PathsConfig, TargetModelConfig, TrackerConfig
from src.coords import TrackCSVWriter, extract_record
from src.geometry import extract_structure, structure_similarity
from src.kalman_tracker import KalmanTracker, TrackState
from src.main import _should_switch_full_scene
from src.measurement import Candidate, measure_frame
from src.target_model import TargetModel


def test_geometry_asymmetric_com_and_shape_classification() -> None:
    # Asymmetric L-shape inside 100x100 bbox -> CoM shifted left/bottom of geometric center (50, 50).
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:90, 10:35] = 255
    mask[65:90, 10:90] = 255
    st_l = extract_structure(mask, (0, 0, 100, 100))
    assert st_l.center_of_object == (50.0, 50.0)
    assert st_l.center_of_mass[0] < 45.0
    assert st_l.center_of_mass[1] > 55.0
    assert st_l.com_offset[0] < -0.05
    assert st_l.com_offset[1] > 0.05
    assert st_l.solidity < 0.70

    # Circle -> sphere, symmetric CoM.
    circ = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(circ, (50, 50), 40, 255, -1)
    st_c = extract_structure(circ, (10, 10, 80, 80), mask_origin=(0, 0))
    assert st_c.shape == "sphere"
    assert abs(st_c.com_offset[0]) < 0.05
    assert abs(st_c.com_offset[1]) < 0.05

    # Triangle -> triangle.
    tri = np.zeros((100, 100), dtype=np.uint8)
    pts = np.array([[50, 10], [10, 90], [90, 90]], np.int32)
    cv2.fillPoly(tri, [pts], 255)
    st_t = extract_structure(tri, (10, 10, 80, 80), mask_origin=(0, 0))
    assert st_t.shape == "triangle"

    assert structure_similarity(st_l, st_l) > 0.99
    assert structure_similarity(st_l, st_c) < 0.80


def test_geometry_edge_cases_empty_and_tiny() -> None:
    st_none = extract_structure(None, (10, 20, 1, 1))
    assert st_none.center_of_object == (10.5, 20.5)
    assert st_none.center_of_mass == (10.5, 20.5)

    empty = np.zeros((40, 40), dtype=np.uint8)
    st_emp = extract_structure(empty, (0, 0, 40, 40))
    assert st_emp.center_of_mass == st_emp.center_of_object


def test_occlusion_puts_more_weight_on_physics_estimator() -> None:
    cfg = KalmanConfig(
        max_coast_frames=20,
        coasting_velocity_damping=0.96,
        occlusion_meas_noise_scale=16.0,
        low_conf_meas_noise_max=25.0,
    )
    trk = KalmanTracker(cfg)
    trk.init_from_bbox((100, 100, 40, 40), confidence=0.95)
    for step in range(1, 12):
        trk.predict(dt=1.0)
        trk.update((120.0 + step * 6.0, 120.0, 40.0, 40.0), score=0.92, structure_score=0.90)

    clean_pw = trk.physics_weight
    pred_cx, pred_cy, _, _ = trk.predict(dt=1.0)

    # Feed a sudden corrupted occluder jump far off trajectory.
    occ_cx, occ_cy, _, _ = trk.update(
        (pred_cx + 80.0, pred_cy - 60.0, 25.0, 25.0),
        score=0.38,
        occluded=True,
        structure_score=0.25,
    )
    assert trk.occlusion_active is True
    assert trk.state == TrackState.COASTING
    assert trk.physics_weight > clean_pw
    assert trk.physics_weight >= 0.80
    # Posterior must stay much closer to physics prediction than corrupted jump.
    assert abs(occ_cx - pred_cx) < abs(occ_cx - (pred_cx + 80.0))

    # Next coast frame keeps moving forward via gentler damping.
    next_cx, _, _, _ = trk.predict(dt=1.0)
    assert next_cx > occ_cx + 2.0

    # Once LOST, predict() must NOT keep drifting statePost off-screen.
    for _ in range(cfg.max_coast_frames + 2):
        trk.predict(dt=1.0)
        trk.update(None)
    assert trk.state == TrackState.LOST
    lost_pos = trk.current_state()
    for _ in range(15):
        assert trk.predict(dt=1.0) == lost_pos


def test_full_scene_recovery_and_switch_logic() -> None:
    tcfg = TargetModelConfig()
    mcfg = MeasurementConfig(
        roi_scale=2.0,
        max_pixel_dist_factor=1.35,
        full_scene_min_score=0.55,
        full_scene_switch_margin=0.12,
        full_scene_confirm_hits=2,
    )
    model = TargetModel(tcfg)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # Strong green target at right side (240..290, 100..150).
    cv2.rectangle(frame, (240, 100), (290, 150), (0, 220, 0), -1)
    init_mask = np.zeros((240, 320), dtype=np.uint8)
    cv2.rectangle(init_mask, (240, 100), (290, 150), 255, -1)
    model.initialize(frame, init_mask, (240, 100, 50, 50))

    # Tracker wrongly drifted to left corner (30, 30) -> local ROI misses target.
    local = measure_frame(frame, model, (30.0, 30.0, 50.0, 50.0), mcfg, full_frame=False)
    assert local.best is None
    assert local.occluded is True

    # Full-scene scan recovers the real green target!
    fs = measure_frame(frame, model, (30.0, 30.0, 50.0, 50.0), mcfg, full_frame=True)
    assert fs.best is not None
    assert abs(fs.best.cx - 265.0) < 5.0
    assert abs(fs.best.cy - 125.0) < 5.0

    # Switch helper checks margin & confirmation.
    cfg = TrackerConfig(measurement=mcfg)
    far_high = Candidate(265, 125, 50, 50, (240, 100, 50, 50), 0.90, 0.90, 0.90, 0.0, "contour")
    # Overwhelming margin snaps immediately.
    do_sw, _, _ = _should_switch_full_scene(far_high, (10, 10, 50, 50), 0.40, cfg, None, 0)
    assert do_sw is True
    # Moderate margin requires confirmation hit.
    far_mod = Candidate(265, 125, 50, 50, (240, 100, 50, 50), 0.70, 0.70, 0.70, 0.0, "contour")
    do_sw1, hint, st = _should_switch_full_scene(far_mod, (10, 10, 50, 50), 0.55, cfg, None, 0)
    assert do_sw1 is False and hint == far_mod.bbox and st == 1
    do_sw2, _, _ = _should_switch_full_scene(far_mod, (10, 10, 50, 50), 0.55, cfg, hint, st)
    assert do_sw2 is True


def test_acp_params_and_stats() -> None:
    model = TargetModel(TargetModelConfig())
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (70, 70), (0, 200, 220), -1)
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (70, 70), 255, -1)
    model.initialize(img, mask, (20, 20, 50, 50))

    stats = model.build_acp_stats((20, 20, 50, 50))
    assert "center_of_object" in stats and "center_of_mass" in stats and "solidity" in stats

    model.apply_acp_params(
        {
            "name": "Yellow Mug",
            "rigidity": "rigid",
            "interaction_hint": "hand_carried",
            "material": "ceramic",
            "approx_size_m": [0.09, 0.11, 0.09],
            "feature_weights": {"color": 0.6, "texture": 0.25, "shape": 0.15},
            "notes": "glossy",
        }
    )
    assert model.label == "Yellow Mug"
    assert model.rigidity == "rigid"
    assert model.material == "ceramic"
    assert model.approx_size_m == [0.09, 0.11, 0.09]
    assert model.acp_status == "OK"


def test_sparse_auditor_extraction_rescaling_and_csv(tmp_path: Path) -> None:
    # Build tiny synthetic video (12 frames, 640x360).
    vid = tmp_path / "synth.avi"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (640, 360))
    for i in range(12):
        f = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.circle(f, (200 + i * 5, 180), 30, (0, 220, 0), -1)
        vw.write(f)
    vw.release()

    cache_dir, fmap, (sx, sy) = extract_frames_to_jpeg(
        vid, tmp_path / "cache", jpeg_quality=75, expected_frames=12, frame_stride=5, max_side=320, start_frame_idx=2
    )
    assert fmap == [0, 2, 5, 10]
    assert len(list(cache_dir.glob("*.jpg"))) == 4
    assert sx == 0.5 and sy == 0.5

    # Verify mask stats rescales back to full resolution.
    mask = np.zeros((180, 320), dtype=np.uint8)
    mask[80:100, 100:120] = 1
    res = _mask_stats(mask > 0, 0.9, inv_sx=1.0 / sx, inv_sy=1.0 / sy)
    assert res is not None
    (cx, cy), bbox, _ = res
    assert abs(cx - 219.0) < 2.0 and abs(cy - 179.0) < 2.0
    assert bbox == (200, 160, 40, 40)

    # Sparse agreement check triggers CORRECTION after disagree_streak_limit=2.
    aud = AuditorClient(AuditorConfig(audit_every=5, frame_stride=5, disagree_streak_limit=2), PathsConfig())
    aud._results[5] = AuditorRecord(5, (200.0, 200.0), (180, 180, 40, 40), 0.9)
    aud._results[10] = AuditorRecord(10, (200.0, 200.0), (180, 180, 40, 40), 0.9)
    decs = aud.evaluate_agreement({5: (10, 10, 40, 40), 10: (10, 10, 40, 40)})
    assert [d.status for d in decs] == ["DISAGREE", "CORRECTION"]

    # TrackCSVWriter writes extended header.
    csv_path = tmp_path / "track.csv"
    rec = extract_record(0, (100.0, 120.0, 40.0, 50.0), "TRACKING", 0.9, (360, 640), com=(102.0, 118.0), shape="sphere", physics_weight=0.25, occluded=False, label="Ball")
    with TrackCSVWriter(csv_path) as cw:
        cw.write(rec)
    rows = list(csv.reader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 2
    assert "com_x" in rows[0] and "physics_weight" in rows[0] and "label" in rows[0]


def test_sustained_occluded_measurement_decays_and_enters_lost() -> None:
    cfg = KalmanConfig(max_coast_frames=5, coasting_velocity_damping=0.96)
    trk = KalmanTracker(cfg)
    trk.init_from_bbox((100, 100, 50, 50), confidence=0.90)
    prev_conf = trk.confidence
    for _ in range(5):
        trk.predict(dt=1.0)
        trk.update((130.0, 125.0, 26.0, 34.0), score=0.83, occluded=True, structure_score=0.50)
        assert trk.state == TrackState.COASTING
        assert trk.confidence < prev_conf
        prev_conf = trk.confidence

    trk.predict(dt=1.0)
    trk.update((130.0, 125.0, 26.0, 34.0), score=0.83, occluded=True, structure_score=0.50)
    assert trk.state == TrackState.LOST
    assert trk.confidence == 0.0
    assert trk.current_velocity() == (0.0, 0.0)


def test_full_scene_blocks_tiny_distractor_and_occlusion_teleport() -> None:
    mcfg = MeasurementConfig(
        full_scene_min_score=0.58,
        full_scene_switch_margin=0.12,
        full_scene_confirm_hits=2,
        occlusion_min_area_ratio=0.45,
        occlusion_max_area_ratio=1.90,
    )
    cfg = TrackerConfig(measurement=mcfg)
    apple_area = 59.0 * 58.0

    # Tiny red book (26x34 -> area_ratio 0.258) must NEVER steal an apple lock.
    tiny = Candidate(274.0, 449.0, 26.0, 34.0, (261, 432, 26, 34), 0.85, 0.80, 0.84, 0.0, "contour")
    do_sw, _, _ = _should_switch_full_scene(
        tiny, (762, 389, 39, 42), 0.0, cfg, None, 0,
        size_area=apple_area, occluded_or_coasting=True, baseline_score=0.85,
    )
    assert do_sw is False

    # Even a full-sized distractor must NOT teleport on a single frame during active occlusion.
    full_sz = Candidate(274.0, 449.0, 56.0, 56.0, (246, 421, 56, 56), 0.80, 0.80, 0.80, 0.0, "contour")
    do_sw_occ, _, _ = _should_switch_full_scene(
        full_sz, (762, 389, 39, 42), 0.0, cfg, None, 0,
        size_area=apple_area, occluded_or_coasting=True, baseline_score=0.85,
    )
    assert do_sw_occ is False

    # When NOT occluded and current lock is genuinely weak (0.40), a valid full-size strong match snaps back.
    strong = Candidate(274.0, 449.0, 56.0, 56.0, (246, 421, 56, 56), 0.88, 0.88, 0.88, 0.0, "contour")
    do_sw_ok, _, _ = _should_switch_full_scene(
        strong, (762, 389, 56, 56), 0.40, cfg, None, 0,
        size_area=apple_area, occluded_or_coasting=False, baseline_score=0.85,
    )
    assert do_sw_ok is True


def test_full_frame_measure_enforces_tight_area_ratio() -> None:
    model = TargetModel(TargetModelConfig())
    mcfg = MeasurementConfig(
        min_area_ratio=0.25,
        max_area_ratio=3.2,
        occlusion_min_area_ratio=0.45,
        occlusion_max_area_ratio=1.90,
        relock_min_appearance_score=0.45,
    )
    # Initialize on a 60x60 green square (area=3600).
    init_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(init_frame, (130, 90), (190, 150), (0, 220, 0), -1)
    init_mask = np.zeros((240, 320), dtype=np.uint8)
    cv2.rectangle(init_mask, (130, 90), (190, 150), 255, -1)
    model.initialize(init_frame, init_mask, (130, 90, 60, 60))

    # Tiny same-color distractor 32x32 (area=1024, area_ratio≈0.284) — passes local 0.25..3.2,
    # must be rejected during full_frame=True LOST/recovery scan (0.45..1.90).
    small_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(small_frame, (40, 40), (72, 72), (0, 220, 0), -1)
    fs_small = measure_frame(small_frame, model, (200.0, 150.0, 60.0, 60.0), mcfg, full_frame=True)
    assert fs_small.best is None
    assert fs_small.occluded is True
    assert fs_small.candidates == []
    local_small = measure_frame(small_frame, model, (56.0, 56.0, 60.0, 60.0), mcfg, full_frame=False)
    assert local_small.best is not None

    # Oversized same-color distractor 92x92 (area=8464, area_ratio≈2.35) — rejected during full_frame=True.
    big_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(big_frame, (40, 40), (132, 132), (0, 220, 0), -1)
    fs_big = measure_frame(big_frame, model, (240.0, 180.0, 60.0, 60.0), mcfg, full_frame=True)
    assert fs_big.best is None
    assert fs_big.candidates == []

    # Valid-size target 54x54 (area=2916, area_ratio=0.81) — accepted during full_frame=True.
    valid_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(valid_frame, (200, 100), (254, 154), (0, 220, 0), -1)
    fs_valid = measure_frame(valid_frame, model, (50.0, 50.0, 60.0, 60.0), mcfg, full_frame=True)
    assert fs_valid.best is not None
    assert abs(fs_valid.best.cx - 227.0) < 5.0
    assert abs(fs_valid.best.cy - 127.0) < 5.0


def test_acp_full_params_and_achromatic_backproject() -> None:
    model = TargetModel(TargetModelConfig())
    # Pure white low-saturation object on black background.
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(img, (25, 25), (75, 75), (220, 220, 220), -1)
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (25, 25), (75, 75), 255, -1)
    model.initialize(img, mask, (25, 25, 50, 50))
    assert model._use_hsv_range is False
    bp = model.backproject(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    assert int(bp[50, 50]) > 0

    model.apply_acp_params(
        {
            "name": "White Ceramic Cup",
            "rigidity": "rigid",
            "interaction_hint": "static",
            "learning_rate": 0.12,
            "scale_adapt": False,
            "feature_weights": {"color": 0.30, "texture": 0.30, "shape": 0.40},
        }
    )
    assert model.structure_weight is not None and 0.35 <= model.structure_weight <= 0.45
    assert model._size_alpha <= 0.02

    trk = KalmanTracker(KalmanConfig(coasting_velocity_damping=0.96))
    trk.set_motion_prior("static")
    d_static = trk._motion_damping
    trk.set_motion_prior("autonomous")
    d_auto = trk._motion_damping
    assert d_static < 0.90 < d_auto


def test_lost_relock_requires_spatial_consistency_and_keeps_conf_zero() -> None:
    cfg = KalmanConfig(max_coast_frames=2, relock_confirm_frames=3)
    trk = KalmanTracker(cfg)
    trk.init_from_bbox((100, 100, 40, 40), confidence=0.95)
    for _ in range(3):
        trk.predict()
        trk.update(None)
    assert trk.state == TrackState.LOST

    # Alternating distant same-color candidates must NOT satisfy relock_confirm_frames.
    for pt in [(120.0, 120.0), (900.0, 500.0), (120.0, 120.0), (900.0, 500.0), (120.0, 120.0)]:
        trk.update((pt[0], pt[1], 40.0, 40.0), score=0.88)
        assert trk.state == TrackState.LOST
        assert trk.relock_streak == 1
        assert trk.confidence == 0.0

    # Consecutive spatially consistent hits DO re-lock and restore confidence.
    trk.update((125.0, 122.0, 40.0, 40.0), score=0.86)
    assert trk.state == TrackState.LOST and trk.relock_streak == 2 and trk.confidence == 0.0
    trk.update((128.0, 124.0, 40.0, 40.0), score=0.87)
    assert trk.state == TrackState.TRACKING
    assert trk.confidence == 0.87
    cx, cy, _, _ = trk.current_state()
    assert (cx, cy) == (128.0, 124.0)
