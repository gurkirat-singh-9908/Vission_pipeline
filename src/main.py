"""CLI entrypoint: live looping video with click/drag selection, ACP web lookup, physics occlusion handling, and sparse SAM 2 auditor."""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2

from .auditor import AuditorClient, extract_frames_to_jpeg
from .config import TrackerConfig, load_config
from .coords import BBox, TrackCSVWriter, bbox_iou, extract_record, format_terminal_line
from .frame_source import CameraSource, FrameDecodeError, FrameSource, VideoFileSource
from .geometry import ObjectStructure
from .kalman_tracker import KalmanTracker, TrackState
from .measurement import Candidate, measure_frame
from .metrics import PipelineMetrics
from .target_init import InitPrompt, InitResult, run_sam2_frame0_mask
from .target_model import TargetModel
from .viz import AnnotatedVideoWriter, build_overlay_state, render_frame

logger = logging.getLogger(__name__)
PKG_DIR = Path(__file__).resolve().parent.parent


def _parse_point(raw: str | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--init-point must be 'x,y', got '{raw}'")
    return (int(parts[0]), int(parts[1]))


def _parse_box(raw: str | None) -> BBox | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--init-box must be 'x,y,w,h', got '{raw}'")
    x, y, w, h = (int(p) for p in parts)
    if w <= 0 or h <= 0:
        raise ValueError(f"--init-box width and height must be positive, got '{raw}'")
    return (x, y, w, h)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Phase 1 single-object tracking pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--video", default=None, help="Override input video path (default source)")
    parser.add_argument(
        "--cam",
        type=int,
        default=None,
        help="Live webcam index (e.g. --cam 0); overrides --video when set",
    )
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV display windows")
    parser.add_argument("--debug", action="store_true", help="Enable debug overlays")
    parser.add_argument(
        "--loop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Loop video continuously (default: on in GUI, off in --headless)",
    )
    parser.add_argument(
        "--audit-every",
        type=int,
        default=None,
        help="Auditor check interval in frames (0 disables background auditor)",
    )
    parser.add_argument(
        "--acp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable async ACP web search (reuses master_acp.py)",
    )
    parser.add_argument("--init-point", default=None, help="Optional initial point as x,y")
    parser.add_argument("--init-box", default=None, help="Optional initial box as x,y,w,h")
    return parser.parse_args(argv)


def _setup_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _create_acp_client(model_id: str) -> Any | None:
    """Lazily import and construct `master_acp.ACPAnalyzer` without modifying v6 files."""
    if str(PKG_DIR) not in sys.path:
        sys.path.insert(0, str(PKG_DIR))
    try:
        from master_acp import ACPAnalyzer  # type: ignore[import-not-found]
    except ImportError as exc:
        logger.warning("ACP unavailable (%s); continuing locally.", exc)
        return None
    return ACPAnalyzer(cwd=str(PKG_DIR), model_id=model_id)


def _trigger_acp(
    acp: Any,
    job_id: int,
    frame_bgr: Any,
    bbox: BBox,
    model: TargetModel,
    struct: ObjectStructure | None,
    reason: str,
) -> bool:
    """Snapshot tight target crop + annotated scene and queue async ACP web search."""
    if acp is None:
        return False
    fh, fw = frame_bgr.shape[:2]
    bx, by, bw, bh = bbox
    x1, y1 = max(0, bx), max(0, by)
    x2, y2 = min(fw, bx + max(1, bw)), min(fh, by + max(1, bh))
    if x2 <= x1 or y2 <= y1:
        return False
    crop = frame_bgr[y1:y2, x1:x2].copy()
    annotated = frame_bgr.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    stats = model.build_acp_stats(bbox, struct)
    prev_lbl = model.label if model.label != "custom" else ""
    ok = bool(acp.analyze_async(job_id, crop, annotated, stats, reason=reason, prev_label=prev_lbl))
    if ok and reason == "initial":
        model.acp_status = "SEARCH"
    return ok


def _apply_auditor_decisions(
    auditor: AuditorClient,
    tracker: KalmanTracker,
    model: TargetModel,
    metrics: PipelineMetrics,
    tracker_history: dict[int, BBox],
    cache_dir: Path,
    slot_by_frame: dict[int, int],
    scale_xy: tuple[float, float],
) -> None:
    """Consume delayed auditor outputs and apply OK view updates or CORRECTION resets."""
    sx, sy = scale_xy
    for dec in auditor.evaluate_agreement(tracker_history):
        slot = slot_by_frame.get(dec.frame_idx)
        frame_path = (cache_dir / f"{slot:06d}.jpg") if slot is not None else None
        if dec.status == "OK":
            metrics.record_audit(agreed=True, corrected=False)
            if frame_path is not None and frame_path.exists():
                hist_frame = cv2.imread(str(frame_path))
                if hist_frame is not None:
                    ax, ay, aw, ah = dec.auditor_record.bbox
                    x1 = max(0, int(round(ax * sx)))
                    y1 = max(0, int(round(ay * sy)))
                    x2 = min(hist_frame.shape[1], int(round((ax + aw) * sx)))
                    y2 = min(hist_frame.shape[0], int(round((ay + ah) * sy)))
                    if x2 > x1 and y2 > y1:
                        model.update(hist_frame[y1:y2, x1:x2], bbox=dec.auditor_record.bbox)
        elif dec.status == "CORRECTION":
            metrics.record_audit(agreed=False, corrected=True)
            tracker.reinitialize_from_auditor(dec.auditor_record.bbox, dec.auditor_record.score)
            if frame_path is not None and frame_path.exists():
                hist_frame = cv2.imread(str(frame_path))
                if hist_frame is not None:
                    ax, ay, aw, ah = dec.auditor_record.bbox
                    x1 = max(0, int(round(ax * sx)))
                    y1 = max(0, int(round(ay * sy)))
                    x2 = min(hist_frame.shape[1], int(round((ax + aw) * sx)))
                    y2 = min(hist_frame.shape[0], int(round((ay + ah) * sy)))
                    if x2 > x1 and y2 > y1:
                        model.update(hist_frame[y1:y2, x1:x2], bbox=dec.auditor_record.bbox, force=True)
        else:
            metrics.record_audit(agreed=False, corrected=False)


def _should_switch_full_scene(
    fs_cand: Candidate | None,
    local_bbox: BBox,
    local_score: float,
    cfg: TrackerConfig,
    prev_hint: BBox | None,
    confirm_streak: int,
    *,
    size_area: float = 0.0,
    occluded_or_coasting: bool = False,
    baseline_score: float = 0.0,
) -> tuple[bool, BBox | None, int]:
    """Decide whether a random full-scene candidate should override the current track."""
    m_cfg = cfg.measurement
    if fs_cand is None or fs_cand.combined_score < m_cfg.full_scene_min_score:
        return False, None, 0
    if bbox_iou(fs_cand.bbox, local_bbox) >= 0.25:
        return False, None, 0
    # Reject tiny/oversized distractors that would trigger occlusion immediately after switching.
    if size_area > 0.0:
        area_ratio = (fs_cand.w * fs_cand.h) / max(1.0, size_area)
        if area_ratio < m_cfg.occlusion_min_area_ratio or area_ratio > m_cfg.occlusion_max_area_ratio:
            return False, None, 0
    # Never treat a missing/occluded local frame as score=0.0 or a distractor steals the track.
    ref_score = max(local_score, baseline_score * 0.85) if occluded_or_coasting else local_score
    margin = fs_cand.combined_score - ref_score
    if margin < m_cfg.full_scene_switch_margin:
        return False, None, 0
    # Instant snap-back only when not actively coasting/occluded and match is overwhelming.
    if not occluded_or_coasting and margin >= max(0.22, m_cfg.full_scene_switch_margin * 1.8):
        return True, None, 0
    if prev_hint is not None and bbox_iou(prev_hint, fs_cand.bbox) >= 0.35:
        streak = confirm_streak + 1
    else:
        streak = 1
    if streak >= max(1, m_cfg.full_scene_confirm_hits):
        return True, None, 0
    return False, fs_cand.bbox, streak


def run_pipeline(cfg: TrackerConfig, args: argparse.Namespace) -> int:
    """Execute the live-looping tracking pipeline."""
    is_live_cam = args.cam is not None
    video_path = args.video or cfg.paths.video
    audit_every = cfg.auditor.audit_every if args.audit_every is None else int(args.audit_every)
    auditor_enabled = cfg.auditor.enabled and audit_every > 0
    auditor_cfg = cfg.auditor.__class__(
        **{**cfg.auditor.__dict__, "enabled": auditor_enabled, "audit_every": max(0, audit_every)}
    )
    acp_enabled = cfg.acp.enabled if args.acp is None else bool(args.acp)
    loop_on = (not args.headless and not is_live_cam) if args.loop is None else bool(args.loop and not is_live_cam)

    init_point = _parse_point(args.init_point)
    init_box = _parse_box(args.init_box)
    pending_prompt: InitPrompt | None = (
        InitPrompt(point=init_point, box=init_box)
        if (init_point is not None or init_box is not None)
        else None
    )
    if args.headless and pending_prompt is None:
        logger.error("Headless mode requires --init-point x,y or --init-box x,y,w,h.")
        return 1

    try:
        source: FrameSource
        if is_live_cam:
            source = CameraSource(cam_index=int(args.cam), target_height=cfg.viz.target_height)
            logger.info("Live webcam mode active (low-freq scaled SAM 2 auditor: %s).", "ON" if auditor_enabled else "OFF")
        else:
            source = VideoFileSource(video_path, loop=loop_on, target_height=cfg.viz.target_height)
    except (FileNotFoundError, FrameDecodeError) as exc:
        logger.error("%s", exc)
        return 1

    metrics = PipelineMetrics(fps_window=cfg.metrics.fps_window)
    overlay = build_overlay_state(cfg.viz, debug=args.debug)
    auditor = AuditorClient(auditor_cfg, cfg.paths)
    tracker = KalmanTracker(cfg.kalman)
    model = TargetModel(cfg.target_model)
    tracker_history: dict[int, BBox] = {}
    slot_by_frame: dict[int, int] = {}
    aud_scale_xy: tuple[float, float] = (1.0, 1.0)
    aud_frame_map: list[int] = []
    cache_dir = Path(cfg.paths.cache_frames_dir)

    acp: Any | None = None
    acp_job_id = 0
    acp_last_ts = 0.0
    acp_init_area = 1.0

    rng = random.Random()
    fs_min = max(5, int(cfg.measurement.full_scene_min_interval))
    fs_max = max(fs_min, int(cfg.measurement.full_scene_max_interval))
    fs_countdown = rng.randint(fs_min, fs_max)
    fs_hint: BBox | None = None
    fs_streak = 0
    fs_flash_frames = 0

    ui: dict[str, object] = {"drag_start": None, "drag_cur": None, "pick": None, "drop": False}
    active = False
    sam2_status = "OFF"
    init_res: InitResult | None = None
    init_frame_idx = 0
    last_struct: ObjectStructure | None = None
    last_video_idx = -1

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        del flags, param
        if event == cv2.EVENT_RBUTTONDOWN:
            ui["drop"] = True
        elif event == cv2.EVENT_LBUTTONDOWN:
            ui["drag_start"] = (x, y)
            ui["drag_cur"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and ui["drag_start"] is not None:
            ui["drag_cur"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and ui["drag_start"] is not None:
            sx, sy = ui["drag_start"]  # type: ignore[misc]
            ui["drag_start"] = None
            ui["drag_cur"] = None
            dx, dy = abs(x - sx), abs(y - sy)
            if dx >= 10 and dy >= 10:
                ui["pick"] = InitPrompt(box=(min(sx, x), min(sy, y), dx, dy))
            else:
                ui["pick"] = InitPrompt(point=(x, y))

    writer: AnnotatedVideoWriter | None = None
    csv_writer: TrackCSVWriter | None = None
    try:
        frame0 = source.read_frame(0)
        fh, fw = frame0.shape[:2]
        writer = AnnotatedVideoWriter(cfg.paths.annotated_video, source.fps, (fw, fh), codec=cfg.viz.output_codec)
        csv_writer = TrackCSVWriter(cfg.paths.track_csv)

        if not args.headless:
            cv2.namedWindow(cfg.viz.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(
                cfg.viz.window_name,
                int(round(fw * cfg.viz.window_scale)),
                int(round(fh * cfg.viz.window_scale)),
            )
            cv2.setMouseCallback(cfg.viz.window_name, on_mouse)

        for idx, _ts, frame in source:
            t_frame_start = time.perf_counter()
            now_m = time.monotonic()

            if idx < last_video_idx:
                logger.info("Video looped back to frame 0")
                tracker_history.clear()
                if active and auditor_enabled and not is_live_cam and init_res is not None and init_frame_idx == 0:
                    auditor.start(
                        cache_dir,
                        init_res.prompt,
                        start_frame_idx=0,
                        frame_map=aud_frame_map,
                        scale_xy=aud_scale_xy,
                    )
            last_video_idx = idx

            if ui["drop"]:
                ui["drop"] = False
                auditor.stop()
                if acp is not None:
                    acp.cancel_inflight()
                tracker_history.clear()
                tracker = KalmanTracker(cfg.kalman)
                model = TargetModel(cfg.target_model)
                active = False
                init_res = None
                last_struct = None
                fs_hint, fs_streak = None, 0
                sam2_status = "OFF"
                logger.info("Target dropped; returning to IDLE live feed")

            pick_prompt: InitPrompt | None = pending_prompt
            pending_prompt = None
            if ui["pick"] is not None:
                pick_prompt = ui["pick"]  # type: ignore[assignment]
                ui["pick"] = None

            if pick_prompt is not None:
                try:
                    sam2_status = "ON"
                    init_res = run_sam2_frame0_mask(frame, pick_prompt, cfg.paths)
                    init_frame_idx = idx
                    model.initialize(frame, init_res.mask, init_res.bbox)
                    tracker.init_from_bbox(init_res.bbox, confidence=init_res.score)
                    last_struct = model.structure
                    tracker_history.clear()
                    fs_countdown = rng.randint(fs_min, fs_max)
                    fs_hint, fs_streak = None, 0
                    acp_init_area = max(1.0, float(init_res.bbox[2] * init_res.bbox[3]))
                    active = True

                    if auditor_enabled:
                        if is_live_cam:
                            auditor.start_live()
                            slot_by_frame = {}
                            aud_frame_map = []
                            aud_scale_xy = (1.0, 1.0)
                        else:
                            _, aud_frame_map, aud_scale_xy = extract_frames_to_jpeg(
                                video_path,
                                cache_dir,
                                jpeg_quality=auditor_cfg.jpeg_quality,
                                expected_frames=source.frame_count,
                                frame_stride=auditor_cfg.frame_stride,
                                max_side=auditor_cfg.max_side,
                                start_frame_idx=idx,
                                target_height=cfg.viz.target_height,
                            )
                            slot_by_frame = {real_i: slot_i for slot_i, real_i in enumerate(aud_frame_map)}
                            auditor.start(
                                cache_dir,
                                init_res.prompt,
                                start_frame_idx=idx,
                                frame_map=aud_frame_map,
                                scale_xy=aud_scale_xy,
                            )

                    if acp_enabled:
                        if acp is None:
                            acp = _create_acp_client(cfg.acp.model_id)
                        if acp is not None:
                            acp_job_id += 1
                            if _trigger_acp(acp, acp_job_id, frame, init_res.bbox, model, last_struct, "initial"):
                                acp_last_ts = now_m
                except (FileNotFoundError, ValueError, RuntimeError) as exc:
                    logger.error("Target init failed: %s", exc)
                    sam2_status = "OFF"
                    active = False
                    if args.headless:
                        return 1

            drag_rect = (
                (ui["drag_start"], ui["drag_cur"])  # type: ignore[assignment]
                if ui["drag_start"] is not None and ui["drag_cur"] is not None
                else None
            )

            if not active:
                rendered = render_frame(
                    frame,
                    None,
                    metrics.rolling_fps,
                    overlay,
                    frame_idx=idx,
                    debug=args.debug,
                    sam2_status=sam2_status,
                    auditor_status="OFF",
                    acp_status="OFF",
                    loop_on=loop_on,
                    drag_rect=drag_rect,
                )
                metrics.record_frame(time.perf_counter() - t_frame_start, "IDLE")
                if not args.headless:
                    cv2.imshow(cfg.viz.window_name, rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("d"), ord("D")):
                        ui["drop"] = True
                    elif not overlay.handle_key(key):
                        break
                continue

            # 0. Non-blocking ACP web-search poll.
            t0 = time.perf_counter()
            if acp is not None:
                acp_res = acp.poll_result()
                if acp_res and acp_res.get("_job_id") == acp_job_id:
                    if "_error" in acp_res:
                        if model.acp_status != "OK":
                            model.acp_status = "ERR"
                    else:
                        model.apply_acp_params(acp_res)
                        tracker.set_motion_prior(model.interaction_hint)
                        logger.info("ACP updated target: %s (%s/%s)", model.label, model.rigidity, model.interaction_hint)
            metrics.record_stage("acp_poll", time.perf_counter() - t0)

            # 1. Non-blocking auditor poll & delayed agreement check.
            t0 = time.perf_counter()
            if auditor_enabled:
                auditor.poll_results()
                _apply_auditor_decisions(
                    auditor,
                    tracker,
                    model,
                    metrics,
                    tracker_history,
                    cache_dir,
                    slot_by_frame,
                    aud_scale_xy,
                )
            metrics.record_stage("auditor_poll", time.perf_counter() - t0)

            # 2. Kalman predict.
            t0 = time.perf_counter()
            pred_state = tracker.predict(dt=1.0)
            cov_xy = tracker.innovation_cov_xy()
            metrics.record_stage("kalman_pred", time.perf_counter() - t0)

            # 3. Measurement inside search ROI (or downscaled full-frame when LOST).
            t0 = time.perf_counter()
            is_lost = tracker.state == TrackState.LOST
            is_coasting = tracker.state == TrackState.COASTING
            meas_res = measure_frame(
                frame,
                model,
                pred_state,
                cfg.measurement,
                full_frame=is_lost,
                coasting=is_coasting,
                cov_xy=None if is_lost else cov_xy,
                return_backproj=args.debug,
            )
            metrics.record_stage("measure", time.perf_counter() - t0)

            # 4. Random full-scene detection even while TRACKING/COASTING to prevent grid runaway.
            full_scene_switched = False
            t0 = time.perf_counter()
            if not is_lost and pick_prompt is None:
                fs_countdown -= 1
                if fs_countdown <= 0:
                    fs_countdown = rng.randint(fs_min, fs_max)
                    fs_flash_frames = 3
                    fs_res = measure_frame(
                        frame,
                        model,
                        pred_state,
                        cfg.measurement,
                        full_frame=True,
                        return_backproj=False,
                    )
                    cur_bbox = meas_res.best.bbox if meas_res.best is not None else (
                        int(round(pred_state[0] - 0.5 * pred_state[2])),
                        int(round(pred_state[1] - 0.5 * pred_state[3])),
                        max(1, int(round(pred_state[2]))),
                        max(1, int(round(pred_state[3]))),
                    )
                    cur_score = meas_res.best.combined_score if meas_res.best is not None else 0.0
                    do_switch, fs_hint, fs_streak = _should_switch_full_scene(
                        fs_res.best,
                        cur_bbox,
                        cur_score,
                        cfg,
                        fs_hint,
                        fs_streak,
                        size_area=model.size_stats.area,
                        occluded_or_coasting=(is_coasting or meas_res.occluded),
                        baseline_score=model.score_ema,
                    )
                    if do_switch and fs_res.best is not None:
                        tracker.relock_from_full_scene(fs_res.best.bbox, fs_res.best.appearance_score)
                        last_struct = fs_res.best.structure or last_struct
                        meas_res = fs_res
                        full_scene_switched = True
            metrics.record_stage("full_scene", time.perf_counter() - t0)

            # 5. Physics-weighted Kalman update / occlusion coasting / LOST state machine.
            t0 = time.perf_counter()
            occluded = False
            if pick_prompt is not None and init_res is not None:
                state_vec = tracker.current_state()
                conf = init_res.score
            elif full_scene_switched and meas_res.best is not None:
                state_vec = tracker.current_state()
                conf = meas_res.best.appearance_score
            elif meas_res.best is not None:
                c = meas_res.best
                was_lost = tracker.state == TrackState.LOST
                state_vec = tracker.update(
                    (c.cx, c.cy, c.w, c.h),
                    score=c.appearance_score,
                    occluded=meas_res.occluded,
                    structure_score=c.structure_score,
                )
                conf = tracker.confidence
                occluded = (tracker.state != TrackState.TRACKING) if was_lost else meas_res.occluded
                if not occluded and tracker.state == TrackState.TRACKING:
                    model.record_clean_score(c.appearance_score)
                    if c.structure is not None:
                        last_struct = c.structure
            else:
                occluded = True
                state_vec = tracker.update(None, score=0.0, occluded=True, structure_score=0.0)
                conf = tracker.confidence
            metrics.record_stage("kalman_upd", time.perf_counter() - t0)

            # 6. Build output record with center of object, center of mass, structure, physics weight.
            st_ref = last_struct
            if st_ref is not None:
                com_pt = (
                    state_vec[0] + st_ref.com_offset[0] * state_vec[2],
                    state_vec[1] + st_ref.com_offset[1] * state_vec[3],
                )
            else:
                com_pt = (state_vec[0], state_vec[1])
            rec = extract_record(
                idx,
                state_vec,
                tracker.state.value,
                conf,
                frame.shape[:2],
                com=com_pt,
                shape=st_ref.shape if st_ref is not None else "unknown",
                rigidity=model.rigidity,
                solidity=st_ref.solidity if st_ref is not None else 1.0,
                orientation_deg=st_ref.orientation_deg if st_ref is not None else 0.0,
                physics_weight=tracker.physics_weight,
                occluded=occluded,
                label=model.label,
            )
            tracker_history[idx] = rec.bbox
            csv_writer.write(rec)
            print(format_terminal_line(rec), flush=True)

            # Low-frequency live webcam single-frame audit.
            if is_live_cam and auditor_enabled and idx > 0 and idx % auditor_cfg.audit_every == 0:
                auditor.submit_live_frame(idx, frame, rec.bbox)

            # Close-up scale-up / periodic ACP web-search refresh.
            if acp is not None and tracker.state == TrackState.TRACKING and not occluded:
                cur_area = max(1.0, float(rec.bbox[2] * rec.bbox[3]))
                if cur_area < 0.5 * acp_init_area:
                    acp_init_area = cur_area
                if cur_area >= cfg.acp.closeup_area_ratio * acp_init_area and (now_m - acp_last_ts >= cfg.acp.closeup_cooldown_s):
                    acp_job_id += 1
                    if _trigger_acp(acp, acp_job_id, frame, rec.bbox, model, last_struct, "closeup"):
                        acp_init_area = cur_area
                        acp_last_ts = now_m
                elif now_m - acp_last_ts >= cfg.acp.refresh_s and not acp.is_busy:
                    acp_job_id += 1
                    if _trigger_acp(acp, acp_job_id, frame, rec.bbox, model, last_struct, "periodic"):
                        acp_last_ts = now_m

            # 7. Render annotated frame and write video.
            t0 = time.perf_counter()
            aud_rec = auditor.get_result(idx) if auditor_enabled else None
            rendered = render_frame(
                frame,
                rec,
                metrics.rolling_fps,
                overlay,
                frame_idx=idx,
                debug=args.debug,
                roi=meas_res.roi,
                prediction=pred_state,
                measurement_bbox=meas_res.best.bbox if meas_res.best is not None else None,
                backproj=meas_res.backproj,
                auditor_bbox=aud_rec.bbox if aud_rec is not None else None,
                target_mask=init_res.mask if (pick_prompt is not None and init_res is not None) else None,
                structure_contour=st_ref.contour if st_ref is not None else None,
                sam2_status=sam2_status,
                auditor_status=auditor.status_label,
                acp_status=model.acp_status if acp_enabled else "OFF",
                full_scene_flash=fs_flash_frames > 0,
                approx_size_m=model.approx_size_m,
                loop_on=loop_on,
                drag_rect=drag_rect,
            )
            if fs_flash_frames > 0:
                fs_flash_frames -= 1
            writer.write(rendered)
            metrics.record_stage("viz_write", time.perf_counter() - t0)
            metrics.record_frame(time.perf_counter() - t_frame_start, rec.state)

            if not args.headless:
                cv2.imshow(cfg.viz.window_name, rendered)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("d"), ord("D")):
                    ui["drop"] = True
                elif not overlay.handle_key(key):
                    logger.info("Quit requested by user at frame %d", idx)
                    break

        print(metrics.summary())
        return 0
    except KeyboardInterrupt as exc:
        logger.info("%s", exc)
        return 130
    except (FileNotFoundError, FrameDecodeError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    finally:
        auditor.stop()
        if acp is not None:
            acp.close()
        source.close()
        if writer is not None:
            writer.close()
        if csv_writer is not None:
            csv_writer.close()
        if not args.headless:
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    _setup_logging(cfg.metrics.log_level)
    return run_pipeline(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
