"""Search-ROI HSV back-projection, CamShift/contour measurement, structure & occlusion gating."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import MeasurementConfig
from .coords import BBox, bbox_center
from .geometry import ObjectStructure, extract_structure
from .target_model import TargetModel

_KERNEL_CACHE: dict[int, np.ndarray] = {}


def _get_ellipse_kernel(ksize: int) -> np.ndarray:
    k = max(1, ksize | 1)
    ker = _KERNEL_CACHE.get(k)
    if ker is None:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        _KERNEL_CACHE[k] = ker
    return ker


@dataclass(frozen=True)
class Candidate:
    """Single candidate object measurement in full-frame pixel coordinates."""

    cx: float
    cy: float
    w: float
    h: float
    bbox: BBox
    appearance_score: float
    structure_score: float
    combined_score: float
    gate_dist: float
    source: str  # "camshift" | "contour"
    structure: ObjectStructure | None = None


@dataclass(frozen=True)
class MeasurementResult:
    """Output of one measurement pass over a video frame."""

    best: Candidate | None
    candidates: list[Candidate]
    roi: BBox
    backproj: np.ndarray | None
    occluded: bool = False


def compute_search_roi(
    cx: float,
    cy: float,
    w: float,
    h: float,
    frame_shape: tuple[int, int],
    scale: float,
    min_size: int,
) -> BBox:
    """Build a clamped `(x, y, w, h)` search ROI around `(cx, cy, w, h)`."""
    fh, fw = frame_shape
    rw = min(fw, max(min_size, int(round(max(1.0, w) * scale))))
    rh = min(fh, max(min_size, int(round(max(1.0, h) * scale))))
    x = max(0, min(fw - rw, int(round(cx - 0.5 * rw))))
    y = max(0, min(fh - rh, int(round(cy - 0.5 * rh))))
    return (x, y, rw, rh)


def _passes_shape_filter(
    w: float,
    h: float,
    model: TargetModel,
    cfg: MeasurementConfig,
    *,
    full_frame: bool = False,
) -> bool:
    """Check candidate area and aspect ratio against initialized target statistics."""
    if w < 2.0 or h < 2.0:
        return False
    area_ratio = (w * h) / max(1.0, model.size_stats.area)
    min_ar = cfg.occlusion_min_area_ratio if full_frame else cfg.min_area_ratio
    max_ar = cfg.occlusion_max_area_ratio if full_frame else cfg.max_area_ratio
    if area_ratio < min_ar or area_ratio > max_ar:
        return False
    rel_aspect = (w / max(1e-3, h)) / max(1e-3, model.size_stats.aspect_ratio)
    return cfg.min_aspect_ratio <= rel_aspect <= cfg.max_aspect_ratio


def _mahalanobis_distance(dx: float, dy: float, cov_xy: np.ndarray | None) -> float:
    """Compute 2D Mahalanobis distance for center innovation `(dx, dy)`."""
    if cov_xy is None or cov_xy.shape != (2, 2):
        return float(np.hypot(dx, dy))
    diff = np.array([dx, dy], dtype=np.float64)
    try:
        inv_cov = np.linalg.inv(cov_xy.astype(np.float64) + np.eye(2) * 1e-3)
        return float(np.sqrt(max(0.0, float(diff.T @ inv_cov @ diff))))
    except np.linalg.LinAlgError:
        return float(np.hypot(dx, dy))


def _is_occluded(cand: Candidate | None, model: TargetModel, cfg: MeasurementConfig) -> bool:
    """Flag suspected partial/full occlusion from missing measurement, score/area/structure drop."""
    if cand is None:
        return True
    if cand.appearance_score < min(0.58, model.score_ema * cfg.occlusion_score_drop_ratio):
        return True
    area_ratio = (cand.w * cand.h) / max(1.0, model.size_stats.area)
    if area_ratio < cfg.occlusion_min_area_ratio or area_ratio > cfg.occlusion_max_area_ratio:
        return True
    if model.structure is not None and cand.structure_score < cfg.occlusion_min_structure:
        return True
    return False


def measure_frame(
    frame_bgr: np.ndarray,
    model: TargetModel,
    pred_state: tuple[float, float, float, float],
    cfg: MeasurementConfig,
    *,
    full_frame: bool = False,
    coasting: bool = False,
    cov_xy: np.ndarray | None = None,
    return_backproj: bool = False,
    frame_gray: np.ndarray | None = None,
) -> MeasurementResult:
    """Locate, structurally score, and gate the best target measurement on `frame_bgr`."""
    fh, fw = frame_bgr.shape[:2]
    pred_cx, pred_cy, pred_w, pred_h = pred_state

    if full_frame:
        roi: BBox = (0, 0, fw, fh)
        # Downscale large frames for 4x faster full-scene back-projection & contours.
        fs_scale = min(1.0, 640.0 / float(max(fh, fw)))
        if fs_scale < 0.99:
            sw = max(32, int(round(fw * fs_scale)))
            sh = max(32, int(round(fh * fs_scale)))
            work_bgr = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            inv_sx, inv_sy = fw / float(sw), fh / float(sh)
        else:
            work_bgr = frame_bgr
            inv_sx = inv_sy = 1.0
    else:
        scale = cfg.roi_scale_coasting if coasting else cfg.roi_scale
        roi = compute_search_roi(pred_cx, pred_cy, pred_w, pred_h, (fh, fw), scale, cfg.min_roi_size)
        rx, ry, rw, rh = roi
        work_bgr = frame_bgr[ry : ry + rh, rx : rx + rw]
        inv_sx = inv_sy = 1.0

    rx, ry, rw, rh = roi
    work_hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    bp = model.backproject(work_hsv)

    _, bp_bin = cv2.threshold(bp, cfg.backproj_threshold, 255, cv2.THRESH_BINARY)
    kernel = _get_ellipse_kernel(cfg.morph_kernel)
    bp_clean = cv2.morphologyEx(bp_bin, cv2.MORPH_OPEN, kernel)
    bp_clean = cv2.morphologyEx(bp_clean, cv2.MORPH_CLOSE, kernel)

    raw_boxes: list[tuple[BBox, str]] = []
    if cfg.use_camshift and not full_frame:
        init_w = max(4, min(rw, int(round(pred_w))))
        init_h = max(4, min(rh, int(round(pred_h))))
        init_x = max(0, min(rw - init_w, int(round(pred_cx - rx - 0.5 * init_w))))
        init_y = max(0, min(rh - init_h, int(round(pred_cy - ry - 0.5 * init_h))))
        term = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
        try:
            _, cs_win = cv2.CamShift(bp_clean, (init_x, init_y, init_w, init_h), term)
            cx_w, cy_w, cw_w, ch_w = cs_win
            if cw_w > 2 and ch_w > 2:
                raw_boxes.append(((rx + cx_w, ry + cy_w, cw_w, ch_w), "camshift"))
        except cv2.error:
            pass

    contours, _ = cv2.findContours(bp_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    limit = cfg.lost_max_candidates if full_frame else 6
    for cnt in contours[:limit]:
        x, y, w, h = cv2.boundingRect(cnt)
        if full_frame and (inv_sx != 1.0 or inv_sy != 1.0):
            bx_f = int(round(x * inv_sx))
            by_f = int(round(y * inv_sy))
            bw_f = max(1, int(round(w * inv_sx)))
            bh_f = max(1, int(round(h * inv_sy)))
            raw_boxes.append(((bx_f, by_f, bw_f, bh_f), "contour"))
        else:
            raw_boxes.append(((rx + x, ry + y, w, h), "contour"))

    max_px_dist = max(cfg.min_pixel_dist, cfg.max_pixel_dist_factor * max(pred_w, pred_h))
    min_score = cfg.relock_min_appearance_score if full_frame else cfg.min_appearance_score
    raw_w_str = model.structure_weight if model.structure_weight is not None else cfg.structure_score_weight
    w_str = max(0.0, min(0.5, float(raw_w_str)))
    w_app = 1.0 - w_str

    accepted: list[Candidate] = []
    all_candidates: list[Candidate] = []
    for box, src in raw_boxes:
        bx, by, bw, bh = box
        bx = max(0, min(fw - 1, bx))
        by = max(0, min(fh - 1, by))
        bw = max(1, min(fw - bx, bw))
        bh = max(1, min(fh - by, bh))
        clamped_box: BBox = (bx, by, bw, bh)

        if not _passes_shape_filter(float(bw), float(bh), model, cfg, full_frame=full_frame):
            continue

        ccx, ccy = bbox_center(clamped_box)
        dx, dy = ccx - pred_cx, ccy - pred_cy
        px_dist = float(np.hypot(dx, dy))
        m_dist = _mahalanobis_distance(dx, dy, cov_xy)

        # Gate distance before expensive appearance/structure work on local frames.
        if not full_frame:
            gate_ok = m_dist <= cfg.max_mahalanobis_dist if cov_xy is not None else px_dist <= max_px_dist
            if not gate_ok or px_dist > max_px_dist:
                continue

        crop = frame_bgr[by : by + bh, bx : bx + bw]
        if full_frame and (inv_sx != 1.0 or inv_sy != 1.0):
            sx1 = max(0, int(round(bx / inv_sx)))
            sy1 = max(0, int(round(by / inv_sy)))
            sx2 = min(bp_clean.shape[1], max(sx1 + 1, int(round((bx + bw) / inv_sx))))
            sy2 = min(bp_clean.shape[0], max(sy1 + 1, int(round((by + bh) / inv_sy))))
            local_bp = cv2.resize(bp_clean[sy1:sy2, sx1:sx2], (bw, bh), interpolation=cv2.INTER_NEAREST)
            local_prob = cv2.resize(bp[sy1:sy2, sx1:sx2], (bw, bh), interpolation=cv2.INTER_LINEAR)
        else:
            lx, ly = max(0, bx - rx), max(0, by - ry)
            local_bp = bp_clean[ly : ly + bh, lx : lx + bw]
            local_prob = bp[ly : ly + bh, lx : lx + bw]
            if local_bp.shape[:2] != crop.shape[:2]:
                local_bp = None
                local_prob = None

        app_score = model.appearance_score(crop, local_bp)
        if app_score < min_score:
            continue

        # Only compute structure, moments, and CoM for surviving candidates.
        com_mask = cv2.bitwise_and(local_prob, local_bp) if (local_prob is not None and local_bp is not None) else local_bp
        c_gray = frame_gray[by : by + bh, bx : bx + bw] if frame_gray is not None else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        struct = extract_structure(
            com_mask,
            clamped_box,
            None,
            crop_gray=c_gray,
            include_contour=not full_frame,
        )

        str_score = model.structure_score(struct)
        comb_score = w_app * app_score + w_str * str_score

        cand = Candidate(
            cx=ccx,
            cy=ccy,
            w=float(bw),
            h=float(bh),
            bbox=clamped_box,
            appearance_score=app_score,
            structure_score=str_score,
            combined_score=comb_score,
            gate_dist=m_dist if cov_xy is not None else px_dist,
            source=src,
            structure=struct,
        )
        all_candidates.append(cand)
        accepted.append(cand)

    best: Candidate | None = None
    if accepted:
        if full_frame:
            best = max(accepted, key=lambda c: c.combined_score)
        else:
            best = max(
                accepted,
                key=lambda c: c.combined_score - cfg.dist_penalty_weight * min(c.gate_dist, cfg.max_mahalanobis_dist),
            )

    occluded = (best is None) if full_frame else _is_occluded(best, model, cfg)
    return MeasurementResult(
        best=best,
        candidates=all_candidates,
        roi=roi,
        backproj=bp if return_backproj else None,
        occluded=occluded,
    )
