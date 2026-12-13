from dataclasses import dataclass, field
import json
import os
import threading
import cv2
import numpy as np

from appearance_shape import (
    CHROMA_BINS,
    COLOR_BINS,
    DeformablePatchGrid,
    ShapeGuesser,
    bayes_color_lut,
    degraded_color_bins,
    estimate_light_and_flatten,
    foreground_mask,
    shift_l_channel,
)
from physics_motion import BackgroundMotionFilter, CausalMover, DistractorBank, PhysicsTracker, clamp_bbox

PATCH_SZ = 48
CTX_SCALE = 1.5


@dataclass
class TrackResult:
    bbox: tuple[float, float, float, float]
    center_px: tuple[float, float]
    contour: np.ndarray | None
    score: float
    psr: float
    color_score: float
    patch_score: float
    shape_sim: float
    shape_guess: str
    rigidity: str
    light_dir: tuple[float, float]
    velocity: tuple[float, float]
    is_stationary: bool
    state: str
    label: str
    acp_status: str = "idle"
    approx_size_m: list[float] | None = None
    notes: str = ""
    patch_pts: list[tuple[int, int]] = field(default_factory=list)
    distractors: list[tuple[float, float, float, float]] = field(default_factory=list)
    mover_bbox: tuple[float, float, float, float] | None = None
    mover_active: bool = False
    miss: int = 0
    coasting: bool = False  # True when this frame is a prediction-only hold (no fresh detection)


def _hann2d(sz: int) -> np.ndarray:
    h = np.hanning(sz).astype(np.float32)
    return np.outer(h, h)


def _gauss2d(sz: int, sigma: float = 4.0) -> np.ndarray:
    y, x = np.ogrid[:sz, :sz]
    c = sz / 2.0
    g = np.exp(-((y - c) ** 2 + (x - c) ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    return g / max(1e-6, float(g.max()))


_HANN = _hann2d(PATCH_SZ)
_G_FFT = np.fft.fft2(_gauss2d(PATCH_SZ)).astype(np.complex64)
_ORB = cv2.ORB_create(nfeatures=120, fastThreshold=12)


def _clip_box(bbox: tuple[float, float, float, float], W: int, H: int) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    x1 = max(0, min(W - 12, int(round(x))))
    y1 = max(0, min(H - 12, int(round(y))))
    w_i = max(12, min(W - x1, int(round(w))))
    h_i = max(12, min(H - y1, int(round(h))))
    return x1, y1, w_i, h_i


def _search_window(cw: float, ch: float, extra_margin: float = 0.0) -> tuple[int, int]:
    """Search patch size with minimum margin for skinny/aspect-extreme or fast-moving objects."""
    base = max(cw, ch)
    pad = max(0.0, float(extra_margin))
    pw = max(int(round(cw * CTX_SCALE + pad)), int(round(0.75 * base + pad)), 84)
    ph = max(int(round(ch * CTX_SCALE + pad)), int(round(0.75 * base + pad)), 84)
    return max(16, pw), max(16, ph)


def _crop_context(arr: np.ndarray, cx: float, cy: float, cw: float, ch: float, extra_margin: float = 0.0) -> np.ndarray:
    pw, ph = _search_window(cw, ch, extra_margin=extra_margin)
    return cv2.getRectSubPix(arr, (pw, ph), (float(cx), float(cy)))


def _crop_inside(arr: np.ndarray, cx: float, cy: float, cw: float, ch: float, extra_margin: float = 0.0) -> tuple[np.ndarray, float, float, int, int]:
    """Search patch that is always a real crop of the frame (no border reflection).

    `getRectSubPix` mirrors pixels at the frame border; a mirrored border is a strong
    synthetic edge that MOSSE happily locks onto (recorded t-sessions: box climbing the
    top/right frame edge). Shifting the window inside the frame removes that artifact.
    Returns (patch, patch_center_x, patch_center_y, pw, ph).
    """
    H, W = arr.shape[:2]
    pw, ph = _search_window(cw, ch, extra_margin=extra_margin)
    pw, ph = min(max(16, pw), W), min(max(16, ph), H)
    x_in = cx - pw * 0.5
    y_in = cy - ph * 0.5
    if x_in >= 0.0 and y_in >= 0.0 and x_in + pw <= W and y_in + ph <= H:
        # Fully inside: keep the interpolated crop (matches the original PSR scale exactly).
        return cv2.getRectSubPix(arr, (pw, ph), (float(cx), float(cy))), float(cx), float(cy), pw, ph
    x0 = float(np.clip(cx - pw * 0.5, 0.0, max(0.0, W - pw)))
    y0 = float(np.clip(cy - ph * 0.5, 0.0, max(0.0, H - ph)))
    patch = arr[int(round(y0)) : int(round(y0)) + ph, int(round(x0)) : int(round(x0)) + pw]
    if patch.shape[0] != ph or patch.shape[1] != pw:
        patch = cv2.copyMakeBorder(patch, 0, ph - patch.shape[0], 0, pw - patch.shape[1], cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(patch), x0 + pw * 0.5, y0 + ph * 0.5, pw, ph


def _mosse_psr(resp: np.ndarray, py: int, px: int) -> float:
    h, w = resp.shape
    mask = np.ones((h, w), dtype=bool)
    mask[max(0, py - 4) : min(h, py + 5), max(0, px - 4) : min(w, px + 5)] = False
    side = resp[mask]
    return float((resp[py, px] - side.mean()) / (side.std() + 1e-6))


def _rand_warp(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    ang, sc = float(rng.uniform(-0.12, 0.12)), float(rng.uniform(0.92, 1.08))
    c, s = sc * np.cos(ang), sc * np.sin(ang)
    M = np.array([[c, -s, 0.0], [s, c, 0.0]], dtype=np.float32)
    M[:, 2] = [w * 0.5 - (M[0, 0] * w * 0.5 + M[0, 1] * h * 0.5),
               h * 0.5 - (M[1, 0] * w * 0.5 + M[1, 1] * h * 0.5)]
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def _gray_edge(bgr_or_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY) if bgr_or_gray.ndim == 3 else bgr_or_gray
    gf = g.astype(np.float32)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    return gf, np.hypot(gx, gy)


def _make_sub_halves(roi_bgr: np.ndarray) -> list[tuple[tuple[float, float], np.ndarray, np.ndarray]]:
    """Build two unoccluded anchor halves (top/bottom or left/right) for grip-occlusion tolerance."""
    h, w = roi_bgr.shape[:2]
    if h < 18 or w < 14:
        return []
    halves = []
    if h >= w:
        sh = max(8, int(round(0.40 * h)))
        slices = [((0.0, -0.30), roi_bgr[:sh, :]), ((0.0, 0.30), roi_bgr[h - sh :, :])]
    else:
        sw = max(8, int(round(0.40 * w)))
        slices = [((-0.30, 0.0), roi_bgr[:, :sw]), ((0.30, 0.0), roi_bgr[:, w - sw :])]
    for off_frac, sub in slices:
        sc = min(1.0, 28.0 / max(1, sub.shape[0], sub.shape[1]))
        sub_s = sub if sc == 1.0 else cv2.resize(sub, (max(6, int(round(sub.shape[1] * sc))), max(6, int(round(sub.shape[0] * sc)))))
        if sub_s.shape[0] < 6 or sub_s.shape[1] < 6:
            continue
        g, e = _gray_edge(sub_s)
        if e.std() < 1.5 and g.std() < 2.0:
            continue
        halves.append((off_frac, g, e))
    return halves


class CustomObjectModel:
    """First-principles self-learning tracker: subject edges/template + degraded LAB + partial shape + LBP + MOSSE + Kalman + inferred CausalMover."""

    def __init__(self):
        self._lock = threading.RLock()
        self.shape_guesser = ShapeGuesser()
        self.patch_grid = DeformablePatchGrid()
        self.physics = PhysicsTracker(0.0, 0.0, 20.0, 20.0)
        self.bg_motion = BackgroundMotionFilter()
        self.distractors = DistractorBank(max_tracks=4)
        self.causal_mover = CausalMover()
        self.reset()

    def reset(self):
        self.active = False
        self.label = "custom"
        self.acp_status = "idle"
        self.rigidity = "rigid"
        self.interaction_hint = "unknown"
        self.notes = ""
        self.approx_size_m: list[float] | None = None
        self.bbox = [0.0, 0.0, 0.0, 0.0]
        self.wh0 = (0.0, 0.0)
        self.scale_s = 1.0  # slow, wh0-anchored object scale state (MOSSE is scale-invariant)
        self.miss = 0
        self.frame_idx = 0
        self.color_weight = 0.30
        self.texture_weight = 0.30
        self.shape_weight = 0.30
        self.lr = 0.07
        self.scale_adapt = True
        self.lam = 1e-3
        self.light_dir = (0.0, -1.0)
        self.light_str = 0.0
        self.lut0 = np.full(COLOR_BINS, 0.5, dtype=np.float32)
        self.lut = self.lut0.copy()
        self.chroma_lut0 = np.full(CHROMA_BINS, 0.5, dtype=np.float32)
        self.chroma_lut = self.chroma_lut0.copy()
        self.A = np.zeros((3, PATCH_SZ, PATCH_SZ), dtype=np.complex64)
        self.B = np.zeros((PATCH_SZ, PATCH_SZ), dtype=np.float32)
        self.A0, self.B0 = self.A.copy(), self.B.copy()
        self.tpl_bgr: np.ndarray | None = None
        self.halves: list[tuple[tuple[float, float], np.ndarray, np.ndarray]] = []
        self.orb_kp, self.orb_des = None, None
        self.lk_pts: np.ndarray | None = None
        self.last_psr = 0.0
        self.last_color = 0.0
        self.last_patch = 0.0
        self.last_shape_sim = 1.0
        self.last_score = 0.0
        self.color_sep = 0.25
        self.fg_l_med = 128.0
        self.last_patch_pts: list[tuple[int, int]] = []
        self._chroma_buf: np.ndarray | None = None
        self.shape_guesser.reset()
        self.patch_grid.reset()
        self.bg_motion.reset()
        self.distractors.reset()
        self.causal_mover.reset()

    def _color_prob(self, bgr: np.ndarray, l_override: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d_bins, c_bins = degraded_color_bins(bgr, l_override=l_override)
        p = 0.55 * self.lut[d_bins] + 0.45 * self.chroma_lut[c_bins]
        return p, d_bins, c_bins

    def _patch_features(self, bgr_patch: np.ndarray) -> np.ndarray:
        if bgr_patch.shape[0] != PATCH_SZ or bgr_patch.shape[1] != PATCH_SZ:
            bgr_patch = cv2.resize(bgr_patch, (PATCH_SZ, PATCH_SZ), interpolation=cv2.INTER_LINEAR)
        prob_patch, _, _ = self._color_prob(bgr_patch)
        gray = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        log_g = np.log1p(gray)
        ch0 = (log_g - log_g.mean()) / (log_g.std() + 1e-5)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ch1 = (mag - mag.mean()) / (mag.std() + 1e-5)
        ch2 = (prob_patch.astype(np.float32) - 0.5) * 2.0
        return np.stack([ch0, ch1, ch2], axis=0) * _HANN[None, :, :]

    def learn_from_roi(self, frame: np.ndarray, bbox: tuple[float, float, float, float], label: str = "custom") -> dict:
        with self._lock:
            return self._learn_from_roi_locked(frame, bbox, label)

    def _learn_from_roi_locked(self, frame: np.ndarray, bbox: tuple[float, float, float, float], label: str = "custom") -> dict:
        self.reset()
        H, W = frame.shape[:2]
        x, y, w, h = _clip_box(bbox, W, H)
        fg_roi, (tx, ty, tw, th), _ = self.shape_guesser.extract_from_roi(frame, (x, y, w, h))
        self.bbox = [float(tx), float(ty), float(tw), float(th)]
        self.wh0 = (float(tw), float(th))
        self.label = label
        if self.shape_guesser.guess == "deformable":
            self.rigidity = "deformable"
            self.shape_weight, self.texture_weight = 0.15, 0.50

        roi_bgr = frame[ty : ty + th, tx : tx + tw]
        self.tpl_bgr = roi_bgr.copy()
        self.halves = _make_sub_halves(roi_bgr)
        roi_l = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)[..., 0]
        self.fg_l_med = float(np.median(roi_l[fg_roi])) if (fg_roi.shape == (th, tw) and fg_roi.any()) else float(np.median(roi_l))
        self.light_dir, self.light_str, l_flat_roi = estimate_light_and_flatten(roi_bgr, fg_roi if fg_roi.shape == (th, tw) else None)

        d_bins, c_bins = degraded_color_bins(frame)
        d_roi, _ = degraded_color_bins(roi_bgr, l_override=l_flat_roi)
        d_bins[ty : ty + th, tx : tx + tw] = d_roi

        bx1, by1 = max(0, int(round(tx - 0.4 * tw))), max(0, int(round(ty - 0.4 * th)))
        bx2, by2 = min(W, int(round(tx + 1.4 * tw))), min(H, int(round(ty + 1.4 * th)))
        ring_mask = np.ones((by2 - by1, bx2 - bx1), dtype=bool)
        rx1, ry1 = tx - bx1, ty - by1
        if fg_roi.shape == (th, tw):
            ring_mask[ry1 : ry1 + th, rx1 : rx1 + tw] &= ~fg_roi
            dfg, cfg = d_roi[fg_roi], c_bins[ty : ty + th, tx : tx + tw][fg_roi]
        else:
            ring_mask[ry1 : ry1 + th, rx1 : rx1 + tw] = False
            dfg, cfg = d_roi.ravel(), c_bins[ty : ty + th, tx : tx + tw].ravel()

        g_mask = np.ones((H, W), dtype=bool)
        g_mask[ty : ty + th, tx : tx + tw] = False
        dbg = np.concatenate([d_bins[by1:by2, bx1:bx2][ring_mask], d_bins[::3, ::3][g_mask[::3, ::3]]])
        cbg = np.concatenate([c_bins[by1:by2, bx1:bx2][ring_mask], c_bins[::3, ::3][g_mask[::3, ::3]]])
        if dbg.size < 16:
            dbg, cbg = d_bins[::4, ::4].ravel(), c_bins[::4, ::4].ravel()

        self.lut0 = bayes_color_lut(dfg, dbg, COLOR_BINS)
        self.lut = self.lut0.copy()
        self.chroma_lut0 = bayes_color_lut(cfg, cbg, CHROMA_BINS)
        self.chroma_lut = self.chroma_lut0.copy()

        fg_prob_m = float((0.55 * self.lut0[dfg] + 0.45 * self.chroma_lut0[cfg]).mean()) if dfg.size else 0.5
        bg_prob_m = float((0.55 * self.lut0[dbg] + 0.45 * self.chroma_lut0[cbg]).mean()) if dbg.size else 0.5
        self.color_sep = fg_prob_m - bg_prob_m
        self.color_weight = float(np.clip(0.18 + 0.50 * self.color_sep, 0.18, 0.55))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi_g = gray[ty : ty + th, tx : tx + tw]
        self.patch_grid.init(roi_bgr, roi_g, c_bins[ty : ty + th, tx : tx + tw], fg_roi)
        self.physics.reset(tx + tw * 0.5, ty + th * 0.5, tw, th)

        cx, cy = tx + tw * 0.5, ty + th * 0.5
        patch_bgr = _crop_context(frame, cx, cy, tw, th)
        rng = np.random.default_rng(42)
        A, B = np.zeros_like(self.A), np.zeros_like(self.B)
        for i in range(9):
            pb = patch_bgr if i == 0 else _rand_warp(patch_bgr, rng)
            F = np.fft.fft2(self._patch_features(pb), axes=(-2, -1))
            A += _G_FFT[None, :, :] * np.conj(F)
            B += np.sum((F * np.conj(F)).real, axis=0)
        self.A0, self.B0 = A / 9.0, B / 9.0
        self.A, self.B = self.A0.copy(), self.B0.copy()

        mask_u8 = (fg_roi.astype(np.uint8) * 255) if fg_roi.shape == (th, tw) else None
        self.orb_kp, self.orb_des = _ORB.detectAndCompute(roi_g, mask_u8)
        pts = cv2.goodFeaturesToTrack(roi_g, 40, 0.01, 5, mask=mask_u8)
        self.lk_pts = None if pts is None else pts.astype(np.float32) + np.array([[[tx, ty]]], np.float32)

        self.last_psr, self.last_color, self.last_patch, self.last_score, self.active = 10.0, fg_prob_m, 1.0, 1.0, True
        return {
            "shape_guess": self.shape_guesser.guess,
            "light_dir": [round(v, 2) for v in self.light_dir],
            "light_str": round(self.light_str, 2),
            "color_sep": round(self.color_sep, 3),
            "patches": len(self.patch_grid.patches),
            "orb_kps": 0 if self.orb_des is None else int(len(self.orb_des)),
            **{k: round(v, 3) for k, v in self.shape_guesser.metrics.items()},
        }

    def apply_acp_params(self, params: dict):
        with self._lock:
            if not params:
                return
            if params.get("name"):
                self.label = str(params["name"])[:40]
            rig = str(params.get("rigidity", "")).lower()
            if rig in ("rigid", "articulated", "deformable"):
                self.rigidity = rig
            hint = str(params.get("interaction_hint", "")).lower()
            if hint in ("hand_carried", "autonomous", "static"):
                self.interaction_hint = hint
            fw = params.get("feature_weights")
            if isinstance(fw, dict):
                if "color" in fw:
                    self.color_weight = float(np.clip(float(fw["color"]), 0.12, 0.70))
                if "texture" in fw:
                    self.texture_weight = float(np.clip(float(fw["texture"]), 0.12, 0.70))
                if "shape" in fw:
                    self.shape_weight = float(np.clip(float(fw["shape"]), 0.05, 0.60))
            elif "color_weight" in params:
                self.color_weight = float(np.clip(float(params["color_weight"]), 0.12, 0.70))
            if "learning_rate" in params:
                self.lr = float(np.clip(float(params["learning_rate"]), 0.01, 0.18))
            if "scale_adapt" in params:
                self.scale_adapt = bool(params["scale_adapt"])
            sz = params.get("approx_size_m")
            if isinstance(sz, list) and len(sz) == 3:
                self.approx_size_m = [float(v) for v in sz]
            self.notes = str(params.get("notes", ""))[:120]
            self.acp_status = f"ready:{self.label}"

    @staticmethod
    def _eval_mosse_mats(
        bgr_p: np.ndarray, lut: np.ndarray, chroma_lut: np.ndarray,
        A: np.ndarray, B: np.ndarray, A0: np.ndarray, B0: np.ndarray, lam: float, use_anchor: bool = False,
    ) -> tuple[np.ndarray, float, tuple[int, int]]:
        if bgr_p.shape[0] != PATCH_SZ or bgr_p.shape[1] != PATCH_SZ:
            bgr_p = cv2.resize(bgr_p, (PATCH_SZ, PATCH_SZ), interpolation=cv2.INTER_LINEAR)
        d_bins, c_bins = degraded_color_bins(bgr_p)
        prob_p = 0.55 * lut[d_bins] + 0.45 * chroma_lut[c_bins]
        gray = cv2.cvtColor(bgr_p, cv2.COLOR_BGR2GRAY).astype(np.float32)
        log_g = np.log1p(gray)
        ch0 = (log_g - log_g.mean()) / (log_g.std() + 1e-5)
        gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ch1 = (mag - mag.mean()) / (mag.std() + 1e-5)
        ch2 = (prob_p.astype(np.float32) - 0.5) * 2.0
        F = np.fft.fft2(np.stack([ch0, ch1, ch2], axis=0) * _HANN[None, :, :], axes=(-2, -1))
        R_on = np.fft.ifft2(np.sum((A / (B + lam)[None, :, :]) * F, axis=0)).real
        if float(B0.max()) > 0:
            R_0 = np.fft.ifft2(np.sum((A0 / (B0 + lam)[None, :, :]) * F, axis=0)).real
            R = R_0 if use_anchor else (0.65 * R_on + 0.35 * R_0)
        else:
            R = R_on
        py, px = np.unravel_index(np.argmax(R), R.shape)
        return R, _mosse_psr(R, int(py), int(px)), (int(py), int(px))

    def _eval_mosse(self, bgr_p: np.ndarray, use_anchor: bool = False) -> tuple[np.ndarray, float, tuple[int, int]]:
        return self._eval_mosse_mats(bgr_p, self.lut, self.chroma_lut, self.A, self.B, self.A0, self.B0, self.lam, use_anchor)

    def _lk_delta(self, prev_gray: np.ndarray | None, gray: np.ndarray) -> tuple[float, float]:
        if prev_gray is None or self.lk_pts is None or len(self.lk_pts) < 6:
            return 0.0, 0.0
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, self.lk_pts, None, winSize=(15, 15), maxLevel=2)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, winSize=(15, 15), maxLevel=2)
        if p1 is None or p0r is None or st is None or st2 is None:
            return 0.0, 0.0
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((self.lk_pts - p0r).reshape(-1, 2), axis=1) < 2.0)
        if int(ok.sum()) < 6:
            return 0.0, 0.0
        d = np.median(p1.reshape(-1, 2)[ok] - self.lk_pts.reshape(-1, 2)[ok], axis=0)
        self.lk_pts = p1.reshape(-1, 1, 2)[ok]
        return float(d[0]), float(d[1])

    def _local_chroma(self, frame: np.ndarray, cx: float, cy: float, half_w: float, half_h: float) -> np.ndarray:
        H_f, W_f = frame.shape[:2]
        if self._chroma_buf is None or self._chroma_buf.shape != (H_f, W_f):
            self._chroma_buf = np.zeros((H_f, W_f), dtype=np.uint8)
        x1, y1 = max(0, int(round(cx - half_w))), max(0, int(round(cy - half_h)))
        x2, y2 = min(W_f, int(round(cx + half_w))), min(H_f, int(round(cy + half_h)))
        if x2 > x1 and y2 > y1:
            _, self._chroma_buf[y1:y2, x1:x2] = degraded_color_bins(frame[y1:y2, x1:x2])
        return self._chroma_buf

    def _check_halves_grip(self, frame: np.ndarray, pred_cx: float, pred_cy: float, w: float, h: float) -> tuple[float, float, float] | None:
        """Unoccluded top/bottom (or left/right) sub-part match when a grip covers the object's middle."""
        if not self.halves:
            return None
        H_f, W_f = frame.shape[:2]
        pw, ph = _search_window(w * 1.15, h * 1.15)
        x1 = max(0, int(round(pred_cx - pw * 0.5)))
        y1 = max(0, int(round(pred_cy - ph * 0.5)))
        x2 = min(W_f, int(round(pred_cx + pw * 0.5)))
        y2 = min(H_f, int(round(pred_cy + ph * 0.5)))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        sc_win = min(1.0, 28.0 / max(1.0, 0.40 * max(w, h)))
        win = frame[y1:y2, x1:x2]
        win_s = win if sc_win == 1.0 else cv2.resize(win, (max(8, int(round((x2 - x1) * sc_win))), max(8, int(round((y2 - y1) * sc_win)))))
        wg, we = _gray_edge(win_s)

        votes_x, votes_y, scores = [], [], []
        for (ox_f, oy_f), hg, he in self.halves:
            th_s, tw_s = hg.shape
            if wg.shape[0] <= th_s + 1 or wg.shape[1] <= tw_s + 1:
                continue
            rg = cv2.matchTemplate(wg, hg, cv2.TM_CCOEFF_NORMED)
            re = cv2.matchTemplate(we, he, cv2.TM_CCOEFF_NORMED)
            comb = 0.45 * rg + 0.55 * re
            _, mv, _, ml = cv2.minMaxLoc(comb)
            if mv >= 0.55:
                hcx = x1 + (ml[0] + tw_s * 0.5) / sc_win
                hcy = y1 + (ml[1] + th_s * 0.5) / sc_win
                votes_x.append(hcx - ox_f * w)
                votes_y.append(hcy - oy_f * h)
                scores.append(float(mv))
        if not votes_x:
            return None
        return float(np.median(votes_x)), float(np.median(votes_y)), float(max(scores))

    def _valid_proposal(self, fw: float, fh: float, wh0: tuple[float, float] | None = None, rigidity: str | None = None) -> bool:
        w0, h0 = wh0 if wh0 is not None else self.wh0
        w0, h0 = max(12.0, w0), max(12.0, h0)
        area0, asp0 = w0 * h0, w0 / h0
        area = fw * fh
        if area < 0.35 * area0 or area > 9.0 * area0:
            return False
        if min(fw, fh) < 0.40 * min(w0, h0):
            return False
        asp = fw / max(1.0, fh)
        rig = rigidity or self.rigidity
        min_a, max_a = (0.30, 3.3) if rig in ("deformable", "articulated") else (0.38, 2.6)
        return (min_a * asp0) <= asp <= (max_a * asp0)

    def _fit_track_box(self, w: float, h: float, frame_wh: tuple[int, int]) -> tuple[float, float]:
        """Project a tracked box onto the admissible size/aspect manifold around `wh0`.

        Stops the two recorded failure modes: box ballooning (area grew 17-21x, whole-frame
        box at psr~5) and sliver collapse (35x164 -> 12x57). MOSSE resizes every patch to
        48x48, so it cannot reject either on its own; the prior has to be explicit.
        """
        W_f, H_f = frame_wh
        w0, h0 = max(12.0, self.wh0[0]), max(12.0, self.wh0[1])
        rig = self.rigidity
        cap = 3.0 if rig == "deformable" else 2.2
        area_lo = 0.30 if rig == "deformable" else 0.35
        asp_lo, asp_hi = (0.45, 2.2) if rig == "deformable" else (0.62, 1.6)
        asp0 = w0 / h0
        asp = float(np.clip(w / max(1.0, h), asp0 * asp_lo, asp0 * asp_hi))
        a0 = w0 * h0
        area = float(np.clip(w * h, area_lo * a0, cap * cap * a0))
        h = float(np.sqrt(area / asp))
        w = asp * h
        w = float(np.clip(w, 12.0, max(12.0, min(cap * w0, W_f - 2.0))))
        h = float(np.clip(h, 12.0, max(12.0, min(cap * h0, H_f - 2.0))))
        return w, h

    def _frame_contour(self, x: float, y: float) -> np.ndarray | None:
        cnt = self.shape_guesser.last_cnt
        return None if cnt is None else (cnt.astype(np.float32) + np.array([[[x, y]]], dtype=np.float32)).astype(np.int32)

    def update(self, prev_gray: np.ndarray | None, gray: np.ndarray, frame: np.ndarray, dt: float = 0.033) -> TrackResult | None:
        with self._lock:
            return self._update_locked(prev_gray, gray, frame, dt)

    def _update_locked(self, prev_gray: np.ndarray | None, gray: np.ndarray, frame: np.ndarray, dt: float = 0.033) -> TrackResult | None:
        if not self.active:
            return None
        self.frame_idx += 1
        H_f, W_f = frame.shape[:2]
        x, y, w, h = self.bbox

        # 1. Background motion compensation + Kalman physics prediction + LK cue
        motion_small = self.bg_motion.compute_motion_mask(gray, (x, y, w, h))
        pred_cx, pred_cy, pred_w, pred_h = self.physics.predict(dt)
        lk_dx, lk_dy = self._lk_delta(prev_gray, gray)
        if self.physics.speed < 25.0 and (lk_dx != 0.0 or lk_dy != 0.0):
            pred_cx = 0.5 * pred_cx + 0.5 * (x + w * 0.5 + lk_dx)
            pred_cy = 0.5 * pred_cy + 0.5 * (y + h * 0.5 + lk_dy)
        pred_cx, pred_cy = float(np.clip(pred_cx, 0, W_f - 1)), float(np.clip(pred_cy, 0, H_f - 1))

        cw_weight, tex_weight, shp_weight = self.color_weight, self.texture_weight, self.shape_weight
        lr_rate, rigidity, hint = self.lr, self.rigidity, self.interaction_hint
        label, acp_st, sz_m, notes = self.label, self.acp_status, self.approx_size_m, self.notes

        # 2. Local PatchGrid + Multi-scale 3-ch MOSSE
        half_span = max(pred_w, pred_h) * 1.6 + 32.0
        chroma_full = self._local_chroma(frame, pred_cx, pred_cy, half_span, half_span)
        p_cx, p_cy, patch_sc, patch_pts = self.patch_grid.track(gray, chroma_full, pred_cx, pred_cy, pred_w, pred_h, self.wh0)

        scales = [0.90, 0.96, 1.0, 1.04, 1.10] if (self.scale_adapt and min(w, h) >= 18) else [1.0]
        extra_margin = min(36.0, 0.35 * max(pred_w, pred_h), max(0.0, (self.physics.speed - 80.0) * dt * 1.4)) if self.physics.speed > 80.0 else 0.0
        best_r, best_psr, best_score_s, best_peak, best_sc = None, 0.0, -1e9, (PATCH_SZ // 2, PATCH_SZ // 2), 1.0
        best_pw, best_ph = _search_window(pred_w, pred_h, extra_margin=extra_margin)
        best_pc = (pred_cx, pred_cy)
        for sc in scales:
            pb, pcx, pcy, pw_s, ph_s = _crop_inside(frame, pred_cx, pred_cy, pred_w * sc, pred_h * sc, extra_margin=extra_margin)
            R, psr, peak = self._eval_mosse(pb)
            score_s = psr * (1.0 if sc == 1.0 else 0.985)
            if best_r is None or score_s > best_score_s:
                best_r, best_psr, best_score_s, best_peak, best_sc = R, psr, score_s, peak, sc
                best_pw, best_ph = pw_s, ph_s
                best_pc = (pcx, pcy)

        py, px = best_peak
        half = PATCH_SZ / 2.0
        sub_x = sub_y = 0.0
        if 1 <= px < PATCH_SZ - 1:
            d = 2.0 * best_r[py, px] - best_r[py, px - 1] - best_r[py, px + 1]
            if d > 1e-6:
                sub_x = float(np.clip(0.5 * (best_r[py, px + 1] - best_r[py, px - 1]) / d, -0.5, 0.5))
        if 1 <= py < PATCH_SZ - 1:
            d = 2.0 * best_r[py, px] - best_r[py - 1, px] - best_r[py + 1, px]
            if d > 1e-6:
                sub_y = float(np.clip(0.5 * (best_r[py + 1, px] - best_r[py - 1, px]) / d, -0.5, 0.5))

        m_cx = best_pc[0] + (px + sub_x - half) * (best_pw / PATCH_SZ)
        m_cy = best_pc[1] + (py + sub_y - half) * (best_ph / PATCH_SZ)

        # Unoccluded sub-half rescue ONLY when center MOSSE PSR dips (e.g. hand gripping middle)
        grip_hit = None
        if best_psr < 5.0:
            grip_hit = self._check_halves_grip(frame, pred_cx, pred_cy, pred_w, pred_h)

        # Subject-only position fusion (CausalMover NEVER overrides locked position)
        if rigidity == "deformable":
            w_m = 0.25 if best_psr >= 5.0 else 0.0
            w_p = 1.0 - w_m if patch_sc >= 0.55 else 0.4
            new_cx = w_m * m_cx + w_p * p_cx + (1.0 - w_m - w_p) * pred_cx
            new_cy = w_m * m_cy + w_p * p_cy + (1.0 - w_m - w_p) * pred_cy
        elif best_psr >= 4.2:
            w_p = 0.20 if patch_sc >= 0.65 else 0.0
            new_cx = (1.0 - w_p) * m_cx + w_p * p_cx
            new_cy = (1.0 - w_p) * m_cy + w_p * p_cy
        elif grip_hit is not None:
            g_cx, g_cy, _ = grip_hit
            w_m = 0.35 if best_psr >= 2.8 else 0.0
            new_cx = w_m * m_cx + (1.0 - w_m) * g_cx
            new_cy = w_m * m_cy + (1.0 - w_m) * g_cy
        elif patch_sc >= 0.75:
            w_m = 0.60 if best_psr >= 2.8 else 0.0
            new_cx = w_m * m_cx + (1.0 - w_m) * p_cx
            new_cy = w_m * m_cy + (1.0 - w_m) * p_cy
        else:
            w_m = 0.50 if best_psr >= 3.0 else 0.0
            new_cx = w_m * m_cx + (1.0 - w_m) * pred_cx
            new_cy = w_m * m_cy + (1.0 - w_m) * pred_cy

        # Anchored scale: a per-frame multiplicative gain compounds (1.05^n -> 21x area in
        # 60 frames, seen in t1/t10). Track one slow scale state, only move it on confident
        # frames, and let the box follow it with bounded per-frame growth.
        w0, h0 = max(12.0, self.wh0[0]), max(12.0, self.wh0[1])
        meas_s = 0.5 * (w / w0) + 0.5 * (h / h0)
        cap_s = 3.0 if rigidity == "deformable" else 2.2
        if self.scale_adapt:
            gain = 0.12 if best_psr >= 6.0 else 0.02
            tgt_s = meas_s * (best_sc if best_psr >= 6.0 else 1.0)
            self.scale_s = float(np.clip((1.0 - gain) * self.scale_s + gain * tgt_s, 0.45, cap_s))
        else:
            self.scale_s = float(np.clip(meas_s, 0.45, cap_s))
        nw = float(np.clip(0.70 * w + 0.30 * w0 * self.scale_s, 12.0, min(float(W_f), cap_s * w0)))
        nh = float(np.clip(0.70 * h + 0.30 * h0 * self.scale_s, 12.0, min(float(H_f), cap_s * h0)))
        nw, nh = self._fit_track_box(nw, nh, (W_f, H_f))

        # Implausible displacement gate: a 90 px/frame teleport onto a wall edge is not the
        # subject. Only a strong correlation may move the lock further than physics allows.
        jump = float(np.hypot(new_cx - pred_cx, new_cy - pred_cy))
        gate = max(0.55 * max(nw, nh), 2.5 * self.physics.speed * dt + 12.0)
        if jump > gate and best_psr < 7.0 and grip_hit is None:
            self.miss += 1
            self.last_psr, self.last_color, self.last_patch = best_psr, float(self.last_color), patch_sc
            self.physics.damp_missed()
            return None if self.miss > 8 else self._result(label, acp_st, sz_m, notes)

        # Distractor update & check
        wx1, wy1 = max(0, int(round(new_cx - 1.6 * nw))), max(0, int(round(new_cy - 1.6 * nh)))
        wx2, wy2 = min(W_f, int(round(new_cx + 1.6 * nw))), min(H_f, int(round(new_cy + 1.6 * nh)))
        if wx2 > wx1 + 12 and wy2 > wy1 + 12:
            p_win, _, _ = self._color_prob(frame[wy1:wy2, wx1:wx2])
            cnts, _ = cv2.findContours(((p_win > 0.56).astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c_boxes = [(wx1 + bx, wy1 + by, bw, bh) for bx, by, bw, bh in (cv2.boundingRect(c) for c in cnts) if bw * bh >= 80]
            self.distractors.update(c_boxes, (new_cx - nw * 0.5, new_cy - nh * 0.5, nw, nh), dt)

        d_pen = self.distractors.match_penalty(new_cx, new_cy, self.physics.is_stationary, self.physics.dwell_s)
        if not (0 <= new_cx < W_f and 0 <= new_cy < H_f) or (d_pen > 0.45 and best_psr < 5.0 and patch_sc < 0.72 and grip_hit is None):
            self.miss += 1
            self.last_psr = best_psr
            self.physics.damp_missed()
            return None if self.miss > 8 else self._result(label, acp_st, sz_m, notes)

        nx, ny, nw, nh = clamp_bbox(new_cx - nw * 0.5, new_cy - nh * 0.5, nw, nh, W_f, H_f)

        # 3. Foreground silhouette (illumination shift compensation + reflective metal via foreground_mask) + shape update
        ix1, iy1, iw, ih = _clip_box((nx, ny, nw, nh), W_f, H_f)
        roi_bgr = frame[iy1 : iy1 + ih, ix1 : ix1 + iw]
        cur_l_med = float(np.median(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)[..., 0]))
        delta_l = self.fg_l_med - cur_l_med
        l_ov = shift_l_channel(roi_bgr, delta_l) if abs(delta_l) >= 10.0 else None
        p_roi, _, _ = self._color_prob(roi_bgr, l_override=l_ov)
        fg_mask_roi = foreground_mask(roi_bgr, p_roi, self.color_sep)
        fg_prob = float(p_roi.mean())
        confident_view = (best_psr >= 5.0) or (best_psr >= 4.2 and patch_sc >= 0.72)
        shape_sim, _ = self.shape_guesser.update_from_mask(
            fg_mask_roi, nw, nh,
            slope=1.5 if confident_view else 2.0,
            admit_thresh=0.50 if confident_view else 0.60,
        )

        if self.frame_idx % 5 == 0 and int(fg_mask_roi.sum()) >= 25:
            self.light_dir, self.light_str, _ = estimate_light_and_flatten(roi_bgr, fg_mask_roi)

        if rigidity == "deformable" and fg_prob >= 0.48 and self.shape_guesser.last_cnt is not None:
            bx, by, bw, bh = cv2.boundingRect(self.shape_guesser.last_cnt)
            # Only a contour of comparable extent refines the box; a tiny fragment or a
            # background contour must not drag the box wider (whole-frame ballooning case).
            if bw >= 14 and bh >= 14 and 0.55 * nw * nh <= bw * bh <= 1.8 * nw * nh:
                nw = float(np.clip(0.8 * nw + 0.2 * bw, 14.0, 3.0 * self.wh0[0]))
                nh = float(np.clip(0.8 * nh + 0.2 * bh, 14.0, 3.0 * self.wh0[1]))
                nw, nh = self._fit_track_box(nw, nh, (W_f, H_f))
                nx, ny, nw, nh = clamp_bbox(0.85 * nx + 0.15 * (ix1 + bx), 0.85 * ny + 0.15 * (iy1 + by), nw, nh, W_f, H_f)

        grip_score = grip_hit[2] if grip_hit is not None else 0.0
        conf = float(np.clip(
            (1.0 - cw_weight - tex_weight * 0.5) * min(1.0, max(best_psr / 10.0, grip_score))
            + (tex_weight * 0.5) * patch_sc
            + cw_weight * fg_prob
            + shp_weight * 0.2 * shape_sim,
            0.0, 1.0,
        ))

        if rigidity == "deformable":
            # A deformable target may fold, so PSR alone is not enough evidence: t1 slid from the
            # ceramic donut (col 0.59) onto bare table (col 0.32) at psr 7.2 and kept LOCKED.
            good_lock = (
                (best_psr >= 4.2 and fg_prob >= 0.42)
                or (patch_sc >= 0.60 and fg_prob >= 0.40)
                or (fg_prob >= 0.58 and shape_sim >= 0.45)
            )
        else:
            good_lock = (
                (best_psr >= 4.2 and fg_prob >= 0.38)  # PSR alone let t1 park on bare table (col 0.32)
                or (grip_score >= 0.56 and best_psr >= 2.2)
                or (best_psr >= 3.2 and patch_sc >= 0.80 and fg_prob >= 0.35)
                or (best_psr >= 2.6 and patch_sc >= 0.75 and fg_prob >= 0.60)
            )

        self.last_psr, self.last_color, self.last_patch = best_psr, fg_prob, patch_sc
        self.last_shape_sim, self.last_score, self.last_patch_pts = shape_sim, conf, patch_pts

        if not good_lock:
            self.miss += 1
            self.physics.damp_missed()
            return None if self.miss > 8 else self._result(label, acp_st, sz_m, notes)

        self.miss = 0
        self.bbox = [nx, ny, nw, nh]
        self.physics.correct(nx + nw * 0.5, ny + nh * 0.5, nw, nh, dt)
        # Observe co-motion passively; never drive subject bbox from CausalMover
        self.causal_mover.update(motion_small, (W_f, H_f), (nx, ny, nw, nh), self.physics.velocity(), dt, hint)

        # 4. Gated online adaptation (freeze MOSSE/PatchGrid/LUT below PSR>=4.2 or when gripped so blur/hand isn't absorbed)
        is_gripped = grip_hit is not None and best_psr < 5.0
        if not is_gripped and best_psr >= 4.2:
            if best_psr >= 6.0 and fg_prob >= 0.45 and rigidity != "deformable":
                pb_u = _crop_context(frame, nx + nw * 0.5, ny + nh * 0.5, nw, nh)
                F_u = np.fft.fft2(self._patch_features(pb_u), axes=(-2, -1))
                self.A = (1.0 - lr_rate) * self.A + lr_rate * (_G_FFT[None, :, :] * np.conj(F_u))
                self.B = (1.0 - lr_rate) * self.B + lr_rate * np.sum((F_u * np.conj(F_u)).real, axis=0)
            if patch_sc >= 0.65:
                self.patch_grid.adapt(gray, chroma_full, nx + nw * 0.5, ny + nh * 0.5, nw, nh, self.wh0, lr=lr_rate * 0.6)
            if best_psr >= 5.5 and fg_prob >= 0.50 and int(fg_mask_roi.sum()) >= 30:
                bx1, by1 = max(0, int(round(nx - 0.35 * nw))), max(0, int(round(ny - 0.35 * nh)))
                bx2, by2 = min(W_f, int(round(nx + 1.35 * nw))), min(H_f, int(round(ny + 1.35 * nh)))
                if bx2 > bx1 and by2 > by1:
                    sub_d, sub_c = degraded_color_bins(frame[by1:by2, bx1:bx2])
                    m_bg = np.ones(sub_d.shape, dtype=bool)
                    sy1, sy2 = max(0, iy1 - by1), min(sub_d.shape[0], iy1 + ih - by1)
                    sx1, sx2 = max(0, ix1 - bx1), min(sub_d.shape[1], ix1 + iw - bx1)
                    m_bg[sy1:sy2, sx1:sx2] = False
                    if sy2 > sy1 and sx2 > sx1 and m_bg.any():
                        roi_d, roi_c = sub_d[sy1:sy2, sx1:sx2], sub_c[sy1:sy2, sx1:sx2]
                        fg_d, fg_c = (roi_d[fg_mask_roi], roi_c[fg_mask_roi]) if fg_mask_roi.shape == roi_d.shape else (roi_d, roi_c)
                        l_cur = bayes_color_lut(fg_d, sub_d[m_bg], COLOR_BINS)
                        c_cur = bayes_color_lut(fg_c, sub_c[m_bg], CHROMA_BINS)
                        self.lut = 0.5 * self.lut0 + 0.5 * ((1.0 - lr_rate * 0.4) * self.lut + (lr_rate * 0.4) * l_cur)
                        self.chroma_lut = 0.5 * self.chroma_lut0 + 0.5 * ((1.0 - lr_rate * 0.4) * self.chroma_lut + (lr_rate * 0.4) * c_cur)

        if self.lk_pts is None or len(self.lk_pts) < 8:
            pts = cv2.goodFeaturesToTrack(gray[iy1 : iy1 + ih, ix1 : ix1 + iw], 40, 0.01, 5)
            self.lk_pts = None if pts is None else pts.astype(np.float32) + np.array([[[ix1, iy1]]], np.float32)

        return self._result(label, acp_st, sz_m, notes)

    def _result(self, label: str, acp_st: str, sz_m: list[float] | None, notes: str) -> TrackResult:
        x, y, w, h = self.bbox
        return TrackResult(
            bbox=(x, y, w, h),
            center_px=(x + w * 0.5, y + h * 0.5),
            contour=self._frame_contour(x, y),
            score=self.last_score,
            psr=self.last_psr,
            color_score=self.last_color,
            patch_score=self.last_patch,
            shape_sim=self.last_shape_sim,
            shape_guess=self.shape_guesser.guess,
            rigidity=self.rigidity,
            light_dir=self.light_dir,
            velocity=self.physics.velocity(),
            is_stationary=self.physics.is_stationary,
            state="LOCKED",
            label=label,
            acp_status=acp_st,
            approx_size_m=sz_m,
            notes=notes,
            patch_pts=self.last_patch_pts,
            distractors=[t.bbox for t in self.distractors.tracks],
            mover_bbox=self.causal_mover.bbox if self.causal_mover.active else None,
            mover_active=self.causal_mover.active,
            miss=int(self.miss),
            coasting=self.miss > 0,
        )

    def _snapshot_locked(self) -> dict | None:
        if not self.active:
            return None
        mover_hint = None
        if self.causal_mover.active and self.causal_mover.causal_conf >= 0.65:
            mover_hint = (self.causal_mover.cx + self.causal_mover.offset[0], self.causal_mover.cy + self.causal_mover.offset[1])
        return {
            "wh0": self.wh0, "bbox": tuple(self.bbox), "rigidity": self.rigidity,
            "lut": self.lut.copy(), "chroma_lut": self.chroma_lut.copy(),
            "A0": self.A0.copy(), "B0": self.B0.copy(), "lam": self.lam,
            "tpl_bgr": None if self.tpl_bgr is None else self.tpl_bgr.copy(),
            "orb_pts": None if not self.orb_kp else np.float32([k.pt for k in self.orb_kp]),
            "orb_des": None if self.orb_des is None else self.orb_des.copy(),
            "shape_bank": [b.copy() for b in self.shape_guesser.bank],
            "patches": [dict(p) for p in self.patch_grid.patches],
            "is_stationary": self.physics.is_stationary, "mover_hint": mover_hint, "frame_idx": self.frame_idx,
        }

    def snapshot_for_redetect(self) -> dict | None:
        with self._lock:
            return self._snapshot_locked()

    def bbox_snapshot(self) -> tuple[float, float, float, float] | None:
        """Thread-safe bbox read (the ACP trigger runs on the capture thread while update() mutates it)."""
        with self._lock:
            return tuple(self.bbox) if self.active else None

    def _template_proposals(self, small_bgr: np.ndarray, tpl_bgr: np.ndarray | None, scale: float, wh0: tuple[float, float]) -> list[tuple[float, float, float, float]]:
        """Multi-scale Edge+Gray template matching for achromatic/reflective targets."""
        if tpl_bgr is None:
            return []
        sh, sw = small_bgr.shape[:2]
        sg, se = _gray_edge(small_bgr)
        w0, h0 = wh0
        props = []
        for mult in (0.65, 0.85, 1.0, 1.35, 1.85):
            tw_s = int(round(w0 * scale * mult))
            th_s = int(round(h0 * scale * mult))
            if min(tw_s, th_s) < 7 or tw_s >= sw - 1 or th_s >= sh - 1:
                continue
            t_rs = cv2.resize(tpl_bgr, (tw_s, th_s), interpolation=cv2.INTER_AREA if tw_s < tpl_bgr.shape[1] else cv2.INTER_LINEAR)
            tg, te = _gray_edge(t_rs)
            if tg.std() < 2.0 and te.std() < 1.5:
                continue
            rg = cv2.matchTemplate(sg, tg, cv2.TM_CCOEFF_NORMED) if tg.std() >= 2.0 else np.zeros((sh - th_s + 1, sw - tw_s + 1), np.float32)
            re = cv2.matchTemplate(se, te, cv2.TM_CCOEFF_NORMED) if te.std() >= 1.5 else rg
            comb = 0.45 * rg + 0.55 * re
            cw_nms, ch_nms = max(4, int(0.6 * tw_s)), max(4, int(0.6 * th_s))
            comb_work = comb.copy()
            for _ in range(3):
                _, mv, _, ml = cv2.minMaxLoc(comb_work)
                if mv < 0.34:
                    break
                props.append((float(mv), (ml[0] / scale, ml[1] / scale, tw_s / scale, th_s / scale)))
                comb_work[max(0, ml[1] - ch_nms) : ml[1] + ch_nms + 1, max(0, ml[0] - cw_nms) : ml[0] + cw_nms + 1] = -1.0
        props.sort(key=lambda t: t[0], reverse=True)
        return [b for _, b in props[:5]]

    def _search_global(
        self, snap: dict, frame: np.ndarray, motion_small: np.ndarray | None,
        ex: float, ey: float, mover_hint: tuple[float, float] | None, distractor_fn=None,
    ) -> dict | None:
        H, W = frame.shape[:2]
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        wh0, rigidity = snap["wh0"], snap["rigidity"]
        min_wh = max(1.0, min(wh0[0], wh0[1]))
        scale = min(1.0, max(280.0 / max(1, H, W), 20.0 / min_wh))
        small = frame if scale == 1.0 else cv2.resize(frame, (int(round(W * scale)), int(round(H * scale))))
        d_s, c_s = degraded_color_bins(small)
        lut, chroma_lut = snap["lut"], snap["chroma_lut"]
        prob = 0.55 * lut[d_s] + 0.45 * chroma_lut[c_s]
        cands: list[tuple[float, float, float, float]] = []

        sg = ShapeGuesser()
        sg.bank = snap["shape_bank"]
        pg = DeformablePatchGrid()
        pg.patches = snap["patches"]

        # 0. Inferred CausalMover search hint (if active)
        if mover_hint is not None:
            w0, h0 = wh0
            cands.append((mover_hint[0] - w0 * 0.5, mover_hint[1] - h0 * 0.5, w0, h0))
            bw_c, bh_c = snap["bbox"][2], snap["bbox"][3]
            if abs(bw_c - w0) > 0.15 * w0 or abs(bh_c - h0) > 0.15 * h0:
                cands.append((mover_hint[0] - bw_c * 0.5, mover_hint[1] - bh_c * 0.5, bw_c, bh_c))

        # 1. Multi-scale Edge+Gray template proposals (catches reflective/achromatic targets on matching walls)
        cands.extend(self._template_proposals(small, snap.get("tpl_bgr"), scale, wh0))

        # 2. Color + Partial Shape contour proposals
        mask = (prob > 0.51).astype(np.uint8) * 255
        k3, k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k5)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        scored = []
        mh, mw = motion_small.shape if motion_small is not None else (0, 0)
        for c in cnts:
            if cv2.contourArea(c) < 35:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            fx, fy, fw, fh = bx / scale, by / scale, bw / scale, bh / scale
            if not self._valid_proposal(fw, fh, wh0=wh0, rigidity=rigidity):
                continue
            shp_s = sg.partial_match(c)
            col_s = float(prob[by : by + bh, bx : bx + bw].mean())
            ccx, ccy = fx + fw * 0.5, fy + fh * 0.5
            dist_ex = float(np.hypot(ccx - ex, ccy - ey))
            if mover_hint is not None:
                dist_ex = min(dist_ex, float(np.hypot(ccx - mover_hint[0], ccy - mover_hint[1])))
            phys_bonus = max(0.0, 0.25 * (1.0 - dist_ex / max(80.0, 0.5 * W)))
            mot_bonus = 0.0
            if motion_small is not None and mh > 0 and mw > 0 and not snap["is_stationary"]:
                mx1, my1 = max(0, int(fx * mw / W)), max(0, int(fy * mh / H))
                mx2, my2 = min(mw, max(mx1 + 1, int((fx + fw) * mw / W))), min(mh, max(my1 + 1, int((fy + fh) * mh / H)))
                mot_val = float(motion_small[my1:my2, mx1:mx2].mean()) / 255.0
                mot_bonus = 0.18 if mot_val > 0.12 else -0.10
            d_pen = distractor_fn(ccx, ccy) if distractor_fn is not None else 0.0
            scored.append((col_s * 0.5 + shp_s * 0.35 + phys_bonus + mot_bonus - d_pen, (fx, fy, fw, fh)))
        for _, box in sorted(scored, key=lambda t: t[0], reverse=True)[:4]:
            cands.append(box)

        # 3. ORB keypoint matching fallback
        orb_cands: set[int] = set()
        if snap["orb_des"] is not None and len(snap["orb_des"]) >= 10 and snap["orb_pts"] is not None:
            kp_f, des_f = _ORB.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
            if des_f is not None and len(des_f) >= 6:
                matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(snap["orb_des"], des_f, k=2)
                good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
                if len(good) >= 6:
                    src = np.float32([snap["orb_pts"][m.queryIdx] for m in good])
                    dst = np.float32([kp_f[m.trainIdx].pt for m in good]) / scale
                    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                    if M is not None and inl is not None and int(inl.sum()) >= 5 and 0.35 <= float(np.hypot(M[0, 0], M[1, 0])) <= 4.0:
                        w0, h0 = wh0
                        warped = cv2.transform(np.float32([[0, 0], [w0, 0], [w0, h0], [0, h0]]).reshape(-1, 1, 2), M).reshape(-1, 2)
                        x1, y1 = warped.min(axis=0)
                        x2, y2 = warped.max(axis=0)
                        fw, fh = float(x2 - x1), float(y2 - y1)
                        if self._valid_proposal(fw, fh, wh0=wh0, rigidity=rigidity):
                            orb_cands.add(len(cands))
                            cands.append((float(x1), float(y1), fw, fh))

        if not cands:
            return None

        # 4. Verify candidates by subject's own visual evidence (MOSSE + Edge/Gray template + Patch + Color)
        chroma_buf = np.zeros((H, W), dtype=np.uint8)
        tpl_bgr = snap.get("tpl_bgr")
        tpl_ge = None
        if tpl_bgr is not None:
            sc_v = min(1.0, 32.0 / max(1, tpl_bgr.shape[0], tpl_bgr.shape[1]))
            t_v = tpl_bgr if sc_v == 1.0 else cv2.resize(tpl_bgr, (max(6, int(round(tpl_bgr.shape[1] * sc_v))), max(6, int(round(tpl_bgr.shape[0] * sc_v)))))
            tpl_ge = _gray_edge(t_v)

        best_val, best_box, best_psr, best_col, best_pat = -1.0, None, 0.0, 0.0, 0.0
        for cand_idx, (bx, by, bw, bh) in enumerate(cands):
            is_orb = cand_idx in orb_cands
            ix, iy, iw, ih = _clip_box((bx, by, bw, bh), W, H)
            if not self._valid_proposal(float(iw), float(ih), wh0=wh0, rigidity=rigidity):
                continue
            cx, cy = ix + iw * 0.5, iy + ih * 0.5
            _, psr, _ = self._eval_mosse_mats(
                _crop_context(frame, cx, cy, iw, ih), lut, chroma_lut, snap["A0"], snap["B0"], snap["A0"], snap["B0"], snap["lam"], use_anchor=True
            )
            half_s = max(iw, ih) * 1.4 + 24.0
            rx1, ry1 = max(0, int(round(cx - half_s))), max(0, int(round(cy - half_s)))
            rx2, ry2 = min(W, int(round(cx + half_s))), min(H, int(round(cy + half_s)))
            if rx2 > rx1 and ry2 > ry1:
                _, chroma_buf[ry1:ry2, rx1:rx2] = degraded_color_bins(frame[ry1:ry2, rx1:rx2])
            _, _, pat_s, _ = pg.track(gray_full, chroma_buf, cx, cy, iw, ih, wh0)
            rd, rc = degraded_color_bins(frame[iy : iy + ih, ix : ix + iw])
            fg_c = float((0.55 * lut[rd] + 0.45 * chroma_lut[rc]).mean())

            tpl_s = 0.0
            if tpl_ge is not None:
                tg, te = tpl_ge
                cand_rs = cv2.resize(frame[iy : iy + ih, ix : ix + iw], (tg.shape[1], tg.shape[0]))
                cg, ce = _gray_edge(cand_rs)
                sg_v = float(cv2.matchTemplate(cg, tg, cv2.TM_CCOEFF_NORMED)[0, 0]) if cg.std() > 1.0 and tg.std() > 1.0 else 0.0
                se_v = float(cv2.matchTemplate(ce, te, cv2.TM_CCOEFF_NORMED)[0, 0]) if ce.std() > 1.0 and te.std() > 1.0 else sg_v
                tpl_s = max(0.0, 0.45 * sg_v + 0.55 * se_v)

            d_pen = distractor_fn(cx, cy) if distractor_fn is not None else 0.0
            dist_ex = float(np.hypot(cx - ex, cy - ey))
            if mover_hint is not None:
                dist_ex = min(dist_ex, float(np.hypot(cx - mover_hint[0], cy - mover_hint[1])))
            phys_b = max(0.0, 1.0 - dist_ex / max(90.0, 0.55 * W))
            mot_b = 0.0
            if motion_small is not None and mh > 0 and mw > 0 and not snap["is_stationary"]:
                mx1, my1 = max(0, int(ix * mw / W)), max(0, int(iy * mh / H))
                mx2, my2 = min(mw, max(mx1 + 1, int((ix + iw) * mw / W))), min(mh, max(my1 + 1, int((iy + ih) * mh / H)))
                mot_b = 1.0 if float(motion_small[my1:my2, mx1:mx2].mean()) / 255.0 > 0.10 else -0.5
            val = 0.35 * min(1.0, psr / 9.0) + 0.22 * tpl_s + 0.18 * pat_s + 0.13 * fg_c + 0.08 * phys_b + 0.08 * mot_b - d_pen
            if rigidity == "deformable":
                ok = (psr >= 4.0 and fg_c >= 0.45) or (pat_s >= 0.62 and fg_c >= 0.50) or (tpl_s >= 0.55 and fg_c >= 0.42)
            else:
                ok = (psr >= 4.2 and (tpl_s >= 0.28 or fg_c >= 0.58 or is_orb or tpl_ge is None)) or (psr >= 4.8 and tpl_s >= 0.42)
            if ok and val > best_val:
                best_val, best_box, best_psr, best_col, best_pat = val, clamp_bbox(float(ix), float(iy), float(iw), float(ih), W, H), psr, fg_c, pat_s

        if best_box is None:
            return None
        return {"bbox": best_box, "score": best_val, "psr": best_psr, "color": best_col, "patch": best_pat, "frame_idx": snap["frame_idx"]}

    def global_redetect_from_snapshot(self, snap: dict, frame: np.ndarray, dt: float = 0.033) -> dict | None:
        if not snap:
            return None
        bx, by, bw, bh = snap["bbox"]
        return self._search_global(snap, frame, None, bx + bw * 0.5, by + bh * 0.5, snap.get("mover_hint"), distractor_fn=None)

    def apply_global_redetect(self, cand: dict | None, score_margin: float = 0.12) -> bool:
        if cand is None:
            return False
        with self._lock:
            if not self.active:
                return False
            cb = cand["bbox"]
            ax, ay, aw, ah = self.bbox
            bx, by, bw, bh = cb
            inter = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0.0, min(ay + ah, by + bh) - max(ay, by))
            iou = inter / max(1e-6, aw * ah + bw * bh - inter)
            # A coasting lock may be rescued, but only by a candidate that is itself strong;
            # otherwise a weak background hit silently hijacks a healthy track.
            rescued = self.miss > 0 and cand["psr"] >= 4.2 and cand["score"] >= self.last_score - 0.10
            accept = rescued or (iou < 0.35 and cand["psr"] >= 5.0 and cand["score"] > self.last_score + score_margin)
            if not accept:
                return False
            self.bbox = list(cb)
            self.miss = 0
            self.lk_pts = None
            self.physics.reset(bx + bw * 0.5, by + bh * 0.5, bw, bh)
            self.last_psr, self.last_color, self.last_patch, self.last_score = cand["psr"], cand["color"], cand["patch"], cand["score"]
            return True

    def redetect(self, frame: np.ndarray, dt: float = 0.033) -> TrackResult | None:
        with self._lock:
            if not self.active:
                return None
            self.miss += 1
            self.physics.damp_missed()
            H, W = frame.shape[:2]
            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_small = self.bg_motion.compute_motion_mask(gray_full, None)
            ex, ey = self.physics.extrapolate(self.miss * dt, frame_wh=(W, H))
            mover_hint = self.causal_mover.predict_hint(motion_small, (W, H), dt) if self.interaction_hint != "autonomous" else None
            snap = self._snapshot_locked()
            if snap is None:
                return None
            hit = self._search_global(
                snap, frame, motion_small, ex, ey, mover_hint,
                distractor_fn=lambda cx, cy: self.distractors.match_penalty(cx, cy, self.physics.is_stationary, self.physics.dwell_s),
            )
            if hit is None:
                return None
            best_box = hit["bbox"]
            self.bbox = list(best_box)
            self.miss = 0
            self.lk_pts = None
            self.physics.correct(best_box[0] + best_box[2] * 0.5, best_box[1] + best_box[3] * 0.5, best_box[2], best_box[3], dt)
            self.last_psr, self.last_color, self.last_patch, self.last_score = hit["psr"], hit["color"], hit["patch"], hit["score"]
            return self._result(self.label, self.acp_status, self.approx_size_m, self.notes)

    def save_profile(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.label.lower()).strip("_") or "custom"
        json_path, npz_path = os.path.join(directory, f"{safe}.json"), os.path.join(directory, f"{safe}.npz")
        with self._lock:
            meta = {
                "label": self.label, "rigidity": self.rigidity, "shape_guess": self.shape_guesser.guess,
                "wh0": list(self.wh0), "color_weight": self.color_weight,
                "texture_weight": self.texture_weight, "shape_weight": self.shape_weight,
                "lr": self.lr, "scale_adapt": self.scale_adapt, "approx_size_m": self.approx_size_m, "notes": self.notes,
            }
            p_arr = np.float32([[p["rel_dx"], p["rel_dy"], p["pw"], p["ph"]] for p in self.patch_grid.patches]) if self.patch_grid.patches else np.empty((0, 4), np.float32)
            p_lbp = np.float32([p["lbp"] for p in self.patch_grid.patches]) if self.patch_grid.patches else np.empty((0, 10), np.float32)
            p_chr = np.float32([p["chroma"] for p in self.patch_grid.patches]) if self.patch_grid.patches else np.empty((0, CHROMA_BINS), np.float32)
            np.savez_compressed(
                npz_path,
                A=self.A, B=self.B, A0=self.A0, B0=self.B0,
                lut=self.lut, lut0=self.lut0, chroma_lut=self.chroma_lut, chroma_lut0=self.chroma_lut0,
                tpl_bgr=self.tpl_bgr if self.tpl_bgr is not None else np.empty((0, 0, 3), np.uint8),
                p_arr=p_arr, p_lbp=p_lbp, p_chr=p_chr,
                bank=np.float32(self.shape_guesser.bank) if self.shape_guesser.bank else np.empty((0, 32, 2), np.float32),
                orb_des=self.orb_des if self.orb_des is not None else np.empty((0, 32), np.uint8),
                orb_pts=np.float32([k.pt for k in self.orb_kp]) if self.orb_kp else np.empty((0, 2), np.float32),
            )
        with open(json_path, "w") as f:
            json.dump(meta, f, indent=2)
        return json_path

    def load_profile(self, json_path: str):
        with open(json_path, "r") as f:
            meta = json.load(f)
        npz = np.load(os.path.splitext(json_path)[0] + ".npz")
        self.reset()
        self.label = meta["label"]
        self.rigidity = meta.get("rigidity", "rigid")
        self.shape_guesser.guess = meta.get("shape_guess", "unknown")
        self.wh0 = tuple(meta["wh0"])
        self.bbox = [0.0, 0.0, self.wh0[0], self.wh0[1]]
        self.color_weight = float(meta["color_weight"])
        self.texture_weight = float(meta.get("texture_weight", 0.3))
        self.shape_weight = float(meta.get("shape_weight", 0.3))
        self.lr = float(meta["lr"])
        self.scale_adapt = bool(meta["scale_adapt"])
        self.approx_size_m = meta.get("approx_size_m")
        self.notes = meta.get("notes", "")
        self.acp_status = f"loaded:{self.label}"
        self.A, self.B, self.A0, self.B0 = npz["A"], npz["B"], npz["A0"], npz["B0"]
        self.lut, self.lut0 = npz["lut"], npz["lut0"]
        self.chroma_lut, self.chroma_lut0 = npz["chroma_lut"], npz["chroma_lut0"]
        if "tpl_bgr" in npz and npz["tpl_bgr"].size > 0:
            self.tpl_bgr = npz["tpl_bgr"]
            self.halves = _make_sub_halves(self.tpl_bgr)
        self.shape_guesser.bank = [b for b in npz["bank"]]
        for row, lbp, ch in zip(npz["p_arr"], npz["p_lbp"], npz["p_chr"]):
            self.patch_grid.patches.append({"rel_dx": float(row[0]), "rel_dy": float(row[1]), "pw": int(row[2]), "ph": int(row[3]), "lbp": lbp, "chroma": ch})
        des, pts = npz["orb_des"], npz["orb_pts"]
        self.orb_des = des if len(des) > 0 else None
        self.orb_kp = [cv2.KeyPoint(float(p[0]), float(p[1]), 31) for p in pts] if len(pts) > 0 else None
        self.physics.reset(self.wh0[0] * 0.5, self.wh0[1] * 0.5, self.wh0[0], self.wh0[1])
        self.active = True
