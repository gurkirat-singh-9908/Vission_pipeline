import cv2
import numpy as np

CHROMA_BINS = 25  # 0 = achromatic; 1..24 = 12 hue angles x 2 chroma levels
COLOR_BINS = 77   # 3 coarse lightness zones x 25 chroma bins + 2 achromatic extremes (jet-black, bright-white)
LBP_BINS = 10     # rotation-invariant uniform LBP


def _build_ab_polar_lut() -> np.ndarray:
    a = np.arange(256, dtype=np.float32) - 128.0
    b = np.arange(256, dtype=np.float32) - 128.0
    bb, aa = np.meshgrid(b, a)  # shape (256, 256) indexed [A, B]
    chroma = np.hypot(aa, bb)
    ang = (np.degrees(np.arctan2(bb, aa)) + 360.0) % 360.0
    hue = np.clip((ang / 30.0).astype(np.int32), 0, 11)
    c_lvl = (chroma >= 45.0).astype(np.int32)
    lut = np.where(chroma < 14.0, 0, 1 + c_lvl * 12 + hue)
    return lut.astype(np.uint8)


def _build_ri_lbp_lut() -> np.ndarray:
    lut = np.full(256, 9, dtype=np.uint8)
    for i in range(256):
        bits = [(i >> k) & 1 for k in range(8)]
        if sum(bits[k] != bits[(k + 1) % 8] for k in range(8)) <= 2:
            lut[i] = sum(bits)
    return lut


_AB_LUT = _build_ab_polar_lut()
_LBP_LUT = _build_ri_lbp_lut()
_L_LUT = np.where(np.arange(256) < 65, 0, np.where(np.arange(256) >= 215, 2, 1)).astype(np.uint8)
_ROT_MATS = [
    np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], dtype=np.float32)
    for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)
]


def estimate_light_and_flatten(bgr: np.ndarray, fg_mask: np.ndarray | None = None) -> tuple[tuple[float, float], float, np.ndarray]:
    """Fits 2D shading plane inside mask -> (light_dir_unit, shading_strength, l_flattened)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.float32)
    H, W = L.shape
    if fg_mask is None:
        fg_mask = np.ones((H, W), dtype=bool)
    ys, xs = np.where(fg_mask)
    if len(xs) < 25:
        return (0.0, -1.0), 0.0, lab[..., 0]

    cx, cy = float(xs.mean()), float(ys.mean())
    dx = (xs.astype(np.float32) - cx) / max(1.0, W * 0.5)
    dy = (ys.astype(np.float32) - cy) / max(1.0, H * 0.5)
    vals = L[ys, xs]
    A_mat = np.column_stack([dx, dy, np.ones_like(dx)])
    try:
        coef, _, _, _ = np.linalg.lstsq(A_mat, vals, rcond=None)
    except np.linalg.LinAlgError:
        return (0.0, -1.0), 0.0, lab[..., 0]

    gx, gy = float(coef[0]), float(coef[1])
    norm = float(np.hypot(gx, gy))
    if norm < 1e-3:
        return (0.0, -1.0), 0.0, lab[..., 0]

    light_dir = (gx / norm, gy / norm)
    strength = float(np.clip(norm / 50.0, 0.0, 1.0))

    # Mildly flatten linear single-source shadow slope across the frame/patch
    xx = (np.arange(W, dtype=np.float32) - cx) / max(1.0, W * 0.5)
    yy = (np.arange(H, dtype=np.float32) - cy) / max(1.0, H * 0.5)
    plane_offset = gx * xx[None, :] + gy * yy[:, None]
    l_flat = np.clip(L - 0.65 * plane_offset, 0.0, 255.0).astype(np.uint8)
    return light_dir, strength, l_flat


def degraded_color_bins(bgr: np.ndarray, l_override: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (degraded_77_bins, chroma_25_bins); merges chromatic shadows while separating black/white achromatics."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = l_override if l_override is not None else lab[..., 0]
    chroma_idx = _AB_LUT[lab[..., 1], lab[..., 2]]
    # Chromatic: <65 dark/maroon, 65..215 normal+shadow merged, >=215 highlight
    full_idx = _L_LUT[L] * CHROMA_BINS + chroma_idx
    # Achromatic (chroma==0): split jet-black (L<38 -> 75) and bright-white (180<=L<215 -> 76)
    achrom = chroma_idx == 0
    full_idx = np.where(achrom & (L < 38), 75, np.where(achrom & (L >= 180) & (L < 215), 76, full_idx)).astype(np.uint8)
    return full_idx, chroma_idx


def shift_l_channel(bgr: np.ndarray, delta_l: float) -> np.ndarray:
    """Shifts LAB L channel by clamped [-28, 28] to compensate global lighting shifts."""
    shift = int(round(float(np.clip(delta_l, -28.0, 28.0))))
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]
    if shift == 0:
        return L
    return np.clip(L.astype(np.int16) + shift, 0, 255).astype(np.uint8)


def edge_contrast_cue(bgr: np.ndarray, l_override: np.ndarray | None = None) -> np.ndarray:
    """Fast [0, 1] edge + local luminance contrast map for achromatic/reflective vs wall separation."""
    gray = l_override if l_override is not None else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip((np.abs(gx) + np.abs(gy)) * (1.0 / 120.0), 0.0, 1.0)
    bg_blur = cv2.blur(gray, (21, 21))
    l_dev = np.clip(np.abs(gray.astype(np.float32) - bg_blur.astype(np.float32)) * (1.0 / 32.0), 0.0, 1.0)
    return np.clip(0.60 * edge + 0.40 * l_dev, 0.0, 1.0)


def bayes_color_lut(bins_fg: np.ndarray, bins_bg: np.ndarray, n_bins: int, alpha: float = 1e-3) -> np.ndarray:
    h_fg = np.bincount(bins_fg.ravel(), minlength=n_bins).astype(np.float32)
    h_bg = np.bincount(bins_bg.ravel(), minlength=n_bins).astype(np.float32)
    p_fg = h_fg / max(1.0, float(h_fg.sum()))
    p_bg = h_bg / max(1.0, float(h_bg.sum()))
    return (p_fg + alpha) / (p_fg + p_bg + 2.0 * alpha)


def fast_lbp_hist(gray: np.ndarray) -> np.ndarray:
    """Vectorized 10-bin rotation-invariant uniform LBP histogram (L2 normalized)."""
    if gray.shape[0] < 4 or gray.shape[1] < 4:
        return np.full(LBP_BINS, 1.0 / np.sqrt(LBP_BINS), dtype=np.float32)
    c = gray[1:-1, 1:-1]
    code = (
        ((gray[:-2, :-2] >= c).astype(np.uint8) << 7)
        | ((gray[:-2, 1:-1] >= c).astype(np.uint8) << 6)
        | ((gray[:-2, 2:] >= c).astype(np.uint8) << 5)
        | ((gray[1:-1, 2:] >= c).astype(np.uint8) << 4)
        | ((gray[2:, 2:] >= c).astype(np.uint8) << 3)
        | ((gray[2:, 1:-1] >= c).astype(np.uint8) << 2)
        | ((gray[2:, :-2] >= c).astype(np.uint8) << 1)
        | (gray[1:-1, :-2] >= c).astype(np.uint8)
    )
    h = np.bincount(_LBP_LUT[code].ravel(), minlength=LBP_BINS).astype(np.float32)
    n = float(np.linalg.norm(h))
    return h / n if n > 1e-6 else h


def foreground_mask(roi_bgr: np.ndarray, p_roi: np.ndarray, color_sep: float) -> np.ndarray:
    """Extracts full object mask even on reflective/achromatic surfaces (avoids 2px highlight collapse)."""
    col_mask = p_roi > 0.52
    if color_sep >= 0.40 and float(col_mask.mean()) >= 0.22:
        return col_mask
    cue = 0.65 * p_roi + 0.55 * edge_contrast_cue(roi_bgr)
    mask = (cue > 0.52).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k) > 0


def _resample_contour(cnt: np.ndarray, n_pts: int = 32) -> np.ndarray | None:
    if cnt is None or len(cnt) < 3:
        return None
    pts = cnt.reshape(-1, 2).astype(np.float32)
    # Uniform arc-length resampling so flat chords & curved arcs weight evenly
    closed = np.vstack([pts, pts[0:1]])
    segs = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(cum[-1])
    if total < 1e-3:
        return None
    targets = np.linspace(0.0, total, n_pts, endpoint=False)
    rx = np.interp(targets, cum, closed[:, 0])
    ry = np.interp(targets, cum, closed[:, 1])
    sub = np.stack([rx, ry], axis=1).astype(np.float32)
    sub = sub - sub.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(sub * sub, axis=1))))
    return sub / max(1e-3, rms)


def classify_contour_shape(cnt: np.ndarray | None, w: float, h: float) -> tuple[str, dict]:
    if cnt is None or len(cnt) < 3:
        return "unknown", {"aspect": w / max(1.0, h), "extent": 1.0, "solidity": 1.0, "circularity": 0.7}
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull)) if len(hull) >= 3 else max(1.0, area)
    bx, by, bw, bh = cv2.boundingRect(cnt)
    aspect = float(bw / max(1.0, bh))
    extent = float(area / max(1.0, bw * bh))
    solidity = float(area / max(1.0, hull_area))
    circularity = float(4.0 * np.pi * area / max(1.0, perim * perim))

    eps = 0.03 * perim
    approx = cv2.approxPolyDP(cnt, eps, True)
    nv = len(approx)

    if solidity < 0.62:
        guess = "deformable"
    elif nv == 3:
        guess = "triangle"
    elif nv == 4 and extent > 0.74:
        guess = "rectangle"
    elif circularity > 0.84 and 0.75 <= aspect <= 1.33:
        guess = "circle"
    elif 5 <= nv <= 8 and solidity >= 0.85:
        guess = "polygon"
    else:
        guess = "irregular"

    return guess, {"aspect": aspect, "extent": extent, "solidity": solidity, "circularity": circularity}


class ShapeGuesser:
    """Extracts GrabCut silhouette, guesses shape class, and performs 80-90% partial matching."""

    def __init__(self, max_bank: int = 6):
        self.max_bank = max_bank
        self.bank: list[np.ndarray] = []
        self.guess = "unknown"
        self.metrics: dict = {}
        self.anchor_cnt: np.ndarray | None = None
        self.last_cnt: np.ndarray | None = None

    def reset(self):
        self.bank.clear()
        self.guess = "unknown"
        self.metrics = {}
        self.anchor_cnt = None
        self.last_cnt = None

    def extract_from_roi(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[int, int, int, int], np.ndarray | None]:
        H, W = frame.shape[:2]
        x, y, w, h = bbox
        pad_x, pad_y = max(6, int(0.2 * w)), max(6, int(0.2 * h))
        cx1, cy1 = max(0, x - pad_x), max(0, y - pad_y)
        cx2, cy2 = min(W, x + w + pad_x), min(H, y + h + pad_y)
        crop = frame[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]
        sc = min(1.0, 160.0 / max(1, ch, cw))
        small = cv2.resize(crop, (max(12, int(round(cw * sc))), max(12, int(round(ch * sc)))))
        sh, sw = small.shape[:2]

        rx1, ry1 = max(1, int(round((x - cx1) * sc))), max(1, int(round((y - cy1) * sc)))
        rw, rh = max(4, min(sw - rx1 - 1, int(round(w * sc)))), max(4, min(sh - ry1 - 1, int(round(h * sc))))
        mask = np.zeros((sh, sw), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        fg_small = None
        if rw >= 4 and rh >= 4 and sw >= 10 and sh >= 10:
            try:
                cv2.grabCut(small, mask, (rx1, ry1, rw, rh), bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
                fg_small = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
            except cv2.error:
                fg_small = None

        if fg_small is None or int((fg_small > 0).sum()) < max(16, int(0.08 * rw * rh)):
            fg_small = np.zeros((sh, sw), np.uint8)
            cv2.ellipse(fg_small, (rx1 + rw // 2, ry1 + rh // 2), (max(2, rw // 2), max(2, rh // 2)), 0, 0, 360, 255, -1)

        fg_crop = cv2.resize(fg_small, (cw, ch), interpolation=cv2.INTER_NEAREST)
        fg_roi = fg_crop[y - cy1 : y - cy1 + h, x - cx1 : x - cx1 + w]
        cnts, _ = cv2.findContours(fg_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea) if cnts else None
        area = float(cv2.contourArea(cnt)) if cnt is not None else float(w * h)

        tight = (x, y, w, h)
        if cnt is not None and area >= 0.2 * w * h:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw >= 12 and bh >= 12:
                tight = (x + bx, y + by, bw, bh)
                cnt = cnt - np.array([[[bx, by]]], dtype=cnt.dtype)
                fg_roi = fg_roi[by : by + bh, bx : bx + bw]

        self.guess, self.metrics = classify_contour_shape(cnt, tight[2], tight[3])
        self.anchor_cnt = cnt
        self.last_cnt = cnt
        pts = _resample_contour(cnt)
        if pts is not None:
            self.bank = [pts]
        return (fg_roi > 0), tight, cnt

    def partial_match(self, cnt: np.ndarray | None, keep_frac: float = 0.76, slope: float = 2.2) -> float:
        """Compares 80-90% best-aligning contour points (1-step ICP centroid shift correction)."""
        q = _resample_contour(cnt)
        if q is None or not self.bank:
            return 0.5
        k = max(8, int(round(len(q) * keep_frac)))
        best_dist = 1e9
        for ref in self.bank:
            for R in _ROT_MATS:
                q_rot = q @ R
                D = np.linalg.norm(ref[:, None, :] - q_rot[None, :, :], axis=2)
                nn_idx = np.argmin(D, axis=0)
                nn_d = D[nn_idx, np.arange(len(q_rot))]
                keep = np.argsort(nn_d)[:k]
                # Align centroid bias caused by missing 10-20% occluded section
                shift = np.median(ref[nn_idx[keep]] - q_rot[keep], axis=0)
                d_aligned = np.linalg.norm(ref[nn_idx[keep]] - (q_rot[keep] + shift), axis=1)
                d_min = float(d_aligned.mean())
                if d_min < best_dist:
                    best_dist = d_min
        return float(np.exp(-slope * best_dist))

    def update_from_mask(
        self, fg_mask_roi: np.ndarray, w: float, h: float,
        slope: float = 2.2, admit_thresh: float = 0.65,
    ) -> tuple[float, str]:
        cnts, _ = cv2.findContours((fg_mask_roi.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return 0.5, self.guess
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 0.18 * w * h:
            return 0.4, self.guess
        sim = self.partial_match(cnt, slope=slope)
        guess, metrics = classify_contour_shape(cnt, w, h)
        self.last_cnt = cnt
        if sim >= admit_thresh:
            # Do not flip rigid/articulated objects to deformable when a lid/part opens
            if self.guess in ("rectangle", "circle", "polygon", "triangle") and guess == "deformable":
                guess = self.guess
            self.guess, self.metrics = guess, metrics
            pts = _resample_contour(cnt)
            if pts is not None and sim < 0.88 and len(self.bank) < self.max_bank:
                self.bank.append(pts)
            elif pts is not None and sim < 0.80 and len(self.bank) >= self.max_bank:
                self.bank.pop(1)  # always preserve bank[0] anchor
                self.bank.append(pts)
        return sim, self.guess


def _patch_grad_energy(gray_patch: np.ndarray) -> float:
    if gray_patch.shape[0] < 2 or gray_patch.shape[1] < 2:
        return 0.0
    g = gray_patch.astype(np.int16)
    dx = np.abs(g[:, 1:] - g[:, :-1]).mean()
    dy = np.abs(g[1:, :] - g[:-1, :]).mean()
    return float(dx + dy)


class DeformablePatchGrid:
    """3x3 local patch grid using rotation-invariant LBP + chroma + gradient energy."""

    def __init__(self):
        self.patches: list[dict] = []

    def reset(self):
        self.patches.clear()

    def init(self, bgr_roi: np.ndarray, gray_roi: np.ndarray, chroma_roi: np.ndarray, fg_mask: np.ndarray):
        self.patches.clear()
        h, w = gray_roi.shape[:2]
        gh, gw = 3, 3
        pw, ph = max(8, w // gw), max(8, h // gh)
        for iy in range(gh):
            for ix in range(gw):
                x1, y1 = ix * pw, iy * ph
                x2, y2 = min(w, x1 + pw), min(h, y1 + ph)
                if x2 - x1 < 6 or y2 - y1 < 6:
                    continue
                if fg_mask.shape == (h, w) and fg_mask[y1:y2, x1:x2].mean() < 0.25:
                    continue
                p_gray = gray_roi[y1:y2, x1:x2]
                lbp_h = fast_lbp_hist(p_gray)
                c_h = np.bincount(chroma_roi[y1:y2, x1:x2].ravel(), minlength=CHROMA_BINS).astype(np.float32)
                cn = float(np.linalg.norm(c_h))
                if cn > 1e-6:
                    c_h /= cn
                rel_dx = (x1 + x2) * 0.5 - w * 0.5
                rel_dy = (y1 + y2) * 0.5 - h * 0.5
                self.patches.append({
                    "rel_dx": float(rel_dx), "rel_dy": float(rel_dy),
                    "pw": x2 - x1, "ph": y2 - y1,
                    "lbp": lbp_h, "chroma": c_h,
                    "grad": _patch_grad_energy(p_gray),
                    "l_mean": float(p_gray.mean()),
                })
        if not self.patches and w >= 6 and h >= 6:
            lbp_h = fast_lbp_hist(gray_roi)
            c_h = np.bincount(chroma_roi.ravel(), minlength=CHROMA_BINS).astype(np.float32)
            cn = float(np.linalg.norm(c_h))
            if cn > 1e-6:
                c_h /= cn
            self.patches.append({
                "rel_dx": 0.0, "rel_dy": 0.0, "pw": w, "ph": h,
                "lbp": lbp_h, "chroma": c_h, "grad": _patch_grad_energy(gray_roi),
                "l_mean": float(gray_roi.mean()),
            })

    def track(self, gray: np.ndarray, chroma_full: np.ndarray, pred_cx: float, pred_cy: float, cur_w: float, cur_h: float, init_wh: tuple[float, float]) -> tuple[float, float, float, list[tuple[int, int]]]:
        """Returns (est_cx, est_cy, mean_score, active_patch_centers)."""
        if not self.patches:
            return pred_cx, pred_cy, 0.0, []
        H, W = gray.shape
        sx = cur_w / max(1.0, init_wh[0])
        sy = cur_h / max(1.0, init_wh[1])

        votes_x, votes_y, scores, pts_vis = [], [], [], []
        for p in self.patches:
            pw, ph = max(6, int(round(p["pw"] * sx))), max(6, int(round(p["ph"] * sy)))
            px0 = pred_cx + p["rel_dx"] * sx
            py0 = pred_cy + p["rel_dy"] * sy
            step = max(4, min(pw, ph) // 2)
            grad0 = p.get("grad")
            l0 = p.get("l_mean")

            best_s, best_x, best_y = -1.0, px0, py0
            for oy in (-step, 0, step):
                for ox in (-step, 0, step):
                    cx_p, cy_p = px0 + ox, py0 + oy
                    x1 = int(round(cx_p - pw * 0.5))
                    y1 = int(round(cy_p - ph * 0.5))
                    x2, y2 = x1 + pw, y1 + ph
                    if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
                        continue
                    p_gray = gray[y1:y2, x1:x2]
                    lbp_c = fast_lbp_hist(p_gray)
                    c_c = np.bincount(chroma_full[y1:y2, x1:x2].ravel(), minlength=CHROMA_BINS).astype(np.float32)
                    cn = float(np.linalg.norm(c_c))
                    if cn > 1e-6:
                        c_c /= cn
                    lbp_sim = float(np.dot(p["lbp"], lbp_c))
                    chroma_sim = float(np.dot(p["chroma"], c_c))
                    if grad0 is not None:
                        grad_c = _patch_grad_energy(p_gray)
                        g_max = max(grad_c, grad0)
                        lum_sim = float(np.exp(-abs(float(p_gray.mean()) - l0) / 55.0)) if l0 is not None else 1.0
                        if g_max < 2.5:
                            # Featureless flat patch cannot distinguish object from smooth wall
                            sc = 0.45 * (0.45 * lbp_sim + 0.30 * chroma_sim + 0.25 * lum_sim)
                        else:
                            grad_sim = min(grad_c, grad0) / g_max
                            sc = 0.40 * lbp_sim + 0.25 * chroma_sim + 0.20 * grad_sim + 0.15 * lum_sim
                            if grad0 >= 3.5 and grad_c < 0.35 * grad0:
                                sc *= grad_c / max(1e-3, 0.35 * grad0)
                    else:
                        sc = 0.55 * lbp_sim + 0.45 * chroma_sim
                    if sc > best_s:
                        best_s, best_x, best_y = sc, cx_p, cy_p

            if best_s >= 0.55:
                votes_x.append(best_x - p["rel_dx"] * sx)
                votes_y.append(best_y - p["rel_dy"] * sy)
                scores.append(best_s)
                pts_vis.append((int(round(best_x)), int(round(best_y))))

        if not votes_x:
            return pred_cx, pred_cy, 0.0, []
        # Coverage-aware score: averaging only the matched patches let a 12x57 sliver of a
        # 35x164 bottle score 0.95 (most patches simply never voted). Unmatched patches now
        # count as 0 similarity, but partially occluded objects keep a usable score.
        cov = len(votes_x) / max(1, len(self.patches))
        score = float(np.mean(scores)) * (0.55 + 0.45 * cov)
        return float(np.median(votes_x)), float(np.median(votes_y)), score, pts_vis

    def adapt(self, gray: np.ndarray, chroma_full: np.ndarray, cx: float, cy: float, cur_w: float, cur_h: float, init_wh: tuple[float, float], lr: float = 0.05):
        if not self.patches:
            return
        H, W = gray.shape
        sx = cur_w / max(1.0, init_wh[0])
        sy = cur_h / max(1.0, init_wh[1])
        for p in self.patches:
            pw, ph = max(6, int(round(p["pw"] * sx))), max(6, int(round(p["ph"] * sy)))
            x1 = int(round(cx + p["rel_dx"] * sx - pw * 0.5))
            y1 = int(round(cy + p["rel_dy"] * sy - ph * 0.5))
            x2, y2 = x1 + pw, y1 + ph
            if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
                continue
            p_gray = gray[y1:y2, x1:x2]
            lbp_c = fast_lbp_hist(p_gray)
            c_c = np.bincount(chroma_full[y1:y2, x1:x2].ravel(), minlength=CHROMA_BINS).astype(np.float32)
            cn = float(np.linalg.norm(c_c))
            if cn > 1e-6:
                c_c /= cn
            p["lbp"] = (1.0 - lr) * p["lbp"] + lr * lbp_c
            p["lbp"] /= max(1e-6, float(np.linalg.norm(p["lbp"])))
            p["chroma"] = (1.0 - lr) * p["chroma"] + lr * c_c
            p["chroma"] /= max(1e-6, float(np.linalg.norm(p["chroma"])))
            if "grad" in p:
                p["grad"] = (1.0 - lr) * p["grad"] + lr * _patch_grad_energy(p_gray)
            if "l_mean" in p:
                p["l_mean"] = (1.0 - lr) * p["l_mean"] + lr * float(p_gray.mean())
