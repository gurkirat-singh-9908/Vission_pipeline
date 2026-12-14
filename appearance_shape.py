import cv2
import numpy as np

CHROMA_BINS = 25  # 0 = achromatic; 1..24 = 12 hue angles x 2 chroma levels
COLOR_BINS = 77   # 3 coarse lightness zones x 25 chroma bins + 2 achromatic extremes (jet-black, bright-white)
LBP_BINS = 10     # rotation-invariant uniform LBP
PRIMITIVE_SHAPES = ("rectangle", "sphere", "triangle")
CANONICAL_COLORS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "black", "gray", "white")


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


def _build_ab_canon_lut() -> np.ndarray:
    """Map LAB (A, B) to chromatic bucket 0..6 (red, orange, yellow, green, cyan, blue, purple) or 255 (achromatic)."""
    a = np.arange(256, dtype=np.float32) - 128.0
    b = np.arange(256, dtype=np.float32) - 128.0
    bb, aa = np.meshgrid(b, a)
    chroma = np.hypot(aa, bb)
    ang = (np.degrees(np.arctan2(bb, aa)) + 360.0) % 360.0
    hue_id = np.where(
        (ang >= 15.0) & (ang < 50.0), 0,          # red
        np.where(ang < 82.0, 1,                   # orange
        np.where(ang < 118.0, 2,                  # yellow
        np.where(ang < 175.0, 3,                  # green
        np.where(ang < 255.0, 4,                  # cyan
        np.where(ang < 312.0, 5, 6)))))           # blue / purple
    )
    return np.where(chroma < 22.0, 255, hue_id).astype(np.uint8)


def _build_ri_lbp_lut() -> np.ndarray:
    lut = np.full(256, 9, dtype=np.uint8)
    for i in range(256):
        bits = [(i >> k) & 1 for k in range(8)]
        if sum(bits[k] != bits[(k + 1) % 8] for k in range(8)) <= 2:
            lut[i] = sum(bits)
    return lut


_AB_LUT = _build_ab_polar_lut()
_AB_CANON = _build_ab_canon_lut()
_AB_CHROMA = np.hypot(np.arange(256, dtype=np.float32)[:, None] - 128.0, np.arange(256, dtype=np.float32)[None, :] - 128.0).astype(np.float32)
_LBP_LUT = _build_ri_lbp_lut()
_L_LUT = np.where(np.arange(256) < 65, 0, np.where(np.arange(256) >= 215, 2, 1)).astype(np.uint8)
_ROT_MATS = [
    np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], dtype=np.float32)
    for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)
]


def _build_canon_bin_masks() -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks [10, COLOR_BINS] and [10, CHROMA_BINS] linking canonical colors to Bayes LUT bins."""
    col_m = np.zeros((len(CANONICAL_COLORS), COLOR_BINS), dtype=bool)
    chr_m = np.zeros((len(CANONICAL_COLORS), CHROMA_BINS), dtype=bool)
    for c_id in range(7):
        bins25 = np.unique(_AB_LUT[_AB_CANON == c_id])
        chr_m[c_id, bins25] = True
        for l_zone in range(3):
            col_m[c_id, l_zone * CHROMA_BINS + bins25] = True
    col_m[7, [0, 75]] = True      # black
    col_m[8, [25]] = True         # gray
    col_m[9, [50, 76]] = True     # white
    chr_m[7:, 0] = True
    return col_m, chr_m


_CANON_COLOR_MASK, _CANON_CHROMA_MASK = _build_canon_bin_masks()


def canonical_color_map(bgr: np.ndarray, l_override: np.ndarray | None = None) -> np.ndarray:
    """Returns uint8 canonical color index (0..9 matching CANONICAL_COLORS) for every pixel."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = l_override if l_override is not None else lab[..., 0]
    a, b = lab[..., 1], lab[..., 2]
    cid = _AB_CANON[a, b]
    chr_val = _AB_CHROMA[a, b]
    achr = (cid == 255) | ((L < 48) & (chr_val < 38.0)) | ((L >= 200) & (chr_val < 32.0))
    return np.where(achr, np.where(L < 55, 7, np.where(L >= 185, 9, 8)), cid).astype(np.uint8)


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
    """Classifies contour strictly into primitive shapes {rectangle, sphere, triangle} + orthogonally sets is_deformable."""
    if cnt is None or len(cnt) < 3:
        return "rectangle", {
            "aspect": w / max(1.0, h), "extent": 1.0, "solidity": 1.0,
            "circularity": 0.7, "is_deformable": False,
        }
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
    is_deformable = bool(solidity < 0.62)

    if nv == 3 or (nv == 4 and extent < 0.56 and solidity > 0.75):
        guess = "triangle"
    elif nv == 4 and extent > 0.72:
        guess = "rectangle"
    elif circularity > 0.81 and 0.68 <= aspect <= 1.47:
        guess = "sphere"
    else:
        guess = "rectangle"

    return guess, {
        "aspect": aspect, "extent": extent, "solidity": solidity,
        "circularity": circularity, "is_deformable": is_deformable,
    }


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


class RelationModel:
    """Object/room color composition, pairwise spatial geometry, and velocity chess-lookahead."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.obj_rel: dict = {"composition": {}, "centers": {}, "edges": {}}
        self.room_state: dict = {"composition": {}, "regions": [], "cid_small": None, "scale": 1.0}
        self.abandoned_colors: list[str] = []
        self.surviving_colors: list[str] = []
        self.color_camouflaged: bool = False

    @staticmethod
    def extract_object_relations(bgr_roi: np.ndarray, fg_mask: np.ndarray | None = None, l_override: np.ndarray | None = None) -> dict:
        h, w = bgr_roi.shape[:2]
        if h < 2 or w < 2:
            return {"composition": {}, "centers": {}, "edges": {}}
        cid = canonical_color_map(bgr_roi, l_override=l_override)
        mask = (fg_mask > 0) if (fg_mask is not None and fg_mask.shape == (h, w) and bool((fg_mask > 0).any())) else np.ones((h, w), dtype=bool)
        n_fg = max(1, int(mask.sum()))
        counts = np.bincount(cid[mask], minlength=len(CANONICAL_COLORS))
        comp: dict[str, float] = {}
        centers: dict[str, tuple[float, float]] = {}
        for idx, cnt in sorted(enumerate(counts), key=lambda t: t[1], reverse=True):
            frac = float(cnt) / float(n_fg)
            if frac < 0.04:
                continue
            name = CANONICAL_COLORS[idx]
            comp[name] = round(frac, 3)
            if frac >= 0.08:
                ys, xs = np.where((cid == idx) & mask)
                nx = float(xs.mean()) / max(1.0, w - 1.0) - 0.5
                ny = float(ys.mean()) / max(1.0, h - 1.0) - 0.5
                centers[name] = (round(nx, 3), round(ny, 3))
        edges: dict[tuple[str, str], dict] = {}
        keys = list(centers.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ca, cb = keys[i], keys[j]
                dx = centers[cb][0] - centers[ca][0]
                dy = centers[cb][1] - centers[ca][1]
                edges[(ca, cb)] = {
                    "dx": round(dx, 3), "dy": round(dy, 3),
                    "dist": round(float(np.hypot(dx, dy)), 3),
                    "ratio": round(comp[cb] / max(1e-3, comp[ca]), 3),
                }
        return {"composition": comp, "centers": centers, "edges": edges}

    def learn_object(self, bgr_roi: np.ndarray, fg_mask: np.ndarray | None = None, l_override: np.ndarray | None = None) -> dict:
        self.obj_rel = self.extract_object_relations(bgr_roi, fg_mask, l_override=l_override)
        self.surviving_colors = list(self.obj_rel["composition"].keys())
        self.abandoned_colors = []
        self.color_camouflaged = False
        return self.obj_rel

    def analyze_room(self, frame: np.ndarray, exclude_bbox: tuple[float, float, float, float] | None = None) -> dict:
        H, W = frame.shape[:2]
        scale = min(1.0, 120.0 / max(1, H, W))
        sw, sh = max(16, int(round(W * scale))), max(16, int(round(H * scale)))
        small = frame if scale == 1.0 else cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        cid_s = canonical_color_map(small)

        bg_mask = np.ones((sh, sw), dtype=bool)
        if exclude_bbox is not None:
            ex, ey, ew, eh = [v * scale for v in exclude_bbox]
            x1, y1 = max(0, int(ex - 0.1 * ew)), max(0, int(ey - 0.1 * eh))
            x2, y2 = min(sw, int(ex + 1.1 * ew)), min(sh, int(ey + 1.1 * eh))
            bg_mask[y1:y2, x1:x2] = False

        n_bg = max(1, int(bg_mask.sum()))
        counts = np.bincount(cid_s[bg_mask], minlength=len(CANONICAL_COLORS))
        room_comp = {
            CANONICAL_COLORS[i]: round(float(c) / n_bg, 3)
            for i, c in enumerate(counts) if (c / n_bg) >= 0.04
        }
        regions: list[dict] = []
        for idx, name in enumerate(CANONICAL_COLORS):
            if room_comp.get(name, 0.0) < 0.05:
                continue
            rmask = ((cid_s == idx) & bg_mask).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(rmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            area = float(cv2.contourArea(c))
            if area < 30.0:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            shape_p, _ = classify_contour_shape(c, bw, bh)
            regions.append({
                "color": name,
                "bbox": (bx / scale, by / scale, bw / scale, bh / scale),
                "center": ((bx + bw * 0.5) / scale, (by + bh * 0.5) / scale),
                "shape": shape_p,
                "frac": round(area / max(1.0, float(sh * sw)), 3),
            })
        self.room_state = {"composition": room_comp, "regions": regions, "cid_small": cid_s, "scale": scale}
        return self.room_state

    def predict_chess_lookahead(
        self,
        lut: np.ndarray,
        chroma_lut: np.ndarray,
        bbox: tuple[float, float, float, float],
        vel: tuple[float, float],
        frame_wh: tuple[int, int],
    ) -> dict:
        """Look ahead 0.15-0.50s along velocity; abandon overlapping colors if >=1 strong color survives."""
        comp = self.obj_rel.get("composition", {})
        cid_s = self.room_state.get("cid_small")
        scale = float(self.room_state.get("scale", 1.0))
        if not comp or cid_s is None:
            self.abandoned_colors, self.surviving_colors, self.color_camouflaged = [], list(comp.keys()), False
            return {"lut": lut, "chroma_lut": chroma_lut, "abandoned": [], "surviving": self.surviving_colors, "camouflaged": False}

        sh, sw = cid_s.shape[:2]
        bx, by, bw, bh = bbox
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        vx, vy = vel
        speed = float(np.hypot(vx, vy))

        ahead_mask = np.zeros((sh, sw), dtype=bool)
        if speed >= 15.0:
            for t_h in (0.15, 0.30, 0.45):
                px, py = (cx + vx * t_h) * scale, (cy + vy * t_h) * scale
                hw, hh = max(2.0, 0.45 * bw * scale), max(2.0, 0.45 * bh * scale)
                x1, y1 = max(0, int(round(px - hw))), max(0, int(round(py - hh)))
                x2, y2 = min(sw, int(round(px + hw))), min(sh, int(round(py + hh)))
                if x2 > x1 and y2 > y1:
                    ahead_mask[y1:y2, x1:x2] = True
        else:
            pad = 0.35 * max(bw, bh) * scale
            ox1, oy1 = max(0, int(round(bx * scale - pad))), max(0, int(round(by * scale - pad)))
            ox2, oy2 = min(sw, int(round((bx + bw) * scale + pad))), min(sh, int(round((by + bh) * scale + pad)))
            ahead_mask[oy1:oy2, ox1:ox2] = True
            ix1, iy1 = max(0, int(round(bx * scale))), max(0, int(round(by * scale)))
            ix2, iy2 = min(sw, int(round((bx + bw) * scale))), min(sh, int(round((by + bh) * scale)))
            ahead_mask[iy1:iy2, ix1:ix2] = False

        # Exclude current object footprint when moving fast so self-color isn't miscounted as ahead clutter
        if speed >= 15.0:
            ix1, iy1 = max(0, int(round(bx * scale))), max(0, int(round(by * scale)))
            ix2, iy2 = min(sw, int(round((bx + bw) * scale))), min(sh, int(round((by + bh) * scale)))
            ahead_mask[iy1:iy2, ix1:ix2] = False

        n_ah = int(ahead_mask.sum())
        if n_ah < 6:
            self.abandoned_colors, self.surviving_colors, self.color_camouflaged = [], list(comp.keys()), False
            return {"lut": lut, "chroma_lut": chroma_lut, "abandoned": [], "surviving": self.surviving_colors, "camouflaged": False}

        ah_counts = np.bincount(cid_s[ahead_mask], minlength=len(CANONICAL_COLORS))
        ah_frac = ah_counts.astype(np.float32) / float(n_ah)
        conflicting = [
            name for name, frac in comp.items()
            if frac >= 0.08 and ah_frac[CANONICAL_COLORS.index(name)] >= 0.22
        ]
        surviving = [name for name, frac in comp.items() if name not in conflicting and frac >= 0.12]
        surv_mass = float(sum(comp[c] for c in surviving))
        chrom_surv = float(sum(comp[c] for c in surviving if c not in ("black", "gray", "white")))
        # Only abandon conflicting colors if meaningful distinct surviving mass (>=32%) remains,
        # and never suppress ambient neutral 'gray' unless distinct chromatic hues retain >=45% of object.
        if "gray" in conflicting and chrom_surv < 0.45:
            conflicting = [c for c in conflicting if c != "gray"]
            surviving = [name for name, frac in comp.items() if name not in conflicting and frac >= 0.12]
            surv_mass = float(sum(comp[c] for c in surviving))

        if conflicting and surviving and surv_mass >= 0.32:
            lut_adj = lut.copy()
            chr_adj = chroma_lut.copy()
            for cname in conflicting:
                cid_i = CANONICAL_COLORS.index(cname)
                lut_adj[_CANON_COLOR_MASK[cid_i]] = np.minimum(lut_adj[_CANON_COLOR_MASK[cid_i]], 0.12)
                if cid_i < 7:
                    chr_adj[_CANON_CHROMA_MASK[cid_i]] = np.minimum(chr_adj[_CANON_CHROMA_MASK[cid_i]], 0.12)
            # Only zero out chroma bin 0 if ALL achromatic shades present in object are abandoned
            if all(a in conflicting for a in ("black", "gray", "white") if a in comp):
                chr_adj[0] = np.minimum(chr_adj[0], 0.12)
            self.abandoned_colors = sorted(conflicting)
            self.surviving_colors = surviving
            self.color_camouflaged = False
            return {"lut": lut_adj, "chroma_lut": chr_adj, "abandoned": self.abandoned_colors, "surviving": surviving, "camouflaged": False}

        camo = any(
            frac >= 0.35 and ah_frac[CANONICAL_COLORS.index(name)] >= 0.30
            for name, frac in comp.items()
        )
        self.abandoned_colors = []
        self.surviving_colors = [c for c in comp if comp[c] >= 0.08]
        self.color_camouflaged = bool(camo)
        return {"lut": lut, "chroma_lut": chroma_lut, "abandoned": [], "surviving": self.surviving_colors, "camouflaged": bool(camo)}

    def score_subset_relation(self, cand_bgr: np.ndarray, surviving: list[str] | None = None, fg_mask: np.ndarray | None = None) -> float:
        """Scores whether candidate preserves the surviving colors' composition ratios and relative spatial offsets."""
        surv = surviving if surviving is not None else self.surviving_colors
        exp_comp = self.obj_rel.get("composition", {})
        surv = [c for c in surv if exp_comp.get(c, 0.0) >= 0.08]
        if not surv:
            return 0.5
        h, w = cand_bgr.shape[:2]
        if h < 4 or w < 4:
            return 0.0
        cid = canonical_color_map(cand_bgr)
        mask = (fg_mask > 0) if (fg_mask is not None and fg_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
        n_pix = max(1, int(mask.sum()))
        counts = np.bincount(cid[mask], minlength=len(CANONICAL_COLORS))

        obs_fracs, obs_centers = {}, {}
        tot_surv = 0
        for cname in surv:
            idx = CANONICAL_COLORS.index(cname)
            cnt = int(counts[idx])
            tot_surv += cnt
            obs_fracs[cname] = cnt / float(n_pix)
            if cnt >= 4:
                ys, xs = np.where((cid == idx) & mask)
                obs_centers[cname] = (float(xs.mean()) / max(1.0, w - 1.0) - 0.5, float(ys.mean()) / max(1.0, h - 1.0) - 0.5)

        if tot_surv < max(6, int(0.08 * n_pix)):
            return 0.0
        # Presence across all expected surviving colors
        pres = float(np.mean([min(1.0, obs_fracs[c] / max(0.05, 0.45 * exp_comp[c])) for c in surv]))

        # Relative composition proportions inside the surviving subset
        if len(surv) == 1:
            c0 = surv[0]
            ratio_sc = float(np.exp(-3.0 * abs(obs_fracs[c0] - exp_comp[c0])))
        else:
            exp_sum = max(1e-4, sum(exp_comp[c] for c in surv))
            obs_sum = max(1.0, float(tot_surv))
            ratio_err = float(np.mean([
                abs((counts[CANONICAL_COLORS.index(c)] / obs_sum) - (exp_comp[c] / exp_sum))
                for c in surv
            ]))
            ratio_sc = float(np.exp(-4.0 * ratio_err))

        # Relative vector geometry between every pair of surviving colors (invariant to lighting & lost color)
        exp_edges = self.obj_rel.get("edges", {})
        geo_scores = []
        for i in range(len(surv)):
            for j in range(i + 1, len(surv)):
                ca, cb = surv[i], surv[j]
                if ca not in obs_centers or cb not in obs_centers:
                    geo_scores.append(0.0)
                    continue
                edge = exp_edges.get((ca, cb))
                sign = 1.0
                if edge is None and (cb, ca) in exp_edges:
                    edge = exp_edges[(cb, ca)]
                    sign = -1.0
                if edge is None:
                    continue
                odx = obs_centers[cb][0] - obs_centers[ca][0]
                ody = obs_centers[cb][1] - obs_centers[ca][1]
                edx, edy = edge["dx"] * sign, edge["dy"] * sign
                vec_err = float(np.hypot(odx - edx, ody - edy))
                dist_err = abs(float(np.hypot(odx, ody)) - edge["dist"])
                # Weight isotropic distance alongside vector offset so mild roll/tilt still scores cleanly
                geo_scores.append(0.55 * float(np.exp(-3.2 * vec_err)) + 0.45 * float(np.exp(-4.0 * dist_err)))

        if geo_scores:
            return float(np.clip(0.35 * pres + 0.30 * ratio_sc + 0.35 * float(np.mean(geo_scores)), 0.0, 1.0))
        return float(np.clip(0.55 * pres + 0.45 * ratio_sc, 0.0, 1.0))
