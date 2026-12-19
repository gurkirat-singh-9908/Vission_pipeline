"""Target appearance model: weighted HSV histograms, size stats, and <=8 view templates."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .config import TargetModelConfig
from .coords import BBox
from .geometry import ObjectStructure, extract_structure, structure_similarity

logger = logging.getLogger(__name__)


def _normalize_hist(hist: np.ndarray) -> np.ndarray:
    """Normalize histogram to unit L1 sum (safe for empty inputs)."""
    arr = hist.astype(np.float32, copy=False)
    total = float(arr.sum())
    if total > 1e-6:
        arr = arr / total
    return arr


def _hist_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Bhattacharyya similarity in `[0, 1]` between two normalized histograms."""
    if a.size == 0 or b.size == 0:
        return 0.0
    dist = float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))
    return float(max(0.0, min(1.0, 1.0 - dist)))


@dataclass
class SizeStats:
    """Tracked object dimension statistics."""

    width: float
    height: float

    @property
    def area(self) -> float:
        return max(1.0, self.width * self.height)

    @property
    def aspect_ratio(self) -> float:
        return max(1e-3, self.width / max(1e-3, self.height))

    def update(self, w: float, h: float, alpha: float) -> None:
        a = max(0.0, min(1.0, alpha))
        self.width = (1.0 - a) * self.width + a * max(1.0, float(w))
        self.height = (1.0 - a) * self.height + a * max(1.0, float(h))


class TargetModel:
    """Stores masked HSV appearance model, size statistics, and view templates."""

    def __init__(self, cfg: TargetModelConfig) -> None:
        self.cfg = cfg
        self.hist_h: np.ndarray = np.zeros((cfg.hue_bins, 1), dtype=np.float32)
        self.hist_s: np.ndarray = np.zeros((cfg.sat_bins, 1), dtype=np.float32)
        self.hist_v: np.ndarray = np.zeros((cfg.val_bins, 1), dtype=np.float32)
        self.hist_hs: np.ndarray = np.zeros((cfg.hue_bins, cfg.sat_bins), dtype=np.float32)
        self._hist_hs_255: np.ndarray = np.zeros((cfg.hue_bins, cfg.sat_bins), dtype=np.float32)
        self._hsv_lo = np.array([0, cfg.min_sat, cfg.min_val], dtype=np.uint8)
        self._hsv_hi = np.array([179, 255, cfg.max_val], dtype=np.uint8)
        self._use_hsv_range = True
        self.size_stats = SizeStats(width=1.0, height=1.0)
        self.views: list[np.ndarray] = []
        self.structure: ObjectStructure | None = None
        self.score_ema: float = 0.72
        self._score_ema_primed: bool = False
        self._hist_weight = float(cfg.hist_score_weight)
        self._tmpl_weight = float(cfg.template_score_weight)
        self.structure_weight: float | None = None
        self._size_alpha = float(cfg.size_ema_alpha)
        self.label: str = "custom"
        self.rigidity: str = "rigid"
        self.interaction_hint: str = "unknown"
        self.material: str = ""
        self.approx_size_m: list[float] | None = None
        self.notes: str = ""
        self.acp_status: str = "OFF"
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def num_views(self) -> int:
        return len(self.views)

    def _valid_hsv_mask(self, hsv: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Build a uint8 mask suppressing low-saturation/extreme-value pixels."""
        base = cv2.inRange(hsv, self._hsv_lo, self._hsv_hi)
        if mask is None:
            out = base
        else:
            m = (mask > 0).astype(np.uint8) * 255
            out = cv2.bitwise_and(base, m)
            if cv2.countNonZero(out) < 15:
                out = m
        if cv2.countNonZero(out) < 1:
            out = np.full(hsv.shape[:2], 255, dtype=np.uint8)
        return out

    def _compute_hists_v_hs(self, hsv: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute normalized 1D V and smoothed 2D (H, S) histograms."""
        v = cv2.calcHist([hsv], [2], mask, [self.cfg.val_bins], [0, 256])
        hs = cv2.calcHist(
            [hsv],
            [0, 1],
            mask,
            [self.cfg.hue_bins, self.cfg.sat_bins],
            [0, 180, 0, 256],
        )
        # Light smoothing absorbs 1-bin camera quantization and minor lighting shifts.
        hs = cv2.GaussianBlur(hs, (5, 5), 1.2)
        return _normalize_hist(v), _normalize_hist(hs)

    def _compute_hists(
        self, hsv: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute normalized 1D (H, S, V) and 2D (H, S) histograms."""
        h = cv2.calcHist([hsv], [0], mask, [self.cfg.hue_bins], [0, 180])
        s = cv2.calcHist([hsv], [1], mask, [self.cfg.sat_bins], [0, 256])
        v, hs = self._compute_hists_v_hs(hsv, mask)
        return _normalize_hist(h), _normalize_hist(s), v, hs

    def _extract_view(
        self,
        roi_bgr: np.ndarray,
        roi_mask: np.ndarray | None,
        *,
        roi_hsv: np.ndarray | None = None,
    ) -> np.ndarray:
        """Create a compact normalized circular-HSV view template for diversity and scoring."""
        sz = self.cfg.template_size
        src_hsv = roi_hsv if roi_hsv is not None else cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        hsv = cv2.resize(src_hsv, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float32)
        hue_rad = hsv[..., 0] * (2.0 * np.pi / 180.0)
        sat = hsv[..., 1] / 255.0
        val = hsv[..., 2] / 255.0

        # Circular chroma encoding separates hues properly even at identical S/V.
        hw = float(np.sqrt(max(1e-6, self.cfg.hue_weight + self.cfg.sat_weight)))
        vw = float(np.sqrt(max(1e-6, self.cfg.val_weight)))
        feat = np.stack(
            [
                np.cos(hue_rad) * sat * hw,
                np.sin(hue_rad) * sat * hw,
                val * vw,
            ],
            axis=-1,
        )
        if roi_mask is not None:
            m = cv2.resize((roi_mask > 0).astype(np.float32), (sz, sz), interpolation=cv2.INTER_NEAREST)
            if float(m.sum()) > 1.0:
                feat *= m[..., None]
        vec = feat.reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec = vec / norm
        return vec.astype(np.float32, copy=False)

    def initialize(self, frame_bgr: np.ndarray, mask: np.ndarray, bbox: BBox) -> None:
        """Initialize histograms, size stats, and the first view template from frame 0."""
        x, y, w, h = bbox
        fh, fw = frame_bgr.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + max(1, w)), min(fh, y + max(1, h))
        roi_bgr = frame_bgr[y1:y2, x1:x2]
        roi_mask = mask[y1:y2, x1:x2]
        if roi_bgr.size == 0:
            raise ValueError(f"Empty ROI during TargetModel.initialize for bbox={bbox}")

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        in_range = cv2.inRange(hsv, self._hsv_lo, self._hsv_hi)
        if roi_mask is not None:
            m = (roi_mask > 0).astype(np.uint8) * 255
            self._use_hsv_range = cv2.countNonZero(cv2.bitwise_and(in_range, m)) >= 15
        else:
            self._use_hsv_range = cv2.countNonZero(in_range) >= 15
        valid_mask = self._valid_hsv_mask(hsv, roi_mask)
        self.hist_h, self.hist_s, self.hist_v, self.hist_hs = self._compute_hists(hsv, valid_mask)
        self._hist_hs_255 = self.hist_hs.copy()
        cv2.normalize(self._hist_hs_255, self._hist_hs_255, 0, 255, cv2.NORM_MINMAX)
        self.size_stats = SizeStats(width=float(max(1, x2 - x1)), height=float(max(1, y2 - y1)))
        self.views = [self._extract_view(roi_bgr, roi_mask, roi_hsv=hsv)]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self.structure = extract_structure(mask, (x1, y1, max(1, x2 - x1), max(1, y2 - y1)), gray)
        self.rigidity = self.structure.rigidity
        self.score_ema = 0.72
        self._score_ema_primed = False
        self._initialized = True
        logger.info(
            "TargetModel initialized: bbox=%s, size=%.1fx%.1f, shape=%s/%s, com=%s, views=%d",
            bbox,
            self.size_stats.width,
            self.size_stats.height,
            self.structure.shape,
            self.structure.rigidity,
            tuple(round(v, 1) for v in self.structure.center_of_mass),
            self.num_views,
        )

    def _template_similarity(self, view_vec: np.ndarray) -> float:
        """Max cosine similarity against stored view templates, mapped to `[0, 1]`."""
        if not self.views:
            return 0.0
        best = max(float(np.dot(view_vec, ref)) for ref in self.views)
        return float(max(0.0, min(1.0, best)))

    def appearance_score(self, roi_bgr: np.ndarray, roi_mask: np.ndarray | None = None) -> float:
        """Score a candidate BGR crop against the target model in `[0, 1]`."""
        if not self._initialized or roi_bgr.size == 0:
            return 0.0
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        valid_mask = self._valid_hsv_mask(hsv, roi_mask)
        v, hs = self._compute_hists_v_hs(hsv, valid_mask)

        hs_w = self.cfg.hue_weight + self.cfg.sat_weight
        w_sum = max(1e-6, hs_w + self.cfg.val_weight)
        hist_score = (
            hs_w * _hist_similarity(self.hist_hs, hs)
            + self.cfg.val_weight * _hist_similarity(self.hist_v, v)
        ) / w_sum

        view_vec = self._extract_view(roi_bgr, roi_mask, roi_hsv=hsv)
        tmpl_score = self._template_similarity(view_vec)

        tw_sum = max(1e-6, self._hist_weight + self._tmpl_weight)
        score = (self._hist_weight * hist_score + self._tmpl_weight * tmpl_score) / tw_sum
        return float(max(0.0, min(1.0, score)))

    def structure_score(self, cand_struct: ObjectStructure | None) -> float:
        """Compare candidate structure/CoM/shape against the initialized model."""
        return structure_similarity(self.structure, cand_struct)

    def record_clean_score(self, score: float) -> None:
        """Update running appearance score baseline from a clean, unoccluded frame."""
        s = max(0.0, min(1.0, float(score)))
        if not self._score_ema_primed:
            self.score_ema = s
            self._score_ema_primed = True
        else:
            self.score_ema = 0.90 * self.score_ema + 0.10 * s

    def build_acp_stats(self, bbox: BBox, struct: ObjectStructure | None = None) -> dict:
        """Pack local geometric & structural cues to assist ACP web search."""
        st = struct or self.structure
        out: dict = {"bbox": [int(v) for v in bbox]}
        if st is not None:
            out.update(
                {
                    "shape": st.shape,
                    "rigidity": self.rigidity,
                    "center_of_object": [round(st.center_of_object[0], 1), round(st.center_of_object[1], 1)],
                    "center_of_mass": [round(st.center_of_mass[0], 1), round(st.center_of_mass[1], 1)],
                    "com_offset": [round(st.com_offset[0], 3), round(st.com_offset[1], 3)],
                    "aspect_ratio": round(st.aspect_ratio, 3),
                    "extent": round(st.extent, 3),
                    "solidity": round(st.solidity, 3),
                    "circularity": round(st.circularity, 3),
                    "orientation_deg": round(st.orientation_deg, 1),
                    "edge_density": round(st.edge_density, 3),
                }
            )
        return out

    def apply_acp_params(self, res: dict) -> None:
        """Integrate async ACP web-search object details into tracker weights & metadata."""
        name = str(res.get("name", "")).strip()
        if name:
            self.label = name[:38]
        rig = str(res.get("rigidity", "")).strip().lower()
        if rig in ("rigid", "articulated", "deformable"):
            self.rigidity = rig
            if rig == "rigid":
                self._size_alpha = min(self.cfg.size_ema_alpha, 0.05)
            elif rig == "deformable":
                self._size_alpha = min(0.16, self.cfg.size_ema_alpha * 1.6)
            else:
                self._size_alpha = self.cfg.size_ema_alpha
        hint = str(res.get("interaction_hint", "")).strip().lower()
        if hint in ("hand_carried", "autonomous", "static"):
            self.interaction_hint = hint
        mat = str(res.get("material", "")).strip()
        if mat:
            self.material = mat[:32]
        sz = res.get("approx_size_m")
        if isinstance(sz, list) and len(sz) >= 2:
            try:
                vals = [float(v) for v in sz[:3]]
                if all(0.005 <= v <= 10.0 for v in vals):
                    self.approx_size_m = vals
            except (TypeError, ValueError):
                pass
        notes = str(res.get("notes", "")).strip()
        if notes:
            self.notes = notes[:120]
        if "learning_rate" in res:
            try:
                lr = float(res["learning_rate"])
                if 0.01 <= lr <= 0.25:
                    self._size_alpha = float(np.clip(lr, 0.02, 0.16))
            except (TypeError, ValueError):
                pass
        if res.get("scale_adapt") is False:
            self._size_alpha = min(self._size_alpha, 0.02)
        fw = res.get("feature_weights")
        if isinstance(fw, dict):
            try:
                c_w = max(0.15, min(0.65, float(fw.get("color", 0.5))))
                t_w = max(0.15, min(0.65, float(fw.get("texture", 0.3))))
                s_w = max(0.05, min(0.55, float(fw.get("shape", 0.2))))
                tot = c_w + t_w + s_w
                if tot > 1e-6:
                    app_tot = max(1e-6, c_w + t_w)
                    self._hist_weight = float(np.clip(c_w / app_tot, 0.30, 0.80))
                    self._tmpl_weight = 1.0 - self._hist_weight
                    self.structure_weight = float(np.clip(s_w / tot, 0.05, 0.50))
            except (TypeError, ValueError):
                pass
        self.acp_status = "OK"

    def backproject(self, hsv_image: np.ndarray) -> np.ndarray:
        """Compute a uint8 H-S histogram back-projection probability map."""
        if not self._initialized or hsv_image.size == 0:
            return np.zeros(hsv_image.shape[:2], dtype=np.uint8)
        bp = cv2.calcBackProject([hsv_image], [0, 1], self._hist_hs_255, [0, 180, 0, 256], scale=1)
        if not self._use_hsv_range:
            return bp
        sat_ok = cv2.inRange(hsv_image, self._hsv_lo, self._hsv_hi)
        return cv2.bitwise_and(bp, sat_ok)

    def update(
        self,
        roi_bgr: np.ndarray,
        roi_mask: np.ndarray | None = None,
        bbox: BBox | None = None,
        force: bool = False,
    ) -> bool:
        """Add a new view template if sufficiently different (capped at `max_views`).

        Returns `True` when a new view template was added.
        """
        if not self._initialized or roi_bgr.size == 0:
            return False

        score = self.appearance_score(roi_bgr, roi_mask)
        if not force and score < self.cfg.update_min_score:
            return False

        if bbox is not None:
            self.size_stats.update(bbox[2], bbox[3], self._size_alpha)

        view_vec = self._extract_view(roi_bgr, roi_mask)
        max_sim = self._template_similarity(view_vec)
        diff = 1.0 - max_sim
        if diff < self.cfg.view_diff_threshold and not (force and len(self.views) == 0):
            return False

        if len(self.views) >= self.cfg.max_views:
            # Keep view 0 as the initial anchor; replace the oldest learned view.
            self.views.pop(1 if len(self.views) > 1 else 0)
        self.views.append(view_vec)
        logger.debug("Added view template #%d (diff=%.3f, score=%.3f)", len(self.views), diff, score)
        return True
