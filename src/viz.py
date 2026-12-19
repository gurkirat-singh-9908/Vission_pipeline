"""Annotated frame rendering, interactive debug overlays, and MP4 video writer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import VizConfig
from .coords import BBox, TrackRecord

_STATE_COLORS = {
    "IDLE": (255, 220, 0),
    "TRACKING": (0, 220, 0),
    "COASTING": (0, 180, 255),
    "LOST": (0, 0, 255),
}


def _draw_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    fg: tuple[int, int, int],
    scale: float = 0.46,
) -> int:
    """Draw a compact dark pill label and return the right edge x coordinate."""
    h, w = canvas.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    px = max(6, min(w - tw - 8, x))
    py = max(th + 6, min(h - 6, y))
    cv2.rectangle(canvas, (px - 5, py - th - 5), (px + tw + 5, py + 4), (20, 20, 20), -1)
    cv2.putText(canvas, text, (px, py), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)
    return px + tw + 12


def _model_color(status: str) -> tuple[int, int, int]:
    if status in ("ON", "RUN", "TRACKING", "OK"):
        return (0, 220, 0)
    if status in ("DONE", "WAIT", "COASTING", "SEARCH"):
        return (0, 190, 255)
    if status in ("LOST", "ERR"):
        return (0, 0, 255)
    return (150, 150, 150)


@dataclass
class OverlayState:
    """Interactive layer toggles controlled by keyboard shortcuts."""

    show_mask: bool = False
    show_roi: bool = False
    show_prediction: bool = False
    show_hud: bool = True

    def handle_key(self, key: int) -> bool:
        """Toggle overlays on `m`/`r`/`p`/`h`; return False on `q`/Esc to quit."""
        if key in (ord("q"), 27):
            return False
        if key == ord("m"):
            self.show_mask = not self.show_mask
        elif key == ord("r"):
            self.show_roi = not self.show_roi
        elif key == ord("p"):
            self.show_prediction = not self.show_prediction
        elif key == ord("h"):
            self.show_hud = not self.show_hud
        return True


def build_overlay_state(cfg: VizConfig, debug: bool) -> OverlayState:
    """Create initial overlay flags from config and CLI `--debug`."""
    return OverlayState(
        show_mask=cfg.show_mask or debug,
        show_roi=cfg.show_roi or debug,
        show_prediction=cfg.show_prediction or debug,
        show_hud=cfg.show_hud,
    )


def render_frame(
    frame_bgr: np.ndarray,
    rec: TrackRecord | None,
    fps: float,
    overlay: OverlayState,
    *,
    frame_idx: int = 0,
    debug: bool = False,
    roi: BBox | None = None,
    prediction: tuple[float, float, float, float] | None = None,
    measurement_bbox: BBox | None = None,
    backproj: np.ndarray | None = None,
    auditor_bbox: BBox | None = None,
    target_mask: np.ndarray | None = None,
    structure_contour: np.ndarray | None = None,
    sam2_status: str = "OFF",
    auditor_status: str = "OFF",
    acp_status: str = "OFF",
    full_scene_flash: bool = False,
    approx_size_m: list[float] | None = None,
    loop_on: bool = False,
    drag_rect: tuple[tuple[int, int], tuple[int, int]] | None = None,
) -> np.ndarray:
    """Render annotated frame (center of object, center of mass, structure & status HUD)."""
    canvas = frame_bgr.copy()
    state_label = rec.state if rec is not None else "IDLE"
    color = (0, 140, 255) if (rec is not None and rec.occluded and state_label != "LOST") else _STATE_COLORS.get(state_label, (255, 255, 255))

    if overlay.show_mask and target_mask is not None and target_mask.shape[:2] == canvas.shape[:2]:
        mask_idx = target_mask > 0
        tint = np.zeros_like(canvas)
        tint[:, :] = (0, 200, 0)
        canvas[mask_idx] = cv2.addWeighted(canvas[mask_idx], 0.65, tint[mask_idx], 0.35, 0)

    if overlay.show_roi and roi is not None:
        rx, ry, rw, rh = roi
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 1)

    if overlay.show_prediction and prediction is not None:
        pcx, pcy, pw, ph = prediction
        px1, py1 = int(round(pcx - 0.5 * pw)), int(round(pcy - 0.5 * ph))
        px2, py2 = int(round(pcx + 0.5 * pw)), int(round(pcy + 0.5 * ph))
        cv2.rectangle(canvas, (px1, py1), (px2, py2), (255, 255, 0), 1)
        cv2.drawMarker(
            canvas,
            (int(round(pcx)), int(round(pcy))),
            (255, 255, 0),
            cv2.MARKER_CROSS,
            10,
            1,
        )

    if debug and measurement_bbox is not None:
        mx, my, mw, mh = measurement_bbox
        cv2.rectangle(canvas, (mx, my), (mx + mw, my + mh), (0, 255, 255), 1)

    if debug and auditor_bbox is not None:
        ax, ay, aw, ah = auditor_bbox
        cv2.rectangle(canvas, (ax, ay), (ax + aw, ay + ah), (255, 0, 255), 2)
        cv2.putText(
            canvas,
            "AUD",
            (ax, max(14, ay - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 0, 255),
            1,
            cv2.LINE_AA,
        )

    if overlay.show_mask and structure_contour is not None and len(structure_contour) >= 3:
        cv2.polylines(canvas, [structure_contour], True, (255, 255, 0), 1, cv2.LINE_AA)

    if drag_rect is not None:
        cv2.rectangle(canvas, drag_rect[0], drag_rect[1], (0, 255, 255), 2)

    # Primary output: center of object dot + distinct center of mass diamond marker.
    if rec is not None:
        cx_i, cy_i = int(round(rec.x)), int(round(rec.y))
        mx_i, my_i = int(round(rec.com_x)), int(round(rec.com_y))
        if rec.state == "LOST":
            cv2.drawMarker(canvas, (cx_i, cy_i), color, cv2.MARKER_TILTED_CROSS, 12, 2)
        else:
            if (mx_i - cx_i) ** 2 + (my_i - cy_i) ** 2 >= 9:
                cv2.line(canvas, (cx_i, cy_i), (mx_i, my_i), (0, 255, 255), 1, cv2.LINE_AA)
                cv2.drawMarker(canvas, (mx_i, my_i), (0, 255, 255), cv2.MARKER_DIAMOND, 8, 1, cv2.LINE_AA)
            cv2.circle(canvas, (cx_i, cy_i), 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx_i, cy_i), 4, color, -1, cv2.LINE_AA)

    if debug and backproj is not None and backproj.size > 0:
        bp_color = cv2.applyColorMap(backproj, cv2.COLORMAP_JET)
        inset_w = min(160, canvas.shape[1] // 4)
        inset_h = max(40, int(round(inset_w * bp_color.shape[0] / max(1, bp_color.shape[1]))))
        inset = cv2.resize(bp_color, (inset_w, inset_h), interpolation=cv2.INTER_NEAREST)
        y0 = canvas.shape[0] - inset_h - 8
        x0 = canvas.shape[1] - inset_w - 8
        if y0 >= 0 and x0 >= 0:
            canvas[y0 : y0 + inset_h, x0 : x0 + inset_w] = inset
            cv2.rectangle(canvas, (x0, y0), (x0 + inset_w, y0 + inset_h), (255, 255, 255), 1)

    if overlay.show_hud:
        # Top-left row: model ON/OFF status pills (camera.py style).
        nx = _draw_pill(canvas, f"SAM2:{sam2_status}", 8, 22, _model_color(sam2_status), scale=0.44)
        nx = _draw_pill(canvas, f"AUD:{auditor_status}", nx, 22, _model_color(auditor_status), scale=0.44)
        nx = _draw_pill(canvas, f"ACP:{acp_status}", nx, 22, _model_color(acp_status), scale=0.44)
        trk_txt = f"TRK:{state_label}" + ("/OCC" if (rec is not None and rec.occluded) else "")
        nx = _draw_pill(canvas, trk_txt, nx, 22, color, scale=0.44)
        if full_scene_flash:
            _draw_pill(canvas, "SCAN", nx, 22, (255, 220, 0), scale=0.44)

        # Top-right pill: loop + frame + conf + physics weight + FPS.
        conf_val = rec.confidence if rec is not None else 0.0
        pw_pct = int(round((rec.physics_weight if rec is not None else 0.0) * 100.0))
        loop_tag = "LOOP" if loop_on else "ONCE"
        right = f"{loop_tag} | F:{frame_idx:04d} | C:{conf_val:.2f} | P:{pw_pct}% | {fps:.0f}fps"
        (rw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        _draw_pill(canvas, right, max(8, canvas.shape[1] - rw - 10), 22, (230, 230, 230), scale=0.44)

        # Compact detail + hint row.
        if state_label == "IDLE":
            hint = "Click/drag target | d/rclick=drop | m=mask r=ROI p=pred h=HUD q=quit"
        else:
            sz = f" ~{approx_size_m[0]*100:.0f}cm" if approx_size_m else ""
            lbl = f"{rec.label} " if (rec is not None and rec.label and rec.label != "custom") else ""
            shp = f"{rec.shape}/{rec.rigidity}" if rec is not None else ""
            hint = f"{lbl}{shp}{sz} | d/rclick=drop | m=mask r=ROI p=pred h=HUD q=quit"
        _draw_pill(canvas, hint, 8, 46, (210, 210, 210), scale=0.40)
    return canvas


class AnnotatedVideoWriter:
    """Thin `cv2.VideoWriter` wrapper with safe cleanup."""

    def __init__(self, path: str | Path, fps: float, frame_size: tuple[int, int], codec: str = "mp4v") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self._writer = cv2.VideoWriter(str(self.path), fourcc, max(1.0, fps), frame_size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter at '{self.path}' with codec '{codec}'.")

    def write(self, frame_bgr: np.ndarray) -> None:
        self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None  # type: ignore[assignment]

    def __enter__(self) -> AnnotatedVideoWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
