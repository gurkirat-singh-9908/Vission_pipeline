"""Coordinate, bounding-box, and CSV serialization helpers."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

BBox = tuple[int, int, int, int]  # (x, y, w, h)


@dataclass(frozen=True)
class TrackRecord:
    """Single-frame tracker output contract."""

    frame_idx: int
    x: float
    y: float
    bbox: BBox
    state: str
    confidence: float
    com_x: float = 0.0
    com_y: float = 0.0
    shape: str = "unknown"
    rigidity: str = "rigid"
    solidity: float = 1.0
    orientation_deg: float = 0.0
    physics_weight: float = 0.0
    occluded: bool = False
    label: str = ""


def bbox_center(bbox: BBox) -> tuple[float, float]:
    """Return `(cx, cy)` center pixel coordinates for an `(x, y, w, h)` bbox."""
    x, y, w, h = bbox
    return (x + 0.5 * w, y + 0.5 * h)


def center_size_to_bbox(
    cx: float,
    cy: float,
    w: float,
    h: float,
    frame_shape: tuple[int, int] | None = None,
) -> BBox:
    """Convert `(cx, cy, w, h)` into integer `(x, y, w, h)` optionally clamped to frame."""
    wi = max(1, int(round(w)))
    hi = max(1, int(round(h)))
    xi = int(round(cx - 0.5 * wi))
    yi = int(round(cy - 0.5 * hi))
    if frame_shape is not None:
        fh, fw = frame_shape
        xi = max(0, min(fw - 1, xi))
        yi = max(0, min(fh - 1, yi))
        wi = max(1, min(fw - xi, wi))
        hi = max(1, min(fh - yi, hi))
    return (xi, yi, wi, hi)


def bbox_iou(a: BBox, b: BBox) -> float:
    """Compute intersection-over-union between two `(x, y, w, h)` boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(1, union))


def extract_record(
    frame_idx: int,
    state_vec: tuple[float, float, float, float],
    state_label: str,
    confidence: float,
    frame_shape: tuple[int, int],
    *,
    com: tuple[float, float] | None = None,
    shape: str = "unknown",
    rigidity: str = "rigid",
    solidity: float = 1.0,
    orientation_deg: float = 0.0,
    physics_weight: float = 0.0,
    occluded: bool = False,
    label: str = "",
) -> TrackRecord:
    """Build a `TrackRecord` from Kalman `(cx, cy, w, h)` state and structure details."""
    cx, cy, w, h = state_vec
    fh, fw = frame_shape
    cx_clamped = max(0.0, min(float(fw - 1), float(cx)))
    cy_clamped = max(0.0, min(float(fh - 1), float(cy)))
    bbox = center_size_to_bbox(cx_clamped, cy_clamped, w, h, frame_shape=frame_shape)
    conf = max(0.0, min(1.0, float(confidence)))
    mx = cx_clamped if com is None else max(0.0, min(float(fw - 1), float(com[0])))
    my = cy_clamped if com is None else max(0.0, min(float(fh - 1), float(com[1])))
    return TrackRecord(
        frame_idx=frame_idx,
        x=cx_clamped,
        y=cy_clamped,
        bbox=bbox,
        state=state_label,
        confidence=conf,
        com_x=mx,
        com_y=my,
        shape=shape,
        rigidity=rigidity,
        solidity=float(solidity),
        orientation_deg=float(orientation_deg),
        physics_weight=max(0.0, min(1.0, float(physics_weight))),
        occluded=bool(occluded),
        label=label,
    )


def format_terminal_line(rec: TrackRecord) -> str:
    """Format one frame record with center, center-of-mass, shape, physics weight, and label."""
    occ = " OCC" if rec.occluded else ""
    lbl = f" [{rec.label}]" if rec.label and rec.label != "custom" else ""
    return (
        f"{rec.frame_idx}, {rec.x:.1f}, {rec.y:.1f}, "
        f"com=({rec.com_x:.1f},{rec.com_y:.1f}), {rec.shape}/{rec.rigidity}, "
        f"{rec.state}{occ}, conf={rec.confidence:.3f}, pw={rec.physics_weight:.2f}{lbl}"
    )


class TrackCSVWriter:
    """Streaming CSV writer for `output/track.csv`."""

    HEADER = (
        "frame",
        "x",
        "y",
        "state",
        "confidence",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "com_x",
        "com_y",
        "shape",
        "rigidity",
        "solidity",
        "orientation_deg",
        "physics_weight",
        "occluded",
        "label",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO | None = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(self.HEADER)

    def write(self, rec: TrackRecord) -> None:
        """Append one frame record to the CSV file."""
        if self._fh is None:
            raise RuntimeError("TrackCSVWriter is already closed.")
        bx, by, bw, bh = rec.bbox
        self._writer.writerow(
            [
                rec.frame_idx,
                f"{rec.x:.2f}",
                f"{rec.y:.2f}",
                rec.state,
                f"{rec.confidence:.4f}",
                bx,
                by,
                bw,
                bh,
                f"{rec.com_x:.2f}",
                f"{rec.com_y:.2f}",
                rec.shape,
                rec.rigidity,
                f"{rec.solidity:.3f}",
                f"{rec.orientation_deg:.1f}",
                f"{rec.physics_weight:.3f}",
                int(rec.occluded),
                rec.label,
            ]
        )

    def close(self) -> None:
        """Flush and close the underlying CSV file."""
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    def __enter__(self) -> TrackCSVWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
