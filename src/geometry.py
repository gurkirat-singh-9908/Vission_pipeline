"""Fast geometric & structural descriptors: center of object, center of mass, shape."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .coords import BBox


@dataclass(frozen=True)
class ObjectStructure:
    """Compact object geometry and structure snapshot in full-frame coordinates."""

    center_of_object: tuple[float, float]
    center_of_mass: tuple[float, float]
    com_offset: tuple[float, float]  # normalized (mx - cx) / w, (my - cy) / h
    shape: str  # "rectangle" | "sphere" | "triangle"
    rigidity: str  # "rigid" | "deformable"
    area_px: float
    aspect_ratio: float
    extent: float
    solidity: float
    circularity: float
    orientation_deg: float
    edge_density: float
    contour: np.ndarray | None = None


def _classify_primitive(
    cnt: np.ndarray | None,
    w: float,
    h: float,
) -> tuple[str, float, float, float, float, bool]:
    """Classify contour into {rectangle, sphere, triangle} plus shape metrics."""
    if cnt is None or len(cnt) < 3:
        return "rectangle", 0.0, w / max(1.0, h), 1.0, 1.0, False
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull)) if len(hull) >= 3 else max(1.0, area)
    _, _, bw, bh = cv2.boundingRect(cnt)
    aspect = float(bw / max(1.0, bh))
    extent = float(area / max(1.0, bw * bh))
    solidity = float(area / max(1.0, hull_area))
    circularity = float(4.0 * np.pi * area / max(1.0, perim * perim))
    nv = len(cv2.approxPolyDP(cnt, 0.03 * perim, True))
    is_deformable = bool(solidity < 0.62)

    if nv == 3 or (nv == 4 and extent < 0.56 and solidity > 0.75):
        shape = "triangle"
    elif nv == 4 and extent > 0.72:
        shape = "rectangle"
    elif circularity > 0.81 and 0.68 <= aspect <= 1.47:
        shape = "sphere"
    else:
        shape = "rectangle"
    return shape, area, aspect, extent, solidity, is_deformable


def extract_structure(
    mask_u8: np.ndarray | None,
    bbox: BBox,
    frame_gray: np.ndarray | None = None,
    *,
    mask_origin: tuple[int, int] | None = None,
    crop_gray: np.ndarray | None = None,
    include_contour: bool = True,
) -> ObjectStructure:
    """Compute center of object, center of mass, orientation, edge density, and shape.

    If `mask_origin` is None, `mask_u8` is assumed to align with `bbox` crop `(x, y, w, h)`
    unless it matches the full frame size.
    """
    bx, by, bw, bh = bbox
    wf = float(max(1, bw))
    hf = float(max(1, bh))
    cx = bx + 0.5 * wf
    cy = by + 0.5 * hf

    crop_mask: np.ndarray | None = None
    if mask_u8 is not None and mask_u8.size > 0:
        if mask_origin is not None:
            ox, oy = mask_origin
            x1 = max(0, bx - ox)
            y1 = max(0, by - oy)
            x2 = min(mask_u8.shape[1], x1 + bw)
            y2 = min(mask_u8.shape[0], y1 + bh)
            if x2 > x1 and y2 > y1:
                crop_mask = mask_u8[y1:y2, x1:x2]
        elif mask_u8.shape[:2] == (bh, bw):
            crop_mask = mask_u8
        elif by + bh <= mask_u8.shape[0] and bx + bw <= mask_u8.shape[1]:
            crop_mask = mask_u8[by : by + bh, bx : bx + bw]

    com_x, com_y = cx, cy
    orientation_deg = 0.0
    cnt_best: np.ndarray | None = None
    area_px = wf * hf

    if crop_mask is not None and crop_mask.size > 0:
        m = cv2.moments(crop_mask, binaryImage=False)
        if m["m00"] > 1e-3:
            com_x = bx + float(m["m10"] / m["m00"])
            com_y = by + float(m["m01"] / m["m00"])
            # Principal axis orientation from second central moments.
            orientation_deg = 0.5 * float(np.degrees(np.arctan2(2.0 * m["mu11"], m["mu20"] - m["mu02"])))
        _, bin_m = cv2.threshold(crop_mask, 0, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt_best = max(cnts, key=cv2.contourArea)

    shape, cnt_area, aspect, extent, solidity, is_deformable = _classify_primitive(cnt_best, wf, hf)
    if cnt_area > 1.0:
        area_px = cnt_area
    perim = float(cv2.arcLength(cnt_best, True)) if (cnt_best is not None and len(cnt_best) >= 3) else 2.0 * (wf + hf)
    circularity = float(min(1.0, 4.0 * np.pi * area_px / max(1.0, perim * perim)))

    edge_density = 0.0
    gcrop: np.ndarray | None = crop_gray
    if gcrop is None and frame_gray is not None and frame_gray.size > 0:
        fh, fw = frame_gray.shape[:2]
        gx1, gy1 = max(0, bx), max(0, by)
        gx2, gy2 = min(fw, bx + bw), min(fh, by + bh)
        gcrop = frame_gray[gy1:gy2, gx1:gx2]
    if gcrop is not None and gcrop.shape[0] >= 3 and gcrop.shape[1] >= 3:
        sx = cv2.Sobel(gcrop, cv2.CV_16S, 1, 0, ksize=3)
        sy = cv2.Sobel(gcrop, cv2.CV_16S, 0, 1, ksize=3)
        mag = np.abs(sx) + np.abs(sy)
        if crop_mask is not None and crop_mask.shape[:2] == mag.shape[:2] and np.any(crop_mask > 0):
            fg = crop_mask > 0
            edge_density = float(np.mean(mag[fg] > 60))
        else:
            edge_density = float(np.mean(mag > 60))

    com_dx = float(np.clip((com_x - cx) / wf, -0.5, 0.5))
    com_dy = float(np.clip((com_y - cy) / hf, -0.5, 0.5))

    full_cnt: np.ndarray | None = None
    if include_contour and cnt_best is not None and len(cnt_best) >= 3:
        approx = cv2.approxPolyDP(cnt_best, 0.02 * perim, True)
        if len(approx) >= 3:
            full_cnt = approx + np.array([[[bx, by]]], dtype=approx.dtype)

    return ObjectStructure(
        center_of_object=(float(cx), float(cy)),
        center_of_mass=(float(com_x), float(com_y)),
        com_offset=(com_dx, com_dy),
        shape=shape,
        rigidity="deformable" if is_deformable else "rigid",
        area_px=float(area_px),
        aspect_ratio=float(aspect),
        extent=float(extent),
        solidity=float(solidity),
        circularity=float(circularity),
        orientation_deg=float(orientation_deg),
        edge_density=float(edge_density),
        contour=full_cnt,
    )


def structure_similarity(ref: ObjectStructure | None, cand: ObjectStructure | None) -> float:
    """Compare two `ObjectStructure` snapshots in `[0, 1]`."""
    if ref is None or cand is None:
        return 0.5
    s_ext = float(np.exp(-2.8 * abs(cand.extent - ref.extent)))
    s_sol = float(np.exp(-2.8 * abs(cand.solidity - ref.solidity)))
    s_circ = float(np.exp(-2.5 * abs(cand.circularity - ref.circularity)))
    s_asp = float(np.exp(-1.8 * abs(np.log(max(1e-3, cand.aspect_ratio) / max(1e-3, ref.aspect_ratio)))))
    com_d = float(np.hypot(cand.com_offset[0] - ref.com_offset[0], cand.com_offset[1] - ref.com_offset[1]))
    s_com = float(np.exp(-3.5 * com_d))
    s_edge = float(np.exp(-3.0 * abs(cand.edge_density - ref.edge_density)))
    return float(
        np.clip(
            0.20 * s_sol
            + 0.18 * s_ext
            + 0.14 * s_circ
            + 0.18 * s_asp
            + 0.18 * s_com
            + 0.12 * s_edge,
            0.0,
            1.0,
        )
    )
