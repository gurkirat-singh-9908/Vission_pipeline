"""Frame-0 target selection UI (point click or box drag) and SAM 2 mask initializer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import PathsConfig
from .coords import BBox

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InitPrompt:
    """User or CLI prompt on frame 0."""

    point: tuple[int, int] | None = None
    box: BBox | None = None


@dataclass(frozen=True)
class InitResult:
    """Initial target mask and bounding box derived from frame 0."""

    prompt: InitPrompt
    mask: np.ndarray  # uint8 binary mask (0 or 255), shape (H, W)
    bbox: BBox
    score: float


def mask_to_bbox(mask: np.ndarray) -> BBox:
    """Return tightly enclosing `(x, y, w, h)` bbox for a binary mask."""
    ys, xs = np.nonzero(mask > 0)
    if xs.size == 0 or ys.size == 0:
        raise ValueError("Cannot compute bounding box from an empty mask.")
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return (x1, y1, max(1, x2 - x1 + 1), max(1, y2 - y1 + 1))


def select_prompt_interactive(frame_bgr: np.ndarray, window_name: str = "Select Target") -> InitPrompt:
    """Let the user click a point or drag a bounding box on frame 0."""
    state: dict[str, object] = {
        "dragging": False,
        "start": None,
        "current": None,
        "point": None,
        "box": None,
    }

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["start"] = (x, y)
            state["current"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["current"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
            state["dragging"] = False
            sx, sy = state["start"]  # type: ignore[misc]
            dx, dy = abs(x - sx), abs(y - sy)
            if dx >= 8 and dy >= 8:
                bx, by = min(sx, x), min(sy, y)
                state["box"] = (bx, by, dx, dy)
                state["point"] = None
            else:
                state["point"] = (x, y)
                state["box"] = None
            state["current"] = (x, y)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    try:
        while True:
            canvas = frame_bgr.copy()
            cv2.putText(
                canvas,
                "Click point OR drag box | ENTER/SPACE=confirm | r=reset | q=quit",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if state["dragging"] and state["start"] and state["current"]:
                sx, sy = state["start"]  # type: ignore[misc]
                cx, cy = state["current"]  # type: ignore[misc]
                cv2.rectangle(canvas, (sx, sy), (cx, cy), (0, 255, 0), 2)
            elif state["box"] is not None:
                bx, by, bw, bh = state["box"]  # type: ignore[misc]
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
            elif state["point"] is not None:
                px, py = state["point"]  # type: ignore[misc]
                cv2.circle(canvas, (px, py), 6, (0, 255, 0), -1)

            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32):  # Enter or Space
                if state["box"] is not None or state["point"] is not None:
                    return InitPrompt(
                        point=state["point"],  # type: ignore[arg-type]
                        box=state["box"],  # type: ignore[arg-type]
                    )
            elif key == ord("r"):
                state["point"] = None
                state["box"] = None
                state["dragging"] = False
            elif key in (ord("q"), 27):  # q or Esc
                raise KeyboardInterrupt("Target selection cancelled by user.")
    finally:
        cv2.destroyWindow(window_name)


def run_sam2_frame0_mask(
    frame_bgr: np.ndarray,
    prompt: InitPrompt,
    paths: PathsConfig,
) -> InitResult:
    """Generate a binary target mask for frame 0 using SAM 2 on CPU."""
    ckpt = Path(paths.sam2_checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"SAM 2 checkpoint missing at '{ckpt}'. "
            "Download sam2.1_hiera_tiny.pt into checkpoints/ and retry."
        )
    if prompt.point is None and prompt.box is None:
        raise ValueError("InitPrompt requires either a point or a box.")

    try:
        import torch
        if not hasattr(torch.jit, "script"):
            # PyTorch 2.16 removed torch.jit.script; SAM2Transforms works in eager mode on CPU.
            torch.jit.script = lambda obj, *args, **kwargs: obj  # type: ignore[attr-defined]
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise RuntimeError(
            "SAM 2 is not installed in the active environment. "
            "Install torch and git+https://github.com/facebookresearch/sam2.git."
        ) from exc

    logger.info("Loading SAM 2 image predictor on CPU from %s", ckpt)
    sam2_model = build_sam2(paths.sam2_config, str(ckpt), device="cpu")
    predictor = SAM2ImagePredictor(sam2_model)

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    point_coords = None
    point_labels = None
    box_xyxy = None
    if prompt.point is not None:
        point_coords = np.array([[prompt.point[0], prompt.point[1]]], dtype=np.float32)
        point_labels = np.array([1], dtype=np.int32)
    if prompt.box is not None:
        bx, by, bw, bh = prompt.box
        box_xyxy = np.array([bx, by, bx + bw, by + bh], dtype=np.float32)

    with torch.inference_mode():
        predictor.set_image(frame_rgb)
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box_xyxy,
            multimask_output=prompt.box is None,
        )

    best_idx = int(np.argmax(scores))
    mask_bool = masks[best_idx] > 0.0
    if not np.any(mask_bool):
        raise RuntimeError("SAM 2 returned an empty mask for frame 0 prompt.")
    mask_u8 = mask_bool.astype(np.uint8) * 255
    bbox = mask_to_bbox(mask_u8)
    score = float(scores[best_idx])
    logger.info("SAM 2 frame-0 mask ready: bbox=%s, score=%.3f", bbox, score)
    return InitResult(prompt=prompt, mask=mask_u8, bbox=bbox, score=score)


def initialize_target(
    frame_bgr: np.ndarray,
    paths: PathsConfig,
    *,
    headless: bool = False,
    init_point: tuple[int, int] | None = None,
    init_box: BBox | None = None,
    window_name: str = "Select Target",
) -> InitResult:
    """Resolve user/CLI prompt and run SAM 2 to produce frame-0 target mask."""
    if init_box is not None or init_point is not None:
        prompt = InitPrompt(point=init_point, box=init_box)
    elif headless:
        raise ValueError(
            "Headless mode requires --init-point x,y or --init-box x,y,w,h."
        )
    else:
        prompt = select_prompt_interactive(frame_bgr, window_name=window_name)
    return run_sam2_frame0_mask(frame_bgr, prompt, paths)
