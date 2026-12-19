"""Scaled-down sparse SAM 2 auditor (video + live webcam) and delayed agreement logic."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import queue
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import AuditorConfig, PathsConfig
from .coords import BBox, bbox_center, bbox_iou
from .frame_source import VideoFileSource
from .target_init import InitPrompt

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuditorRecord:
    """Single-frame SAM 2 auditor output in full-frame pixel coordinates."""

    frame_idx: int
    centroid: tuple[float, float]
    bbox: BBox
    score: float


@dataclass(frozen=True)
class AuditDecision:
    """Outcome of comparing delayed auditor output with tracker history."""

    frame_idx: int
    status: str  # "OK" | "DISAGREE" | "CORRECTION"
    iou: float
    center_dist: float
    auditor_record: AuditorRecord


def _sam2_overrides(sam_image_size: int) -> list[str]:
    """Build Hydra overrides for downscaled SAM 2 Hiera-T inference."""
    sz = int(sam_image_size)
    if sz == 1024 or sz <= 0:
        return []
    feat = sz // 16
    return [
        f"++model.image_size={sz}",
        f"++model.memory_attention.layer.self_attention.feat_sizes=[{feat},{feat}]",
        f"++model.memory_attention.layer.cross_attention.feat_sizes=[{feat},{feat}]",
    ]


def _downscale_frame(frame: np.ndarray, max_side: int) -> tuple[np.ndarray, float, float]:
    """Downscale BGR frame so max(H, W) <= max_side. Returns (img, scale_x, scale_y)."""
    h, w = frame.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return frame, 1.0, 1.0
    sc = float(max_side) / float(max(h, w))
    nw = max(16, int(round(w * sc)))
    nh = max(16, int(round(h * sc)))
    small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return small, nw / float(w), nh / float(h)


def extract_frames_to_jpeg(
    video_path: str | Path,
    cache_dir: str | Path,
    jpeg_quality: int = 75,
    expected_frames: int = 0,
    *,
    frame_stride: int = 30,
    max_side: int = 512,
    start_frame_idx: int = 0,
    target_height: int | None = None,
) -> tuple[Path, list[int], tuple[float, float]]:
    """Extract sparse, downscaled JPEG keyframes for low-cost SAM 2 auditing.

    Returns `(cache_dir, frame_map, (scale_x, scale_y))` where `frame_map[slot]` is the
    original video frame index and `(scale_x, scale_y)` converts full -> cached pixels.
    """
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(frame_stride))
    vid_stat = Path(video_path).stat()
    vid_size, vid_mtime_ns = int(vid_stat.st_size), int(vid_stat.st_mtime_ns)
    meta_path = out_dir / "frame_map.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("stride") == stride
                and meta.get("max_side") == int(max_side)
                and meta.get("target_height") == target_height
                and meta.get("video") == str(video_path)
                and int(meta.get("video_size", -1)) == vid_size
                and int(meta.get("video_mtime_ns", -1)) == vid_mtime_ns
                and int(meta.get("expected_frames", -1)) == int(expected_frames)
                and start_frame_idx in meta.get("frame_map", [])
                and len(list(out_dir.glob("*.jpg"))) == len(meta.get("frame_map", []))
            ):
                fm = [int(v) for v in meta["frame_map"]]
                sx, sy = float(meta["scale_x"]), float(meta["scale_y"])
                logger.info("Reusing %d sparse cached keyframes in %s (stride=%d)", len(fm), out_dir, stride)
                return out_dir, fm, (sx, sy)
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            pass

    for p in out_dir.glob("*.jpg"):
        p.unlink(missing_ok=True)

    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(max(45, min(95, jpeg_quality)))]
    frame_map: list[int] = []
    sx, sy = 1.0, 1.0
    slot = 0
    with VideoFileSource(video_path, target_height=target_height) as src:
        for idx, _, frame in src:
            if idx % stride != 0 and idx != start_frame_idx:
                continue
            small, sx, sy = _downscale_frame(frame, max_side)
            cv2.imwrite(str(out_dir / f"{slot:06d}.jpg"), small, params)
            frame_map.append(idx)
            slot += 1

    meta_path.write_text(
        json.dumps(
            {
                "video": str(video_path),
                "video_size": vid_size,
                "video_mtime_ns": vid_mtime_ns,
                "stride": stride,
                "max_side": int(max_side),
                "target_height": target_height,
                "expected_frames": int(expected_frames),
                "scale_x": sx,
                "scale_y": sy,
                "frame_map": frame_map,
            }
        ),
        encoding="utf-8",
    )
    logger.info(
        "Extracted %d sparse keyframes to %s (stride=%d, max_side=%d, scale=%.2fx%.2f)",
        len(frame_map),
        out_dir,
        stride,
        max_side,
        sx,
        sy,
    )
    return out_dir, frame_map, (sx, sy)


def _mask_stats(
    mask_bool: np.ndarray,
    logit_score: float,
    inv_sx: float = 1.0,
    inv_sy: float = 1.0,
) -> tuple[tuple[float, float], BBox, float] | None:
    ys, xs = np.nonzero(mask_bool)
    if xs.size == 0 or ys.size == 0:
        return None
    x1, x2 = float(xs.min()) * inv_sx, float(xs.max() + 1) * inv_sx
    y1, y2 = float(ys.min()) * inv_sy, float(ys.max() + 1) * inv_sy
    cx = float(xs.mean()) * inv_sx
    cy = float(ys.mean()) * inv_sy
    bbox: BBox = (
        int(round(x1)),
        int(round(y1)),
        max(1, int(round(x2 - x1))),
        max(1, int(round(y2 - y1))),
    )
    return (cx, cy), bbox, float(logit_score)


def _scale_prompt(prompt_point: tuple[int, int] | None, prompt_box: BBox | None, sx: float, sy: float) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    points = labels = box = None
    if prompt_point is not None:
        points = np.array([[prompt_point[0] * sx, prompt_point[1] * sy]], dtype=np.float32)
        labels = np.array([1], dtype=np.int32)
    if prompt_box is not None:
        bx, by, bw, bh = prompt_box
        box = np.array([bx * sx, by * sy, (bx + bw) * sx, (by + bh) * sy], dtype=np.float32)
    return points, labels, box


def _auditor_worker(
    frames_dir: str,
    frame_map: list[int],
    scale_xy: tuple[float, float],
    sam_image_size: int,
    checkpoint: str,
    model_cfg: str,
    start_slot: int,
    prompt_point: tuple[int, int] | None,
    prompt_box: BBox | None,
    results_path: str,
    out_queue: Any,
    stop_event: Any,
    min_mask_area_px: int,
    min_mask_score: float,
    async_loading_frames: bool,
    offload_video_to_cpu: bool,
    offload_state_to_cpu: bool,
) -> None:
    """Isolated worker running scaled-down sparse SAM 2 video predictor on CPU."""
    worker_log = logging.getLogger("auditor.worker")
    try:
        import torch
        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda obj, *args, **kwargs: obj  # type: ignore[attr-defined]
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as exc:
        out_queue.put({"error": f"SAM 2 import failed: {exc}"})
        return

    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        out_queue.put({"error": f"SAM 2 checkpoint missing: {ckpt_path}"})
        return

    sx, sy = scale_xy
    inv_sx = 1.0 / max(1e-6, sx)
    inv_sy = 1.0 / max(1e-6, sy)
    out_file = Path(results_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        overrides = _sam2_overrides(sam_image_size)
        predictor = build_sam2_video_predictor(
            model_cfg,
            str(ckpt_path),
            device="cpu",
            hydra_overrides_extra=overrides,
        )
        with torch.inference_mode():
            state = predictor.init_state(
                video_path=frames_dir,
                offload_video_to_cpu=offload_video_to_cpu,
                offload_state_to_cpu=offload_state_to_cpu,
                async_loading_frames=async_loading_frames,
            )
            points, labels, box = _scale_prompt(prompt_point, prompt_box, sx, sy)
            slot = max(0, min(len(frame_map) - 1, int(start_slot))) if frame_map else 0
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=slot,
                obj_id=1,
                points=points,
                labels=labels,
                box=box,
            )

            with out_file.open("w", encoding="utf-8") as fh:
                for out_slot, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state):
                    if stop_event.is_set():
                        break
                    real_idx = frame_map[out_slot] if out_slot < len(frame_map) else int(out_slot)
                    for i, oid in enumerate(out_obj_ids):
                        if int(oid) != 1:
                            continue
                        logits = out_mask_logits[i, 0]
                        mask_bool = (logits > 0.0).cpu().numpy()
                        area = int(mask_bool.sum())
                        if area < min_mask_area_px:
                            continue
                        score = float(torch.sigmoid(logits[logits > 0.0]).mean().item())
                        if score < min_mask_score:
                            continue
                        stats = _mask_stats(mask_bool, score, inv_sx, inv_sy)
                        if stats is None:
                            continue
                        centroid, bbox, conf = stats
                        payload = {
                            "frame_idx": int(real_idx),
                            "centroid": [round(centroid[0], 2), round(centroid[1], 2)],
                            "bbox": list(bbox),
                            "score": round(conf, 4),
                        }
                        fh.write(json.dumps(payload) + "\n")
                        fh.flush()
                        out_queue.put(payload)
            predictor.reset_state(state)
    except Exception as exc:  # pragma: no cover - runtime safety in worker process
        worker_log.exception("Auditor worker failed")
        out_queue.put({"error": str(exc)})
    finally:
        out_queue.put({"done": True})


def _live_auditor_worker(
    sam_image_size: int,
    checkpoint: str,
    model_cfg: str,
    results_path: str,
    in_queue: Any,
    out_queue: Any,
    stop_event: Any,
    min_mask_area_px: int,
    min_mask_score: float,
) -> None:
    """Low-frequency single-frame SAM 2 image auditor for live webcam mode."""
    try:
        import torch
        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda obj, *args, **kwargs: obj  # type: ignore[attr-defined]
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        out_queue.put({"error": f"SAM 2 import failed: {exc}"})
        out_queue.put({"done": True})
        return

    out_file = Path(results_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        sz = int(sam_image_size)
        model = build_sam2(
            model_cfg,
            str(checkpoint),
            device="cpu",
            hydra_overrides_extra=_sam2_overrides(sz),
        )
        predictor = SAM2ImagePredictor(model)
        if sz != 1024 and sz > 0:
            predictor._bb_feat_sizes = [(sz // 4, sz // 4), (sz // 8, sz // 8), (sz // 16, sz // 16)]

        with out_file.open("w", encoding="utf-8") as fh:
            while not stop_event.is_set():
                try:
                    job = in_queue.get(timeout=0.3)
                except queue.Empty:
                    continue
                if job is None or stop_event.is_set():
                    break
                real_idx, small_bgr, box_xywh, inv_sx, inv_sy = job
                rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
                bx, by, bw, bh = box_xywh
                box_xyxy = np.array([bx, by, bx + bw, by + bh], dtype=np.float32)
                with torch.inference_mode():
                    predictor.set_image(rgb)
                    masks, scores, _ = predictor.predict(box=box_xyxy, multimask_output=False)
                mask_bool = masks[0] > 0.0
                area = int(mask_bool.sum())
                conf = float(scores[0])
                if area < min_mask_area_px or conf < min_mask_score:
                    continue
                stats = _mask_stats(mask_bool, conf, inv_sx, inv_sy)
                if stats is None:
                    continue
                centroid, bbox, score = stats
                payload = {
                    "frame_idx": int(real_idx),
                    "centroid": [round(centroid[0], 2), round(centroid[1], 2)],
                    "bbox": list(bbox),
                    "score": round(score, 4),
                }
                fh.write(json.dumps(payload) + "\n")
                fh.flush()
                out_queue.put(payload)
    except Exception as exc:  # pragma: no cover
        out_queue.put({"error": str(exc)})
    finally:
        out_queue.put({"done": True})


class AuditorClient:
    """Manages scaled-down sparse SAM 2 auditor (video or live webcam)."""

    def __init__(self, cfg: AuditorConfig, paths: PathsConfig) -> None:
        self.cfg = cfg
        self.paths = paths
        self._ctx = mp.get_context("spawn")
        self._queue: Any = None
        self._in_queue: Any = None
        self._stop_event: Any = None
        self._proc: mp.Process | None = None
        self._results: dict[int, AuditorRecord] = {}
        self._done = False
        self._disagree_streak = 0
        self._last_checked_frame = -1
        self._live_mode = False

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    @property
    def done(self) -> bool:
        return self._done

    def start(
        self,
        frames_dir: str | Path,
        prompt: InitPrompt,
        start_frame_idx: int = 0,
        *,
        frame_map: list[int] | None = None,
        scale_xy: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        """Spawn the sparse SAM 2 video predictor process."""
        if not self.cfg.enabled:
            self._done = True
            return
        self.stop()
        self._results.clear()
        self._done = False
        self._disagree_streak = 0
        self._last_checked_frame = -1
        self._live_mode = False
        ckpt = Path(self.paths.sam2_checkpoint)
        if not ckpt.exists():
            raise FileNotFoundError(f"SAM 2 checkpoint missing at '{ckpt}'. Cannot start auditor.")
        if 0 < self.cfg.sam_image_size < 512:
            logger.warning(
                "auditor.sam_image_size=%d is below recommended 512px floor; real-scene IoU may degrade severely.",
                self.cfg.sam_image_size,
            )

        if frame_map is None:
            jpgs = sorted(Path(frames_dir).glob("*.jpg"))
            frame_map = list(range(len(jpgs)))
        try:
            start_slot = frame_map.index(int(start_frame_idx))
        except ValueError:
            start_slot = min(range(len(frame_map)), key=lambda i: abs(frame_map[i] - start_frame_idx)) if frame_map else 0

        self._queue = self._ctx.Queue()
        self._stop_event = self._ctx.Event()
        self._proc = self._ctx.Process(
            target=_auditor_worker,
            args=(
                str(frames_dir),
                frame_map,
                scale_xy,
                self.cfg.sam_image_size,
                str(ckpt),
                self.paths.sam2_config,
                start_slot,
                prompt.point,
                prompt.box,
                self.paths.auditor_results,
                self._queue,
                self._stop_event,
                self.cfg.min_mask_area_px,
                self.cfg.min_mask_score,
                self.cfg.async_loading_frames,
                self.cfg.offload_video_to_cpu,
                self.cfg.offload_state_to_cpu,
            ),
            daemon=True,
        )
        self._proc.start()
        logger.info(
            "Started sparse SAM 2 auditor (pid=%s, sz=%d, frames=%d, stride=%d)",
            self._proc.pid,
            self.cfg.sam_image_size,
            len(frame_map),
            self.cfg.frame_stride,
        )

    def start_live(self) -> None:
        """Spawn the low-frequency single-frame SAM 2 auditor for live webcam mode."""
        if not self.cfg.enabled:
            self._done = True
            return
        self.stop()
        self._results.clear()
        self._done = False
        self._disagree_streak = 0
        self._last_checked_frame = -1
        self._live_mode = True
        ckpt = Path(self.paths.sam2_checkpoint)
        if not ckpt.exists():
            logger.warning("SAM 2 checkpoint missing at '%s'; live auditor disabled.", ckpt)
            self._done = True
            return
        self._in_queue = self._ctx.Queue(maxsize=1)
        self._queue = self._ctx.Queue()
        self._stop_event = self._ctx.Event()
        self._proc = self._ctx.Process(
            target=_live_auditor_worker,
            args=(
                self.cfg.sam_image_size,
                str(ckpt),
                self.paths.sam2_config,
                self.paths.auditor_results,
                self._in_queue,
                self._queue,
                self._stop_event,
                self.cfg.min_mask_area_px,
                self.cfg.min_mask_score,
            ),
            daemon=True,
        )
        self._proc.start()
        logger.info("Started live SAM 2 auditor (pid=%s, sz=%d, every=%d frames)", self._proc.pid, self.cfg.sam_image_size, self.cfg.audit_every)

    def submit_live_frame(self, frame_idx: int, frame_bgr: np.ndarray, bbox: BBox) -> bool:
        """Enqueue one downscaled frame for live audit (drops if worker busy)."""
        if not self._live_mode or not self.is_running or self._in_queue is None:
            return False
        small, sx, sy = _downscale_frame(frame_bgr, self.cfg.max_side)
        bx, by, bw, bh = bbox
        sbox = (bx * sx, by * sy, max(2.0, bw * sx), max(2.0, bh * sy))
        try:
            self._in_queue.put_nowait((int(frame_idx), small, sbox, 1.0 / max(1e-6, sx), 1.0 / max(1e-6, sy)))
            return True
        except queue.Full:
            return False

    @property
    def status_label(self) -> str:
        """Short status label for HUD indicators."""
        if not self.cfg.enabled:
            return "OFF"
        if self.is_running:
            return "ON"
        if self._results and self._done:
            return "DONE"
        return "OFF"

    def poll_results(self) -> list[AuditorRecord]:
        """Drain any ready auditor records without blocking the fast loop."""
        if self._queue is None:
            return []
        fresh: list[AuditorRecord] = []
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if "done" in item:
                self._done = True
                break
            if "error" in item:
                logger.error("Auditor error: %s", item["error"])
                self._done = True
                break
            rec = AuditorRecord(
                frame_idx=int(item["frame_idx"]),
                centroid=(float(item["centroid"][0]), float(item["centroid"][1])),
                bbox=tuple(int(v) for v in item["bbox"]),  # type: ignore[assignment]
                score=float(item["score"]),
            )
            self._results[rec.frame_idx] = rec
            fresh.append(rec)
        return fresh

    def get_result(self, frame_idx: int) -> AuditorRecord | None:
        """Return cached auditor result for `frame_idx`, if available."""
        return self._results.get(frame_idx)

    def evaluate_agreement(self, tracker_history: dict[int, BBox]) -> list[AuditDecision]:
        """Compare newly arrived delayed auditor outputs against same-frame tracker boxes."""
        decisions: list[AuditDecision] = []
        if not self.cfg.enabled or self.cfg.audit_every <= 0:
            return decisions

        # Evaluate every arriving sparse keyframe that aligns with audit_every (or all if stride >= audit_every).
        check_all = self._live_mode or self.cfg.frame_stride >= self.cfg.audit_every
        ready_frames = sorted(
            idx
            for idx in self._results
            if idx > self._last_checked_frame
            and (check_all or idx % self.cfg.audit_every == 0)
            and idx in tracker_history
        )
        for idx in ready_frames:
            self._last_checked_frame = idx
            aud = self._results[idx]
            trk_box = tracker_history[idx]
            iou = bbox_iou(trk_box, aud.bbox)
            tcx, tcy = bbox_center(trk_box)
            acx, acy = aud.centroid
            center_dist = float(np.hypot(tcx - acx, tcy - acy))
            max_center_dist = max(
                self.cfg.agree_min_center_px,
                self.cfg.agree_center_dist_factor * max(aud.bbox[2], aud.bbox[3]),
            )
            agreed = iou >= self.cfg.agree_iou_threshold or center_dist <= max_center_dist

            if agreed:
                self._disagree_streak = 0
                logger.info("Auditor frame %d: OK (iou=%.2f, dist=%.1fpx)", idx, iou, center_dist)
                decisions.append(AuditDecision(idx, "OK", iou, center_dist, aud))
            else:
                self._disagree_streak += 1
                if self._disagree_streak >= self.cfg.disagree_streak_limit:
                    self._disagree_streak = 0
                    logger.warning("Auditor frame %d: CORRECTION (iou=%.2f, dist=%.1fpx)", idx, iou, center_dist)
                    decisions.append(AuditDecision(idx, "CORRECTION", iou, center_dist, aud))
                else:
                    logger.warning(
                        "Auditor frame %d: DISAGREE %d/%d (iou=%.2f, dist=%.1fpx)",
                        idx,
                        self._disagree_streak,
                        self.cfg.disagree_streak_limit,
                        iou,
                        center_dist,
                    )
                    decisions.append(AuditDecision(idx, "DISAGREE", iou, center_dist, aud))
        return decisions

    def stop(self, timeout_s: float = 2.0) -> None:
        """Signal the worker to stop and reap its process cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._in_queue is not None:
            try:
                self._in_queue.put_nowait(None)
            except Exception:
                pass
        if self._proc is not None:
            self._proc.join(timeout=timeout_s)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
            self._proc = None
        for q in (self._in_queue, self._queue):
            if q is not None:
                try:
                    q.close()
                except Exception:
                    pass
        self._in_queue = None
        self._queue = None
        self._live_mode = False
