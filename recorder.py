import json
import os
import re
import time
import cv2
import numpy as np


class TestRecorder:
    """Records annotated test video (.mp4) + per-frame telemetry (.jsonl) for a fixed duration."""

    def __init__(self, out_dir: str, duration_s: float = 60.0):
        self.out_dir = out_dir
        self.duration_s = float(duration_s)
        self.writer: cv2.VideoWriter | None = None
        self.log_f = None
        self.video_path: str | None = None
        self.log_path: str | None = None
        self.start_t = 0.0
        self.frame_idx = 0
        self.active = False

    def start(self, frame_shape: tuple[int, ...], fps: float = 20.0):
        self.stop()
        os.makedirs(self.out_dir, exist_ok=True)
        h, w = frame_shape[:2]
        fps = float(np.clip(fps if fps and fps > 1.0 else 20.0, 10.0, 30.0))
        nums = [
            int(m.group(1))
            for fn in os.listdir(self.out_dir)
            if (m := re.match(r"^t(\d+)\.(?:mp4|avi|jsonl)$", fn))
        ]
        tag = f"t{(max(nums) + 1) if nums else 1}"
        self.video_path = os.path.join(self.out_dir, f"{tag}.mp4")
        self.log_path = os.path.join(self.out_dir, f"{tag}.jsonl")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(self.video_path, fourcc, fps, (w, h))
        if not self.writer.isOpened():
            self.video_path = os.path.join(self.out_dir, f"{tag}.avi")
            self.writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        self.log_f = open(self.log_path, "w", buffering=1)
        self.start_t = time.monotonic()
        self.frame_idx = 0
        self.active = True
        print(f"[REC] started ({self.duration_s:.0f}s) -> {self.video_path}", flush=True)

    def remaining_s(self) -> float:
        if not self.active:
            return 0.0
        return max(0.0, self.duration_s - (time.monotonic() - self.start_t))

    def write(self, frame: np.ndarray, state: str, res, model) -> bool:
        """Writes one frame + telemetry; returns False once duration_s elapses."""
        if not self.active:
            return False
        elapsed = time.monotonic() - self.start_t
        if elapsed >= self.duration_s:
            self.stop()
            return False
        if self.writer is not None:
            self.writer.write(frame)
        if self.log_f is not None:
            rec = {
                "f": self.frame_idx,
                "t": round(elapsed, 3),
                "state": state,
                "label": model.label,
                "acp": model.acp_status,
                "miss": model.miss,
            }
            if res is not None:
                rec.update({
                    "bbox": [round(v, 1) for v in res.bbox],
                    "psr": round(res.psr, 2),
                    "col": round(res.color_score, 3),
                    "pat": round(res.patch_score, 3),
                    "shp": round(res.shape_sim, 3),
                    "guess": res.shape_guess,
                    "comp": getattr(res, "color_composition", {}),
                    "abandoned": getattr(res, "abandoned_colors", []),
                    "bf": round(float(getattr(res, "bf_score", 1.0)), 3),
                    "rel": round(float(getattr(res, "rel_score", 1.0)), 3),
                    "static": res.is_stationary,
                    "coast": bool(getattr(res, "coasting", False)),
                })
            self.log_f.write(json.dumps(rec) + "\n")
        self.frame_idx += 1
        return True

    def stop(self):
        if not self.active and self.writer is None and self.log_f is None:
            return
        path = self.video_path
        frames = self.frame_idx
        self.active = False
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.log_f is not None:
            self.log_f.close()
            self.log_f = None
        if path:
            print(f"[REC] saved {frames} frames -> {path}", flush=True)
