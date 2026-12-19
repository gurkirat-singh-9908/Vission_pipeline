"""Frame source abstraction for offline video and future live cameras."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FrameDecodeError(RuntimeError):
    """Raised when a video source fails to open or decode a frame."""


class FrameSource(ABC):
    """Abstract source yielding `(frame_idx, timestamp_s, bgr_frame)` tuples."""

    @property
    @abstractmethod
    def fps(self) -> float:
        """Nominal frame rate in frames per second."""

    @property
    @abstractmethod
    def frame_size(self) -> tuple[int, int]:
        """Frame dimensions as `(width, height)`."""

    @property
    @abstractmethod
    def frame_count(self) -> int:
        """Estimated frame count, or `0` if unknown/live."""

    @abstractmethod
    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield `(idx, timestamp_s, frame)` sequentially."""

    @abstractmethod
    def read_frame(self, idx: int = 0) -> np.ndarray:
        """Read a single frame by index without closing the source."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying capture handles."""

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def _resize_to_height(frame: np.ndarray, target_height: int | None) -> np.ndarray:
    """Resize frame proportionally to `target_height` pixels when requested."""
    if not target_height or target_height <= 0:
        return frame
    h, w = frame.shape[:2]
    if h == target_height or h == 0:
        return frame
    new_w = max(2, int(round(w * (target_height / float(h)))))
    interp = cv2.INTER_LINEAR if target_height > h else cv2.INTER_AREA
    return cv2.resize(frame, (new_w, target_height), interpolation=interp)


class VideoFileSource(FrameSource):
    """OpenCV `VideoCapture` implementation for local video files."""

    def __init__(
        self,
        path: str | Path,
        loop: bool = False,
        target_height: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.loop = bool(loop)
        self.target_height = target_height
        if not self.path.exists():
            raise FileNotFoundError(f"Video file not found: {self.path}")

        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            self._cap.release()
            raise FrameDecodeError(
                f"Failed to open video '{self.path}'. "
                "Verify codec support (e.g. VP8/VP9 for .webm) and file integrity."
            )

        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self._fps <= 1e-3:
            self._fps = 30.0
        raw_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        raw_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if target_height and target_height > 0 and raw_h > 0:
            self._width = max(2, int(round(raw_w * (target_height / float(raw_h)))))
            self._height = target_height
        else:
            self._width = raw_w
            self._height = raw_h
        self._frame_count = max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        logger.info(
            "Opened video %s (%dx%d @ %.2f FPS, header frames=%d)",
            self.path,
            self._width,
            self._height,
            self._fps,
            self._frame_count,
        )

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return (self._width, self._height)

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def read_frame(self, idx: int = 0) -> np.ndarray:
        """Seek to `idx` and return the decoded BGR frame."""
        if idx < 0:
            raise ValueError(f"Frame index must be non-negative, got {idx}")
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise FrameDecodeError(
                f"Failed to decode frame {idx} from '{self.path}'. "
                "Check .webm VP8/VP9 stream integrity or OpenCV FFmpeg backend."
            )
        frame = _resize_to_height(frame, self.target_height)
        if self._width == 0 or self._height == 0:
            self._height, self._width = frame.shape[:2]
        return frame

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Iterate through frames starting at frame 0 (rewinding if `loop=True`)."""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        idx = 0
        try:
            while True:
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    if idx == 0:
                        raise FrameDecodeError(
                            f"Could not decode frame 0 from '{self.path}'. "
                            "Check .webm codec support and file integrity."
                        )
                    if self.loop:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                        idx = 0
                        continue
                    break
                frame = _resize_to_height(frame, self.target_height)
                if self._width == 0 or self._height == 0:
                    self._height, self._width = frame.shape[:2]
                pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts = pos_ms / 1000.0 if pos_ms > 0.0 else idx / self._fps
                yield idx, ts, frame
                idx += 1
        finally:
            self.close()

    def close(self) -> None:
        """Release the OpenCV VideoCapture handle."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None  # type: ignore[assignment]


class CameraSource(FrameSource):
    """Live webcam capture via OpenCV `VideoCapture` (V4L2 preferred on Linux)."""

    def __init__(
        self,
        cam_index: int = 0,
        target_height: int = 720,
        fps: float = 30.0,
        buffer_size: int = 2,
    ) -> None:
        self.cam_index = int(cam_index)
        self.target_height = target_height
        cap = cv2.VideoCapture(self.cam_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.cam_index)
        if not cap.isOpened():
            cap.release()
            raise FrameDecodeError(
                f"Failed to open webcam index {self.cam_index}. "
                "Check /dev/video* permissions and connected devices."
            )

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        req_w = int(round(target_height * 16.0 / 9.0)) if target_height > 0 else 1280
        req_h = target_height if target_height > 0 else 720
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(req_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(req_h))
        cap.set(cv2.CAP_PROP_FPS, float(fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, float(max(1, buffer_size)))

        self._cap = cap
        self._fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
        if self._fps <= 1e-3:
            self._fps = float(fps)
        self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or req_w)
        self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or req_h)
        logger.info(
            "Opened webcam %d (%dx%d @ %.1f FPS)",
            self.cam_index,
            self._width,
            self._height,
            self._fps,
        )

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return (self._width, self._height)

    @property
    def frame_count(self) -> int:
        return 0

    def read_frame(self, idx: int = 0) -> np.ndarray:
        del idx
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise FrameDecodeError(f"Failed to grab frame from webcam {self.cam_index}.")
        frame = _resize_to_height(frame, self.target_height)
        self._height, self._width = frame.shape[:2]
        return frame

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        idx = 0
        try:
            while True:
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    raise FrameDecodeError(f"Lost webcam feed on index {self.cam_index}.")
                frame = _resize_to_height(frame, self.target_height)
                self._height, self._width = frame.shape[:2]
                yield idx, idx / self._fps, frame
                idx += 1
        finally:
            self.close()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None  # type: ignore[assignment]
