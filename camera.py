import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")

import argparse
from collections import deque
from dataclasses import dataclass
import glob
import threading
import time
import cv2
import numpy as np

from detector_model import CustomObjectModel, TrackResult
from master_acp import ACPAnalyzer
from recorder import TestRecorder

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PROFILES_DIR = os.path.join(PKG_DIR, "profiles")
RECORDINGS_DIR = os.path.join(PKG_DIR, "recordings")


@dataclass
class VisionConfig:
    cam: str = "2"
    record: bool = False
    rec_duration_s: float = 60.0
    buffer_size: int = 8
    fps: float = 30.0
    bg_interval_s: float = 9.0
    bf_verify: bool = True
    bf_interval: int = 15
    use_acp: bool = True
    acp_interval_s: float = 12.0
    debug: bool = True
    filters: bool = True
    headless: bool = False


def parse_args(argv: list[str] | None = None) -> VisionConfig:
    p = argparse.ArgumentParser(description="Self-learning first-principles object detection and tracking pipeline")
    p.add_argument("--cam", default="2", help="Camera index (e.g. 2 for /dev/video2) or path to video file")
    p.add_argument("--record", action=argparse.BooleanOptionalAction, default=False, help="Enable/disable automatic recording")
    p.add_argument("--rec-duration", type=float, default=60.0, help="Recording segment duration in seconds")
    p.add_argument("--buffer-size", type=int, default=8, help="Hardware/ring capture buffer size in frames")
    p.add_argument("--fps", type=float, default=30.0, help="Requested camera capture FPS")
    p.add_argument("--bg-interval", type=float, default=9.0, help="Unconditional global re-detection interval in seconds")
    p.add_argument("--bf-verify", action=argparse.BooleanOptionalAction, default=True, help="Verify live lock against ACP screenshots via BFMatcher")
    p.add_argument("--bf-interval", type=int, default=15, help="Frames between iterative BFMatcher checks")
    p.add_argument("--acp", action=argparse.BooleanOptionalAction, default=True, help="Enable/disable async ACP web lookup")
    p.add_argument("--acp-interval", type=float, default=12.0, help="Periodic ACP refresh interval in seconds")
    p.add_argument("--debug", action=argparse.BooleanOptionalAction, default=True, help="Show/hide debug vectors and overlays")
    p.add_argument("--filters", action=argparse.BooleanOptionalAction, default=True, help="Show 4-panel Filter Inspector (BFMatcher, Color/Chess, Edges, MOSSE)")
    p.add_argument("--headless", action="store_true", default=False, help="Run without OpenCV GUI window")
    a = p.parse_args(argv)
    return VisionConfig(
        cam=str(a.cam),
        record=bool(a.record),
        rec_duration_s=max(1.0, float(a.rec_duration)),
        buffer_size=max(1, int(a.buffer_size)),
        fps=max(5.0, float(a.fps)),
        bg_interval_s=max(0.1, float(a.bg_interval)),
        bf_verify=bool(a.bf_verify),
        bf_interval=max(1, int(a.bf_interval)),
        use_acp=bool(a.acp),
        acp_interval_s=max(0.5, float(a.acp_interval)),
        debug=bool(a.debug),
        filters=bool(a.filters),
        headless=bool(a.headless),
    )


def _fit_text(text: str, max_w: int, scale: float = 0.46) -> str:
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    if tw <= max_w or len(text) <= 4:
        return text
    lo, hi = 1, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        (w, _), _ = cv2.getTextSize(text[:mid] + "...", cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        if w <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + "..."


def _draw_pill(frame: np.ndarray, text: str, x: int, y: int, fg: tuple[int, int, int], scale: float = 0.52):
    H, W = frame.shape[:2]
    text = _fit_text(text, max(40, W - 12), scale)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    px = max(4, min(W - tw - 8, x))
    py = max(th + 6, min(H - 6, y))
    cv2.rectangle(frame, (px - 4, py - th - 5), (px + tw + 4, py + 4), (20, 20, 20), -1)
    cv2.putText(frame, text, (px, py), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)


def _draw_hud(frame: np.ndarray, left: str, right: str, sub: str, fg: tuple[int, int, int]):
    """Render a 2-line compact top HUD so long ACP names never clip REC/FPS/status."""
    W = frame.shape[1]
    (rw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    right_x = max(8, W - rw - 8)
    _draw_pill(frame, _fit_text(left, max(80, right_x - 16), 0.46), 8, 20, fg, scale=0.46)
    _draw_pill(frame, right, right_x, 20, fg, scale=0.46)
    if sub:
        _draw_pill(frame, _fit_text(sub, max(80, W - 16), 0.44), 8, 44, fg, scale=0.44)


class VisionPipeline:
    """Single-in (frame) / single-out (TrackResult) self-learning vision pipeline."""

    def __init__(
        self,
        use_acp: bool = True,
        acp_client: ACPAnalyzer | None = None,
        bg_redetect_interval_s: float = 9.0,
        acp_refresh_s: float = 12.0,
        bf_verify: bool = True,
        bf_interval: int = 15,
        config: VisionConfig | None = None,
    ):
        cfg = config
        self.model = CustomObjectModel()
        if cfg is not None:
            use_acp = cfg.use_acp
            bg_redetect_interval_s = cfg.bg_interval_s
            acp_refresh_s = cfg.acp_interval_s
            bf_verify = cfg.bf_verify
            bf_interval = cfg.bf_interval
        self.model.bf_verify = bool(bf_verify)
        self.model.bf_interval = max(1, int(bf_interval))
        self.acp = acp_client if acp_client is not None else (ACPAnalyzer(cwd=PKG_DIR) if use_acp else None)
        self.state = "IDLE"
        self.prev_gray: np.ndarray | None = None
        self.last_ts: float | None = None
        self.job_id = 0
        self.bg_redetect_interval_s = float(bg_redetect_interval_s)
        self.acp_refresh_s = float(acp_refresh_s)
        self._last_acp_ts = 0.0
        self._acp_init_area = 1.0

        # Background 7.5s global re-detection worker
        self._last_bg_ts = 0.0
        self._bg_epoch = 0
        self._bg_lock = threading.Lock()
        self._bg_cv = threading.Condition(self._bg_lock)
        self._bg_req: tuple[dict, np.ndarray] | None = None
        self._bg_cand: dict | None = None
        self._bg_busy = False
        self._stop_bg = False
        self._bg_thread = threading.Thread(target=self._bg_worker, daemon=True, name="bg-redetect")
        self._bg_thread.start()

    def _bg_worker(self):
        while True:
            with self._bg_cv:
                while not self._stop_bg and self._bg_req is None:
                    self._bg_cv.wait(timeout=0.5)
                if self._stop_bg:
                    return
                snap, frame_copy = self._bg_req
                epoch = self._bg_epoch
                self._bg_req = None
                self._bg_busy = True
            cand = None
            try:
                cand = self.model.global_redetect_from_snapshot(snap, frame_copy, dt=0.033)
            except Exception:
                cand = None
            with self._bg_cv:
                self._bg_busy = False
                if cand is not None and not self._stop_bg and epoch == self._bg_epoch:
                    self._bg_cand = cand

    def _trigger_acp(self, frame: np.ndarray, stats: dict, reason: str) -> bool:
        if self.acp is None or not self.model.active:
            return False
        bbox = self.model.bbox_snapshot()
        if bbox is None:
            return False
        x, y, w, h = [int(round(v)) for v in bbox]
        H, W = frame.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + max(1, w)), min(H, y + max(1, h))
        # Freeze captured snapshot immediately so ACP web lookup never depends on live frames
        crop = frame[y1:y2, x1:x2].copy()
        if reason != "initial":
            self.model.add_acp_screenshot(crop, tag=reason)
        annotated = frame.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        next_id = self.job_id + 1
        prev_lbl = self.model.label if self.model.label != "custom" else ""
        if self.acp.analyze_async(next_id, crop, annotated, stats, reason=reason, prev_label=prev_lbl):
            self.job_id = next_id
            self._last_acp_ts = time.monotonic()
            if reason == "initial":
                self.model.acp_status = "researching"
            return True
        return False

    def select_roi(self, frame: np.ndarray, bbox: tuple[float, float, float, float]) -> dict:
        stats = self.model.learn_from_roi(frame, bbox, label="custom")
        self.state = "LOCKED"
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.last_ts = time.perf_counter()
        self._last_bg_ts = time.monotonic()
        self._acp_init_area = max(1.0, float(self.model.bbox[2] * self.model.bbox[3]))
        with self._bg_lock:
            self._bg_epoch += 1
            self._bg_req = None
            self._bg_cand = None
        self._trigger_acp(frame, stats, reason="initial")
        return stats

    def drop(self):
        if self.acp is not None:
            self.acp.cancel_inflight()
        with self._bg_lock:
            self._bg_epoch += 1
            self._bg_req = None
            self._bg_cand = None
        self.model.reset()
        self.state = "IDLE"

    def save_profile(self) -> str | None:
        return self.model.save_profile(PROFILES_DIR) if self.model.active else None

    def load_latest_profile(self) -> str | None:
        files = sorted(glob.glob(os.path.join(PROFILES_DIR, "*.json")), key=os.path.getmtime, reverse=True)
        if not files:
            return None
        self.model.load_profile(files[0])
        self.state = "SEARCHING"
        return files[0]

    def process_frame(self, frame: np.ndarray, dt: float | None = None) -> TrackResult | None:
        now = time.perf_counter()
        now_m = time.monotonic()
        if dt is None:
            dt = 0.033 if self.last_ts is None else max(0.005, min(0.25, now - self.last_ts))
        self.last_ts = now

        if self.acp is not None:
            acp_res = self.acp.poll_result()
            if acp_res and acp_res.get("_job_id") == self.job_id and self.model.active:
                if "_error" in acp_res:
                    if not self.model.acp_status.startswith("ready:") or acp_res.get("_reason") == "initial":
                        self.model.acp_status = f"local ({acp_res['_error']})"
                else:
                    self.model.apply_acp_params(acp_res)

        # Apply completed 7.5s background global re-detection candidate if better/recovered
        cand = None
        with self._bg_lock:
            if self._bg_cand is not None:
                cand = self._bg_cand
                self._bg_cand = None
        if cand is not None and self.model.active:
            if self.model.apply_global_redetect(cand):
                self.state = "LOCKED"

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res: TrackResult | None = None
        if self.state == "LOCKED":
            res = self.model.update(self.prev_gray, gray, frame, dt=dt)
            if res is None:
                self.state = "SEARCHING"
        elif self.state == "SEARCHING":
            res = self.model.redetect(frame, dt=dt)
            if res is not None:
                self.state = "LOCKED"
        self.prev_gray = gray

        # Schedule parallel 9.0s global re-detection unconditionally even while LOCKED
        if self.model.active and self.state in ("LOCKED", "SEARCHING"):
            if now_m - self._last_bg_ts >= self.bg_redetect_interval_s:
                with self._bg_cv:
                    if not self._bg_busy and self._bg_req is None:
                        snap = self.model.snapshot_for_redetect()
                        if snap is not None:
                            self._bg_req = (snap, frame.copy())
                            self._last_bg_ts = now_m
                            self._bg_cv.notify()

        # Trigger close-up scale-up ACP re-query (4.0s cooldown) or periodic 12s ACP refresh
        if self.state == "LOCKED" and res is not None and self.acp is not None:
            cur_area = max(1.0, float(res.bbox[2] * res.bbox[3]))
            if cur_area < 0.5 * self._acp_init_area:
                self._acp_init_area = cur_area
            stats = {"shape": res.shape_guess, "bbox": [float(v) for v in res.bbox]}
            if cur_area >= 1.85 * self._acp_init_area and (now_m - self._last_acp_ts >= 4.0):
                if self._trigger_acp(frame, stats, reason="closeup"):
                    self._acp_init_area = cur_area
            elif now_m - self._last_acp_ts >= self.acp_refresh_s and not self.acp.is_busy:
                self._trigger_acp(frame, stats, reason="periodic")

        return res

    def close(self):
        with self._bg_cv:
            self._stop_bg = True
            self._bg_req = None
            self._bg_cv.notify_all()
        if self._bg_thread.is_alive():
            self._bg_thread.join(timeout=2.0)
        if self.acp is not None:
            self.acp.close()


class BufferedCapture:
    """Threaded camera/video grabber with larger hardware & ring buffers so capture stays ahead of processing."""

    def __init__(self, cap: cv2.VideoCapture, buffer_size: int = 8):
        self.cap = cap
        self.buffer_size = max(1, int(buffer_size))
        self._buf: deque[tuple[int, np.ndarray]] = deque(maxlen=self.buffer_size)
        self._cv = threading.Condition()
        self._seq = 0
        self._read_seq = 0
        self._stop = False
        self._eof = False
        self._thread = threading.Thread(target=self._reader, daemon=True, name="cam-buffer")
        self._thread.start()

    def _reader(self):
        while True:
            with self._cv:
                if self._stop:
                    return
            ret, frame = self.cap.read()
            with self._cv:
                if self._stop:
                    return
                if not ret:
                    self._eof = True
                    self._cv.notify_all()
                    return
                self._seq += 1
                self._buf.append((self._seq, frame))
                self._cv.notify_all()

    @property
    def captured_frames(self) -> int:
        with self._cv:
            return self._seq

    @property
    def buffered_count(self) -> int:
        with self._cv:
            return len(self._buf)

    def recent_frames(self, k: int | None = None) -> list[np.ndarray]:
        with self._cv:
            items = list(self._buf)[-k:] if k is not None else list(self._buf)
            return [f.copy() for _, f in items]

    def read(self, timeout: float = 1.0) -> tuple[bool, np.ndarray | None]:
        with self._cv:
            deadline = time.monotonic() + max(0.05, float(timeout))
            while not self._stop and not self._eof and self._seq <= self._read_seq:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cv.wait(timeout=rem)
            if not self._buf or self._seq <= self._read_seq:
                return False, None
            seq, frame = self._buf[-1]
            self._read_seq = seq
            return True, frame.copy()

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def get(self, prop_id: int) -> float:
        return float(self.cap.get(prop_id))

    def release(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.cap.release()


def _open_camera(source: str | int = 1, buffer_size: int = 8, fps: float = 30.0) -> cv2.VideoCapture:
    src = int(source) if str(source).isdigit() else str(source)
    if isinstance(src, int):
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(src)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, float(fps))
    else:
        cap = cv2.VideoCapture(src)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, max(1, int(buffer_size)))
    return cap


def main(argv: list[str] | None = None):
    cfg = parse_args(argv)
    raw_cap = _open_camera(cfg.cam, buffer_size=cfg.buffer_size, fps=cfg.fps)
    if not raw_cap.isOpened():
        raise RuntimeError(f"Cannot open camera/source: {cfg.cam}")

    buf_cap = BufferedCapture(raw_cap, buffer_size=cfg.buffer_size)
    pipe = VisionPipeline(config=cfg)
    recorder = TestRecorder(RECORDINGS_DIR, duration_s=cfg.rec_duration_s)
    win = "Self-Learning Vision"
    f_win = "Filter Inspector (BFMatcher | Color | Edges | MOSSE)"
    show_filters = bool(cfg.filters and not cfg.headless)
    pipe.model.collect_filter_vis = show_filters
    if not cfg.headless:
        cv2.namedWindow(win)
    ui = {"drag_start": None, "drag_cur": None, "pick": None, "drop": False}
    show_debug = cfg.debug
    cam_fps = buf_cap.get(cv2.CAP_PROP_FPS) or cfg.fps

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_RBUTTONDOWN:
            ui["drop"] = True
        elif event == cv2.EVENT_LBUTTONDOWN:
            ui["drag_start"] = ui["drag_cur"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and ui["drag_start"] is not None:
            ui["drag_cur"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and ui["drag_start"] is not None:
            sx, sy = ui["drag_start"]
            ui["drag_start"] = ui["drag_cur"] = None
            if abs(x - sx) > 15 and abs(y - sy) > 15:
                ui["pick"] = (min(sx, x), min(sy, y), abs(x - sx), abs(y - sy))

    if not cfg.headless:
        cv2.setMouseCallback(win, on_mouse)
    notice = ""
    try:
        while buf_cap.isOpened():
            ret, frame = buf_cap.read(timeout=1.0)
            if not ret or frame is None:
                break
            if cfg.record and recorder.video_path is None:
                recorder.start(frame.shape, fps=cam_fps)
            t0 = time.perf_counter()

            if ui["drop"]:
                pipe.drop()
                ui["drop"], notice = False, ""
            if ui["pick"] is not None:
                pipe.select_roi(frame, ui["pick"])
                ui["pick"], notice = None, ""

            res = pipe.process_frame(frame)
            if pipe.state == "IDLE":
                if ui["drag_start"] and ui["drag_cur"]:
                    cv2.rectangle(frame, ui["drag_start"], ui["drag_cur"], (0, 255, 255), 2)
                left = f"RAW FEED | buf={buf_cap.buffered_count}/{cfg.buffer_size}"
                sub, col = "Drag ROI | l=load v=debug f=filters r=rec q=quit", (255, 220, 0)
            elif pipe.state == "LOCKED" and res is not None:
                x, y, w, h = res.bbox
                cx, cy = int(round(res.center_px[0])), int(round(res.center_px[1]))
                box_col = (0, 140, 255) if res.coasting else (0, 255, 0)
                cv2.rectangle(frame, (int(round(x)), int(round(y))), (int(round(x + w)), int(round(y + h))), box_col, 1 if res.coasting else 2)
                if res.contour is not None and len(res.contour) >= 3:
                    cv2.polylines(frame, [res.contour], True, (255, 255, 0), 1)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

                if show_debug:
                    for px, py in res.patch_pts:
                        cv2.circle(frame, (px, py), 3, (255, 255, 0), -1)
                    for dx, dy, dw, dh in res.distractors:
                        cv2.rectangle(frame, (int(dx), int(dy)), (int(dx + dw), int(dy + dh)), (0, 0, 220), 1)
                    lx, ly = res.light_dir
                    cv2.arrowedLine(frame, (cx, cy), (int(cx + lx * 32), int(cy + ly * 32)), (255, 255, 255), 2)
                    vx, vy = res.velocity
                    if np.hypot(vx, vy) > 10.0:
                        cv2.arrowedLine(frame, (cx, cy), (int(cx + vx * 0.25), int(cy + vy * 0.25)), (255, 0, 255), 2)
                    if res.mover_active and res.mover_bbox is not None:
                        hx, hy, hw, hh = res.mover_bbox
                        hcx, hcy = int(round(hx + hw * 0.5)), int(round(hy + hh * 0.5))
                        cv2.rectangle(frame, (int(round(hx)), int(round(hy))), (int(round(hx + hw)), int(round(hy + hh))), (0, 180, 255), 2)
                        cv2.line(frame, (hcx, hcy), (cx, cy), (0, 215, 255), 1, cv2.LINE_AA)
                        _draw_pill(frame, "CO-MOVER", int(round(hx)), max(56, int(round(hy)) - 4), (0, 180, 255), scale=0.40)

                comp_txt = " ".join(f"{k}:{int(round(v * 100))}%" for k, v in list(res.color_composition.items())[:3])
                ab_txt = f" NO[{','.join(res.abandoned_colors)}]" if res.abandoned_colors else ""
                lbl_y = int(round(y)) - 8 if y >= 72 else int(round(y + h)) + 20
                _draw_pill(frame, f"{res.label} ({res.shape_guess}/{res.rigidity}) psr={res.psr:.1f} bf={res.bf_score:.2f}", int(round(x)), lbl_y, (0, 255, 0))
                sz = f" ~{res.approx_size_m[0]*100:.0f}cm" if res.approx_size_m else ""
                mot = "STATIC" if res.is_stationary else "MOVING"
                left = f"{'COAST' if res.coasting else 'LOCKED'} [{res.acp_status}]{sz}"
                sub = f"{mot} {comp_txt}{ab_txt} rel={res.rel_score:.2f} | s=save d=drop f=filters"
                col = (0, 255, 0)
            else:
                left = f"SEARCHING ({pipe.model.label}) [{pipe.model.acp_status}]"
                sub = "d=drop l=load r=rec q=quit"
                col = (0, 165, 255)

            ms = (time.perf_counter() - t0) * 1000.0
            fps_now = 1000.0 / max(ms, 0.1)
            rec_tag = f"REC {int(np.ceil(recorder.remaining_s()))}s" if recorder.active else "REC OFF"
            right = f"{rec_tag} | b={buf_cap.buffered_count} | {fps_now:.0f}fps ({ms:.1f}ms)"
            if notice:
                sub = f"{sub} {notice}".strip()
            _draw_hud(frame, left, right, sub, col)
            recorder.write(frame, pipe.state, res, pipe.model)

            if not cfg.headless:
                cv2.imshow(win, frame)
                if show_filters:
                    cv2.imshow(f_win, pipe.model.render_filter_panel(pipe.state))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord("d"), ord("D")):
                    pipe.drop()
                    notice = ""
                elif key in (ord("r"), ord("R")):
                    if recorder.active:
                        recorder.stop()
                        notice = "| rec stopped"
                    else:
                        recorder.start(frame.shape, fps=cam_fps)
                        notice = f"| rec {cfg.rec_duration_s:.0f}s"
                elif key in (ord("v"), ord("V")):
                    show_debug = not show_debug
                elif key in (ord("f"), ord("F")):
                    show_filters = not show_filters
                    pipe.model.collect_filter_vis = show_filters
                    if not show_filters:
                        try:
                            cv2.destroyWindow(f_win)
                        except cv2.error:
                            pass
                    notice = f"| filters {'on' if show_filters else 'off'}"
                elif key in (ord("s"), ord("S")):
                    saved = pipe.save_profile()
                    notice = f"| saved {os.path.basename(saved)}" if saved else ""
                elif key in (ord("l"), ord("L")):
                    loaded = pipe.load_latest_profile()
                    notice = f"| loaded {os.path.basename(loaded)}" if loaded else "| no profile"
    finally:
        recorder.stop()
        pipe.close()
        buf_cap.release()
        if not cfg.headless:
            cv2.destroyAllWindows()
        pipe.close()


if __name__ == "__main__":
    main()
