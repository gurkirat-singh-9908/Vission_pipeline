from dataclasses import dataclass
import cv2
import numpy as np


def clamp_bbox(x: float, y: float, w: float, h: float, frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
    """Clamp bbox strictly inside [0, W-w] x [0, H-h] without drifting off-screen."""
    w = float(np.clip(w, 12.0, max(12.0, float(frame_w))))
    h = float(np.clip(h, 12.0, max(12.0, float(frame_h))))
    x = float(np.clip(x, 0.0, max(0.0, float(frame_w) - w)))
    y = float(np.clip(y, 0.0, max(0.0, float(frame_h) - h)))
    return x, y, w, h


class PhysicsTracker:
    """Constant-acceleration Kalman physics filter + scale velocity + dwell stats."""

    def __init__(self, cx: float, cy: float, w: float, h: float):
        self.kf = cv2.KalmanFilter(6, 2)
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=np.float32
        )
        self.kf.processNoiseCov = np.diag([4.0, 4.0, 4000.0, 4000.0, 12000.0, 12000.0]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        self.reset(cx, cy, w, h)

    def reset(self, cx: float, cy: float, w: float, h: float):
        state = np.array([[cx], [cy], [0.0], [0.0], [0.0], [0.0]], dtype=np.float32)
        self.kf.statePre = state.copy()
        self.kf.statePost = state.copy()
        self.kf.errorCovPost = np.diag([10.0, 10.0, 5000.0, 5000.0, 15000.0, 15000.0]).astype(np.float32)
        self.w = float(w)
        self.h = float(h)
        self.vw = 0.0
        self.vh = 0.0
        self.speed = 0.0
        self.accel = 0.0
        self.smoothness = 1.0
        self.is_stationary = True
        self.dwell_s = 0.0
        self._prev_v = np.zeros(2, dtype=np.float32)

    def predict(self, dt: float) -> tuple[float, float, float, float]:
        dt = float(np.clip(dt, 1e-3, 0.25))
        dt2 = 0.5 * dt * dt
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0, dt2, 0],
            [0, 1, 0, dt, 0, dt2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 0.85, 0],
            [0, 0, 0, 0, 0, 0.85],
        ], dtype=np.float32)
        pred = self.kf.predict().ravel()
        pw = max(12.0, self.w + self.vw * dt)
        ph = max(12.0, self.h + self.vh * dt)
        return float(pred[0]), float(pred[1]), pw, ph

    def correct(self, cx: float, cy: float, w: float, h: float, dt: float):
        dt = float(np.clip(dt, 1e-3, 0.25))
        meas = np.array([[np.float32(cx)], [np.float32(cy)]], dtype=np.float32)
        post = self.kf.correct(meas).ravel()
        v = post[2:4]
        a = post[4:6]
        self.speed = float(np.linalg.norm(v))
        self.accel = float(np.linalg.norm(a))
        dv = float(np.linalg.norm(v - self._prev_v))
        self.smoothness = float(0.8 * self.smoothness + 0.2 / (1.0 + dv / 40.0))
        self._prev_v = v.copy()

        self.vw = 0.7 * self.vw + 0.3 * ((w - self.w) / dt)
        self.vh = 0.7 * self.vh + 0.3 * ((h - self.h) / dt)
        self.w, self.h = float(w), float(h)

        moving_now = self.speed > 18.0
        if moving_now == (not self.is_stationary):
            self.dwell_s += dt
        else:
            self.is_stationary = not moving_now
            self.dwell_s = 0.0

    def damp_missed(self):
        """Decay velocity and acceleration on missed frames to prevent runaway extrapolation."""
        self.kf.statePost[2:4] *= 0.72
        self.kf.statePost[4:6] *= 0.45
        self.kf.statePre[2:4] *= 0.72
        self.kf.statePre[4:6] *= 0.45
        self.vw *= 0.6
        self.vh *= 0.6
        self.speed = float(np.linalg.norm(self.kf.statePost[2:4]))

    def velocity(self) -> tuple[float, float]:
        s = self.kf.statePost.ravel()
        return float(s[2]), float(s[3])

    def extrapolate(self, steps_s: float, frame_wh: tuple[int, int] | None = None) -> tuple[float, float]:
        s = self.kf.statePost.ravel()
        t = float(np.clip(steps_s, 0.0, 1.0))
        decay = float(np.exp(-1.5 * t))
        ex = float(s[0] + (s[2] * t + 0.5 * s[4] * t * t) * decay)
        ey = float(s[1] + (s[3] * t + 0.5 * s[5] * t * t) * decay)
        if frame_wh is not None:
            ex = float(np.clip(ex, 0.0, max(0.0, frame_wh[0] - 1.0)))
            ey = float(np.clip(ey, 0.0, max(0.0, frame_wh[1] - 1.0)))
        return ex, ey


class BackgroundMotionFilter:
    """Compensates global camera motion (RANSAC) to isolate independent moving objects."""

    def __init__(self):
        self.prev_small: np.ndarray | None = None
        self.prev_pts: np.ndarray | None = None
        self.camera_moving = False

    def reset(self):
        self.prev_small = None
        self.prev_pts = None
        self.camera_moving = False

    def compute_motion_mask(self, gray: np.ndarray, ignore_box: tuple[float, float, float, float] | None = None) -> np.ndarray:
        H, W = gray.shape
        scale = min(1.0, 240.0 / max(1, H, W))
        small = gray if scale == 1.0 else cv2.resize(gray, (max(16, int(round(W * scale))), max(16, int(round(H * scale)))))
        sh, sw = small.shape

        if self.prev_small is None or self.prev_small.shape != small.shape:
            self.prev_small = small
            self.prev_pts = cv2.goodFeaturesToTrack(small, 120, 0.02, 8)
            return np.zeros((sh, sw), dtype=np.uint8)

        warped_prev = self.prev_small
        self.camera_moving = False
        if self.prev_pts is not None and len(self.prev_pts) >= 10:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_small, small, self.prev_pts, None, winSize=(15, 15), maxLevel=2)
            if p1 is not None and st is not None:
                ok = st.ravel() == 1
                if ignore_box is not None:
                    ix, iy, iw, ih = [v * scale for v in ignore_box]
                    pts0 = self.prev_pts.reshape(-1, 2)
                    outside = (pts0[:, 0] < ix) | (pts0[:, 0] > ix + iw) | (pts0[:, 1] < iy) | (pts0[:, 1] > iy + ih)
                    ok &= outside
                g0, g1 = self.prev_pts.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
                if len(g0) >= 8:
                    M, inl = cv2.estimateAffinePartial2D(g0, g1, method=cv2.RANSAC, ransacReprojThreshold=2.5)
                    if M is not None and inl is not None and int(inl.sum()) >= 6:
                        shift = float(np.hypot(M[0, 2], M[1, 2]))
                        self.camera_moving = shift > 1.2
                        warped_prev = cv2.warpAffine(self.prev_small, M, (sw, sh), borderMode=cv2.BORDER_REPLICATE)

        diff = cv2.absdiff(small, warped_prev)
        _, mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)

        self.prev_small = small
        self.prev_pts = cv2.goodFeaturesToTrack(small, 120, 0.02, 8)
        return mask


@dataclass
class DistractorTrack:
    bbox: tuple[float, float, float, float]
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    is_moving: bool = False
    dwell_s: float = 0.0
    missed: int = 0


class DistractorBank:
    """Tracks up to 4 lookalike background noise objects to prevent lock-jumping."""

    def __init__(self, max_tracks: int = 4):
        self.max_tracks = max_tracks
        self.tracks: list[DistractorTrack] = []

    def reset(self):
        self.tracks.clear()

    def update(self, cand_boxes: list[tuple[float, float, float, float]], subject_box: tuple[float, float, float, float], dt: float):
        sx, sy, sw, sh = subject_box
        scx, scy = sx + sw * 0.5, sy + sh * 0.5
        gate_sub = max(25.0, 0.65 * max(sw, sh))

        noise_cands = []
        for bx, by, bw, bh in cand_boxes:
            cx, cy = bx + bw * 0.5, by + bh * 0.5
            if np.hypot(cx - scx, cy - scy) > gate_sub:
                noise_cands.append((bx, by, bw, bh, cx, cy))

        matched = set()
        dt = float(np.clip(dt, 1e-3, 0.25))
        for tr in self.tracks:
            px, py = tr.cx + tr.vx * dt, tr.cy + tr.vy * dt
            best_i, best_d = -1, 60.0
            for i, (_, _, _, _, cx, cy) in enumerate(noise_cands):
                if i in matched:
                    continue
                d = float(np.hypot(cx - px, cy - py))
                if d < best_d:
                    best_i, best_d = i, d
            if best_i >= 0:
                matched.add(best_i)
                bx, by, bw, bh, cx, cy = noise_cands[best_i]
                nvx, nvy = (cx - tr.cx) / dt, (cy - tr.cy) / dt
                tr.vx = 0.6 * tr.vx + 0.4 * nvx
                tr.vy = 0.6 * tr.vy + 0.4 * nvy
                tr.bbox, tr.cx, tr.cy, tr.missed = (bx, by, bw, bh), cx, cy, 0
                moving = np.hypot(tr.vx, tr.vy) > 18.0
                tr.dwell_s = tr.dwell_s + dt if moving == tr.is_moving else 0.0
                tr.is_moving = moving
            else:
                tr.missed += 1

        self.tracks = [t for t in self.tracks if t.missed <= 6]
        for i, (bx, by, bw, bh, cx, cy) in enumerate(noise_cands):
            if i not in matched and len(self.tracks) < self.max_tracks:
                self.tracks.append(DistractorTrack((bx, by, bw, bh), cx, cy))

    def match_penalty(self, cx: float, cy: float, subject_stationary: bool, subject_dwell: float) -> float:
        for tr in self.tracks:
            if np.hypot(cx - tr.cx, cy - tr.cy) < max(24.0, 0.5 * max(tr.bbox[2], tr.bbox[3])):
                if subject_stationary != (not tr.is_moving) and (subject_dwell > 0.6 or tr.dwell_s > 0.6):
                    return 0.55
                return 0.25
        return 0.0


def _box_edge_gap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float]:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    gx = max(0.0, max(ax1 - bx2, bx1 - ax2))
    gy = max(0.0, max(ay1 - by2, by1 - ay2))
    gap = float(np.hypot(gx, gy))
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    iou = inter / max(1e-6, aw * ah + bw * bh - inter)
    return gap, iou


class CausalMover:
    """Motion-only inferred co-moving carrier (zero skin hardcoding; search hint only)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.bbox: tuple[float, float, float, float] | None = None
        self.cx = 0.0
        self.cy = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.offset = (0.0, 0.0)
        self.causal_conf = 0.0
        self.streak = 0
        self.missed = 0

    def _find_moving_blobs(
        self,
        motion_small: np.ndarray | None,
        frame_wh: tuple[int, int],
        ref_center: tuple[float, float],
        max_dist: float,
    ) -> list[tuple[float, float, float, float]]:
        if motion_small is None:
            return []
        mh, mw = motion_small.shape
        if mh < 4 or mw < 4:
            return []
        W, H = frame_wh
        sx, sy = W / float(mw), H / float(mh)
        cnts, _ = cv2.findContours(motion_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs = []
        for c in cnts:
            area = float(cv2.contourArea(c)) * sx * sy
            if area < 250.0 or area > 0.35 * W * H:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            fx, fy, fw, fh = bx * sx, by * sy, bw * sx, bh * sy
            if np.hypot(fx + fw * 0.5 - ref_center[0], fy + fh * 0.5 - ref_center[1]) <= max_dist:
                blobs.append((fx, fy, fw, fh))
        return blobs

    def update(
        self,
        motion_small: np.ndarray | None,
        frame_wh: tuple[int, int],
        subject_box: tuple[float, float, float, float],
        subject_vel: tuple[float, float],
        dt: float,
        interaction_hint: str = "unknown",
    ) -> tuple[float, float, float, float] | None:
        if interaction_hint == "autonomous":
            self.reset()
            return None

        dt = float(np.clip(dt, 1e-3, 0.25))
        sx, sy, sw, sh = subject_box
        scx, scy = sx + sw * 0.5, sy + sh * 0.5
        svx, svy = subject_vel
        s_speed = float(np.hypot(svx, svy))

        blobs = self._find_moving_blobs(motion_small, frame_wh, (scx, scy), max(160.0, 2.2 * max(sw, sh)))
        best_blob = None
        best_gap = 1e9
        for b in blobs:
            gap, iou = _box_edge_gap(subject_box, b)
            # Exclude blob that is mostly the subject itself moving alone
            if iou > 0.55 and b[2] * b[3] <= 1.6 * sw * sh:
                continue
            if gap <= 22.0 and gap < best_gap:
                best_gap = gap
                best_blob = b

        if best_blob is not None:
            hx, hy, hw, hh = best_blob
            hcx, hcy = hx + hw * 0.5, hy + hh * 0.5
            if self.bbox is not None and self.missed <= 4:
                nvx, nvy = (hcx - self.cx) / dt, (hcy - self.cy) / dt
                self.vx = 0.55 * self.vx + 0.45 * nvx
                self.vy = 0.55 * self.vy + 0.45 * nvy
            else:
                self.vx, self.vy = 0.0, 0.0
            self.bbox, self.cx, self.cy, self.missed = best_blob, hcx, hcy, 0

            m_speed = float(np.hypot(self.vx, self.vy))
            cos_sim = (self.vx * svx + self.vy * svy) / max(1e-6, m_speed * s_speed) if (s_speed > 25.0 and m_speed > 20.0) else 0.0
            ratio_ok = (0.45 * s_speed <= m_speed <= 2.2 * s_speed) if s_speed > 25.0 else False

            if s_speed > 25.0 and m_speed > 20.0 and cos_sim >= 0.72 and ratio_ok:
                self.streak += 1
                ox, oy = scx - hcx, scy - hcy
                if self.causal_conf > 0.1:
                    self.offset = (0.65 * self.offset[0] + 0.35 * ox, 0.65 * self.offset[1] + 0.35 * oy)
                else:
                    self.offset = (ox, oy)
                if self.streak >= 3:
                    self.causal_conf = float(min(1.0, self.causal_conf + 0.25))
            else:
                # Moving hand next to stationary subject -> decay causal link immediately
                self.streak = 0
                self.causal_conf = max(0.0, self.causal_conf - 0.35)
        else:
            self.missed += 1
            self.vx *= 0.7
            self.vy *= 0.7
            self.streak = 0
            self.causal_conf = max(0.0, self.causal_conf - 0.20)
            if self.missed > 6:
                self.bbox = None

        self.active = self.causal_conf >= 0.65 and self.bbox is not None
        return self.bbox if self.active else None

    def predict_hint(self, motion_small: np.ndarray | None, frame_wh: tuple[int, int], dt: float) -> tuple[float, float] | None:
        """During SEARCHING only: tracks verified co-moving carrier and proposes hint center."""
        if self.causal_conf < 0.65 or self.bbox is None:
            return None
        W, H = frame_wh
        dt = float(np.clip(dt, 1e-3, 0.25))
        px = float(np.clip(self.cx + self.vx * dt, 0.0, W - 1.0))
        py = float(np.clip(self.cy + self.vy * dt, 0.0, H - 1.0))
        blobs = self._find_moving_blobs(motion_small, frame_wh, (px, py), max(120.0, 2.0 * max(self.bbox[2], self.bbox[3])))
        if blobs:
            b = min(blobs, key=lambda r: np.hypot(r[0] + r[2] * 0.5 - px, r[1] + r[3] * 0.5 - py))
            hcx, hcy = b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
            self.vx = 0.6 * self.vx + 0.4 * ((hcx - self.cx) / dt)
            self.vy = 0.6 * self.vy + 0.4 * ((hcy - self.cy) / dt)
            self.cx, self.cy, self.bbox, self.missed = hcx, hcy, b, 0
        else:
            self.missed += 1
            self.vx *= 0.7
            self.vy *= 0.7
            self.causal_conf = max(0.0, self.causal_conf - 0.15)
            if self.missed > 6:
                self.active = False
                self.bbox = None
                return None
            self.cx, self.cy = px, py
        return float(np.clip(self.cx + self.offset[0], 0.0, W - 1.0)), float(np.clip(self.cy + self.offset[1], 0.0, H - 1.0))
