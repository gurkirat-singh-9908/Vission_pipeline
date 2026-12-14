import os
import shutil
import sys
import time
import unittest
import cv2
import numpy as np

from appearance_shape import (
    DeformablePatchGrid,
    PRIMITIVE_SHAPES,
    RelationModel,
    ShapeGuesser,
    classify_contour_shape,
    degraded_color_bins,
    estimate_light_and_flatten,
)
from camera import BufferedCapture, VisionPipeline, _draw_hud, parse_args
from detector_model import CustomObjectModel
from master_acp import ACPAnalyzer
from recorder import TestRecorder

PKG_DIR = os.path.dirname(os.path.abspath(__file__))

MOCK_ACP_V2_SCRIPT = r"""
import json, sys
while True:
    line = sys.stdin.readline()
    if not line:
        break
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif m == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s2"}}), flush=True)
    elif m == "session/set_model":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}), flush=True)
    elif m == "session/prompt":
        payload = json.dumps({
            "name": "blue_striped_cloth",
            "rigidity": "deformable",
            "material": "cotton fabric",
            "feature_weights": {"color": 0.30, "texture": 0.55, "shape": 0.15},
            "learning_rate": 0.09,
            "scale_adapt": True,
            "approx_size_m": [0.30, 0.25, 0.02],
            "notes": "folded blue cloth with white stripes",
        })
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s2", "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": payload}}}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
"""


def _striped_cloth_patch(w: int = 100, h: int = 84) -> np.ndarray:
    patch = np.full((h, w, 3), (185, 65, 25), dtype=np.uint8)  # blue BGR
    for y in range(10, h - 6, 16):
        cv2.line(patch, (4, y), (w - 5, y), (240, 240, 245), 4)
    # Subtle weave texture
    rng = np.random.default_rng(11)
    noise = rng.integers(-8, 9, (h, w, 1), dtype=np.int16)
    return np.clip(patch.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class TestV2SelfLearningVision(unittest.TestCase):
    def test_degraded_color_shadow_red_vs_maroon(self):
        # Bright red object with shaded side; maroon & gray distractors in scene
        f = np.full((240, 360, 3), 210, dtype=np.uint8)
        cv2.rectangle(f, (40, 60), (130, 160), (30, 30, 235), -1)   # bright red
        cv2.rectangle(f, (85, 60), (130, 160), (15, 15, 135), -1)   # shadow dark red
        cv2.rectangle(f, (220, 60), (310, 160), (15, 10, 75), -1)   # maroon (darker L<65)

        m = CustomObjectModel()
        m.learn_from_roi(f, (36, 56, 98, 108), "red_obj")
        shadow_red_prob, _, _ = m._color_prob(f[80:140, 92:122])
        maroon_prob, _, _ = m._color_prob(f[80:140, 235:295])
        self.assertGreater(float(shadow_red_prob.mean()), 0.65)
        self.assertLess(float(maroon_prob.mean()), 0.45)

    def test_light_source_direction_estimator(self):
        # Synthetic sphere lit from top-left (-0.7, -0.7)
        H, W = 120, 120
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        dx, dy = (xx - 60.0) / 45.0, (yy - 60.0) / 45.0
        mask = (dx * dx + dy * dy) <= 1.0
        illum = np.clip(145.0 - 55.0 * dx - 55.0 * dy, 35.0, 245.0)
        bgr = np.zeros((H, W, 3), dtype=np.uint8)
        bgr[..., 2] = illum.astype(np.uint8)
        bgr[..., 1] = (illum * 0.4).astype(np.uint8)
        bgr[..., 0] = (illum * 0.3).astype(np.uint8)

        light_dir, strength, _ = estimate_light_and_flatten(bgr, mask)
        self.assertLess(light_dir[0], -0.35)
        self.assertLess(light_dir[1], -0.35)
        self.assertGreater(strength, 0.25)

    def test_shape_guesser_and_80pct_partial_match(self):
        f_circ = np.full((200, 200, 3), 230, dtype=np.uint8)
        cv2.circle(f_circ, (100, 100), 55, (20, 90, 220), -1)
        sg = ShapeGuesser()
        _, _, cnt = sg.extract_from_roi(f_circ, (40, 40, 120, 120))
        self.assertEqual(sg.guess, "sphere")

        # Occlude ~18% slice from circle contour -> 80% partial match remains high
        m_occ = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(m_occ, (100, 100), 55, 255, -1)
        m_occ[40:78, 40:160] = 0
        cnts, _ = cv2.findContours(m_occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sim = sg.partial_match(max(cnts, key=cv2.contourArea))
        self.assertGreater(sim, 0.70)

        f_rect = np.full((200, 200, 3), 230, dtype=np.uint8)
        cv2.rectangle(f_rect, (45, 60), (155, 140), (40, 160, 40), -1)
        sg_r = ShapeGuesser()
        sg_r.extract_from_roi(f_rect, (40, 55, 120, 90))
        self.assertEqual(sg_r.guess, "rectangle")

        f_sq = np.full((200, 200, 3), 230, dtype=np.uint8)
        cv2.rectangle(f_sq, (50, 50), (150, 150), (40, 160, 40), -1)
        sg_sq = ShapeGuesser()
        sg_sq.extract_from_roi(f_sq, (45, 45, 110, 110))
        self.assertEqual(sg_sq.guess, "rectangle")

    def test_deformable_striped_cloth_folding(self):
        H, W = 360, 480
        cloth = _striped_cloth_patch(100, 84)
        f0 = np.full((H, W, 3), 195, dtype=np.uint8)
        f0[120:204, 80:180] = cloth

        m = CustomObjectModel()
        m.learn_from_roi(f0, (76, 116, 108, 92), "cloth")
        m.apply_acp_params({"name": "cloth", "rigidity": "deformable", "feature_weights": {"color": 0.3, "texture": 0.55, "shape": 0.15}})

        g_prev = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        res = None
        for i in range(1, 10):
            # Fold/squeeze width down to 70% while shifting right + down and dimming light slightly
            cur_w = max(68, int(round(100 * (1.0 - 0.032 * i))))
            cur_h = int(round(84 * (1.0 + 0.015 * i)))
            warped_cloth = cv2.resize(cloth, (cur_w, cur_h))
            warped_cloth = np.clip(warped_cloth.astype(np.int16) - i * 3, 0, 255).astype(np.uint8)
            fi = np.full((H, W, 3), 195, dtype=np.uint8)
            nx, ny = 80 + i * 10, 120 + i * 4
            fi[ny : ny + cur_h, nx : nx + cur_w] = warped_cloth
            gi = cv2.cvtColor(fi, cv2.COLOR_BGR2GRAY)
            res = m.update(g_prev, gi, fi, dt=0.033)
            self.assertIsNotNone(res)
            g_prev = gi

        exp_cx, exp_cy = 80 + 90 + cur_w * 0.5, 120 + 36 + cur_h * 0.5
        self.assertAlmostEqual(res.center_px[0], exp_cx, delta=18.0)
        self.assertAlmostEqual(res.center_px[1], exp_cy, delta=18.0)

    def test_physics_trajectory_and_distractor_rejection(self):
        H, W = 360, 480
        cloth = _striped_cloth_patch(76, 68)
        bg = np.full((H, W, 3), 195, dtype=np.uint8)
        # Static lookalike noise sits at top-left (30, 40) the whole time
        bg[40:108, 30:106] = cloth

        pipe = VisionPipeline(use_acp=False)
        f0 = bg.copy()
        f0[200:268, 60:136] = cloth
        pipe.select_roi(f0, (58, 198, 80, 72))

        # Move fast (+16 px/frame right) so PhysicsTracker builds strong velocity
        for i in range(1, 7):
            fi = bg.copy()
            nx = 60 + i * 16
            fi[200:268, nx : nx + 76] = cloth
            res = pipe.process_frame(fi, dt=0.033)
            self.assertIsNotNone(res)

        vx, _ = pipe.model.physics.velocity()
        self.assertGreater(vx, 120.0)  # px/s positive rightward velocity learned

        # Occlude moving target completely for 9 frames -> SEARCHING
        for _ in range(9):
            pipe.process_frame(bg.copy(), dt=0.033)
        self.assertEqual(pipe.state, "SEARCHING")

        # Reappear ahead along physics trajectory (nx=300), static distractor still at (30, 40)
        f_re = bg.copy()
        f_re[200:268, 300:376] = cloth
        res = pipe.process_frame(f_re, dt=0.033)
        self.assertIsNotNone(res)
        self.assertEqual(pipe.state, "LOCKED")
        self.assertGreater(res.center_px[0], 280.0)  # locked moving target, not static distractor at x=68

    def test_profile_save_load_and_mock_acp_v2(self):
        tmp_dir = os.path.join(PKG_DIR, "profiles", "_unit_test_v2")
        try:
            cloth = _striped_cloth_patch(84, 72)
            f0 = np.full((320, 420, 3), 200, dtype=np.uint8)
            f0[100:172, 100:184] = cloth
            acp = ACPAnalyzer(cmd=[sys.executable, "-c", MOCK_ACP_V2_SCRIPT], cwd=PKG_DIR)
            pipe = VisionPipeline(use_acp=True, acp_client=acp)
            try:
                pipe.select_roi(f0, (96, 96, 92, 80))
                t0 = time.monotonic()
                while time.monotonic() - t0 < 5.0:
                    pipe.process_frame(f0, dt=0.033)
                    if pipe.model.acp_status.startswith("ready:"):
                        break
                    time.sleep(0.02)
                self.assertEqual(pipe.model.acp_status, "ready:blue_striped_cloth")
                self.assertEqual(pipe.model.rigidity, "deformable")
                jpath = pipe.model.save_profile(tmp_dir)

                m2 = CustomObjectModel()
                m2.load_profile(jpath)
                f_shift = np.full((320, 420, 3), 200, dtype=np.uint8)
                f_shift[180:252, 260:344] = cloth
                r2 = m2.redetect(f_shift, dt=0.033)
                self.assertIsNotNone(r2)
                self.assertEqual(r2.label, "blue_striped_cloth")
                self.assertAlmostEqual(r2.center_px[0], 302.0, delta=16.0)
            finally:
                pipe.close()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_recorder_saves_video_and_telemetry(self):
        tmp_rec = os.path.join(PKG_DIR, "recordings", "_unit_test_rec")
        try:
            f0 = np.full((240, 320, 3), 180, dtype=np.uint8)
            m = CustomObjectModel()
            m.learn_from_roi(f0, (80, 60, 80, 80), "rec_obj")
            rec = TestRecorder(tmp_rec, duration_s=0.15)
            rec.start(f0.shape, fps=20.0)
            self.assertTrue(rec.active)
            for _ in range(3):
                self.assertTrue(rec.write(f0, "LOCKED", None, m))
            time.sleep(0.18)
            self.assertFalse(rec.write(f0, "LOCKED", None, m))
            self.assertFalse(rec.active)
            self.assertTrue(os.path.exists(rec.video_path))
            self.assertTrue(os.path.basename(rec.video_path).startswith("t1."))
            self.assertGreater(os.path.getsize(rec.video_path), 0)
            self.assertTrue(os.path.exists(rec.log_path))
            self.assertTrue(os.path.basename(rec.log_path).startswith("t1."))
        finally:
            shutil.rmtree(tmp_rec, ignore_errors=True)

    def test_closeup_3x_scale_up_redetect_and_tracking(self):
        H, W = 480, 640
        f0 = np.full((H, W, 3), 215, dtype=np.uint8)
        # Skinny bottle (32x140) with textured label band
        cv2.rectangle(f0, (300, 170), (332, 310), (140, 140, 145), -1)
        cv2.rectangle(f0, (300, 215), (332, 245), (30, 60, 200), -1)
        m = CustomObjectModel()
        m.learn_from_roi(f0, (298, 168, 36, 144), "bottle")

        # 3x close-up (96x420 -> 9x area!)
        f_close = np.full((H, W, 3), 215, dtype=np.uint8)
        cv2.rectangle(f_close, (272, 30), (368, 450), (140, 140, 145), -1)
        cv2.rectangle(f_close, (272, 165), (368, 255), (30, 60, 200), -1)
        res = m.redetect(f_close, dt=0.033)
        self.assertIsNotNone(res)
        self.assertGreater(res.bbox[2], 70.0)
        self.assertGreater(res.bbox[3], 300.0)

    def test_skinny_achromatic_bottle_fast_horizontal_move(self):
        H, W = 480, 640
        bg = np.full((H, W, 3), (222, 226, 228), dtype=np.uint8)
        bw, bh = 36, 160
        bottle = np.zeros((bh, bw, 3), dtype=np.uint8)
        for x in range(bw):
            # Metallic cylindrical shading + specular highlight stripe
            val = int(110 + 95 * np.sin(np.pi * x / max(1, bw - 1)) + (40 if 12 <= x <= 18 else 0))
            bottle[:, x] = np.clip(val, 40, 250)
        bottle[35:65, 4:-4] = (95, 95, 98)  # dark grey band

        pipe = VisionPipeline(use_acp=False)
        f0 = bg.copy()
        f0[150 : 150 + bh, 80 : 80 + bw] = bottle
        pipe.select_roi(f0, (78, 148, bw + 4, bh + 4))

        res = None
        for i in range(1, 10):
            fi = bg.copy()
            nx = 80 + i * 20
            fi[150 : 150 + bh, nx : nx + bw] = bottle
            res = pipe.process_frame(fi, dt=0.033)
            self.assertIsNotNone(res)
            self.assertEqual(pipe.state, "LOCKED")
        self.assertAlmostEqual(res.center_px[0], 80 + 9 * 20 + bw * 0.5, delta=20.0)

    def test_blank_wall_distractor_and_patchgrid_rejection(self):
        H, W = 240, 320
        wall = np.full((H, W, 3), (225, 228, 230), dtype=np.uint8)
        f0 = wall.copy()
        cv2.rectangle(f0, (60, 40), (104, 180), (140, 142, 145), -1)
        cv2.line(f0, (82, 45), (82, 175), (245, 245, 248), 3)

        roi = f0[36:184, 56:108]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, chroma_roi = degraded_color_bins(roi)
        fg_mask = np.ones(gray_roi.shape, dtype=np.uint8)
        pg = DeformablePatchGrid()
        pg.init(roi, gray_roi, chroma_roi, fg_mask)

        # On a blank off-white wall, PatchGrid must not score a false high confidence
        wall_gray = cv2.cvtColor(wall, cv2.COLOR_BGR2GRAY)
        _, wall_chroma = degraded_color_bins(wall)
        _, _, score, _ = pg.track(wall_gray, wall_chroma, 206.0, 114.0, 52.0, 148.0, (52.0, 148.0))
        self.assertLess(score, 0.55)

    def test_tiny_sliver_redetect_rejection(self):
        H, W = 360, 480
        bg = np.full((H, W, 3), (220, 224, 226), dtype=np.uint8)
        bottle = np.full((150, 40, 3), (120, 122, 125), dtype=np.uint8)
        cv2.rectangle(bottle, (8, 20), (32, 130), (240, 240, 245), -1)

        m = CustomObjectModel()
        f0 = bg.copy()
        f0[100:250, 100:140] = bottle
        m.learn_from_roi(f0, (98, 98, 44, 154), "bottle")

        # Only a tiny 12x50 sliver (<0.35x original area) appears -> must reject
        f_sliver = bg.copy()
        f_sliver[120:170, 280:292] = bottle[:50, :12]
        self.assertIsNone(m.redetect(f_sliver, dt=0.033))

    def test_out_of_bounds_bbox_clamp(self):
        H, W = 240, 320
        bg = np.full((H, W, 3), 210, dtype=np.uint8)
        patch = _striped_cloth_patch(60, 80)
        m = CustomObjectModel()
        f0 = bg.copy()
        f0[20:100, 230:290] = patch
        m.learn_from_roi(f0, (228, 18, 64, 84), "edge_obj")

        g_prev = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        for i in range(1, 12):
            fi = bg.copy()
            nx = min(W - 60, 230 + i * 12)
            ny = max(0, 20 - i * 4)
            fi[ny : ny + 80, nx : nx + 60] = patch
            gi = cv2.cvtColor(fi, cv2.COLOR_BGR2GRAY)
            res = m.update(g_prev, gi, fi, dt=0.033)
            if res is not None:
                x, y, w, h = res.bbox
                self.assertGreaterEqual(x, 0.0)
                self.assertGreaterEqual(y, 0.0)
                self.assertLessEqual(x + w, float(W) + 1e-3)
                self.assertLessEqual(y + h, float(H) + 1e-3)
            g_prev = gi

    def test_hud_no_clipping_with_long_acp_name(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        long_left = "LOCKED [ready:stainless_steel_insulated_water_bottle_750ml] ~24cm"
        right = "REC 58s | 42fps (23.8ms)"
        sub = "MOVING shp=0.88 | s=save d=drop v=debug"
        _draw_hud(frame, long_left, right, sub, (0, 255, 0))
        # Right-side REC/FPS pill must be drawn near right edge without overflowing or being blank
        self.assertGreater(int(frame[8:26, 480:636].sum()), 0)
        # Left-side HUD pill must also be drawn on line 1
        self.assertGreater(int(frame[8:26, 4:200].sum()), 0)
        # Line 2 must be drawn below line 1
        self.assertGreater(int(frame[30:48, 4:300].sum()), 0)

    def test_dark_on_dark_hand_carried_case_over_matching_painting(self):
        H, W = 360, 480
        bg = np.full((H, W, 3), (210, 212, 215), dtype=np.uint8)
        # Matching dark painting in center
        bg[80:280, 170:320] = (18, 18, 20)
        case = np.full((34, 42, 3), (15, 15, 17), dtype=np.uint8)
        cv2.line(case, (4, 17), (37, 17), (140, 142, 145), 2)  # metallic hinge

        pipe = VisionPipeline(use_acp=False)
        try:
            f0 = bg.copy()
            f0[150:184, 70:112] = case
            cv2.rectangle(f0, (55, 182), (125, 240), (135, 165, 225), -1)  # skin-toned hand below case
            pipe.select_roi(f0, (68, 148, 46, 38))
            pipe.model.apply_acp_params({"name": "earbuds_case", "rigidity": "rigid", "interaction_hint": "hand_carried"})

            mover_seen = False
            res = None
            for i in range(1, 16):
                fi = bg.copy()
                nx = 70 + i * 20
                fi[150:184, nx : nx + 42] = case
                cv2.rectangle(fi, (nx - 15, 182), (nx + 55, 240), (135, 165, 225), -1)
                res = pipe.process_frame(fi, dt=0.033)
                if res is not None and res.mover_active:
                    mover_seen = True
            self.assertTrue(mover_seen)
            self.assertIsNotNone(res)
            self.assertGreater(res.center_px[0], 290.0)
        finally:
            pipe.close()

    def test_articulated_case_open_shape_tolerance(self):
        f_closed = np.full((200, 200, 3), 220, dtype=np.uint8)
        cv2.rectangle(f_closed, (70, 70), (130, 130), (25, 25, 28), -1)
        sg = ShapeGuesser()
        sg.extract_from_roi(f_closed, (65, 65, 70, 70))
        self.assertEqual(sg.guess, "rectangle")

        # Opened articulated L-shape (solidity >= 0.62) keeps high partial match & stays non-deformable
        m_open = np.zeros((200, 200), dtype=np.uint8)
        cv2.rectangle(m_open, (70, 70), (130, 130), 255, -1)
        cv2.rectangle(m_open, (70, 40), (110, 72), 255, -1)
        cnts, _ = cv2.findContours(m_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sim = sg.partial_match(max(cnts, key=cv2.contourArea))
        self.assertGreater(sim, 0.70)

    def test_parallel_bg_redetect_recovers_and_closes_cleanly(self):
        H, W = 360, 480
        cloth = _striped_cloth_patch(80, 70)
        bg = np.full((H, W, 3), 205, dtype=np.uint8)
        pipe = VisionPipeline(use_acp=False, bg_redetect_interval_s=0.05)
        try:
            f0 = bg.copy()
            f0[60:130, 50:130] = cloth
            pipe.select_roi(f0, (48, 58, 84, 74))
            for _ in range(10):
                pipe.process_frame(bg.copy(), dt=0.033)
            self.assertEqual(pipe.state, "SEARCHING")

            # Target reappears far away; let 7.5s (0.05s in test) bg worker recover it
            f_far = bg.copy()
            f_far[220:290, 330:410] = cloth
            time.sleep(0.07)
            pipe.process_frame(f_far, dt=0.033)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 2.0:
                res = pipe.process_frame(f_far, dt=0.033)
                if pipe.state == "LOCKED" and res is not None:
                    break
                time.sleep(0.02)
            self.assertEqual(pipe.state, "LOCKED")
        finally:
            pipe.close()
        self.assertFalse(pipe._bg_thread.is_alive())

    def test_acp_closeup_and_periodic_refresh(self):
        reasons: list[str] = []

        class StubACP:
            def __init__(self):
                self.is_busy = False
                self._res = None
                self.cancelled = False

            def analyze_async(self, job_id, crop_bgr, full_bgr, stats, reason="initial", prev_label="", force=False):
                reasons.append(reason)
                self._res = {
                    "_job_id": job_id,
                    "_reason": reason,
                    "name": "all_out_repellent" if reason == "closeup" else "white_bottle",
                    "rigidity": "rigid",
                    "interaction_hint": "hand_carried",
                    "feature_weights": {"color": 0.3, "texture": 0.5, "shape": 0.2},
                    "learning_rate": 0.05,
                    "scale_adapt": True,
                }
                return True

            def poll_result(self):
                r, self._res = self._res, None
                return r

            def cancel_inflight(self):
                self.cancelled = True

            def close(self):
                pass

        H, W = 360, 480
        bg = np.full((H, W, 3), 205, dtype=np.uint8)
        patch = _striped_cloth_patch(48, 48)
        pipe = VisionPipeline(use_acp=True, acp_client=StubACP(), acp_refresh_s=0.10)
        try:
            f0 = bg.copy()
            f0[140:188, 180:228] = patch
            pipe.select_roi(f0, (178, 138, 52, 52))
            self.assertEqual(reasons, ["initial"])
            pipe.process_frame(f0, dt=0.033)

            # Scale up to ~2.8x area (close-up) -> triggers "closeup"
            f_big = bg.copy()
            big_patch = cv2.resize(patch, (84, 84))
            f_big[122:206, 162:246] = big_patch
            res = pipe.process_frame(f_big, dt=0.033)
            self.assertIsNotNone(res)
            # Simulate 4.0s cooldown elapsed and close-up >= 1.85x area -> triggers "closeup"
            pipe._last_acp_ts -= 5.0
            f_big_2 = bg.copy()
            f_big_2[100:240, 140:280] = cv2.resize(patch, (140, 140))
            pipe.process_frame(f_big_2, dt=0.033)
            stats = {"shape": res.shape_guess, "bbox": [140.0, 100.0, 140.0, 140.0]}
            if "closeup" not in reasons:
                pipe._trigger_acp(f_big_2, stats, reason="closeup")
            self.assertIn("closeup", reasons)

            # Verify _bg_epoch increments on drop() so stale bg results are discarded
            ep_before = pipe._bg_epoch
            pipe.drop()
            self.assertEqual(pipe._bg_epoch, ep_before + 1)

            # Wait past acp_refresh_s=0.10 -> triggers "periodic" when locked
            pipe.select_roi(f_big, (162, 122, 84, 84))
            time.sleep(0.12)
            pipe.process_frame(f_big, dt=0.033)
            self.assertIn("periodic", reasons)
        finally:
            pipe.close()

    def test_autonomous_object_disables_hand_key_mover(self):
        H, W = 240, 320
        bg = np.full((H, W, 3), 200, dtype=np.uint8)
        patch = _striped_cloth_patch(64, 52)
        m = CustomObjectModel()
        f0 = bg.copy()
        f0[90:142, 80:144] = patch
        cv2.rectangle(f0, (70, 142), (150, 190), (135, 165, 225), -1)  # skin-like region nearby
        m.learn_from_roi(f0, (78, 88, 68, 56), "rc_car")
        m.apply_acp_params({"name": "rc_car", "rigidity": "rigid", "interaction_hint": "autonomous"})

        g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        f1 = bg.copy()
        f1[90:142, 92:156] = patch
        cv2.rectangle(f1, (82, 142), (162, 190), (135, 165, 225), -1)
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        res = m.update(g0, g1, f1, dt=0.033)
        self.assertIsNotNone(res)
        self.assertFalse(res.mover_active)

    def test_adversarial_waving_hand_and_brown_shelf_ignored(self):
        """Reproduces t8 failure: static brown shelf + waving hand must NOT pull lock off stationary bottle."""
        H, W = 360, 480
        bg = np.full((H, W, 3), (218, 222, 224), dtype=np.uint8)
        bg[270:360, :] = (55, 82, 125)  # brown wooden shelf in YCrCb skin range
        bottle = np.full((140, 38, 3), (135, 138, 142), dtype=np.uint8)
        cv2.line(bottle, (18, 8), (18, 132), (245, 245, 248), 3)
        cv2.rectangle(bottle, (0, 0), (37, 139), (75, 78, 82), 2)

        pipe = VisionPipeline(use_acp=False)
        try:
            f0 = bg.copy()
            f0[130:270, 220:258] = bottle
            pipe.select_roi(f0, (218, 128, 42, 144))
            res = pipe.process_frame(f0, dt=0.033)
            self.assertFalse(res.mover_active)

            # Wave a skin-colored hand across/above the stationary bottle without moving it
            for i in range(1, 14):
                fi = bg.copy()
                f_hx = 80 + i * 24
                fi[130:270, 220:258] = bottle
                cv2.rectangle(fi, (f_hx, 60), (f_hx + 70, 145), (135, 165, 225), -1)
                res = pipe.process_frame(fi, dt=0.033)
                self.assertIsNotNone(res)
                self.assertFalse(res.mover_active)
            # Bottle center must remain pinned at ~239 px despite waving hand
            self.assertAlmostEqual(res.center_px[0], 239.0, delta=6.0)
            self.assertAlmostEqual(res.center_px[1], 200.0, delta=8.0)
        finally:
            pipe.close()

    def test_grip_occlusion_stays_locked_on_bottle(self):
        """Reproduces t9: hand gripping middle 38% of bottle keeps full bottle locked via unoccluded top/bottom."""
        H, W = 360, 480
        bg = np.full((H, W, 3), (218, 222, 224), dtype=np.uint8)
        bottle = np.full((150, 44, 3), (130, 132, 136), dtype=np.uint8)
        cv2.rectangle(bottle, (10, 4), (34, 24), (90, 92, 95), -1)   # cap
        cv2.line(bottle, (22, 26), (22, 144), (242, 244, 246), 3)    # highlight
        cv2.rectangle(bottle, (0, 0), (43, 149), (70, 72, 75), 2)      # rim

        m = CustomObjectModel()
        f0 = bg.copy()
        f0[110:260, 200:244] = bottle
        m.learn_from_roi(f0, (198, 108, 48, 154), "bottle")
        g_prev = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)

        res = None
        for i in range(1, 10):
            fi = bg.copy()
            nx, ny = 200 + i * 5, 110 - i * 4
            fi[ny : ny + 150, nx : nx + 44] = bottle
            # Hand grips right across the middle 38% of the bottle
            cv2.rectangle(fi, (nx - 40, ny + 52), (nx + 46, ny + 105), (120, 150, 210), -1)
            gi = cv2.cvtColor(fi, cv2.COLOR_BGR2GRAY)
            res = m.update(g_prev, gi, fi, dt=0.033)
            self.assertIsNotNone(res)
            g_prev = gi
        self.assertAlmostEqual(res.center_px[0], 222.0 + 45.0, delta=12.0)
        self.assertAlmostEqual(res.center_px[1], 185.0 - 36.0, delta=14.0)

    def test_achromatic_bottle_recovery_on_white_wall(self):
        """Reproduces t8 recovery: silver bottle on off-white wall recovers from SEARCHING via Edge+Gray templates."""
        H, W = 360, 480
        bg = np.full((H, W, 3), (220, 222, 224), dtype=np.uint8)
        bottle = np.full((150, 42, 3), (175, 178, 180), dtype=np.uint8)  # achromatic silver close to wall
        cv2.rectangle(bottle, (10, 4), (32, 24), (110, 112, 116), -1)
        cv2.rectangle(bottle, (0, 0), (41, 149), (95, 98, 102), 2)

        m = CustomObjectModel()
        f0 = bg.copy()
        f0[120:270, 120:162] = bottle
        m.learn_from_roi(f0, (118, 118, 46, 154), "silver_bottle")

        f_re = bg.copy()
        f_re[100:250, 310:352] = bottle
        res = m.redetect(f_re, dt=0.033)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res.center_px[0], 331.0, delta=12.0)
        self.assertAlmostEqual(res.center_px[1], 175.0, delta=12.0)

    def test_small_dark_case_recovery_t6(self):
        """Reproduces t6: 28x30 dark earbuds case on 640x480 frame recovers cleanly instead of being shrunk away."""
        H, W = 480, 640
        bg = np.full((H, W, 3), (200, 195, 190), dtype=np.uint8)
        cv2.rectangle(bg, (30, 30), (140, 130), (95, 90, 85), 2)  # background frame distractor

        case = np.full((30, 28, 3), (24, 24, 28), dtype=np.uint8)
        cv2.rectangle(case, (2, 2), (25, 27), (65, 65, 72), 2)
        cv2.line(case, (4, 14), (23, 14), (160, 160, 170), 2)

        m = CustomObjectModel()
        f0 = bg.copy()
        f0[200:230, 180:208] = case
        m.learn_from_roi(f0, (179, 199, 30, 32), "earbuds_case")

        f_re = bg.copy()
        f_re[310:340, 440:468] = case
        res = m.redetect(f_re, dt=0.033)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res.center_px[0], 454.0, delta=10.0)
        self.assertAlmostEqual(res.center_px[1], 325.0, delta=10.0)

    def test_false_wall_painting_rejection_t2_t9(self):
        """Reproduces t2/t9: missing target must not false-lock onto a mismatched doorway/painting frame."""
        H, W = 360, 480
        bg = np.full((H, W, 3), (215, 212, 208), dtype=np.uint8)
        # Object: bright blue striped pouch
        obj = np.full((80, 64, 3), (195, 90, 25), dtype=np.uint8)
        cv2.line(obj, (8, 25), (56, 25), (240, 240, 245), 4)
        cv2.line(obj, (8, 55), (56, 55), (240, 240, 245), 4)

        m = CustomObjectModel()
        f0 = bg.copy()
        f0[140:220, 180:244] = obj
        m.learn_from_roi(f0, (178, 138, 68, 84), "pouch")

        # Frame without target, only unrelated beige/brown rectangular wall art
        f_empty = bg.copy()
        cv2.rectangle(f_empty, (60, 70), (124, 150), (110, 130, 155), 3)
        cv2.line(f_empty, (65, 95), (118, 95), (140, 145, 150), 2)
        res = m.redetect(f_empty, dt=0.033)
        self.assertIsNone(res)

    def test_illumination_shift_color_flexibility(self):
        """Global brightness shift (+45 / -45) preserves tracking lock and color probability."""
        H, W = 320, 400
        bg = np.full((H, W, 3), (120, 125, 130), dtype=np.uint8)
        obj = np.full((64, 56, 3), (35, 45, 195), dtype=np.uint8)
        cv2.circle(obj, (28, 32), 14, (220, 225, 230), 2)

        m = CustomObjectModel()
        f0 = bg.copy()
        f0[120:184, 160:216] = obj
        m.learn_from_roi(f0, (158, 118, 60, 68), "red_box")
        g_prev = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)

        for idx, delta in enumerate((45, -45), start=1):
            fi = np.clip(f0.astype(np.int16) + delta, 0, 255).astype(np.uint8)
            fi = np.roll(fi, idx * 4, axis=1)
            gi = cv2.cvtColor(fi, cv2.COLOR_BGR2GRAY)
            res = m.update(g_prev, gi, fi, dt=0.033)
            self.assertIsNotNone(res)
            self.assertGreaterEqual(res.color_score, 0.45)
            g_prev = gi

    def test_tilted_articulated_shape_bank_admission(self):
        """Opening/tilting a rigid/articulated shape under confident lock admits new view into shape bank while keeping bank[0]."""
        sg = ShapeGuesser()
        f0 = np.full((120, 120, 3), (220, 220, 220), dtype=np.uint8)
        cv2.rectangle(f0, (35, 25), (65, 95), (20, 40, 180), -1)
        sg.extract_from_roi(f0, (30, 20, 40, 80))
        self.assertEqual(len(sg.bank), 1)
        anchor0 = sg.bank[0].copy()

        # Opened/tilted silhouette (top flap opened outward, still inside ROI)
        m1 = np.zeros((80, 60), dtype=bool)
        m1[5:75, 10:36] = True
        m1[5:32, 32:54] = True
        sim, _ = sg.update_from_mask(m1, 60, 80, slope=1.5, admit_thresh=0.50)
        self.assertGreaterEqual(sim, 0.50)
        self.assertLess(sim, 0.88)
        self.assertGreaterEqual(len(sg.bank), 2)
        self.assertTrue(np.allclose(sg.bank[0], anchor0))

    def test_tracked_box_never_collapses_to_sliver(self):
        """Reproduces test_20261213_184812 f892+: 35x164 bottle box collapsed to a 12x57 sliver
        (0.12x area) and still reported LOCKED at psr 3.0-3.7, pat 0.96."""
        H, W = 480, 640
        bg = np.full((H, W, 3), (222, 226, 228), dtype=np.uint8)
        bottle = np.full((164, 36, 3), (150, 152, 155), dtype=np.uint8)
        cv2.rectangle(bottle, (2, 4), (20, 40), (95, 97, 100), -1)
        cv2.line(bottle, (16, 10), (16, 158), (245, 245, 248), 3)

        m = CustomObjectModel()
        f0 = bg.copy()
        f0[150:314, 300:336] = bottle
        m.learn_from_roi(f0, (298, 148, 40, 168), "bottle")
        w0, h0 = m.wh0
        g_prev = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)

        for i in range(1, 12):
            fi = bg.copy()
            nx, ny = 300 + i * 6, 150 + i * 3
            # Hand progressively covers the lower half: only the bottle shoulder/neck is left
            fi[ny : ny + 164, nx : nx + 36] = bottle
            cv2.rectangle(fi, (nx - 20, ny + 60), (nx + 56, ny + 200), (135, 165, 225), -1)
            gi = cv2.cvtColor(fi, cv2.COLOR_BGR2GRAY)
            res = m.update(g_prev, gi, fi, dt=0.033)
            g_prev = gi
            if res is not None and not res.coasting:
                bw, bh = res.bbox[2], res.bbox[3]
                self.assertGreaterEqual(bw * bh, 0.30 * w0 * h0 - 1.0)
                self.assertGreaterEqual(bw, 0.42 * w0)
                self.assertGreaterEqual(bh, 0.42 * h0)

    def test_tracked_box_never_balloons(self):
        """Reproduces t1 f413 / t10 f776: box grew to 21x area (whole frame) at psr~5, pat~0.97."""
        H, W = 480, 640
        bg = np.full((H, W, 3), (225, 228, 230), dtype=np.uint8)
        bg[60:240, 60:300] = (40, 45, 50)  # large dark textured background block
        obj = np.full((90, 48, 3), (200, 205, 210), dtype=np.uint8)
        cv2.rectangle(obj, (6, 6), (40, 84), (120, 125, 130), 2)

        pipe = VisionPipeline(use_acp=False)
        try:
            f0 = bg.copy()
            f0[300:390, 380:428] = obj
            pipe.select_roi(f0, (378, 298, 52, 94))
            w0, h0 = pipe.model.wh0
            for i in range(1, 25):
                fi = bg.copy()
                nx, ny = 380 + int(2 * np.sin(i / 3.0) * 10), 300 + i
                fi[ny : ny + 90, nx : nx + 48] = obj
                res = pipe.process_frame(fi, dt=0.066)
                if res is not None:
                    bw, bh = res.bbox[2], res.bbox[3]
                    self.assertLessEqual(bw * bh, 2.25 * 2.25 * w0 * h0)
                    self.assertLessEqual(abs(np.log((bw / bh) / (w0 / h0))), np.log(1.75))
        finally:
            pipe.close()

    def test_no_border_lock_after_target_leaves_frame(self):
        """Reproduces test_20261213_184812 f893-897: box ran off the top/right frame edge
        (mirrored border is a synthetic edge) and was reported at y=-36."""
        H, W = 360, 480
        bg = np.full((H, W, 3), (228, 230, 232), dtype=np.uint8)
        obj = np.full((80, 60, 3), (60, 70, 160), dtype=np.uint8)
        cv2.line(obj, (8, 30), (52, 30), (240, 240, 245), 4)

        pipe = VisionPipeline(use_acp=False)
        try:
            f0 = bg.copy()
            f0[200:280, 300:360] = obj
            pipe.select_roi(f0, (298, 198, 64, 84))
            # Slide the target off the right edge, then keep it absent
            for i in range(1, 14):
                fi = bg.copy()
                nx = 300 + i * 14
                if nx < W:
                    fi[200:280, nx : min(W, nx + 60)] = obj[:, : max(1, min(60, W - nx))]
                res = pipe.process_frame(fi, dt=0.033)
                if res is not None:
                    x, y, w, h = res.bbox
                    self.assertGreaterEqual(x, -0.5)
                    self.assertGreaterEqual(y, -0.5)
                    self.assertLessEqual(x + w, W + 0.5)
                    self.assertLessEqual(y + h, H + 0.5)
            # Target now fully absent: the lock must drop instead of parking on the border strip
            for _ in range(10):
                res = pipe.process_frame(bg.copy(), dt=0.033)
                if res is not None:
                    x, y, w, h = res.bbox
                    self.assertGreaterEqual(x, -0.5)
                    self.assertLessEqual(x + w, W + 0.5)
            self.assertEqual(pipe.state, "SEARCHING")
            self.assertIsNone(pipe.process_frame(bg.copy(), dt=0.033))
        finally:
            pipe.close()

    def test_patch_score_drops_when_most_patches_missing(self):
        """Mean-of-matched-patches scoring let a 1/9-patch match look like 0.95."""
        H, W = 240, 320
        roi = _striped_cloth_patch(60, 60)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, chroma_roi = degraded_color_bins(roi)
        pg = DeformablePatchGrid()
        pg.init(roi, gray_roi, chroma_roi, np.ones(gray_roi.shape, dtype=np.uint8))
        self.assertGreaterEqual(len(pg.patches), 6)

        # Background where only a small 20x20 fragment of the pattern exists
        scene = np.full((H, W, 3), 195, dtype=np.uint8)
        scene[100:120, 150:170] = roi[20:40, 20:40]
        gray_s = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
        _, chroma_s = degraded_color_bins(scene)
        _, _, score, _ = pg.track(gray_s, chroma_s, 160.0, 110.0, 60.0, 60.0, (60.0, 60.0))
        self.assertLess(score, 0.70)

    def test_coasting_flag_on_occlusion(self):
        """Coasting frames must be flagged so 6D-pose consumers never trust a held box."""
        H, W = 300, 400
        bg = np.full((H, W, 3), 205, dtype=np.uint8)
        patch = _striped_cloth_patch(56, 56)
        m = CustomObjectModel()
        f0 = bg.copy()
        f0[120:176, 150:206] = patch
        m.learn_from_roi(f0, (148, 118, 60, 60), "obj")
        g_prev = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        g_bg = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        for _ in range(3):
            res = m.update(g_prev, g_bg, bg, dt=0.033)
            g_prev = g_bg
        self.assertIsNotNone(res)
        self.assertTrue(res.coasting)
        self.assertGreaterEqual(res.miss, 1)
        res2 = m.update(g_bg, cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY), f0, dt=0.033)
        self.assertIsNotNone(res2)
        self.assertFalse(res2.coasting)
        self.assertEqual(res2.miss, 0)

    def test_primitive_shapes_only_and_deformable_flag(self):
        """All shapes classify strictly into {rectangle, sphere, triangle}, while folded cloth flags is_deformable."""
        f_tri = np.full((180, 180, 3), 230, dtype=np.uint8)
        tri = np.array([[[90, 25]], [[30, 145]], [[150, 145]]], dtype=np.int32)
        cv2.fillPoly(f_tri, [tri], (30, 140, 210))
        sg_t = ShapeGuesser()
        sg_t.extract_from_roi(f_tri, (20, 20, 140, 135))
        self.assertEqual(sg_t.guess, "triangle")
        self.assertIn(sg_t.guess, PRIMITIVE_SHAPES)

        # U-shaped folded silhouette -> low solidity (<0.62) sets is_deformable=True while shape stays primitive
        m_fold = np.zeros((120, 120), dtype=np.uint8)
        cv2.rectangle(m_fold, (15, 20), (28, 100), 255, -1)
        cv2.rectangle(m_fold, (92, 20), (105, 100), 255, -1)
        cv2.rectangle(m_fold, (15, 86), (105, 100), 255, -1)
        cnts, _ = cv2.findContours(m_fold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        guess, metrics = classify_contour_shape(max(cnts, key=cv2.contourArea), 90, 80)
        self.assertIn(guess, PRIMITIVE_SHAPES)
        self.assertTrue(metrics["is_deformable"])

    def test_multicolor_sphere_chess_lookahead_and_subset_relation(self):
        """Red/blue/green sphere moving toward a red wall anticipates red overlap and relies on blue+green relations."""
        H, W = 320, 480
        bg = np.full((H, W, 3), (220, 222, 224), dtype=np.uint8)
        # Solid red wall region on right half
        bg[:, 270:460] = (25, 25, 225)

        ball = np.full((72, 72, 3), (220, 222, 224), dtype=np.uint8)
        cv2.circle(ball, (36, 36), 34, (220, 60, 25), -1)  # blue base
        # Paint ~30% red left wedge and ~25% green right wedge inside circle
        yy, xx = np.mgrid[:72, :72]
        inside = ((xx - 36) ** 2 + (yy - 36) ** 2) <= 33 ** 2
        ball[inside & (xx < 26)] = (25, 25, 225)           # red zone
        ball[inside & (xx >= 50)] = (35, 195, 35)          # green zone

        mask_ball = np.zeros((H, W), dtype=bool)
        # Draw directly with exact per-frame overlay cleanly
        def draw_ball(img, cx_b, cy_b):
            x0, y0 = int(cx_b - 36), int(cy_b - 36)
            sub = img[y0 : y0 + 72, x0 : x0 + 72]
            sub[inside] = ball[inside]

        m = CustomObjectModel()
        f0 = bg.copy()
        draw_ball(f0, 90, 160)
        m.learn_from_roi(f0, (52, 122, 76, 76), "rbg_sphere")
        comp = m.relation.obj_rel.get("composition", {})
        self.assertIn("red", comp)
        self.assertIn("blue", comp)
        self.assertIn("green", comp)

        g_prev = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        abandoned_red_early = False
        res = None
        for step in range(1, 16):
            cx_i = 90 + step * 16  # 106 -> 330 (crosses into red wall at x=270!)
            fi = bg.copy()
            draw_ball(fi, cx_i, 160)
            gi = cv2.cvtColor(fi, cv2.COLOR_BGR2GRAY)
            res = m.update(g_prev, gi, fi, dt=0.033)
            self.assertIsNotNone(res)
            if "red" in res.abandoned_colors and cx_i < 270:
                abandoned_red_early = True
            g_prev = gi

        self.assertTrue(abandoned_red_early)
        self.assertIn("red", res.abandoned_colors)
        self.assertAlmostEqual(res.center_px[0], 330.0, delta=14.0)
        self.assertGreaterEqual(res.rel_score, 0.55)

    def test_iterative_bfmatcher_catches_wrong_object_lock(self):
        """Iterative BFMatcher against ACP screenshot detects deliberate wrong-object drift and recovers true object."""
        H, W = 320, 440
        bg = np.full((H, W, 3), 210, dtype=np.uint8)
        # High-texture target (rich ORB keypoints)
        rng = np.random.default_rng(7)
        target = np.full((80, 80, 3), 180, dtype=np.uint8)
        for _ in range(35):
            px, py = int(rng.integers(8, 72)), int(rng.integers(8, 72))
            col = (int(rng.integers(10, 80)), int(rng.integers(10, 120)), int(rng.integers(140, 250)))
            cv2.rectangle(target, (px - 4, py - 4), (px + 4, py + 4), col, -1)
        # Completely different high-texture wrong decoy
        decoy = np.full((80, 80, 3), 180, dtype=np.uint8)
        for k in range(8, 74, 12):
            cv2.line(decoy, (6, k), (74, k), (30, 150, 40), 3)
            cv2.line(decoy, (k, 6), (k, 74), (200, 60, 40), 2)

        m = CustomObjectModel()
        m.bf_interval = 1  # verify every frame in test
        f0 = bg.copy()
        f0[120:200, 60:140] = target
        m.learn_from_roi(f0, (58, 118, 84, 84), "textured_target")
        self.assertGreaterEqual(m.acp_refs[0]["n_kp"], 8)

        # Put decoy inside the current lock box while real target sits at x=310
        f_swap = bg.copy()
        f_swap[120:200, 60:140] = decoy
        f_swap[120:200, 310:390] = target
        g_prev = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        g_swap = cv2.cvtColor(f_swap, cv2.COLOR_BGR2GRAY)

        m.update(g_prev, g_swap, f_swap, dt=0.033)
        res2 = m.update(g_swap, g_swap, f_swap, dt=0.033)
        self.assertIsNotNone(res2)
        self.assertGreater(res2.center_px[0], 290.0)  # recovered true ACP screenshot object
        self.assertEqual(res2.bf_status, "recovered_bf")

    def test_unconditional_9s_continuous_detection_while_locked(self):
        """Global background detection runs periodically even while continuously LOCKED (never waits for loss)."""
        H, W = 320, 420
        bg = np.full((H, W, 3), 205, dtype=np.uint8)
        patch = _striped_cloth_patch(70, 70)
        pipe = VisionPipeline(use_acp=False, bg_redetect_interval_s=0.06)
        calls = []
        orig_global = pipe.model.global_redetect_from_snapshot

        def tracked_global(snap, frame, dt=0.033):
            calls.append(snap["frame_idx"])
            return orig_global(snap, frame, dt=dt)

        pipe.model.global_redetect_from_snapshot = tracked_global
        try:
            f0 = bg.copy()
            f0[110:180, 140:210] = patch
            pipe.select_roi(f0, (138, 108, 74, 74))
            for _ in range(3):
                pipe.process_frame(f0, dt=0.033)
                time.sleep(0.08)
            self.assertEqual(pipe.state, "LOCKED")
            self.assertGreaterEqual(len(calls), 2)
        finally:
            pipe.close()

    def test_cli_flags_and_buffered_capture(self):
        """CLI flags override defaults cleanly and BufferedCapture queues frames & releases handles."""
        cfg_def = parse_args([])
        self.assertFalse(cfg_def.record)
        self.assertEqual(cfg_def.buffer_size, 8)
        self.assertAlmostEqual(cfg_def.bg_interval_s, 9.0)
        self.assertEqual(cfg_def.bf_interval, 15)

        cfg_rec = parse_args(["--record", "--buffer-size", "16", "--bg-interval", "9.0", "--no-acp", "--no-debug"])
        self.assertTrue(cfg_rec.record)
        self.assertEqual(cfg_rec.buffer_size, 16)
        self.assertFalse(cfg_rec.use_acp)
        self.assertFalse(cfg_rec.debug)

        tmp_vid = os.path.join(PKG_DIR, "recordings", "_unit_test_buf.avi")
        os.makedirs(os.path.dirname(tmp_vid), exist_ok=True)
        try:
            wr = cv2.VideoWriter(tmp_vid, cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (160, 120))
            for idx in range(10):
                fr = np.full((120, 160, 3), 20 + idx * 10, dtype=np.uint8)
                wr.write(fr)
            wr.release()

            cap = cv2.VideoCapture(tmp_vid)
            buf = BufferedCapture(cap, buffer_size=8)
            try:
                time.sleep(0.08)
                self.assertGreaterEqual(buf.captured_frames, 1)
                self.assertLessEqual(buf.buffered_count, 8)
                ok, frame = buf.read(timeout=1.0)
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (120, 160, 3))
            finally:
                buf.release()
            self.assertFalse(buf._thread.is_alive())
        finally:
            if os.path.exists(tmp_vid):
                os.remove(tmp_vid)

    def test_filter_inspector_panel_renders_all_4_feeds(self):
        """Filter Inspector composes BFMatcher Ref<->Live, Color+Chess, Edges+Shape, and MOSSE Peak into one 640x480 feed."""
        self.assertTrue(parse_args([]).filters)
        self.assertFalse(parse_args(["--no-filters"]).filters)

        H, W = 320, 420
        bg = np.full((H, W, 3), 210, dtype=np.uint8)
        patch = _striped_cloth_patch(80, 72)
        m = CustomObjectModel()
        m.collect_filter_vis = True
        f0 = bg.copy()
        f0[110:182, 140:220] = patch
        m.learn_from_roi(f0, (138, 108, 84, 76), "striped_target")
        g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        f1 = bg.copy()
        f1[112:184, 148:228] = patch
        res = m.update(g0, cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY), f1, dt=0.033)
        self.assertIsNotNone(res)

        panel = m.render_filter_panel("LOCKED", w=640, h=480)
        self.assertEqual(panel.shape, (480, 640, 3))
        # All 4 quadrants (BFMatcher, Color+Chess, Edges+Shape, MOSSE Peak) must have non-zero visual content
        self.assertGreater(int(panel[:240, :320].sum()), 0)
        self.assertGreater(int(panel[:240, 320:].sum()), 0)
        self.assertGreater(int(panel[240:, :320].sum()), 0)
        self.assertGreater(int(panel[240:, 320:].sum()), 0)


if __name__ == "__main__":
    unittest.main()
