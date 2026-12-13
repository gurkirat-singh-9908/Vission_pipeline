# Vission_pipeline — State (`STATE.md`)

_Last updated: 13 December 2026_

## 1. Current Focus
Stage 1 v5.1 complete: made color, shape, and global re-detection more flexible and first-principles grounded (`appearance_shape.py` + `detector_model.py`), while preserving single-in/single-out `VisionPipeline.process_frame`.

## 2. Key Decisions & Constraints
- **Inferred `CausalMover` (`physics_motion.py`):** Removed hardcoded YCrCb skin `HandKeyMover` (which latched onto brown wooden shelves and yanked locks off stationary targets during waving-hand tests). `CausalMover` inspects independent motion blobs (`BackgroundMotionFilter`) and builds `causal_conf` ONLY when contact (`edge_gap <= 22 px`), subject speed (`> 25 px/s`), and shared velocity (`cos >= 0.72`, `0.45..2.2x` speed) persist for `>= 3` frames. Search hint only—never overrides `update()`.
- **Achromatic / Reflective Silhouettes (`appearance_shape.py`):** `foreground_mask()` combines degraded LAB probability with `edge_contrast_cue` + morphological close when `color_sep < 0.40` or color area `< 22%`, fixing 2px specular highlight collapse (`shp=0.40` -> full bottle contour).
- **Grip Occlusion + Multi-Scale Edge+Gray Recovery (`detector_model.py`):**
  - `_make_sub_halves` + `_check_halves_grip`: matches unoccluded top/bottom (or left/right) halves when a hand grips the object's middle, maintaining lock and freezing online MOSSE/LUT updates while gripped (`is_gripped`).
  - `_template_proposals`: runs fast multi-scale Edge+Gray `cv2.matchTemplate` (`[0.65, 0.85, 1.0, 1.35, 1.85]`) in `_search_global` so silver/dark objects on matching walls recover even with low `color_prob` and `0` `ORB` keypoints.
- **Flexible Color, Shape & Re-Detection (v5.1):**
  - `appearance_shape.py`: Added `shift_l_channel` (`±28` LAB luminance shift compensation) and parameterized `ShapeGuesser.partial_match` / `update_from_mask` (`slope`, `admit_thresh`) for organic multi-view/articulated shape admission anchored to `bank[0]`.
  - `detector_model.py`: Shifted color blend to `0.55/0.45` LUT/chroma + L shift compensation; velocity-expanded `_search_window` for `speed > 80 px/s`; relaxed rigid secondary lock (`psr >= 3.2 and pat >= 0.80 and fg_prob >= 0.35`, gating all online adaptation strictly to `psr >= 4.2`); target-aware `_search_global` scale (`min(wh0)*scale >= 20 px`), 3-peak NMS per scale in `_template_proposals`, and structural verification (`tpl_s >= 0.28` or `fg_c >= 0.58` or `ORB`) to reject false wall/doorway locks.
- **Parallel Recovery & ACP Refresh (`camera.py`, `master_acp.py`, `recorder.py`):** `7.5 s` parallel global re-detect thread (`_bg_epoch`-safe), `12 s` periodic + repeatable `1.85x` close-up ACP re-queries, `t1..tn` sequential 60 s recordings.

## 3. Completed Files
- `appearance_shape.py` — light estimator, degraded 77-bin LAB, RI-LBP, `foreground_mask`, `ShapeGuesser`, `DeformablePatchGrid`.
- `physics_motion.py` — `PhysicsTracker`, `BackgroundMotionFilter`, `DistractorBank`, `CausalMover`.
- `detector_model.py` — streamlined v5 `CustomObjectModel` with Edge+Gray proposals & grip-occlusion sub-halves.
- `master_acp.py` — snapshot-based `agy acp` JSON-RPC client with `periodic`/`closeup` refresh & session cleanup.
- `camera.py` — `/dev/video1` pipeline (`7.5 s` bg re-detect, `12 s` + close-up ACP, `CO-MOVER` debug overlay).
- `recorder.py` — sequential `t1..tn` `.mp4` + `.jsonl` 60 s test recorder.
- `test_camera.py` — 25 headless unit/regression tests covering adversarial waving hand, brown shelf rejection, middle-grip occlusion, silver-on-white recovery, `28x30` small dark case recovery (`t6`), false wall/painting rejection (`t2`/`t9`), `±45` illumination shift color flexibility, and tilted/articulated shape bank admission.

## 4. Next Actions
1. Run `python3 camera.py` against `/dev/video1` (test waving hand over stationary bottle, gripping middle while moving, close-up ACP re-ID, and fast motion) to confirm live behavior (`t10`).
2. Once real-world tracking exceeds ~85% efficiency, prepare Stage 2 neural network distillation & 6D `solvePnP` (`ROBO_ws`).
