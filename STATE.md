# Vission_pipeline — State (`STATE.md`)

_Last updated: 14 December 2026_

## 1. Current Focus
Stage 1 v6 complete: **flag-configured, relation-aware, BFMatcher-verified tracker** across [camera.py](file:///home/kirat/ROBOARM/ManualPhase1/Vission_pipeline/camera.py), [detector_model.py](file:///home/kirat/ROBOARM/ManualPhase1/Vission_pipeline/detector_model.py), [appearance_shape.py](file:///home/kirat/ROBOARM/ManualPhase1/Vission_pipeline/appearance_shape.py), and [recorder.py](file:///home/kirat/ROBOARM/ManualPhase1/Vission_pipeline/recorder.py). The single-in / single-out `VisionPipeline.process_frame(frame) -> TrackResult | None` boundary is unchanged.

## 2. Key Decisions & Constraints
- **CLI Flags instead of hardcoded modes (`VisionConfig`, `parse_args` in `camera.py`):**
  - `--no-record` by default (`--record` enables 60 s auto-recording; `r` toggles live), `--rec-duration 60.0`, `--cam 1`, `--buffer-size 8`, `--fps 30.0`, `--bg-interval 9.0`, `--bf-verify` / `--no-bf-verify` (`--bf-interval 15`), `--acp` / `--no-acp` (`--acp-interval 12.0`), `--debug` / `--no-debug`, `--headless`.
- **Larger Frame Buffer (`BufferedCapture`):**
  - Sets `cv2.CAP_PROP_BUFFERSIZE` + `CAP_PROP_FPS` and grabs camera frames continuously on a background reader thread into an in-memory `collections.deque(maxlen=buffer_size)` (`default=8`) so camera capture never drops/stalls behind processing.
- **Primitive Shapes Only (`appearance_shape.py`):**
  - `classify_contour_shape` strictly outputs `{"rectangle", "sphere", "triangle"}` while tracking flexibility via an orthogonal `is_deformable` metric (`solidity < 0.62`) so folded cloth retains `DeformablePatchGrid` tracking.
- **Object/Room Color Composition & Velocity Chess-Lookahead (`RelationModel`):**
  - Quantizes foreground and room pixels into 10 canonical LAB+luminance colors (`red`, `orange`, `yellow`, `green`, `cyan`, `blue`, `purple`, `black`, `gray`, `white`), recording `%` composition and pairwise intra-object spatial vectors `(dx, dy, dist, ratio)`.
  - Projects velocity across a `0.15–0.50 s` corridor: if upcoming background clutter overlaps an object color (`>= 22%`) and strong distinct surviving colors retain `>= 32%` of the object (suppressing `"gray"` only when distinct chromatic hues keep `>= 45%`), proactively abandons conflicting color bins (`lut`/`chroma_lut`) and verifies the surviving subset ratios + relative geometry (`score_subset_relation`).
- **Iterative ACP Screenshot `BFMatcher` Guard (`detector_model.py`):**
  - Stores initial + refreshed ACP frozen screenshots in `self.acp_refs` (`_ORB_VERIFY`, `cv2.BFMatcher(cv2.NORM_HAMMING)`). Runs every `bf_interval` (`15`) frames with geometric RANSAC filtering (`0.72` Lowe ratio), skipping safely when textureless (`< 8` keypoints). After 2 consecutive mismatches, searches globally to break wrong-object locks while holding healthy tilted tracks (`psr >= 5.5, pat >= 0.65, col >= 0.30`) unless a stronger BF-verified candidate exists elsewhere.
- **Unconditional 9-Second Continuous Detection (`camera.py`, `detector_model.py`):**
  - Global detection + relation check + BFMatcher verification runs unconditionally every `9.0 s` (`--bg-interval 9.0`) even while `LOCKED`, switching immediately when BFMatcher flags identity mismatch or a stronger verified match (`IoU < 0.35`) beats live lock.
- **Preserved v5.2 Safety Manifold:** Kept `_fit_track_box`, anchored `self.scale_s`, coverage-aware `DeformablePatchGrid`, border-safe `_crop_inside`, displacement gate, and `coasting` flag.

## 3. Completed Files
- `appearance_shape.py` — primitive `{rectangle, sphere, triangle}` classifier + `is_deformable`, 10-color `canonical_color_map`, `RelationModel` (object/room composition, pairwise spatial vectors, `0.15–0.50s` chess lookahead, subset scoring).
- `detector_model.py` — `acp_refs` screenshot store, iterative `BFMatcher` 2-strike guard (`_verify_bf_mats`, `_check_bf_and_recover`), relation/lookahead integration in `_update_locked` & `_search_global`, `TrackResult` telemetry (`color_composition`, `abandoned_colors`, `bf_score`, `bf_status`, `rel_score`).
- `camera.py` — `VisionConfig` + `argparse` CLI flags (`--no-record` default, `--filters` default), threaded `BufferedCapture` (`buffer_size=8`), `9.0 s` unconditional background scan, composition/relation/BF HUD + 4-panel `"Filter Inspector"` (`BFMatcher` Ref|Live, Color+Chess, Edges+Shape, MOSSE Peak).
- `recorder.py` — logs `comp`, `abandoned`, `bf`, and `rel` telemetry fields alongside existing fields.
- `replay.py` — offline replay harness over `recordings/*.jsonl` + `.mp4`.
- `test_camera.py` — **35** headless unit/regression tests passing in `5.39 s` (`640x480` CPU speed `58.9 FPS`, `t1`–`t13` headless replay `oob=0`).
- `NN/` — Single task-agnostic 8-neuron pure NumPy network ([child_nn.py](file:///home/kirat/ROBOARM/ManualPhase1/Vission_pipeline/NN/child_nn.py)): `Layer` + `EightNeuronNet` (`forward`, `backward`, `step`, `train_supervised`, `train_rl`, `grow_neurons`), finite-difference gradient & Net2WiderNet verified.

## 4. Next Actions
1. Review & push v6 updates to GitHub (`gurkirat-singh-9908/Vission_pipeline`) if sharing updated code with Manus.
2. Run live test on `/dev/video1`:
   - Normal preview: `python3 camera.py`
   - Recorded stress test: `python3 camera.py --record --buffer-size 8 --bg-interval 9.0`
   - Move a multi-colored object toward a matching-color wall/shirt to verify live chess abandonment (`NO[...]`) and wrong-object `BFMatcher` recovery.
3. Once live metrics hold cleanly, begin Stage 2 neural distillation + 6D `solvePnP` (`ROBO_ws`).
4. In `NN/`, assign any task (supervised or RL) to `EightNeuronNet` in `child_nn.py` when ready.

## 5. Phase 1 Offline Single-Object Pipeline (`src/`)
_Updated: 19 December 2026_
- **Env:** Local `.venv` (Python `3.11.15` via `uv`), CPU-only `torch==2.16.0+cpu`, `opencv-python==4.14.0.94`, `sam-2==1.0` (`2b90b9f5`), `checkpoints/sam2.1_hiera_tiny.pt` (`149M`), `requirements.lock` written.
- **Modules:** `config.yaml`, `src/config.py`, `src/frame_source.py`, `src/target_init.py`, `src/geometry.py`, `src/target_model.py`, `src/measurement.py`, `src/kalman_tracker.py`, `src/auditor.py`, `src/coords.py`, `src/viz.py`, `src/metrics.py`, `src/main.py`, plus `tests/test_kalman_tracker.py`, `tests/test_target_model.py`, and `tests/test_phase1_boost.py` (`18/18` in `tests/` passed in `0.25s`).
- **Latest Boost Features & Hardening (v6 files untouched):**
  - **Lazy ACP Web Search (`master_acp.ACPAnalyzer`):** Enabled via `acp.enabled: true` (`--acp`/`--no-acp`), lazy-spawns `agy acp` only after first target pick, refreshes on close-up (`>=1.85x` area, `4s` cooldown) and periodic (`12s`), passes local CoM/center/structure cues, integrates `feature_weights` (`color`/`texture`/`shape` → `structure_weight`), `learning_rate`, `scale_adapt`, `rigidity`, `interaction_hint` (`KalmanTracker.set_motion_prior()`), label, material, and `approx_size_m`.
  - **Geometry & Structure (`src/geometry.py`):** Computes Center of Object, moment-weighted Center of Mass (`com_x, com_y, com_offset`, anchored smoothly to filtered center in `main.py`), primitive shape (`rectangle`/`sphere`/`triangle`), `rigidity`, `solidity`, `extent`, `circularity`, `orientation_deg`, and Sobel `edge_density`. Logged to terminal + `track.csv` (18 columns) and drawn on HUD/overlay.
  - **Occlusion Physics Weighting (`src/kalman_tracker.py`, `src/measurement.py`, `src/main.py`):** Flags occlusion on sharp appearance drop, area collapse/spike, or structure collapse; dynamically inflates measurement noise `R` (scaled relative to `P_pre`) so exact `physics_weight = R/(P+R)` stays `>=0.80` during occlusion; preserves momentum via `set_motion_prior()` (`static=0.70`, `hand_carried=0.96`, `autonomous=0.98`); increments `coast_frames` and decays confidence even under occluded measurements so sustained false locks exit cleanly to `LOST` (velocity zeroed, position frozen). During `LOST`, `_relock_anchor` requires `relock_confirm_frames` spatially consistent hits (`dist <= max(40.0, 1.35*max(w,h))`), keeps `confidence=0.0` and `occluded=True`, and skips `model.record_clean_score()` / `last_struct` updates until `TRACKING` resumes.
  - **Random Full-Scene Recovery (`src/main.py`, `src/measurement.py`):** Tightened local ROI (`2.2`) & distance gating (`1.35`) + random full-scene scan every `25–60` frames (downscaled `<=640px`). `_passes_shape_filter(..., full_frame=True)` enforces `[occlusion_min_area_ratio=0.45, occlusion_max_area_ratio=1.90]` during both `LOST` re-lock and random full-scene scans, blocking tiny/oversized distractors before appearance/structure scoring; `measure_frame(..., full_frame=True)` reports `occluded = (best is None)`; never compares against `0.0` during active occlusion/coasting (`ref_score = max(local, score_ema * 0.85)`), and blocks 1-frame snap-back while coasting.
  - **Low-Saturation / Optimization Fixes (`src/target_model.py`, `src/geometry.py`):** Added `_use_hsv_range` so achromatic/white/gray objects are not zeroed by `backproject()`, skipped unused 1D `h`/`s` histograms & redundant `cvtColor` in `appearance_score()`, and replaced boolean mask multiplication with `cv2.threshold`.
  - **Ultra-Low-Occurrence Sparse SAM 2 Auditor (`src/auditor.py`):** `sam_image_size=512`, `max_side=512`, `frame_stride=60`, `audit_every=180` (~6s check interval, 15 keyframes = **`212.1 KB`** cache vs `63 MB` full extraction), cache keyed by video `size` + `mtime_ns`, warns if `sam_image_size < 512`, loop-back only restarts from `0` when picked at frame `0`, and `LiveAuditor` (`--cam`) now writes `output/auditor.jsonl` (`0.46–0.66s/frame` steady-state on CPU).
- **Verified Benchmarks on `data.webm` (`1274×720` @ `29.75` FPS, `876` frames, real moving red apple `--init-box 665,222,64,64`):**
  - Fast loop (`--headless --no-acp --audit-every 0 --init-box 665,222,64,64`): **`81.56` avg FPS** (`12.26 ms/frame`; `measure=1.597 ms`, `viz_write=5.255 ms`, `full_scene=0.069 ms`); `TRACKING=697 (79.6%)`, `COASTING=96 (11.0%)`, `LOST=83 (9.5%)`; **zero false relocks** (`x` stayed in `[696.5, 885.54]`, all `83` `LOST` rows kept `conf=0.0000, occ=1, com=(785.19,422.97)`, F810 stayed `LOST`, clean re-lock to apple at F825).
  - Sparse `180/60` `512px` SAM 2 auditor (`--headless --no-acp --init-box 665,222,64,64`): **`53.73` avg FPS** (`18.61 ms/frame`; `measure=2.505 ms`, `auditor_poll=0.140 ms`, `viz_write=10.030 ms`), **`212.1 KB`** cache (`15` keyframes, 100% propagated), **`5/5 OK (100.0% agreement)`** (`iou=0.55–0.95`, `dist=2.0–11.0px`), `x` stayed in `[696.5, 885.54]`.
  - `LiveAuditor` real `512px` SAM 2 CPU check (`data.webm` frames 0 & 300): first frame `3.67s` (spawn + load), steady-state `0.46–0.66s/frame`, `IoU=0.835`, wrote `output/auditor.jsonl`.
- **Next:** Run interactive live test with ACP + sparse auditor: `.venv/bin/python -m src.main --video data.webm` (or `--cam 0`) to verify live ACP web search (`ACP:SEARCH/OK`), HUD pill spacing at `window_scale=2.5`, and real webcam flow.
