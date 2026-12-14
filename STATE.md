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

## 4. Next Actions
1. Review & push v6 updates to GitHub (`gurkirat-singh-9908/Vission_pipeline`) if sharing updated code with Manus.
2. Run live test on `/dev/video1`:
   - Normal preview: `python3 camera.py`
   - Recorded stress test: `python3 camera.py --record --buffer-size 8 --bg-interval 9.0`
   - Move a multi-colored object toward a matching-color wall/shirt to verify live chess abandonment (`NO[...]`) and wrong-object `BFMatcher` recovery.
3. Once live metrics hold cleanly, begin Stage 2 neural distillation + 6D `solvePnP` (`ROBO_ws`).
