# Vission_pipeline — State (`STATE.md`)

_Last updated: 13 December 2026_

## 1. Current Focus
Stage 1 v5.2: a telemetry-driven robustness pass. The two new sessions (`test_20261213_184812`, `test_20261213_190937`) plus `t1`–`t13` were replayed offline frame-by-frame (`replay.py`) to find where the lock actually breaks, then the four root causes were fixed inside `detector_model.py` / `appearance_shape.py`. `VisionPipeline.process_frame` contract is unchanged.

## 2. Key Decisions & Constraints
- **Box validity manifold (`_fit_track_box`):** every committed box is projected onto admissible area `[0.35, 2.2²]×wh0` (rigid) / `[0.30, 3.0²]×wh0` (deformable) and aspect `0.62–1.6×` / `0.45–2.2×` of the initial aspect. MOSSE resizes every patch to 48×48, so it is scale-invariant and cannot reject a wrong-sized box on its own — the prior has to be explicit.
- **Anchored scale state (`self.scale_s`):** the old `nw = 0.5*w + 0.5*pred_w*best_sc` compounded multiplicatively (1.05ⁿ ≈ 21× area in 60 frames → whole-frame box at `psr≈5`, `pat≈0.97`, `t1` f413 / `t10` f776). Scale is now one slow state anchored to `wh0`, moved only on `psr ≥ 6` frames (gain 0.12, else 0.02), and the box follows it with bounded per-frame growth.
- **Coverage-aware patch score (`DeformablePatchGrid.track`):** the score was the mean of *matched* patches only, so a 12×57 sliver of a 35×164 bottle scored 0.96. Score is now `mean × (0.55 + 0.45·coverage)` — sliver drops to ~0.6, half-occluded objects stay usable.
- **In-frame search crop (`_crop_inside`):** `getRectSubPix` mirrors pixels at the frame border, and that mirrored strip is a strong synthetic edge MOSSE locks onto (`test_20261213_184812` f893-897: box walked off the top/right corner). Windows are now shifted inside the frame instead of reflected; the interpolated crop is kept when the window is fully in-frame so PSR calibration is unchanged.
- **Displacement gate:** a new center further than `max(0.55·max(w,h), 2.5·speed·dt + 12)` from the prediction is rejected unless `psr ≥ 7` (or a grip half matches) — kills ~90 px/frame teleports onto wall edges.
- **Coasting flag:** `TrackResult.coasting` / `miss` mark prediction-only hold frames (up to 8). HUD shows `COAST` with a thin orange box, telemetry logs `coast`. Downstream 6D pose must never trust a coasting box.
- **Background re-detect gating:** a coasting lock is only rescued by a candidate with `psr ≥ 4.2` and `score ≥ last_score − 0.10`; previously any candidate rescued any miss.
- **Deformable contour growth bounded:** the silhouette bbox may only refine the box when its area is 0.55–1.8× the current box (a small fragment or a background contour no longer widens it).
- **Thread-safe bbox read:** ACP snapshot capture uses `model.bbox_snapshot()` under the model lock.

### Evidence from the recorded sessions
- `test_20261213_184812`: 822/923 LOCKED, but at f570–572 the box jumped from the steel bottle onto painting foliage and ran to `y=-36`; at f892+ it collapsed to a 12×57 sliver and teleported ~90 px/frame to the top-right corner.
- `test_20261213_190937`: 569 LOCKED / 225 SEARCHING; lock lost every ~10 s after 9 misses, recovering at `psr≈4.6` with a shrunken box.
- `t1` f413 `[0,129,387,351]` (21× area) and `t10` f776 `[85,83,426,397]` (20× area) — ballooning while classified deformable.

## 3. Completed Files
- `detector_model.py` — `_fit_track_box`, `_crop_inside`, anchored scale, displacement gate, coasting output, gated bg re-detect.
- `appearance_shape.py` — coverage-aware `DeformablePatchGrid.track` score.
- `camera.py` — `COAST` HUD state, thread-safe ACP bbox.
- `recorder.py` — `coast` telemetry field.
- `replay.py` — offline replay/metrics harness over `recordings/*.jsonl` + `.mp4` (lock %, stray, off-frame, jumps, PSR, aspect drift, area ratio).
- `test_camera.py` — 30 headless tests (5 new: sliver guard, balloon guard, border lock, patch coverage, coasting flag).

## 4. Next Actions
1. Re-run `python3 camera.py` on `/dev/video1` and record `t14`+ (same script: waving hand, middle grip, fast swing, target leaving frame, target leaving and returning) to confirm the fixed failure modes live.
2. Watch the `COAST` tag — if it flickers during normal motion, the displacement gate floor (`0.55·max(w,h)`) is too tight for fast swings.
3. Once real-world tracking exceeds ~85% across edge cases, prepare Stage 2 neural distillation & 6D `solvePnP` (`ROBO_ws`).
