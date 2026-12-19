# Vission_pipeline — Variant 2 (`variant-2`) Auditor Guide for Manus

> **Purpose of this README:** Gives Manus (code auditor & test engineer) everything needed to understand, run, stress-test, and improve **Variant 2** — the modular single-object tracking pipeline under `src/` built alongside the existing v6 root files (`camera.py`, `detector_model.py`, `appearance_shape.py`, `physics_motion.py`, `master_acp.py`).

- **GitHub branch:** `variant-2` (branched from `main` at `a10702e`)
- **Existing v6 files:** untouched (Variant 2 only lazily imports `master_acp.ACPAnalyzer` for optional async web lookup)
- **Hardware target:** AMD Ryzen 5 5600H laptop, **CPU only**, no NVIDIA GPU, `7.1Gi` RAM (`2.2Gi` available), Linux

---

## 1. Goal & Contract

Track **one user-selected object** with high **identity consistency** on CPU at real-time speed:

- **Input:** `FrameSource` yielding `(idx, timestamp_s, frame_bgr)` — looping offline video (`data.webm`, default, scaled to `720p` = `1274×720`) or live webcam (`--cam <idx>`, V4L2, `1280×720`).
- **Live UX (inspired by `camera.py`):** No blocking frame-0 selection dialog and **no selection time limit**. Video loops continuously in `IDLE`; left-click (point) or left-drag (box) locks onto a target at any time via SAM 2; right-click or `d` drops back to `IDLE`.
- **Output:**
  1. Per-frame terminal line:
     ```text
     frame, x, y, com=(com_x,com_y), shape/rigidity, STATE[ OCC], conf=0.000, pw=0.00 [label]
     ```
  2. `output/track.csv` (18 columns):
     `frame,x,y,state,confidence,bbox_x,bbox_y,bbox_w,bbox_h,com_x,com_y,shape,rigidity,solidity,orientation_deg,physics_weight,occluded,label`
  3. `output/annotated.mp4` (center-of-object dot + CoM diamond + contour + HUD status pills)
  4. `output/auditor.jsonl` (`{frame_idx, centroid, bbox, score}`)

---

## 2. Architecture

```text
FrameSource (VideoFileSource [loop, 720p] | CameraSource [V4L2, 720p])
   │
   ├── IDLE: live playback + click/drag UI (no timeout)
   │     └── On pick ──► SAM 2 Image Predictor (target_init.py) ──► mask + bbox
   │                      ├── TargetModel.initialize()  (HSV 2D H-S + V + <=8 views)
   │                      ├── KalmanTracker.init_from_bbox()
   │                      ├── AuditorClient.start() / start_live()  (separate spawn proc)
   │                      └── ACPAnalyzer.analyze_async()  (lazy, optional web search)
   │
   └── ACTIVE fast loop (every frame, non-blocking CPU):
         0. Poll ACP web lookup (master_acp.py) -> label, rigidity, interaction_hint,
            feature_weights (shape -> structure_weight), learning_rate, scale_adapt
         1. Poll delayed SAM 2 auditor queue -> OK (update view) | M disagrees -> CORRECTION
         2. Kalman predict [cx, cy, w, h, vx, vy] (damped velocity on coast/occlusion)
         3. Measurement in tight search ROI (2.2x / 2.6x coasting):
              HSV back-projection + CamShift/contours + geometry/CoM + Mahalanobis/px gate
              + occlusion detector (appearance drop / area collapse-spike / structure drop)
         4. Random full-scene scan (every 25-60 frames, downscaled <=640px):
              size-gated [0.45, 1.90], blocks occlusion teleports, multi-hit confirm
         5. Physics-weighted Kalman update:
              on occlusion, inflates R relative to P_pre so physics_weight >= 0.80;
              sustained occlusion increments coast_frames -> decays conf -> LOST
              LOST requires K=5 spatially consistent hits (_relock_anchor) with conf=0.0
         6. Emit TrackRecord (center of object, CoM, structure, physics_weight) + CSV + HUD
```

---

## 3. Repository Layout (Every Important File)

### Variant 2 Pipeline (`src/` — 13 files)
| File | Lines | Responsibility |
| :--- | ---: | :--- |
| `src/__init__.py` | 1 | Package marker |
| `src/config.py` | 197 | Frozen dataclasses (`TrackerConfig`, `PathsConfig`, `TargetModelConfig`, `MeasurementConfig`, `KalmanConfig`, `AuditorConfig`, `ACPConfig`, `VizConfig`, `MetricsConfig`) + strict YAML loader |
| `src/frame_source.py` | 259 | `FrameSource` ABC, `VideoFileSource` (loop rewind + aspect-preserving `target_height`), `CameraSource` (V4L2/MJPG live webcam), explicit missing/decode errors |
| `src/target_init.py` | 202 | Frame-0 mask via SAM 2 image predictor (`checkpoints/sam2.1_hiera_tiny.pt`), PyTorch 2.16 `torch.jit.script` eager shim, interactive prompt helper |
| `src/geometry.py` | 186 | `extract_structure()` & `structure_similarity()` — center of object, moment-weighted center of mass (`com_offset`), primitive shape (`rectangle`/`sphere`/`triangle`), `rigidity`, `solidity`, `extent`, `circularity`, `orientation_deg`, Sobel `edge_density` |
| `src/target_model.py` | 371 | Joint 2D H-S (Gaussian-smoothed `5×5, σ=1.2`) + 1D V histogram, circular-HSV view templates (capped at 8, anchor view 0 kept), `_use_hsv_range` fallback for achromatic targets, `apply_acp_params()`, `build_acp_stats()`, `score_ema` |
| `src/measurement.py` | 289 | Search-ROI HSV back-projection, CamShift + contours, `roi_hsv` reuse, shape/area gating (`[0.45, 1.90]` enforced on `full_frame=True`), Mahalanobis + pixel gating, structure-combined score, occlusion flag (`best is None` sets `occluded=True`) |
| `src/kalman_tracker.py` | 268 | `cv2.KalmanFilter(6, 4)` `[cx,cy,w,h,vx,vy]`, `TRACKING`/`COASTING`/`LOST`, adaptive `R` inflation (`physics_weight = R/(P+R)`), `set_motion_prior()`, sustained-occlusion decay → `LOST` (velocity zeroed), `_relock_anchor` spatial consistency, `relock_from_full_scene()`, `reinitialize_from_auditor()` |
| `src/auditor.py` | 632 | Separate `spawn` process SAM 2 video predictor (sparse `frame_stride=60`, `audit_every=180`, `sam_image_size=512`, `max_side=512`, `jpeg_quality=75`, cache keyed by video `size`/`mtime_ns`) + `LiveAuditor` (`SAM2ImagePredictor` at `512px` for `--cam`, writes `output/auditor.jsonl`) + delayed same-frame agreement (`OK` / `DISAGREE` / `CORRECTION`) |
| `src/coords.py` | 203 | `TrackRecord` (18-field output contract), `bbox_iou`, `bbox_center`, `extract_record`, `format_terminal_line`, `TrackCSVWriter` |
| `src/viz.py` | 237 | `camera.py`-style pill HUD (`SAM2:ON|OFF`, `AUD:ON|DONE|OFF`, `ACP:OFF|SEARCH|OK|ERR`, `TRK:IDLE|TRACKING|COASTING|LOST[/OCC]`, `SCAN`, `P:%`, `FPS`), center dot + CoM diamond + contour, debug overlays (`m`/`r`/`p`/`h`), `AnnotatedVideoWriter` |
| `src/metrics.py` | 93 | Rolling FPS, per-stage avg ms latency, state distribution `%`, auditor agreement summary |
| `src/main.py` | 685 | CLI wiring, live-loop UI + mouse callbacks, lazy `master_acp.ACPAnalyzer` integration, random full-scene scan guard (`_should_switch_full_scene`), CoM anchored to filtered state, clean `finally` teardown |

### Config, Dependencies, Tests & Data
| File | Purpose |
| :--- | :--- |
| `config.yaml` | Single source of all thresholds, paths, ROI/Kalman/auditor/ACP/viz defaults |
| `requirements.txt` | Base dependency spec (`numpy`, `scipy`, `opencv-python==4.14.0.94`, `torch>=2.5.1`, `torchvision`, `pyyaml`, `tqdm`, `pytest`, + `sam2` note) |
| `requirements.lock` | Exact tested Python 3.11 `.venv` freeze (`torch==2.16.0+cpu`, `sam-2==1.0`, etc.) |
| `tests/test_kalman_tracker.py` | Unit tests for `TRACKING → COASTING → LOST → relock`, constant-velocity prediction, auditor reset |
| `tests/test_target_model.py` | Unit tests for red-vs-blue separation, value-shift robustness, 8-view cap, duplicate suppression |
| `tests/test_phase1_boost.py` | 11 regression tests covering geometry/CoM, physics-weighted occlusion, sustained occlusion→`LOST`, full-scene tiny-distractor/teleport guard, `LOST` spatial-consistency re-lock, ACP params + achromatic `backproject`, sparse auditor extraction/rescaling/CSV |
| `data.webm` | Test video (`VP8`, native `989×559` → scaled `1274×720`, `29.75` FPS, `876` frames; contains moving red apple occluded by yellow lightbulb around F775–F815) |
| `STATE.md` | Engineering state log & verified benchmark history |

### Reused Existing v6 Files (do not break)
- `master_acp.py` — lazily imported by `src/main.py` for async `agy acp` web search (`--acp` / `--no-acp`).
- `camera.py`, `detector_model.py`, `appearance_shape.py`, `physics_motion.py`, `recorder.py`, `replay.py`, `test_camera.py`, `ReadMe.md` — preserved intact from v6 (`main`).

### Not Committed (Gitignored / Local Only)
- `checkpoints/sam2.1_hiera_tiny.pt` (`149M`, exceeds GitHub 100 MB file limit — download command below)
- `cache/frames/` (auto-generated sparse `512px` JPEGs + `frame_map.json`, ~`212 KB` for `data.webm`)
- `output/` (`annotated.mp4`, `track.csv`, `auditor.jsonl`)
- `.venv/` (local Python 3.11 virtual environment)

---

## 4. Environment Setup (Fresh Clone)

```bash
git checkout variant-2
python3.11 -m venv .venv
source .venv/bin/activate

# 1. CPU-only PyTorch (avoids multi-GB CUDA wheel)
pip install torch>=2.5.1 torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. Core stack
pip install "numpy>=1.26,<3" "scipy>=1.11" "opencv-python==4.14.0.94" pyyaml tqdm pytest

# 3. SAM 2 (no-build-isolation avoids missing torch during setup)
pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"

# 4. Download SAM 2.1 tiny checkpoint (149 MB)
mkdir -p checkpoints
curl -L --fail --retry 3 -o checkpoints/sam2.1_hiera_tiny.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

> **Note on PyTorch 2.16+:** `torch==2.16.0+cpu` removed `torch.jit.script`, which `sam2`'s `SAM2Transforms` still calls. Both `src/target_init.py` and `src/auditor.py` install a 1-line eager identity shim only when `not hasattr(torch.jit, "script")`.

---

## 5. Run & Test Commands

```bash
source .venv/bin/activate

# Unit & regression suite (run via `python -m pytest` so repo root is on sys.path)
python -m py_compile src/*.py tests/*.py
python -m pytest -v tests/

# Default interactive: looping data.webm @ 720p, ACP + sparse 180/60 512px auditor, 2.5x window
python -m src.main

# Interactive with debug overlays (ROI, Kalman prediction, raw measurement, back-proj inset, auditor box)
python -m src.main --debug

# Live webcam (e.g. /dev/video0 or /dev/video2) with low-frequency 512px LiveAuditor
python -m src.main --cam 0 --debug

# Disable ACP web lookup or auditor
python -m src.main --no-acp --audit-every 0

# Reproducible headless benchmark (moving red apple occluded by yellow lightbulb)
python -m src.main --video data.webm --headless --no-acp --audit-every 0 --init-box 665,222,64,64
python -m src.main --video data.webm --headless --no-acp --init-box 665,222,64,64
```

### Interactive Controls
| Input | Action |
| :--- | :--- |
| Left click | Select target point (runs SAM 2 mask immediately) |
| Left click + drag | Draw target box |
| Right click or `d` | Drop target and return to `IDLE` (video keeps looping) |
| `m` | Toggle mask / structure contour overlay |
| `r` | Toggle search ROI box |
| `p` | Toggle Kalman prediction box + cross |
| `h` | Toggle HUD status pills |
| `q` or `Esc` | Clean exit (stops auditor/ACP, releases capture/writer) |

---

## 6. Key `config.yaml` Defaults

| Section | Key Defaults | Why |
| :--- | :--- | :--- |
| `target_model` | `hue_weight: 0.50`, `sat_weight: 0.40`, `val_weight: 0.10`, `max_views: 8` | Lighting-robust appearance; red-vs-blue similarity = `0.065` |
| `measurement` | `roi_scale: 2.2`, `roi_scale_coasting: 2.6`, `max_pixel_dist_factor: 1.35`, `full_scene_min_interval: 25`, `full_scene_max_interval: 60`, `occlusion_min_area_ratio: 0.45`, `occlusion_max_area_ratio: 1.90` | Tight local ROI prevents grid drift; size gate blocks tiny/huge distractors during `LOST` and random full-scene scans |
| `kalman` | `max_coast_frames: 45`, `relock_confirm_frames: 5`, `occlusion_meas_noise_scale: 16.0`, `coasting_velocity_damping: 0.96` | Physics dominates occluded frames (`pw >= 0.80`); sustained occlusion decays cleanly to `LOST` |
| `auditor` | `audit_every: 180`, `frame_stride: 60`, `sam_image_size: 512`, `max_side: 512`, `jpeg_quality: 75`, `disagree_streak_limit: 2` | Low-frequency, small-footprint (`~212 KB` cache) CPU-friendly SAM 2 auditing |
| `acp` | `enabled: true`, `refresh_s: 12.0`, `closeup_cooldown_s: 4.0`, `closeup_area_ratio: 1.85` | Reuses `master_acp.py` asynchronously after target pick |
| `viz` | `target_height: 720`, `window_scale: 2.5` | 720p processing/output with larger viewing window |

---

## 7. Verified Benchmarks (Ryzen 5 5600H CPU, `data.webm` `1274×720`, 876 frames)

Target: moving red apple (`--init-box 665,222,64,64`, occluded by yellow lightbulb at F775–F815).

| Run | Avg FPS | Avg ms/frame | Key Metrics |
| :--- | ---: | ---: | :--- |
| Fast loop (`--no-acp --audit-every 0`) | **81.56** | `12.26 ms` | `measure=1.597 ms`, `full_scene=0.069 ms`, `viz_write=5.255 ms`; `TRACKING=79.6%`, `COASTING=11.0%`, `LOST=9.5%`; `0` false relocks (`x ∈ [696.5, 885.54]`); all `83` `LOST` rows kept `conf=0.0000, occ=1, com=(785.19, 422.97)`; clean re-lock at F825 |
| Sparse auditor (`180/60`, `512px`) | **53.73** | `18.61 ms` | `auditor_poll=0.140 ms`, cache `212.1 KB` (15 keyframes, 100% propagated), **`5/5 OK (100.0% agreement)`** (`iou=0.55–0.95`, `dist=2.0–11.0px`) |
| `LiveAuditor` (`512px` SAM 2 CPU check) | — | `460–660 ms` steady | First call `3.67s` (spawn + load), `IoU=0.835`, writes `output/auditor.jsonl` |
| Unit tests (`python -m pytest -v tests/`) | — | `0.24s` | **`18/18` passed** |

---

## 8. Known Issues & Auditor Checklist for Manus

### Unverified Live Paths
- [ ] Live `agy acp` subprocess round-trip with network web search (`--acp`) — verify timeouts, malformed JSON recovery, and `ACP:SEARCH → OK|ERR` transitions.
- [ ] Interactive GUI click/drag on **non-stride frames** (e.g. `idx=137` with `frame_stride=60`), right-click/`d` drop, and HUD pill layout at `window_scale=2.5` on smaller displays (`1274*2.5 = 3185×1800`).
- [ ] Physical webcam capture (`--cam 0` / `--cam 2`) with `LiveAuditor` running continuously.

### Known Limitations & Optimization Opportunities
1. **Non-stride synchronous JPEG re-extraction (`src/auditor.py`, `src/main.py`):** Picking a frame not in `meta["frame_map"]` wipes and synchronously re-decodes the video (`~2.5s` on `data.webm`; scales linearly on long videos). Candidate fix: append/extract the picked frame on-demand or run extraction in a background thread.
2. **`LiveAuditor` self-prompting bias (`src/auditor.py`):** In `--cam` mode, `LiveAuditor` prompts `SAM2ImagePredictor` with the tracker's own bbox, so it validates local mask alignment rather than independently catching full-frame drift. Consider periodic downscaled global verification or memory-bank propagation.
3. **Genuine scale changes during `LOST` (`src/measurement.py`):** `_passes_shape_filter(..., full_frame=True)` enforces `[0.45, 1.90]` of `size_stats.area`. If a target moves far closer/farther while `LOST`, full-frame re-lock waits until scale returns inside bounds or auditor issues `CORRECTION`. Consider widening after prolonged `LOST` if appearance score is very high.
4. **Video writer latency (`src/viz.py`, `src/main.py`):** `viz_write` (`5.25–10.03 ms/frame`) is now the largest single cost in the fast loop (bigger than `measure=1.6 ms`). Moving `AnnotatedVideoWriter.write()` to a bounded queue thread or adding `--no-save-video` would boost FPS further on CPU.
5. **Deformable / multi-colored / fast-rotation stress tests:** `data.webm` tests a mostly rigid red apple under occlusion. Add test clips or synthetic tests for deformable cloth, specular/achromatic white objects, rapid scale change, and identical-color distractors crossing directly behind the target.
6. **Code hygiene & edge cases to audit:**
   - Check `src/main.py` modularity (`run_pipeline` is long — consider extracting session state).
   - Check `src/auditor.py` memory usage (RSS) on multi-minute videos and `stop()` cleanup guarantees when killed mid-propagation.
   - Check `src/main.py` `output/track.csv` behavior when looping (currently appends endlessly with wrapping `frame` indices while playing on loop).
   - Verify `tests/` can run cleanly even if called as `pytest` directly (consider `pyproject.toml` or `conftest.py` so `src` import works without `-m`).
   - Next phase readiness: keep `FrameSource` and `TrackRecord` contracts clean for GStreamer, moving camera, and ROS2 `ROBO_ws` 6D pose integration.
