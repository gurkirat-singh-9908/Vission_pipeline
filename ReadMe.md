# Vission_pipeline

> **Core Objective:** Create a **single-input, single-output** self-learning vision pipeline: raw camera frame in -> modular detection/tracking add-on elements -> **6D object pose** out (`x, y, z, roll, pitch, yaw` / quaternion + translation) for downstream robotic arm control (`ROBO_ws`).

---

## Project Objective & Roadmap

1. **Stage 1 — First-Principles Self-Learning 2D/Appearance/Motion Tracker (Current):**
   - **Zero pre-trained class assumptions:** User drags a bounding box on any custom object (rigid, articulated, or deformable like folded cloth) in the live feed.
   - **Self-learning feature extraction:**
     - **Degraded LAB Color + Lighting Compensation (`appearance_shape.py`):** Merges shadow/light shades of the same hue into stable color bins while keeping black/white/maroon separated, plus ±28 LAB `L`-channel shift compensation and 0.55/0.45 degraded-bin + hue-chroma Bayes LUTs.
     - **Partial Shape & Multi-View Bank (`ShapeGuesser`):** Extracts foreground contour (`GrabCut` + `foreground_mask` edge-contrast fallback for reflective/achromatic surfaces), classifies geometry, and performs 80–90% ICP partial contour matching with multi-view/articulated bank admission.
     - **Texture & Structural Matching (`DeformablePatchGrid` + MOSSE + Edge/Gray Templates):** Rotation-invariant LBP + chroma patch grid for deformable/folded targets, 3-channel (log-gray, Sobel edge, color probability) MOSSE correlation filter, and multi-scale Edge+Gray template matching with 3-peak NMS.
     - **Grip-Occlusion Tolerance:** Matches unoccluded top/bottom or left/right sub-halves when a hand grips the object's middle, freezing online template adaptation while gripped or blurry (`best_psr < 4.2`).
     - **Physics & Motion Layer (`physics_motion.py`):** Kalman constant-velocity prediction (`PhysicsTracker`), affine-compensated background motion (`BackgroundMotionFilter`), static-vs-moving distractor suppression (`DistractorBank`), and motion-only inferred `CausalMover` (used strictly as a global search hint, never overrides locked position).
     - **Parallel Recovery & Master ACP (`master_acp.py`, `camera.py`):** 7.5 s background global re-detection thread plus asynchronous `agy acp` web/vision lookup on frozen ROI snapshots (initial lock, 12 s periodic refresh, and 1.85x close-up refresh) to identify object name, rigidity, interaction hint, and approximate physical size.
2. **Stage 2 — Neural Distillation & 6D Pose Estimation (Next):**
   - Once real-world tracking reliability exceeds ~85% across edge cases (`t1`–`t13` recordings), distill the learned first-principles features/weights into a compact trainable neural network and integrate camera intrinsics + `solvePnP` to emit full 6D pose (`x, y, z, roll, pitch, yaw`) for `ROBO_ws` (`location -> ik -> bridge -> arm`).

---

## Repository Layout

| File / Dir | Purpose |
| :--- | :--- |
| `camera.py` | `VisionPipeline` (`process_frame(frame) -> TrackResult \| None`), `/dev/video1` UI, 7.5 s bg re-detect, ACP triggers |
| `detector_model.py` | `CustomObjectModel` (3-ch MOSSE, sub-half grip rescue, multi-scale Edge+Gray global search, ORB fallback) |
| `appearance_shape.py` | Light estimator, `shift_l_channel`, degraded 77-bin LAB + chroma LUTs, `foreground_mask`, `ShapeGuesser`, `DeformablePatchGrid` |
| `physics_motion.py` | `PhysicsTracker` (Kalman), `BackgroundMotionFilter`, `DistractorBank`, `CausalMover` |
| `master_acp.py` | Asynchronous `agy acp` JSON-RPC client for object identification & physical priors |
| `recorder.py` | Sequential `t1`..`tn` 60 s `.mp4` + `.jsonl` telemetry recorder |
| `replay.py` | Offline replay + metrics over `recordings/` (lock %, jumps, off-frame, PSR, box drift) |
| `test_camera.py` | 30 headless unit & regression tests |
| `STATE.md` | Current engineering state, key decisions, and next actions |
| `recordings/` | Recorded real-world test sessions (`t1`..`t13` `.mp4` + `.jsonl` telemetry) |
| `archive/` | Archived earlier prototypes |

---

## Quick Start & Verification

```bash
# Run syntax check + 30 unit/regression tests
python3 -m py_compile *.py && python3 -m unittest -v test_camera.py

# Replay every recorded session offline and print tracking metrics
python3 replay.py            # or: python3 replay.py t8 test_20261213_190937

# Run live camera pipeline (/dev/video1)
python3 camera.py
```

### Latest Verified Baseline
- **Unit tests:** 30/30 passing (`test_camera.py`)
- **CPU speed (640x480):** ~54.7 FPS (`18.30 ms/frame`)
- **Recorded sessions:** `t1`–`t13` in `recordings/` (`t1`–`t9` headless replay verified with `oob=0`; `t10`–`t13` newly recorded for further analysis and Stage 2 tuning).
- **Offline replay:** all 15 sessions replayed frame-by-frame (`replay.py`) as the Stage 1 regression metric; `TrackResult.coasting` marks prediction-only hold frames.
