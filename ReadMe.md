# Vission_pipeline

> **Core Objective:** Create a **single-input, single-output** self-learning vision pipeline: raw camera frame in -> modular detection/tracking add-on elements -> **6D object pose** out (`x, y, z, roll, pitch, yaw` / quaternion + translation) for downstream robotic arm control (`ROBO_ws`).

---

## Project Objective & Roadmap

1. **Stage 1 (v6) — Flag-Driven, Relation-Aware & Identity-Verified Tracker (Current):**
   - **Zero pre-trained class assumptions:** User drags a bounding box on any custom object (rigid, articulated, or deformable like folded cloth) in the live feed.
   - **CLI Flags & Buffered Capture (`camera.py`):** Explicit runtime flags (`--no-record` default / `--record`, `--buffer-size 8`, `--fps 30`, `--bg-interval 9.0`, `--bf-interval 15`, `--acp` / `--no-acp`, `--debug` / `--no-debug`) plus threaded `BufferedCapture` (`CAP_PROP_BUFFERSIZE` + ring `deque`).
   - **Primitive Shapes & Object/Room Color Relations (`appearance_shape.py`):**
     - Classifies overall geometry strictly into `{"rectangle", "sphere", "triangle"}` with orthogonal `is_deformable` tracking flag for cloth.
     - Quantizes 10 canonical LAB+luminance colors to extract object `%` composition, pairwise spatial geometry, and background room color regions; projects `(vx, vy)` across `0.15–0.50 s` ("chess lookahead") to abandon an overlapping background color when surviving colors preserve `>= 32%` mass.
   - **Iterative ACP Screenshot `BFMatcher` & Unconditional 9s Detection (`detector_model.py`):**
     - Matches live object crops iteratively (`--bf-interval 15` frames) against frozen ACP web-search screenshot(s) via `BFMatcher` + RANSAC to catch wrong-object drift early.
     - Runs full-frame global verification unconditionally every `9.0 s` (`--bg-interval 9.0`) even while `LOCKED`.
   - **Core Self-Learning Features:** Degraded LAB shadows + lighting shift compensation, `DeformablePatchGrid` LBP+chroma patches, 3-ch MOSSE, unoccluded sub-half grip rescue, Kalman physics trajectory + inferred `CausalMover` search hint, and async `agy acp` lookup (`master_acp.py`).
2. **Stage 2 — Neural Distillation & 6D Pose Estimation (Next):**
   - Once real-world tracking reliability exceeds ~85% across edge cases (`t1`–`t13` recordings), distill the learned first-principles features/weights into a compact trainable neural network and integrate camera intrinsics + `solvePnP` to emit full 6D pose (`x, y, z, roll, pitch, yaw`) for `ROBO_ws` (`location -> ik -> bridge -> arm`).

---

## Repository Layout

| File / Dir | Purpose |
| :--- | :--- |
| `camera.py` | `VisionPipeline` (`process_frame(frame) -> TrackResult \| None`), CLI flags (`VisionConfig`), `BufferedCapture`, `9.0 s` bg re-detect, ACP triggers |
| `detector_model.py` | `CustomObjectModel` (3-ch MOSSE, sub-half grip rescue, multi-scale Edge+Gray search, iterative ACP `BFMatcher`, relation-aware lookahead) |
| `appearance_shape.py` | Light estimator, `shift_l_channel`, degraded 77-bin LAB + chroma LUTs, primitive shapes, `RelationModel`, `ShapeGuesser`, `DeformablePatchGrid` |
| `physics_motion.py` | `PhysicsTracker` (Kalman), `BackgroundMotionFilter`, `DistractorBank`, `CausalMover` |
| `master_acp.py` | Asynchronous `agy acp` JSON-RPC client for object identification & physical priors |
| `recorder.py` | Sequential `t1`..`tn` 60 s `.mp4` + `.jsonl` telemetry recorder |
| `replay.py` | Offline replay + metrics over `recordings/` (lock %, jumps, off-frame, PSR, box drift) |
| `test_camera.py` | 35 headless unit & regression tests |
| `STATE.md` | Current engineering state, key decisions, and next actions |
| `recordings/` | Recorded real-world test sessions (`t1`..`t13` `.mp4` + `.jsonl` telemetry) |
| `archive/` | Archived earlier prototypes |

---

## Quick Start & Verification

```bash
# Run syntax check + 35 unit/regression tests
python3 -m py_compile *.py && python3 -m unittest -v test_camera.py

# Replay every recorded session offline and print tracking metrics
python3 replay.py            # or: python3 replay.py t8 test_20261213_190937

# Run live camera pipeline (/dev/video1, --no-record default, buffer=8, 9s continuous bg detection)
python3 camera.py

# Enable 60s auto-recording + custom buffer via CLI flags
python3 camera.py --record --buffer-size 12 --bg-interval 9.0
```

### Latest Verified Baseline
- **Unit tests:** 35/35 passing (`test_camera.py`)
- **CPU speed (640x480):** ~58.9 FPS (`16.98 ms/frame`)
- **Recorded sessions:** `t1`–`t13` replayed headlessly (`oob=0`, `use_acp=False`, `--bg-interval 9.0`); `TrackResult.coasting` marks prediction-only hold frames.
