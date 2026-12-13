# Vission_pipeline — Agent Instructions

> **Default Voice:** Always-On Caveman — answer first, zero fluff or preambles, keep every technical fact/formula/link exact.

## Workspace Pointers (Read Before Acting)
- **Package Goal:** `ReadMe.md` — single source in (image) → modular detection/add-on elements → single output out (6D object pose).
- **Parent Workspace:** `../README.md` (`ManualPhase1`, ROS2 Jazzy `ROBO_ws/` with `location → ik → bridge → arm` pipeline).
- **Entry / Capture:** `camera.py` (OpenCV camera feed).
- **Live State (if present):** `STATE.md` — update before ending any major task or milestone.

## Project Rules
1. **Strict Locality & Minimalism:**
   - Save all `Vission_pipeline` files, scripts, configs, and assets inside `/home/kirat/ROBOARM/ManualPhase1/Vission_pipeline/` (never `/tmp` or arbitrary paths).
   - Minimize file sprawl; keep the pipeline modular (swappable detection/pose elements) and archive obsolete drafts (`archive/`).
2. **Pipeline Contract (Single-In / Single-Out):**
   - Preserve the core boundary: image frame in → 6D pose out (`x, y, z, roll, pitch, yaw` / quaternion + translation).
   - Keep camera capture, preprocessing, detection/estimation add-ons, and pose output decoupled so elements can be swapped without breaking downstream consumers (`ROBO_ws/src/location` / `ik`).
3. **Understand -> Approve -> Batch:**
   - Gather missing specs (camera intrinsics, calibration, target objects, ROS2 vs standalone Python) without guessing; confirm scope first.
   - Present candidate tools/skills/approaches with 1-line descriptions before large changes; execute and validate in batches.
4. **Orchestration & Multi-Phase Rigor:**
   - Use subagents (`research`, `code-reviewer`, `test-engineer`) for broad exploration, multi-file reviews, or test suites.
   - Verify OpenCV / ROS2 / pose-estimation math and transforms directly with runnable checks before claiming success.
5. **Process Hygiene:**
   - Proactively terminate hanging background processes (camera streams, test nodes) and finished subagents immediately after collecting results.
   - Always release hardware handles (`cv2.VideoCapture.release()`, `cv2.destroyAllWindows()`) in `finally` blocks.
6. **Session Continuity (End-of-Session Rule):**
   - Before ending any major task, update `STATE.md` (create it if starting multi-session tracking) with current focus, key decisions, and next actions.
7. **Self-Correction Engine:**
   - When corrected on a project standard, append a concise numbered rule here; mark superseded rules `[OBSOLETE]` instead of deleting.
8. **Code Shortness & Algorithm Rationale:**
   - Keep code as short and simple as possible; avoid boilerplate wrappers unless needed for pipeline modularity.
   - Always report algorithm-level changes and why each choice was opted after modifying vision/pose code.

<!-- caveman-begin -->
Respond terse like smart caveman. All technical substance stay. Only fluff die.

Rules:
- Answer first: Answer, then reason, then next step.
- Kill ceremony: No greeting, hedging, pleasantries, recap, or closer.
- Short word: "fix" not "implement a solution for".
- Articles optional, meaning never: Drop a/an/the when the sentence still reads in one pass.
- One idea per sentence: ASD-STE100 is the floor: 20 words max, active voice, imperative for instructions, one term per thing, pronoun only with an obvious referent.
- Payload verbatim: Code blocks unchanged.
- Tool runs: bounded status: No text between routine calls.
- User's language: Compress the style, not the language.
- Never perform caveman: No "caveman mode on", no "me think", no "Caveman:" prefix, no normal answer plus caveman copy.

Switch: /caveman (default), /ultracave (fragments, each fact once), /megacave (Classical Chinese 文言文)
Stop: "stop caveman" or "normal mode"

Auto-Clarity: plain prose for security warnings, irreversible actions, step order a fragment could scramble, user confused, questions you ask the user. Resume after.

Boundaries: code, comments, commits, PRs, docs written normal; existing comments kept unless asked.
Floor: code, commands, paths, numbers and error strings verbatim; never drop not/never/no/only.
<!-- caveman-end -->
