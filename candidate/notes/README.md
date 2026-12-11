# Candidate Engineering Notes

After completing each level, save brief answers to `assessment/level-0X/QUESTIONNAIRE.md` here as:
- `level-01-answers.md` (Pick-and-Place, Obstacles & Real-World Faults)
- `level-02-answers.md` (The Black Box & Efficiency Challenge)
- `level-03-answers.md` (Independent Level 3 — Live Prompt-Driven Object Segmentation & Localization)

Commit these alongside `candidate/` and `assessment/results.json` on your named branch.

---

## Completed Questionnaire Answers

- **Level 1 Answers:** [`level-01-answers.md`](./level-01-answers.md)
- **Level 2 Answers:** [`level-02-answers.md`](./level-02-answers.md)
- **Level 3 Answers:** [`level-03-answers.md`](./level-03-answers.md)

### Level 1 Summary Q&A
1. **Language & Routing Approach:** JavaScript (`js-module`) with `planJointPath` (direct swept check, dynamic obstacle-aware + polar roadmap, Lazy A*, greedy shortcutting, Halton fallback).
2. **Physical Limits & Swept Collisions:** Swept link + carried `0.07 × 0.07 × 0.08 m` module OBB collision checking paired with IK branch compatibility (`solveIK(...).allSolutions`).
3. **Fault & Uncertainty Recovery:** `graspWithRecovery` detects `GRIPPER_SLIP_FAULT` (`openGripper()` + `getObjectPose` refresh + retry up to 5 attempts) and post-grasp held-object-to-TCP offset compensation keeps placement error at `0.00 mm` under `±10 mm` XY sensor noise.
4. **Custom Scenario & Verification:** `candidate/experiments/custom_chicane_obstacle.json` (inner `0.80 m` cylinder + angled baffle + shifted stations + rotated module + noise + slip fault); verified `getObjectPose(id)` held-state behavior and `4 mm` platform trim directly in `packages/`.

### Level 2 Summary Q&A
1. **Black Box Design:** Dual-layer persistent store (`candidate/black-box/handover.json`, `handover.md`, and `store.js`) separating `verifiedFacts` from `outdatedOrContradictedClaims` with citations.
2. **Contradictions Caught:** Debunked the false `speedScale <= 0.80` cap (source allows `[0.05, 1.0]`), the misdiagnosed Station A IK rewrite blame (`06_raw_fault_trace.json` confirms `GRIPPER_SLIP_FAULT` at `dXY = 9.4 mm`), and the obsolete `0.28 m` barrier height (`MC-412` raised it to `0.42 m`).
3. **Optimization Hypothesis & Result:** Raised `speedScale` to `1.0`, added time-scored `planLiftAndPlace` across dynamic obstacle-clearing corridor heights, enabled direct swept-safe pick approach (`8 mm` margin), and removed unused post-release lift — improving `avgTime` **+32.30%** (`6.8418 s` → `4.6317 s`), `avgJoint` **+8.90%**, `avgPath` **+13.39%**, and `avgCmds` **+19.26%** (`12/12` pass, `0` collisions).
4. **Trade-Offs & Continuity:** Trades vertical standoff clearance (`0.14 m` → `0.065 m`) and post-release retreat for cycle-time reduction while keeping `100%` swept-collision safety; a fresh session gets all verified limits, debunked myths, and file ownership from `candidate/black-box/` alone.

### Level 3 Summary Q&A
1. **Hybrid Architecture & Sampling Rate:** `VisionGrounder` (`candidate/vision/grounder.py`) runs OpenAI/Gemini VLM calls asynchronously on a background thread (`request_async()` / `poll_result()`), keeping `SegmenterTracker.process_frame()` non-blocking (`avg = 7.61 ms`, `p95 = 13.90 ms` under `600 ms` simulated VLM latency; **`128.7 FPS`** sustained on 199 `640×480` CPU frames).
2. **Mask Image Processing:** Elliptical morphological open (`3×3`) + close (`5×5`), connected-component filtering, and `extract_mask_geometry()` (`cv2.moments`, `cv2.boundingRect`, `cv2.minAreaRect`, principal-axis `orientation_deg`) verified on a `32.5°` rotated shape (`centroid=[310.0, 225.0]`, `area=5371 px`, `angle=32.846°`).
3. **Failure & Re-Acquisition Handling:** Absolute LAB foreground gate (`d_fg_sq < 14.0`), FG/BG margin (`> 1.2`), jump & area-consistency guards prevent hallucinated masks (`area_px = 0` on `LOST`) and cleanly recover `LOST → REACQUIRING → TRACKING` on re-entry.
4. **Live API Readiness:** Export `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL` (see `candidate/vision/.env.example`) and run `python candidate/vision/runner.py --prompt "..." --video <file>` or `--live <camera|dir|url>` with zero code edits.
