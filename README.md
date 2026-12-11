# PROJECT ATLAS — Autonomous Robotics & Live Vision Challenge

A **3-level, 180-minute engineering assessment** combining industrial robotics simulation (**Levels 1–2**, ATLAS-6R 6-axis robot arm) with an **independent Computer Vision challenge** (**Level 3**, live prompt-driven object segmentation & localization).

---

## Start Here (5 Minutes)

1. **Fork this repo** (click **Fork** at the top right of GitHub) and clone **your fork**:
   ```bash
   git clone https://github.com/<your-username>/project-atlas.git
   cd project-atlas
   ```
2. **Create a branch with your own name BEFORE writing any code:**
   ```bash
   git checkout -b <your-name>
   ```
   *(Example: `git checkout -b aarav-sharma`. Do all your work and submit only from this branch — do **not** push to `main` and do **not** open a Pull Request to the upstream repo.)*
3. **Install & launch the 3D simulator** (for Levels 1–2; requires **Node.js >= 20**, CPU-only, no GPU needed):
   ```bash
   npm install
   npm run diagnostic       # JS 1-move example (or `npm run diagnostic:py` for Python)
   npm run dev              # Opens 3D workcell at http://localhost:5173
   ```
4. **Open your first task:** [`assessment/level-01/TASK.md`](./assessment/level-01/TASK.md).
5. **Write your ATLAS-6R controller in Python or JavaScript inside `candidate/`**, test with `npm run sim -- --scenario baseline --seed 42`, then run `npm run validate -- --level 1` to save your pass result and unlock `assessment/level-02/TASK.md`.
6. **Level 3 (Independent Computer Vision Task):** [`assessment/level-03/TASK.md`](./assessment/level-03/TASK.md) is open immediately with **no local validator** — build your solution inside `candidate/vision/` for live evaluation with an unseen video/frame stream, plain-English prompt, and evaluator-provided API key.

---

## Python & JavaScript — Equal First-Class Support

For **Levels 1–2**, both **Python** and **JavaScript** (as well as C++, Go, Rust, etc.) run against the exact same deterministic simulator and Three.js 3D viewer via [`candidate/atlas.config.json`](./candidate/atlas.config.json):

- **Python (zero extra packages needed for Levels 1–2):** Set `"mode": "command"` in `candidate/atlas.config.json`, edit [`candidate/controller/mission_controller.py`](./candidate/controller/mission_controller.py), and import `AtlasClient` from [`sdk/python/atlas_client.py`](./sdk/python/atlas_client.py).
  - *Windows note:* If `python --version` does not work in your terminal, change `"python ..."` to `"py ..."` in `candidate/atlas.config.json` (and make sure Python 3 is installed).
- **JavaScript (default config):** Keep `"mode": "js-module"` in `candidate/atlas.config.json` and edit [`candidate/controller/missionController.js`](./candidate/controller/missionController.js).
- **Other languages (C++ / Go / Rust / Java):** Set `"mode": "command"` and call `POST ${ATLAS_SIM_URL}/tool` (documented in [`docs/API_AND_ROBOT.md`](./docs/API_AND_ROBOT.md)).

For **Level 3 (Independent CV Task)**, use Python (recommended, e.g., OpenCV/NumPy/ONNX) or any language inside [`candidate/vision/`](./candidate/vision/).

---

## Quick Map — Where Everything Lives

| Folder / File | What It Is |
|---|---|
| **[`assessment/level-01/TASK.md`](./assessment/level-01/TASK.md)** | **Level 1 (open):** Pick-and-place, dynamic 3D obstacles, sensor noise & gripper slip recovery. |
| **[`assessment/level-02/`](./assessment/level-02/)** | **Level 2 (unlocks after Level 1):** Shift Handover Black Box & Efficiency Optimization. |
| **[`assessment/level-03/TASK.md`](./assessment/level-03/TASK.md)** | **Level 3 (open, independent — no validator):** Live prompt-driven object segmentation & localization (CV). |
| **[`candidate/controller/`](./candidate/controller/)** | Write your Levels 1–2 robot controller here (`mission_controller.py` or `missionController.js`). |
| **[`candidate/black-box/`](./candidate/black-box/)** | Write your Level 2 persistent shift handover here. |
| **[`candidate/vision/`](./candidate/vision/)** | Write your independent Level 3 computer vision pipeline here. |
| **[`candidate/notes/`](./candidate/notes/)** | Save your short answers per level (`level-01-answers.md` .. `level-03-answers.md`). |
| **[`docs/API_AND_ROBOT.md`](./docs/API_AND_ROBOT.md)** | Single reference doc with plain-English terms, robot limits, tool API, and multi-language details. |

*(Put all your work inside `candidate/`. Do **not** modify `packages/` — final evaluation runs your `candidate/` code against a separate canonical copy of `packages/`.)*

---

## Commands You Will Actually Use (Levels 1–2)

| Command | What It Does |
|---|---|
| `npm run dev` | Opens the interactive 3D dashboard (`http://localhost:5173`) — works with Python, JS, and other languages |
| `npm run diagnostic` / `npm run diagnostic:py` | Runs a 1-move example in JS or Python |
| `npm run sim -- --scenario baseline --seed 42` | Runs your controller in the terminal (add `--json` for JSON output) |
| `npm run benchmark -- --scenario baseline --runs 5` | Runs repeated seeded tests (supports `--save-baseline` and `--compare-baseline`) |
| `npm run validate -- --level 1` | Validates Level 1, saves pass to `assessment/results.json`, and unlocks Level 2 |
| `npm run validate -- --level 2` | Validates Level 2 (all 6 scenarios + Black Box handover) and saves pass to `assessment/results.json` |

*(Level 3 has no automated `npm run validate` check — run your own verification & FPS benchmark inside `candidate/vision/`.)*

---

## Good to Know Up Front

- **Runtime requirement:** Node.js >= 20 runs the ATLAS-6R simulator engine and 3D viewer even when your controller is written in Python or another language.
- **Code structure:** Keep your code inside `candidate/` clean, simple, and easy to explain. (In JS `js-module` mode, avoid Node-only `fs` imports inside `missionController.js` so it also runs inside the browser dashboard.)
- **Unconventional setups (Levels 1–2):** If you build an unconventional architecture outside the standard validator hook, `--override --reason "<explanation>"` on `npm run validate` logs your reason in `assessment/results.json` for live review.
- **Submitting your work:** After each level, commit `candidate/` and `assessment/results.json` (never commit real `.env` API keys!) and push to **your named branch** (`git push -u origin <your-name>`). When done, submit your fork branch link (`https://github.com/<your-username>/project-atlas/tree/<your-name>`).

---

## Assessment Timeline (180 Minutes Total)

| Stage | Task File | Evaluator | Time |
|---|---|---|---:|
| **Level 1** — Pick-and-Place, Obstacles & Real-World Faults | `assessment/level-01/TASK.md` (open) | `npm run validate -- --level 1` | 60 min |
| **Level 2** — The Black Box & Efficiency Challenge | `assessment/level-02/TASK.md` (unlocks after L1) | `npm run validate -- --level 2` | 55 min |
| **Level 3** — Live Prompt-Driven Object Segmentation & Localization *(Independent)* | `assessment/level-03/TASK.md` (open) | Live demo (API key + unseen video/prompt) | 55 min |
| **Final Demonstration** | Live walkthrough, Level 3 live test & Q&A | Interactive review | 10 min |

*(Other files: [`docs/ENGINEERING_LOG_TEMPLATE.md`](./docs/ENGINEERING_LOG_TEMPLATE.md), [`docs/REFERENCES.md`](./docs/REFERENCES.md), exported robot files in `assets/`.)*

---

## Candidate Engineering Q&A (Levels 1–3)

### Level 1 — Pick-and-Place, Obstacles & Real-World Faults (`assessment/level-01/QUESTIONNAIRE.md`)

1. **Language & Routing Approach:** Which language did you choose, and how does your controller dynamically plan collision-free 3D paths across `baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`, and `obstacle_inner_block`?  
   I chose **JavaScript** (`mode: "js-module"` in `candidate/atlas.config.json`) with `candidate/controller/missionController.js` and `candidate/strategies/pathPlanner.js`, so the same code runs in both the headless CLI/validator and the Three.js 3D browser viewer with zero IPC overhead. `planJointPath` first checks a direct swept joint-space segment (`baseline`), and when blocked builds a deterministic roadmap from corridor heights, base-centered polar sweeps, obstacle-clearance points read dynamically from `env.obstacles`, and a Halton fallback, running **Lazy A\*** + greedy shortcut smoothing.

2. **Physical Limits & Swept Collisions:** Which simulator rule (3D coordinates, swept link/carried-box collision, IK branch selection, grasp range, or safe release height) mattered most when designing your controller?  
   **Swept link and carried-box collision checking** paired with **IK branch compatibility** mattered most. Endpoints that look clear statically can sweep an arm link or the carried `0.07 × 0.07 × 0.08 m` Energy Module through a barrier or column during joint interpolation, so every segment is verified with `checkCollision({ fromJoints, toJoints })` and `solveIK(...).allSolutions` is filtered to branches supporting collision-free descent.

3. **Fault & Uncertainty Recovery:** How did you diagnose and handle `GRIPPER_SLIP_FAULT` and bounded sensor uncertainty in `soak_test_fault`?  
   In `soak_test_fault`, `closeGripper()` injects `GRIPPER_SLIP_FAULT` on attempt #1 (`holdingObjectId === null`, `graspQuality = 0.15`), which `graspWithRecovery` detects via return status and `inspectGripper()`, then calls `openGripper()`, refreshes `getObjectPose('EM-01')`, and retries cleanly up to 5 attempts. Under `±10 mm` XY sensor uncertainty, the controller approaches the measured pose directly without adding XY bias (inside the `32 mm` grasp radius) and compensates the live held-object-to-TCP offset at destination yaw before releasing `5 mm` above resting surface (`0.00 mm` placement error).

4. **Custom Scenario & Verification:** What custom scenario did you add under `candidate/experiments/`, what obstacle layout could still break your solution, and name one detail you verified yourself instead of trusting an AI assistant on faith.  
   I added [`candidate/experiments/custom_chicane_obstacle.json`](./candidate/experiments/custom_chicane_obstacle.json), a dual-obstacle S-chicane combining an inner `0.80 m` cylinder (`[0.36, -0.13, 0.40]`), an angled outer baffle (`[0.54, 0.08, 0.22]`), shifted stations, rotated `EM-01` (`yaw = -0.6`), `±10 mm` sensor noise, and a transient gripper slip fault (`PASS`, `0` collisions). A narrow horizontal tunnel requiring non-vertical wrist tilt or an obstacle directly over a station could still break top-down waypoint generation. I verified directly in `packages/simulation-engine/index.js` and `packages/collision-engine/index.js` that `getObjectPose(id)` returns the true held pose once `obj.held === true` and that platforms are trimmed by `4 mm` for collision checking.

---

### Level 2 — The Black Box & Efficiency Challenge (`assessment/level-02/QUESTIONNAIRE.md`)

1. **Black Box Design:** What format/structure did you choose under `candidate/black-box/` (`handover.json`, `handover.md`, script, DB, etc.), and why?  
   I built a dual-layer persistent Black Box under `candidate/black-box/`: a structured JSON knowledge base (`handover.json`), a concise briefing (`handover.md`), and an ES module API (`store.js` with `saveEntry`, `listEntries`, `queryEntries`, `exportHandover`) that persists to disk in Node.js and works in the Vite 3D dashboard via JSON bundling + `localStorage`. Separating `verifiedFacts` from `outdatedOrContradictedClaims` with explicit citations lets any fresh chat or engineer get the truth immediately without re-reading raw shift logs.

2. **Contradictions Caught:** Name two outdated or false claims you caught in `assessment/level-02/shift-records/` and how you verified the real truth against the codebase/simulator.  
   - **False `speedScale <= 0.80` cap (`02_experiment_speed_cap.json` / `05_shift_beta_contradiction.md`):** Engineer M. Chen tested `1.2` (`SPEED_LIMIT_EXCEEDED`) and guessed `0.80` was the safe ceiling, whereas `packages/robot-model/index.js` (`ROBOT_MODEL.timing.maxSpeedScale = 1.0`) and `packages/simulation-engine/index.js` explicitly allow `[0.05, 1.0]`.  
   - **Misdiagnosed Station A IK failure (`05_shift_beta_contradiction.md`) & obsolete `0.28 m` barrier (`01_shift_alpha_log.md`):** Shift Beta blamed `packages/kinematics/index.js`, which `06_raw_fault_trace.json` (`REC-06`) disproves (`dXY = 9.4 mm` inside `32 mm` `graspRadiusXY`; real cause was `GRIPPER_SLIP_FAULT`), while `MC-412` and `scenarios/public/obstacle_barrier.json` confirm the central barrier was raised from `0.28 m` to `0.42 m`.

3. **Optimization Hypothesis & Result:** What bottleneck did you target from your Level 1 baseline, what change did you make, and what were the exact before/after metrics?  
   Targeting the artificial `0.85`/`0.60` `speedScale` caps, fixed `0.14 m` hover/lift clearances, decoupled lift-then-place planning, and an unused post-release lift, I raised `TRANSIT_SPEED` and `PRECISION_SPEED` to `1.0`, added time-scored `planLiftAndPlace` across dynamic obstacle-clearing corridor heights (`buildHoverOffsets`), allowed direct swept-safe joint pick approach (`safetyMargin = 0.008 m`), and ended cleanly after `openGripper()`. Across all 6 scenarios (12/12 runs passing, `0` collisions), average `simTime` improved **+32.30%** (`6.8418 s` → `4.6317 s`), `totalJointMovement` improved **+8.90%** (`9.2999 rad` → `8.4723 rad`), `endEffectorPathLength` improved **+13.39%** (`1.9595 m` → `1.6971 m`), and `commandCount` dropped **+19.26%** (`9.50` → `7.67`).

4. **Trade-Offs & Continuity:** What safety/clearance trade-off did your optimization introduce, and how well did a fresh AI chat (or reader) understand the robot state using only your Black Box output?  
   Lowering minimum hover/lift clearance (`0.14 m` → `0.065 m`), enabling direct joint-space pick approach (guarded by `8 mm` swept safety margin), and skipping post-release retreat trades vertical standoff margin and end-of-cycle clearance for ~2.2 s faster cycle time—safe in deterministic swept-checked workcells provided no post-mission homing move assumes a prior vertical retreat. Using only `candidate/black-box/handover.md` and `store.js`, a fresh reader immediately sees verified limits, `MC-412`/`REC-06` fault root causes, debunked myths, and active vs. protected files.

---

### Level 3 — Live Prompt-Driven Object Segmentation & Localization (`assessment/level-03/QUESTIONNAIRE.md`)

1. **Hybrid Architecture & Sampling Rate:** How did you decouple slow plain-English VLM/LLM grounding from your fast per-frame segmentation loop, and what sustained FPS / p95 frame latency did you measure?  
   `VisionGrounder` (`candidate/vision/grounder.py`) executes VLM/LLM API calls on a background daemon worker thread via non-blocking `request_async()` / `poll_result()` queues on startup, periodic keyframes (`VISION_KEYFRAME_INTERVAL_S = 2.0 s`), and `REACQUIRING`/`LOST` transitions, so `SegmenterTracker.process_frame()` never blocks on network I/O. Even with a simulated `600 ms` VLM round-trip, per-frame tracking averaged `7.61 ms` (`p95 = 13.90 ms`), and the 199-frame `640×480` CPU benchmark sustained **`128.7 FPS`** (`avg = 7.72 ms`, `p95 = 11.95 ms`), far above the `15 FPS` target.

2. **Mask Image Processing:** What morphological cleaning and geometric calculations (centroid, orientation angle, area, jitter filtering) do you run on the binary segmentation mask, and how did you verify their accuracy?  
   Each frame's LAB + Hue-Saturation likelihood map is cleaned with elliptical morphological opening (`3×3`) to remove isolated speckles and closing (`5×5`) to fill interior holes, followed by `cv2.connectedComponentsWithStats` filtering by minimum area, foreground log-likelihood, and proximity to the velocity-predicted centroid. Directly from the cleaned binary mask, `extract_mask_geometry()` computes `area_px`/`area_pct` and `centroid_px`/`centroid_norm` via `cv2.moments`, `bbox` via `cv2.boundingRect`, `obb_points` via `cv2.minAreaRect`, and principal-axis angle `orientation_deg = 0.5 * atan2(2 * mu11, mu20 - mu02)`—verified on a synthetic `32.5°` rotated shape (`centroid=[310.0, 225.0]` vs. `(310.0, 225.0)`, `area=5371` vs. `5280 px`, `angle=32.846°`).

3. **Failure & Re-Acquisition Handling:** How does your pipeline detect drift or object absence (`LOST`) without hallucinating a mask, and how does it re-acquire cleanly when the object returns?  
   Every candidate component must satisfy an absolute foreground LAB Mahalanobis gate (`d_fg_sq < 14.0`), foreground-vs-background margin (`d_bg_sq - d_fg_sq > 1.2`), frame-to-frame jump limit (`<= max(60 px, 0.25 * diag)`), and area-consistency check (`0.15×–4.5×` EMA area). When the target leaves or is occluded, no component passes, so the pipeline emits an empty mask (`area_px = 0`), transitions `TRACKING → REACQUIRING` (2-frame grace) → `LOST`, triggers asynchronous full-frame/VLM re-grounding, and transitions `LOST → REACQUIRING → TRACKING` on re-entry (verified across frames `35–52` in `sample_clip.mp4`).

4. **Live API Readiness:** How should the evaluator plug in their live API key, plain-English prompt, and unseen video or frame stream right now, and what edge case could still challenge your pipeline?  
   The evaluator sets `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` (OpenAI-compatible or Google Gemini REST auto-detected in `grounder.py`, template in `candidate/vision/.env.example`) and runs `python candidate/vision/runner.py --prompt "<description>" --video <file>` or `--live <camera|dir|url>` with zero code changes. A challenging edge case is a camouflaged object whose color and luminance closely match a textured background (e.g., a matte black cable on a dark mat under rapid motion), where adding lightweight edge/optical-flow or local ONNX mask refinement (e.g., MobileSAM) would further tighten mask boundaries.
