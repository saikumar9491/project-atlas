# ATLAS-6R Cell 04 — Persistent Engineering Black Box (Shift Handover)

> **Purpose:** Single source of truth distilled from `assessment/level-02/shift-records/` (`01_shift_alpha_log.md` through `07_open_questions.md`) and verified directly against `packages/`. A fresh engineer or AI session can rely on this file without re-reading raw shift logs.

---

## 1. Verified Facts & Physical Limits

1. **Kinematics & Tooling (`packages/robot-model/index.js`, `01_shift_alpha_log.md`)**
   - `d1 = 0.32 m`, `L2 = 0.42 m`, `L3 = 0.38 m` (max wrist reach `0.80 m`), `dTool = 0.14 m`.
   - `EM-01` size is `0.07 × 0.07 × 0.08 m` (center sits `0.04 m` above bottom). Collision checking sweeps every arm link, gripper, and carried module OBB (`packages/collision-engine/index.js`).
2. **Speed & Timing (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`, `REC-02`)**
   - Valid `speedScale` range is **`[0.05, 1.0]`** (`ROBOT_MODEL.timing.maxSpeedScale = 1.0`).
   - Every move command adds **`0.15 s`** fixed dispatch/settle overhead (`moveCommandOverhead`), plus trapezoidal/triangular slowest-joint motion time. Gripper open/close takes `0.35 s`.
3. **IK Branch Continuity (`packages/kinematics/index.js`, `REC-03`)**
   - `solveIK` defaults `seedJoints` to `ROBOT_MODEL.homeJoints` when omitted and sorts valid branches by `jointSpaceDistance(branch, seedJoints)`. Always pass `{ seedJoints: currentJoints }` to avoid ~180° J4/J6 wrist flips.
4. **Workcell Changes (`MC-412` / `04_maintenance_change_order.txt`, `scenarios/public/`)**
   - Central barrier upgraded to **`0.42 m` tall** (`obstacle_barrier.json`, `soak_test_fault.json`).
   - Station B shifted `+40 mm Y` in `soak_test_fault.json` (`[0.46, 0.38, 0.02]`) with bounded sensor noise (`maxPositionError = 0.010 m`, `<= 0.012 m` per `MC-412`).
   - `efficiency_corridor.json` adds a `0.28 m` `lower_baffle` and a `z = 0.68 m` `overhead_duct` (`size [0.20, 0.12, 0.12]`), creating a fast mid-height corridor (`z ~ 0.36–0.54 m`).
5. **Grasp, Release & Fault Diagnosis (`packages/simulation-engine/index.js`, `REC-06`, `06_raw_fault_trace.json`)**
   - `closeGripper()` capture envelope: `graspRadiusXY = 32 mm`, `graspToleranceZ = 28 mm`, downward alignment `cos >= 0.94`.
   - `openGripper()` safe release: `<= 45 mm` above surface (`UNSAFE_DROP_HEIGHT` if higher).
   - Station A attempt #1 failure in soak tests is injected `GRIPPER_SLIP_FAULT` (`graspQuality = 0.15`), **not** an IK bug. `REC-06` shows IK hit `dXY = 9.4 mm` and retrying after `openGripper()` succeeded (`quality = 0.853`).

---

## 2. Outdated, False & Contradicted Claims (Do NOT Repeat)

| Claim in Raw Logs | Status | Real Truth & Citations |
|---|---|---|
| "`baffle_main` is `0.28 m` tall; `z = 0.36 m` clears central barriers." (`01_shift_alpha_log.md`) | **OUTDATED** | `MC-412` upgraded central barrier to **`0.42 m`**, `obstacle_pillar_shifted` has a `0.88 m` column, and `efficiency_corridor` has an overhead duct at `z = 0.68 m`. Route dynamically from `env.obstacles`. |
| "Safe max `speedScale` is `0.80` — never exceed `0.80`." (`REC-02`, `05_shift_beta_contradiction.md`) | **FALSE / CONTRADICTED** | M. Chen tested `1.2` (`SPEED_LIMIT_EXCEEDED`) and guessed `0.80`. Source code (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`) explicitly allows **`[0.05, 1.0]`**. |
| "Station A grasp failure is an IK bug; rewrite `packages/kinematics/index.js`." (`05_shift_beta_contradiction.md`) | **FALSE / MISDIAGNOSED** | `06_raw_fault_trace.json` (`REC-06`) proves IK achieved `dXY = 9.4 mm`; the failure was `GRIPPER_SLIP_FAULT`, resolved by `openGripper()` + retry. Also, `packages/` is protected core. |
| "`GRIPPER_SLIP_FAULT` recovery is not implemented in `missionController.js`." (`MC-412`, `REC-07`) | **OUTDATED** | Now implemented via `graspWithRecovery()` in `candidate/controller/missionController.js` and verified passing on `soak_test_fault`. |

---

## 3. Key Code Files & Next Actions

- **Protected Core (DO NOT EDIT):** `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js`
- **Active Candidate Files:** `candidate/controller/missionController.js`, `candidate/strategies/pathPlanner.js`, `candidate/black-box/store.js`, `candidate/black-box/handover.json`
- **Next Actions for Level 2 Optimization:**
  1. Remove the artificial `0.85` / `0.60` speed ceiling where safe — use `speedScale = 1.0` for collision-free transit and approach/descent moves (since `moveToPose` / `moveJoints` perform exact atomic swept collision checks and bounded noise still requires zero extra XY bias, not slower speed).
  2. Minimize `commandCount` (`0.15 s` overhead per move) and `totalJointMovement` by generating tighter intermediate corridor heights, merging/eliminating unnecessary lift/approach detours when direct or 1-waypoint swept transitions are safe, and selecting minimum-joint-travel IK branches.
  3. Benchmark with `npm run benchmark -- ... --compare-baseline` and validate with `npm run validate -- --level 2`.
