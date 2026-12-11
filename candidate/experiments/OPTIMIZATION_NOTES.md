# Level 2 Optimization Notes (`ATLAS-6R`)

## 1. Saved Level 1 Baseline (`candidate/experiments/baseline_metrics.json`)

Captured via `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline`:

| Scenario | Pass | `simTime` (s) | `totalJointMovement` (rad) | `endEffectorPathLength` (m) | `commandCount` | Collisions |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 2/2 | 6.0572 | 7.5252 | 1.8342 | 8 | 0 |
| `obstacle_barrier` | 2/2 | 6.6705 | 9.5386 | 2.0137 | 9 | 0 |
| `obstacle_pillar_shifted` | 2/2 | 6.6578 | 11.3399 | 1.8725 | 9 | 0 |
| `obstacle_inner_block` | 2/2 | 7.0945 | 8.5056 | 1.9520 | 10 | 0 |
| `efficiency_corridor` | 2/2 | 7.0281 | 8.8915 | 1.9240 | 10 | 0 |
| `soak_test_fault` | 2/2 | 7.5427 | 9.9986 | 2.1608 | 11 | 0 |
| **Aggregate Average** | **12/12** | **6.8418** | **9.2999** | **1.9595** | **9.50** | **0** |

---

## 2. Diagnosed Bottlenecks & Hypotheses

1. **False `speedScale` ceiling (`0.85` transit / `0.60` precision):**
   - *Diagnosis:* `REC-02` / Shift Beta assumed `0.80` was the hard engine ceiling, whereas `packages/robot-model/index.js` (`ROBOT_MODEL.timing.maxSpeedScale = 1.0`) and `packages/simulation-engine/index.js` permit `[0.05, 1.0]`. Because every move runs deterministic analytical IK and atomic swept collision checking, raising `TRANSIT_SPEED` and `PRECISION_SPEED` to `1.0` cuts motion time without adding XY error or collision risk.
2. **Suboptimal fixed `dz = 0.14 m` hover / lift selection & unnecessary post-release lift:**
   - *Diagnosis:* `planApproachAndTarget` stopped at the first valid `dz = 0.14 m` regardless of obstacle geometry, forcing extra vertical travel on `baseline` and a 2-hop outer swing on `obstacle_inner_block`, while `executeVerticalLift` ran an unused post-release lift after `openGripper()` (`+0.15 s` overhead + lift duration).
   - *Hypothesis:* Allowing direct swept joint-space approach (`allowDirect = true` with `0.008 m` safety margin) when safe, jointly scoring `(lift, prePlace, placeDescent)` across obstacle-clearing corridor heights (`buildHoverOffsets`) by estimated total time, and completing immediately after safe `openGripper()` release will cut both `simTime` and `commandCount`.

---

## 3. After-Optimization Metrics (`--compare-baseline`)

| Scenario | Pass | `simTime` (s) | `totalJointMovement` (rad) | `endEffectorPathLength` (m) | `commandCount` | Collisions |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 2/2 | 3.8185 | 6.3968 | 1.5253 | 6 | 0 |
| `obstacle_barrier` | 2/2 | 4.3506 | 8.8762 | 1.7526 | 7 | 0 |
| `obstacle_pillar_shifted` | 2/2 | 4.8428 | 10.3894 | 1.5884 | 8 | 0 |
| `obstacle_inner_block` | 2/2 | 4.5108 | 8.0225 | 1.9107 | 7 | 0 |
| `efficiency_corridor` | 2/2 | 5.1718 | 7.7732 | 1.5943 | 9 | 0 |
| `soak_test_fault` | 2/2 | 5.0959 | 9.3757 | 1.8115 | 9 | 0 |
| **Aggregate Average** | **12/12** | **4.6317** | **8.4723** | **1.6971** | **7.67** | **0** |
| **Improvement vs Baseline** | **100%** | **+32.30%** | **+8.90%** | **+13.39%** | **+19.26%** | **0** |

---

## 4. Trade-Offs Accepted

- **Tighter approach clearance & joint-space direct approach:** Lowering preferred hover/lift clearances from `0.14 m` to `0.065 m` and permitting direct joint-space pick approach (guarded by `safetyMargin = 0.008 m` swept checking) trades vertical standoff margin for faster cycle time, relying on the simulator's exact swept OBB/capsule collision checker and `±10 mm` bounded noise staying well inside the `32 mm` grasp envelope.
- **No post-release vertical retreat:** Ending the mission right after `openGripper()` saves one move command (`~0.6 s`) per cycle while keeping all placement criteria satisfied (`dXY = 0.00 mm`, `drop = 5.0 mm`), though a multi-cycle workcell would add a short clearance lift before homing.
