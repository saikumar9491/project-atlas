/**
 * PROJECT ATLAS — Dynamic Fault-Resilient Mission Controller (Level 1)
 *
 * Pure ES module (zero Node `fs` imports) that runs identically in headless CLI
 * (`npm run sim`, `npm run benchmark`, `npm run validate`) and the 3D browser viewer.
 *
 * Capabilities:
 *   - Reads workspace, platforms, obstacles, target object, and destination dynamically.
 *   - Plans collision-free 3D joint trajectories using `planJointPath` (Lazy A* + shortcutting).
 *   - Selects compatible IK branches for approach + linear descent.
 *   - Recovers from transient gripper slip faults (`GRIPPER_SLIP_FAULT`) via `openGripper()` + retry.
 *   - Compensates post-grasp TCP-to-object offset so placement stays centered under sensor noise.
 */

import { planJointPath, isLinearMoveSafe, estimateMoveTime } from '../strategies/pathPlanner.js';

const TRANSIT_SPEED = 1.0;
const PRECISION_SPEED = 1.0;
const MAX_GRASP_ATTEMPTS = 5;
const SAFE_RELEASE_CLEARANCE_Z = 0.005; // 5 mm above resting center (<< 45 mm limit)
const MOVE_OVERHEAD = 0.15;

/**
 * Build candidate vertical hover offsets, including obstacle-clearing corridor heights.
 */
function buildHoverOffsets(baseOffsets, targetZ, env) {
  const offsets = [...baseOffsets];
  for (const obs of env.obstacles || []) {
    const oz = obs.position[2];
    const zTop = obs.type === 'cylinder' ? oz + obs.height * 0.5 : oz + obs.size[2] * 0.5;
    const clearDz = Number((zTop + 0.09 - targetZ).toFixed(3));
    if (clearDz >= 0.05 && clearDz <= 0.55 && !offsets.some((v) => Math.abs(v - clearDz) < 0.02)) {
      offsets.push(clearDz);
    }
  }
  return offsets;
}

/**
 * Find the fastest collision-free (qApproach, qTarget, waypoints, dz) plan across hover heights & IK branches.
 */
function planApproachAndTarget(tools, qCurrent, targetPos, yaw, env, hoverOffsets, allowDirect = false) {
  let bestPlan = null;

  // Optional direct joint-space approach when swept path from current pose is clean
  if (allowDirect) {
    const targetPose = { position: [...targetPos], yaw };
    const ikTarget = tools.solveIK(targetPose, { seedJoints: qCurrent });
    if (ikTarget.ok) {
      for (const sol of ikTarget.data.allSolutions.slice(0, 2)) {
        const qTarget = sol.joints;
        const colTarget = tools.checkCollision(qTarget);
        if (!colTarget.ok || colTarget.data.colliding) continue;
        const swept = tools.checkCollision(
          { fromJoints: qCurrent, toJoints: qTarget },
          { safetyMargin: 0.008 }
        );
        if (swept.ok && !swept.data.colliding) {
          const estTime = estimateMoveTime(qCurrent, qTarget, TRANSIT_SPEED) + MOVE_OVERHEAD;
          bestPlan = {
            ok: true,
            direct: true,
            dz: 0,
            qApproach: qTarget,
            qTarget,
            approachPose: targetPose,
            targetPose,
            linearDescent: false,
            waypoints: [qTarget],
            estimatedTime: estTime,
          };
          break;
        }
      }
    }
  }

  const candidateOffsets = buildHoverOffsets(hoverOffsets, targetPos[2], env);
  for (const branchLimit of [1, 2]) {
    for (const dz of candidateOffsets) {
      const approachPose = {
        position: [targetPos[0], targetPos[1], targetPos[2] + dz],
        yaw,
      };
      const ikApproach = tools.solveIK(approachPose, { seedJoints: qCurrent });
      if (!ikApproach.ok) continue;

      const sols =
        branchLimit === 1
          ? ikApproach.data.allSolutions.slice(0, 1)
          : ikApproach.data.allSolutions.slice(1, 2);

      for (const sol of sols) {
        const qApproach = sol.joints;
        const colApproach = tools.checkCollision(qApproach);
        if (!colApproach.ok || colApproach.data.colliding) continue;

        const targetPose = { position: [...targetPos], yaw };
        const ikTarget = tools.solveIK(targetPose, { seedJoints: qApproach });
        if (!ikTarget.ok) continue;

        const qTarget = ikTarget.data.joints;
        const colTarget = tools.checkCollision(qTarget);
        if (!colTarget.ok || colTarget.data.colliding) continue;

        const descentTime = estimateMoveTime(qApproach, qTarget, PRECISION_SPEED) + MOVE_OVERHEAD;
        const transitLB = estimateMoveTime(qCurrent, qApproach, TRANSIT_SPEED) + MOVE_OVERHEAD;
        if (bestPlan && transitLB + descentTime >= bestPlan.estimatedTime) {
          continue;
        }

        const linearSafe = isLinearMoveSafe(tools, qApproach, targetPose);
        const jointSafe =
          !linearSafe &&
          Boolean(tools.checkCollision({ fromJoints: qApproach, toJoints: qTarget }).data?.colliding === false);

        if (!linearSafe && !jointSafe) continue;

        const plan = planJointPath(tools, qCurrent, qApproach, env, {
          speedScale: TRANSIT_SPEED,
          yaw,
        });
        if (!plan.ok) continue;

        const totalEstimatedTime = (plan.estimatedTime ?? 0) + descentTime;

        if (!bestPlan || totalEstimatedTime < bestPlan.estimatedTime) {
          bestPlan = {
            ok: true,
            direct: false,
            dz,
            qApproach,
            qTarget,
            approachPose,
            targetPose,
            linearDescent: linearSafe,
            waypoints: plan.waypoints,
            estimatedTime: totalEstimatedTime,
          };
        }
      }
    }
    if (bestPlan) break;
  }

  return bestPlan || { ok: false, reason: 'Could not find collision-free approach and transit path.' };
}

/**
 * Execute a list of joint waypoints and fail fast on any unexpected motion error.
 */
function executeJointWaypoints(tools, waypoints, speedScale = TRANSIT_SPEED) {
  for (const q of waypoints) {
    const res = tools.moveJoints(q, { speedScale });
    if (!res.ok) return res;
  }
  return { ok: true };
}

/**
 * Jointly choose the fastest collision-free (lift, pre-place transit, place descent) plan.
 */
function planLiftAndPlace(tools, targetPos, pickYaw, destPos, destYaw, estPlaceTcp, env) {
  const curTcp = tools.getEndEffectorPose().data.position;
  const qCur = tools.getJointPositions().data;
  const liftOffsets = buildHoverOffsets([0.065, 0.12], targetPos[2], env);

  let best = null;
  for (const liftDz of liftOffsets) {
    const liftPose = { position: [curTcp[0], curTcp[1], targetPos[2] + liftDz], yaw: pickYaw };
    const linearLift = isLinearMoveSafe(tools, qCur, liftPose);
    const ikLift = tools.solveIK(liftPose, { seedJoints: qCur });
    if (!ikLift.ok) continue;
    const qAfterLift = ikLift.data.joints;
    if (!linearLift) {
      const swept = tools.checkCollision({ fromJoints: qCur, toJoints: qAfterLift });
      if (!swept.ok || swept.data.colliding) continue;
    }

    const liftTime = estimateMoveTime(qCur, qAfterLift, PRECISION_SPEED) + MOVE_OVERHEAD;
    if (best && liftTime + MOVE_OVERHEAD * 2 >= best.totalEstimatedTime) continue;

    const placePlan = planApproachAndTarget(
      tools,
      qAfterLift,
      estPlaceTcp,
      destYaw,
      env,
      [0.065, 0.10, 0.15, 0.28, 0.36],
      false
    );
    if (!placePlan.ok) continue;

    const totalEstimatedTime = liftTime + placePlan.estimatedTime;
    if (!best || totalEstimatedTime < best.totalEstimatedTime) {
      best = {
        ok: true,
        liftPose,
        qAfterLift,
        linearLift,
        placePlan,
        totalEstimatedTime,
      };
    }
  }
  return best || { ok: false, reason: 'Unable to find collision-free lift and place plan.' };
}

/**
 * Grasp target object with automatic recovery from GRIPPER_SLIP_FAULT or minor pose drift.
 */
function graspWithRecovery(tools, targetId) {
  for (let attempt = 1; attempt <= MAX_GRASP_ATTEMPTS; attempt++) {
    const closeRes = tools.closeGripper();
    const grip = tools.inspectGripper().data;

    if (closeRes.ok && grip.holdingObjectId === targetId) {
      return { ok: true, attempt, graspQuality: grip.graspQuality };
    }

    // Documented recovery: open gripper jaws cleanly before retrying
    const openRes = tools.openGripper();
    if (!openRes.ok) return openRes;

    // Refresh object pose reading and adjust TCP if reading changed significantly
    const refreshed = tools.getObjectPose(targetId);
    if (refreshed.ok) {
      const curTcp = tools.getEndEffectorPose().data.position;
      const p = refreshed.data.position;
      const diff = Math.hypot(p[0] - curTcp[0], p[1] - curTcp[1], p[2] - curTcp[2]);
      if (diff > 0.002) {
        const qCur = tools.getJointPositions().data;
        const adjPose = { position: p, yaw: refreshed.data.yaw || 0 };
        if (isLinearMoveSafe(tools, qCur, adjPose)) {
          tools.moveToPose(adjPose, { mode: 'linear', speedScale: PRECISION_SPEED });
        }
      }
    }
  }

  return {
    ok: false,
    code: 'GRASP_FAILED',
    message: `Failed to grasp "${targetId}" after ${MAX_GRASP_ATTEMPTS} attempts.`,
  };
}

/**
 * Main mission entry point invoked by CLI, benchmark, validator, and 3D dashboard.
 */
export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const dest = env.destination;
  const targetId = dest?.targetObjectId || env.objects[0]?.id;

  if (!targetId || !dest) {
    return {
      controller: 'atlas-dynamic-v1',
      ok: false,
      error: 'Missing target object or destination in environment scan.',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 1. Read target object pose dynamically
  const objRes = tools.getObjectPose(targetId);
  if (!objRes.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, error: objRes.message };
  }
  const obj = objRes.data;
  const pickYaw = obj.yaw || 0;
  const qStart = tools.getJointPositions().data;

  // 2. Plan transit from start -> pre-pick -> pick (or direct if swept-safe)
  const pickPlan = planApproachAndTarget(
    tools,
    qStart,
    obj.position,
    pickYaw,
    env,
    [0.065, 0.095, 0.14, 0.22],
    true
  );
  if (!pickPlan.ok) {
    return {
      controller: 'atlas-dynamic-v1',
      ok: false,
      error: `Pick planning failed: ${pickPlan.reason}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // Publish planned Cartesian preview for the 3D dashboard
  const previewPts = [
    tools.getEndEffectorPose().data.position,
    ...pickPlan.waypoints.map((q) => tools.computeFK(q).data.tcp.position),
    ...(pickPlan.direct ? [] : [obj.position]),
  ];
  tools.setPlannedPath(previewPts);

  // 3. Execute approach & descent to object
  const moveToPrePick = executeJointWaypoints(tools, pickPlan.waypoints, TRANSIT_SPEED);
  if (!moveToPrePick.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, error: moveToPrePick.message };
  }

  if (!pickPlan.direct) {
    const descendPick = pickPlan.linearDescent
      ? tools.moveToPose(pickPlan.targetPose, { mode: 'linear', speedScale: PRECISION_SPEED })
      : tools.moveJoints(pickPlan.qTarget, { speedScale: PRECISION_SPEED });
    if (!descendPick.ok) {
      return { controller: 'atlas-dynamic-v1', ok: false, error: descendPick.message };
    }
  }

  // 4. Grasp with slip recovery
  const grasp = graspWithRecovery(tools, targetId);
  if (!grasp.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, error: grasp.message };
  }

  // 5. Jointly plan optimal lift + transit + pre-place above Processing Station B
  const destPos = dest.position;
  const destYaw = dest.yaw ?? 0;

  // Estimate rotated grasp offset to pre-check safe release pose
  const heldNow = tools.getObjectPose(targetId).data;
  const tcpNow = tools.getEndEffectorPose().data.position;
  const vx = heldNow.position[0] - tcpNow[0];
  const vy = heldNow.position[1] - tcpNow[1];
  const vz = heldNow.position[2] - tcpNow[2];
  const dYaw = destYaw - pickYaw;
  const rotOffX = Math.cos(dYaw) * vx - Math.sin(dYaw) * vy;
  const rotOffY = Math.sin(dYaw) * vx + Math.cos(dYaw) * vy;
  const estPlaceTcp = [
    destPos[0] - rotOffX,
    destPos[1] - rotOffY,
    destPos[2] + SAFE_RELEASE_CLEARANCE_Z - vz,
  ];

  const liftAndPlace = planLiftAndPlace(
    tools,
    obj.position,
    pickYaw,
    destPos,
    destYaw,
    estPlaceTcp,
    env
  );
  if (!liftAndPlace.ok) {
    return {
      controller: 'atlas-dynamic-v1',
      ok: false,
      error: `Place planning failed: ${liftAndPlace.reason}`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const { placePlan } = liftAndPlace;
  tools.setPlannedPath([
    ...previewPts,
    liftAndPlace.liftPose.position,
    ...placePlan.waypoints.map((q) => tools.computeFK(q).data.tcp.position),
    destPos,
  ]);

  // Execute optimal lift
  const liftRes = liftAndPlace.linearLift
    ? tools.moveToPose(liftAndPlace.liftPose, { mode: 'linear', speedScale: PRECISION_SPEED })
    : tools.moveJoints(liftAndPlace.qAfterLift, { speedScale: PRECISION_SPEED });
  if (!liftRes.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, error: liftRes.message };
  }

  // 6. Execute transit to pre-place above Processing Station B
  const moveToPrePlace = executeJointWaypoints(tools, placePlan.waypoints, TRANSIT_SPEED);
  if (!moveToPrePlace.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, error: moveToPrePlace.message };
  }

  // 7. Re-measure live held-object-to-TCP offset at destination yaw for pinpoint centering
  const qPrePlace = tools.getJointPositions().data;
  const heldAtDest = tools.getObjectPose(targetId).data;
  const tcpAtDest = tools.getEndEffectorPose().data.position;
  const liveOffX = heldAtDest.position[0] - tcpAtDest[0];
  const liveOffY = heldAtDest.position[1] - tcpAtDest[1];
  const liveOffZ = heldAtDest.position[2] - tcpAtDest[2];
  const exactPlacePose = {
    position: [
      destPos[0] - liveOffX,
      destPos[1] - liveOffY,
      destPos[2] + SAFE_RELEASE_CLEARANCE_Z - liveOffZ,
    ],
    yaw: destYaw,
  };

  let descendPlace;
  if (isLinearMoveSafe(tools, qPrePlace, exactPlacePose)) {
    descendPlace = tools.moveToPose(exactPlacePose, { mode: 'linear', speedScale: PRECISION_SPEED });
  } else {
    descendPlace = placePlan.linearDescent
      ? tools.moveToPose(placePlan.targetPose, { mode: 'linear', speedScale: PRECISION_SPEED })
      : tools.moveJoints(placePlan.qTarget, { speedScale: PRECISION_SPEED });
  }
  if (!descendPlace.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, error: descendPlace.message };
  }

  // 8. Safe release (mission completes cleanly on openGripper)
  const release = tools.openGripper();
  if (!release.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, error: release.message };
  }

  const finalStatus = tools.getMissionStatus().data;
  return {
    controller: 'atlas-dynamic-v1',
    ok: finalStatus.success,
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    graspAttempts: grasp.attempt,
    missionStatus: finalStatus,
  };
}

export default runMission;
