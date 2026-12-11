/**
 * Dynamic 3D Collision-Free Path Planner for ATLAS-6R.
 *
 * Pure ES module (no Node-only `fs` imports) so it runs identically in
 * headless CLI (`npm run sim`, `npm run validate`) and the browser 3D viewer.
 *
 * Strategy:
 *   1. Try direct swept joint-space segment first.
 *   2. If blocked, build a deterministic roadmap from:
 *        - Corridor overhead & polar arcs around the robot base
 *        - Obstacle-clearance waypoints around every obstacle in `env.obstacles`
 *        - Deterministic Halton quasi-random fallback samples if needed
 *   3. Run Lazy A* (verifying swept collisions only on promising edges) to find
 *      a collision-free joint trajectory.
 *   4. Apply greedy shortcut smoothing to remove redundant waypoints and reduce
 *      per-move command overhead.
 */

const JOINT_VELOCITIES = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0];
const JOINT_ACCELS = [5.5, 5.0, 6.0, 8.0, 8.0, 10.0];
const MOVE_OVERHEAD = 0.15;
const SHOULDER_Z = 0.32;
const MAX_WRIST_REACH = 0.79; // Slightly conservative inside 0.80 m reach
const MIN_WRIST_REACH = 0.08;
const D_TOOL = 0.14;

function wrapPi(a) {
  let x = ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  if (x <= -Math.PI) x += 2 * Math.PI;
  return x;
}

/**
 * Estimate joint-space move time using ATLAS-6R trapezoidal velocity limits.
 */
export function estimateMoveTime(qA, qB, speedScale = 1.0) {
  let maxTime = 0;
  for (let i = 0; i < 6; i++) {
    const dq = Math.abs(qB[i] - qA[i]);
    if (dq < 1e-9) continue;
    const vMax = JOINT_VELOCITIES[i] * speedScale;
    const aMax = JOINT_ACCELS[i] * speedScale;
    const dAccel = (vMax * vMax) / aMax;
    const t = dq <= dAccel ? 2 * Math.sqrt(dq / aMax) : dq / vMax + vMax / aMax;
    if (t > maxTime) maxTime = t;
  }
  return maxTime;
}

/**
 * Estimate total execution time (including 0.15 s overhead per move) for a waypoint sequence.
 */
export function estimatePathTime(qStart, waypoints, speedScale = 1.0) {
  let prev = qStart;
  let total = 0;
  for (const q of waypoints) {
    total += estimateMoveTime(prev, q, speedScale) + MOVE_OVERHEAD;
    prev = q;
  }
  return total;
}

export function jointDistance(qA, qB) {
  let s = 0;
  for (let i = 0; i < 6; i++) {
    const d = qA[i] - qB[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

/**
 * Check if a top-down Cartesian TCP position is inside workspace and wrist reach.
 */
function isReachableTopDown(pos, workspace) {
  const [x, y, z] = pos;
  const margin = 0.05;
  if (
    x < workspace.xMin + margin ||
    x > workspace.xMax - margin ||
    y < workspace.yMin + margin ||
    y > workspace.yMax - margin ||
    z < workspace.zMin + 0.04 ||
    z > workspace.zMax - 0.06
  ) {
    return false;
  }
  // For top-down pose, wrist center sits dTool above TCP
  const wcZ = z + D_TOOL;
  const dist = Math.hypot(x, y, wcZ - SHOULDER_Z);
  return dist >= MIN_WRIST_REACH && dist <= MAX_WRIST_REACH;
}

/**
 * Deterministic Halton sequence value in [0, 1) for quasi-random sampling.
 */
function halton(index, base) {
  let result = 0;
  let f = 1 / base;
  let i = index;
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

/**
 * Min-heap priority queue for Lazy A*.
 */
class MinHeap {
  constructor() {
    this.items = [];
  }
  push(item) {
    this.items.push(item);
    let i = this.items.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.items[p].f <= this.items[i].f) break;
      [this.items[p], this.items[i]] = [this.items[i], this.items[p]];
      i = p;
    }
  }
  pop() {
    if (this.items.length === 0) return null;
    const top = this.items[0];
    const last = this.items.pop();
    if (this.items.length > 0) {
      this.items[0] = last;
      let i = 0;
      const n = this.items.length;
      while (true) {
        let best = i;
        const l = 2 * i + 1;
        const r = 2 * i + 2;
        if (l < n && this.items[l].f < this.items[best].f) best = l;
        if (r < n && this.items[r].f < this.items[best].f) best = r;
        if (best === i) break;
        [this.items[i], this.items[best]] = [this.items[best], this.items[i]];
        i = best;
      }
    }
    return top;
  }
  get size() {
    return this.items.length;
  }
}

/**
 * Generate geometrically informed 3D candidate TCP positions around workspace & obstacles.
 */
function generateStructuredPoints(pStart, pGoal, env) {
  const ws = env.workspace;
  const candidates = [];
  const seen = new Set();

  const addPoint = (pt) => {
    if (!isReachableTopDown(pt, ws)) return;
    const key = `${Math.round(pt[0] * 30)}_${Math.round(pt[1] * 30)}_${Math.round(pt[2] * 30)}`;
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push(pt);
  };

  // 1. Direct corridor points at multiple heights (handles low baffles, mid-corridors, and barriers)
  const heights = [0.20, 0.30, 0.38, 0.44, 0.50, 0.56, 0.68, 0.82];
  for (const u of [0.25, 0.5, 0.75]) {
    const x = pStart[0] + (pGoal[0] - pStart[0]) * u;
    const y = pStart[1] + (pGoal[1] - pStart[1]) * u;
    for (const z of heights) {
      addPoint([x, y, z]);
    }
  }

  // 2. Polar sweep arcs around robot base (handles tall pillars & inner blocks)
  const aStart = Math.atan2(pStart[1], pStart[0]);
  const aGoal = Math.atan2(pGoal[1], pGoal[0]);
  const dShort = wrapPi(aGoal - aStart);
  const dLong = dShort >= 0 ? dShort - 2 * Math.PI : dShort + 2 * Math.PI;
  const radii = [0.22, 0.34, 0.48, 0.62];
  const polarZ = [0.24, 0.42, 0.60];

  for (const r of radii) {
    for (const f of [0.0, 0.25, 0.5, 0.75, 1.0]) {
      const a = aStart + dShort * f;
      for (const z of polarZ) {
        addPoint([r * Math.cos(a), r * Math.sin(a), z]);
      }
    }
    // Also sample long-way arc behind the base in case front corridor is blocked
    for (const f of [0.33, 0.67]) {
      const a = aStart + dLong * f;
      for (const z of [0.40, 0.60]) {
        addPoint([r * Math.cos(a), r * Math.sin(a), z]);
      }
    }
  }

  // 3. Points directly around & above every obstacle in the environment
  for (const obs of env.obstacles || []) {
    const [ox, oy, oz] = obs.position;
    const zTop = obs.type === 'cylinder' ? oz + obs.height * 0.5 : oz + obs.size[2] * 0.5;
    const rObs =
      obs.type === 'cylinder'
        ? obs.radius
        : Math.hypot(obs.size[0] * 0.5, obs.size[1] * 0.5);

    // Tighter + wider top-clearance points (EM-01 half-height is 0.04 m)
    addPoint([ox, oy, zTop + 0.08]);
    addPoint([ox, oy, zTop + 0.14]);
    addPoint([ox, oy, zTop + 0.22]);

    for (const rPad of [0.12, 0.20]) {
      const rClear = rObs + rPad;
      for (let k = 0; k < 8; k++) {
        const ang = (k * Math.PI) / 4;
        for (const z of [0.22, 0.38, 0.56]) {
          addPoint([ox + rClear * Math.cos(ang), oy + rClear * Math.sin(ang), z]);
        }
      }
    }
  }

  return candidates;
}

/**
 * Convert candidate 3D TCP points into statically collision-free joint configurations.
 */
function buildNodesFromPoints(tools, points, yaw, qStart, qGoal, safetyMargin, maxBranches = 1) {
  const nodes = [
    { q: [...qStart], tcp: tools.computeFK(qStart).data.tcp.position },
    { q: [...qGoal], tcp: tools.computeFK(qGoal).data.tcp.position },
  ];

  // Include robot home posture as a reliable central hub if collision-free
  const home = tools.getRobotSpec().homeJoints;
  if (!tools.checkCollision(home, { safetyMargin }).data?.colliding) {
    nodes.push({ q: [...home], tcp: tools.computeFK(home).data.tcp.position });
  }

  for (const pt of points) {
    const pose = tools.createTopDownPose(pt, yaw);
    const ik = tools.solveIK(pose, { seedJoints: qStart });
    if (!ik.ok) continue;

    const branches = ik.data.allSolutions.slice(0, maxBranches);
    for (const sol of branches) {
      const col = tools.checkCollision(sol.joints, { safetyMargin });
      if (col.ok && !col.data.colliding) {
        nodes.push({ q: sol.joints, tcp: pt });
      }
    }
  }

  return nodes;
}

/**
 * Run Lazy A* on a node list to find a verified swept-collision-free joint path from node 0 to node 1.
 */
function lazyAStarSearch(tools, nodes, speedScale, safetyMargin) {
  const n = nodes.length;
  const startIdx = 0;
  const goalIdx = 1;

  const edgeCache = new Map();
  const isEdgeSafe = (i, j) => {
    const a = Math.min(i, j);
    const b = Math.max(i, j);
    const key = `${a}_${b}`;
    if (edgeCache.has(key)) return edgeCache.get(key);
    const res = tools.checkCollision(
      { fromJoints: nodes[i].q, toJoints: nodes[j].q },
      { safetyMargin }
    );
    const safe = Boolean(res.ok && !res.data.colliding);
    edgeCache.set(key, safe);
    return safe;
  };

  // Precompute neighbor indices for each node (k nearest in joint space + goal/start)
  const kNeighbors = Math.min(22, n - 1);
  const neighbors = new Array(n);
  for (let i = 0; i < n; i++) {
    const dists = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      dists.push({ j, d: jointDistance(nodes[i].q, nodes[j].q) });
    }
    dists.sort((a, b) => a.d - b.d);
    const list = dists.slice(0, kNeighbors).map((x) => x.j);
    if (i !== goalIdx && !list.includes(goalIdx)) list.push(goalIdx);
    neighbors[i] = list;
  }

  const pq = new MinHeap();
  const bestG = new Float64Array(n).fill(Infinity);
  const closed = new Uint8Array(n);
  const parent = new Int32Array(n).fill(-1);

  bestG[startIdx] = 0;
  pq.push({
    u: startIdx,
    p: -1,
    g: 0,
    f: estimateMoveTime(nodes[startIdx].q, nodes[goalIdx].q, speedScale),
  });

  while (pq.size > 0) {
    const cur = pq.pop();
    const { u, p, g } = cur;
    if (closed[u]) continue;

    // Lazily verify the incoming edge only when this node is popped as most promising
    if (p !== -1) {
      if (!isEdgeSafe(p, u)) {
        continue;
      }
    }

    closed[u] = 1;
    bestG[u] = g;
    parent[u] = p;

    if (u === goalIdx) {
      const pathIndices = [];
      let trace = goalIdx;
      while (trace !== -1) {
        pathIndices.push(trace);
        trace = parent[trace];
      }
      pathIndices.reverse();
      return pathIndices.map((idx) => nodes[idx].q);
    }

    for (const v of neighbors[u]) {
      if (closed[v]) continue;
      const a = Math.min(u, v);
      const b = Math.max(u, v);
      const key = `${a}_${b}`;
      if (edgeCache.has(key) && !edgeCache.get(key)) continue;

      const edgeCost = estimateMoveTime(nodes[u].q, nodes[v].q, speedScale) + MOVE_OVERHEAD;
      const gNew = g + edgeCost;
      if (gNew < bestG[v]) {
        const h = v === goalIdx ? 0 : estimateMoveTime(nodes[v].q, nodes[goalIdx].q, speedScale);
        pq.push({ u: v, p: u, g: gNew, f: gNew + h });
      }
    }
  }

  return null;
}

/**
 * Greedy shortcut smoothing: skips intermediate waypoints when direct swept segment is safe.
 */
function shortcutPath(tools, pathJoints, safetyMargin) {
  if (!pathJoints || pathJoints.length <= 2) return pathJoints;
  const smoothed = [pathJoints[0]];
  let i = 0;
  while (i < pathJoints.length - 1) {
    let jumped = false;
    for (let j = pathJoints.length - 1; j > i + 1; j--) {
      const res = tools.checkCollision(
        { fromJoints: pathJoints[i], toJoints: pathJoints[j] },
        { safetyMargin }
      );
      if (res.ok && !res.data.colliding) {
        smoothed.push(pathJoints[j]);
        i = j;
        jumped = true;
        break;
      }
    }
    if (!jumped) {
      smoothed.push(pathJoints[i + 1]);
      i++;
    }
  }
  return smoothed;
}

/**
 * Plan a verified collision-free sequence of joint waypoints from `qStart` to `qGoal`.
 * Returns array of joint arrays EXCLUDING `qStart` and INCLUDING `qGoal` (or [] if already there).
 */
export function planJointPath(tools, qStart, qGoal, env, options = {}) {
  const speedScale = options.speedScale ?? 1.0;
  const yaw = options.yaw ?? 0;
  const safetyMargin = options.safetyMargin ?? 0.008;

  if (jointDistance(qStart, qGoal) < 1e-4) {
    return { ok: true, waypoints: [], estimatedTime: 0 };
  }

  // Stage 1: Direct swept segment check (zero-detour fast path)
  const direct = tools.checkCollision(
    { fromJoints: qStart, toJoints: qGoal },
    { safetyMargin }
  );
  if (direct.ok && !direct.data.colliding) {
    return {
      ok: true,
      waypoints: [qGoal],
      estimatedTime: estimatePathTime(qStart, [qGoal], speedScale),
    };
  }

  // Also try direct check with 0 margin if only margin failed on tight clearance
  if (safetyMargin > 0) {
    const directTight = tools.checkCollision({ fromJoints: qStart, toJoints: qGoal });
    if (directTight.ok && !directTight.data.colliding) {
      return {
        ok: true,
        waypoints: [qGoal],
        estimatedTime: estimatePathTime(qStart, [qGoal], speedScale),
      };
    }
  }

  const pStart = tools.computeFK(qStart).data.tcp.position;
  const pGoal = tools.computeFK(qGoal).data.tcp.position;

  // Stage 2: Structured obstacle-aware roadmap + Lazy A* (single closest branch first, multi-branch fallback)
  const structuredPts = generateStructuredPoints(pStart, pGoal, env);
  for (const [margin, branches] of [
    [safetyMargin, 1],
    [0, 1],
    [0, 2],
  ]) {
    const nodes = buildNodesFromPoints(tools, structuredPts, yaw, qStart, qGoal, margin, branches);
    const rawPath = lazyAStarSearch(tools, nodes, speedScale, margin);
    if (rawPath) {
      const smoothed = shortcutPath(tools, rawPath, margin);
      const waypoints = smoothed.slice(1);
      return {
        ok: true,
        waypoints,
        estimatedTime: estimatePathTime(qStart, waypoints, speedScale),
      };
    }
  }

  // Stage 3: Deterministic Halton fallback sampling across full reachable workspace
  const ws = env.workspace;
  const haltonPts = [...structuredPts];
  for (let i = 1; i <= 140; i++) {
    const x = ws.xMin + 0.08 + halton(i, 2) * (ws.xMax - ws.xMin - 0.16);
    const y = ws.yMin + 0.08 + halton(i, 3) * (ws.yMax - ws.yMin - 0.16);
    const z = 0.18 + halton(i, 5) * 0.72;
    haltonPts.push([x, y, z]);
  }
  const nodesFallback = buildNodesFromPoints(tools, haltonPts, yaw, qStart, qGoal, 0);
  const fallbackPath = lazyAStarSearch(tools, nodesFallback, speedScale, 0);
  if (fallbackPath) {
    const smoothed = shortcutPath(tools, fallbackPath, 0);
    const waypoints = smoothed.slice(1);
    return {
      ok: true,
      waypoints,
      estimatedTime: estimatePathTime(qStart, waypoints, speedScale),
    };
  }

  return { ok: false, reason: 'No collision-free joint path found between start and goal.' };
}

/**
 * Verify whether a Cartesian linear move from `startJoints` to `targetPose` is
 * kinematically valid and swept-collision-free before executing it.
 */
export function isLinearMoveSafe(tools, startJoints, targetPose) {
  const fkStart = tools.computeFK(startJoints);
  if (!fkStart.ok) return false;
  const pStart = fkStart.data.tcp.position;
  const pEnd = targetPose.position;
  const dist = Math.hypot(pEnd[0] - pStart[0], pEnd[1] - pStart[1], pEnd[2] - pStart[2]);
  const steps = Math.max(2, Math.ceil(dist / 0.015));

  let prevQ = [...startJoints];
  for (let k = 1; k <= steps; k++) {
    const u = k / steps;
    const pInterp = [
      pStart[0] + (pEnd[0] - pStart[0]) * u,
      pStart[1] + (pEnd[1] - pStart[1]) * u,
      pStart[2] + (pEnd[2] - pStart[2]) * u,
    ];
    const ik = tools.solveIK(
      { position: pInterp, yaw: targetPose.yaw ?? 0 },
      { seedJoints: prevQ }
    );
    if (!ik.ok) return false;
    const col = tools.checkCollision({ fromJoints: prevQ, toJoints: ik.data.joints });
    if (!col.ok || col.data.colliding) return false;
    prevQ = ik.data.joints;
  }
  return true;
}
