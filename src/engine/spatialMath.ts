import {
  BoundingBox3D,
  ClearanceReport,
  FEATURE_NAMES,
  FrameFeatureRow,
  PlaneFitResult,
  Pose6DoF,
  QuatXYZW,
  Ray3D,
  SpatialDriftReport,
  SpatialFrame,
  TelemetryFeatureMap,
  Vec3,
} from './types';

const QUAT_NORM_EPS = 1e-12;
const COV_RIDGE_EPS = 1e-9;
const NORM_EPS = 1e-12;
const EIG_TIE_EPS = 1e-12;

export function isFiniteVec3(v: Vec3): boolean {
  return (
    v.length === 3 &&
    Number.isFinite(v[0]) &&
    Number.isFinite(v[1]) &&
    Number.isFinite(v[2])
  );
}

export function vec3Distance(a: Vec3, b: Vec3): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function normalizeVec3(v: Vec3): Vec3 {
  const len = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (!Number.isFinite(len) || len < NORM_EPS) {
    return [0, 0, 1];
  }
  return [v[0] / len, v[1] / len, v[2] / len];
}

export function validatePose6DoF(pose: Pose6DoF): void {
  if (!isFiniteVec3(pose.positionM)) {
    throw new Error(`positionM must contain 3 finite numbers`);
  }
  const q = pose.quaternionXYZW;
  if (
    q.length !== 4 ||
    !Number.isFinite(q[0]) ||
    !Number.isFinite(q[1]) ||
    !Number.isFinite(q[2]) ||
    !Number.isFinite(q[3])
  ) {
    throw new Error(`quaternionXYZW must contain 4 finite numbers`);
  }
  const norm = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (norm < QUAT_NORM_EPS) {
    throw new Error(`quaternionXYZW norm is near zero (${norm.toExponential(3)}); invalid orientation`);
  }
}

export function normalizeQuaternion(q: QuatXYZW): QuatXYZW {
  const norm = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!Number.isFinite(norm) || norm < QUAT_NORM_EPS) {
    throw new Error('Cannot normalize zero-norm or non-finite quaternion');
  }
  let qx = q[0] / norm;
  let qy = q[1] / norm;
  let qz = q[2] / norm;
  let qw = q[3] / norm;
  if (qw < 0) {
    qx = -qx;
    qy = -qy;
    qz = -qz;
    qw = -qw;
  }
  return [qx, qy, qz, qw];
}

export function eulerXYZToQuaternion(
  rollRad: number,
  pitchRad: number,
  yawRad: number,
): QuatXYZW {
  const cr = Math.cos(rollRad * 0.5);
  const sr = Math.sin(rollRad * 0.5);
  const cp = Math.cos(pitchRad * 0.5);
  const sp = Math.sin(pitchRad * 0.5);
  const cy = Math.cos(yawRad * 0.5);
  const sy = Math.sin(yawRad * 0.5);

  const qx = sr * cp * cy - cr * sp * sy;
  const qy = cr * sp * cy + sr * cp * sy;
  const qz = cr * cp * sy - sr * sp * cy;
  const qw = cr * cp * cy + sr * sp * sy;
  return normalizeQuaternion([qx, qy, qz, qw]);
}

export function quaternionToRotationMatrix(q: QuatXYZW): readonly [Vec3, Vec3, Vec3] {
  const [qx, qy, qz, qw] = normalizeQuaternion(q);
  return [
    [
      1 - 2 * (qy * qy + qz * qz),
      2 * (qx * qy - qz * qw),
      2 * (qx * qz + qy * qw),
    ],
    [
      2 * (qx * qy + qz * qw),
      1 - 2 * (qx * qx + qz * qz),
      2 * (qy * qz - qx * qw),
    ],
    [
      2 * (qx * qz - qy * qw),
      2 * (qy * qz + qx * qw),
      1 - 2 * (qx * qx + qy * qy),
    ],
  ];
}

export function quaternionAngleDeg(a: QuatXYZW, b: QuatXYZW): number {
  const ua = normalizeQuaternion(a);
  const ub = normalizeQuaternion(b);
  const dot = Math.abs(
    ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2] + ua[3] * ub[3],
  );
  const clamped = Math.min(1, Math.max(0, dot));
  return (2 * Math.acos(clamped) * 180) / Math.PI;
}

export function filterFinitePoints(pointsM: ReadonlyArray<Vec3>): Vec3[] {
  const out: Vec3[] = [];
  for (let i = 0; i < pointsM.length; i++) {
    const p = pointsM[i];
    if (isFiniteVec3(p)) {
      out.push([p[0], p[1], p[2]]);
    }
  }
  return out;
}

export function transformPointsToWorld(
  localPointsM: ReadonlyArray<Vec3>,
  pose: Pose6DoF,
): Vec3[] {
  validatePose6DoF(pose);
  const finite = filterFinitePoints(localPointsM);
  if (finite.length === 0) {
    return [];
  }
  const r = quaternionToRotationMatrix(pose.quaternionXYZW);
  const [tx, ty, tz] = pose.positionM;
  return finite.map(([x, y, z]) => [
    r[0][0] * x + r[0][1] * y + r[0][2] * z + tx,
    r[1][0] * x + r[1][1] * y + r[1][2] * z + ty,
    r[2][0] * x + r[2][1] * y + r[2][2] * z + tz,
  ]);
}

export function voxelDownsampleDeterministic(
  pointsM: ReadonlyArray<Vec3>,
  voxelSizeM: number,
): Vec3[] {
  if (!Number.isFinite(voxelSizeM) || voxelSizeM <= 0) {
    throw new Error(`voxelSizeM must be finite and > 0, got ${voxelSizeM}`);
  }
  const finite = filterFinitePoints(pointsM);
  if (finite.length === 0) {
    return [];
  }

  interface Bucket {
    vx: number;
    vy: number;
    vz: number;
    sx: number;
    sy: number;
    sz: number;
    count: number;
  }

  const buckets = new Map<string, Bucket>();
  for (let i = 0; i < finite.length; i++) {
    const [x, y, z] = finite[i];
    const vx = Math.floor(x / voxelSizeM);
    const vy = Math.floor(y / voxelSizeM);
    const vz = Math.floor(z / voxelSizeM);
    const key = `${vx},${vy},${vz}`;
    const existing = buckets.get(key);
    if (existing) {
      existing.sx += x;
      existing.sy += y;
      existing.sz += z;
      existing.count += 1;
    } else {
      buckets.set(key, { vx, vy, vz, sx: x, sy: y, sz: z, count: 1 });
    }
  }

  const sorted = Array.from(buckets.values()).sort((a, b) => {
    if (a.vx !== b.vx) return a.vx - b.vx;
    if (a.vy !== b.vy) return a.vy - b.vy;
    return a.vz - b.vz;
  });

  return sorted.map((b) => [b.sx / b.count, b.sy / b.count, b.sz / b.count]);
}

/**
 * Exact Jacobi eigensolver for a 3x3 real symmetric matrix.
 * Returns eigenvalues sorted ascending and their corresponding unit eigenvectors.
 */
export function solveSymmetric3x3Eigen(
  matrix: readonly [Vec3, Vec3, Vec3],
): { eigenvalues: Vec3; eigenvectors: readonly [Vec3, Vec3, Vec3] } {
  const a: number[][] = [
    [matrix[0][0], matrix[0][1], matrix[0][2]],
    [matrix[1][0], matrix[1][1], matrix[1][2]],
    [matrix[2][0], matrix[2][1], matrix[2][2]],
  ];
  const v: number[][] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  const maxSweeps = 50;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let p = 0;
    let q = 1;
    let maxOff = Math.abs(a[0][1]);
    if (Math.abs(a[0][2]) > maxOff) {
      p = 0;
      q = 2;
      maxOff = Math.abs(a[0][2]);
    }
    if (Math.abs(a[1][2]) > maxOff) {
      p = 1;
      q = 2;
      maxOff = Math.abs(a[1][2]);
    }
    if (maxOff < 1e-15) {
      break;
    }

    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0;
    a[q][p] = 0;

    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = a[r][p];
        const arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
      }
    }

    for (let r = 0; r < 3; r++) {
      const vrp = v[r][p];
      const vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }

  const pairs = [0, 1, 2].map((col) => ({
    val: a[col][col],
    vec: normalizeVec3([v[0][col], v[1][col], v[2][col]]),
  }));
  pairs.sort((x, y) => x.val - y.val);

  return {
    eigenvalues: [pairs[0].val, pairs[1].val, pairs[2].val],
    eigenvectors: [pairs[0].vec, pairs[1].vec, pairs[2].vec],
  };
}

export function fitRegularizedPlane(
  pointsM: ReadonlyArray<Vec3>,
  ridgeEps: number = COV_RIDGE_EPS,
): PlaneFitResult {
  if (!Number.isFinite(ridgeEps) || ridgeEps <= 0) {
    throw new Error(`ridgeEps must be finite and > 0, got ${ridgeEps}`);
  }
  const finite = filterFinitePoints(pointsM);
  const n = finite.length;
  if (n === 0) {
    return {
      centroidM: [0, 0, 0],
      normalUnit: [0, 0, 1],
      planarityRmseM: 0,
      maxDeviationM: 0,
      curvatureRatio: 0,
      degenerateRank: true,
    };
  }

  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < n; i++) {
    cx += finite[i][0];
    cy += finite[i][1];
    cz += finite[i][2];
  }
  cx /= n;
  cy /= n;
  cz /= n;

  if (n < 3) {
    return {
      centroidM: [cx, cy, cz],
      normalUnit: [0, 0, 1],
      planarityRmseM: 0,
      maxDeviationM: 0,
      curvatureRatio: 0,
      degenerateRank: true,
    };
  }

  let sxx = 0;
  let sxy = 0;
  let sxz = 0;
  let syy = 0;
  let syz = 0;
  let szz = 0;
  for (let i = 0; i < n; i++) {
    const dx = finite[i][0] - cx;
    const dy = finite[i][1] - cy;
    const dz = finite[i][2] - cz;
    sxx += dx * dx;
    sxy += dx * dy;
    sxz += dx * dz;
    syy += dy * dy;
    syz += dy * dz;
    szz += dz * dz;
  }

  const covReg: [Vec3, Vec3, Vec3] = [
    [sxx / n + ridgeEps, sxy / n, sxz / n],
    [sxy / n, syy / n + ridgeEps, syz / n],
    [sxz / n, syz / n, szz / n + ridgeEps],
  ];

  const { eigenvalues, eigenvectors } = solveSymmetric3x3Eigen(covReg);
  const e0 = Math.max(eigenvalues[0], ridgeEps);
  const e1 = Math.max(eigenvalues[1], ridgeEps);
  const e2 = Math.max(eigenvalues[2], ridgeEps);

  // Guard rank-1 (collinear) and rank-0 (constant) clouds where smallest eigenvalues tie
  const isTie = e1 - e0 < EIG_TIE_EPS;
  let normal: Vec3 = isTie ? [0, 0, 1] : normalizeVec3(eigenvectors[0]);
  if (normal[2] < 0) {
    normal = [-normal[0], -normal[1], -normal[2]];
  }

  let sumSq = 0;
  let maxDev = 0;
  for (let i = 0; i < n; i++) {
    const dx = finite[i][0] - cx;
    const dy = finite[i][1] - cy;
    const dz = finite[i][2] - cz;
    const signed = dx * normal[0] + dy * normal[1] + dz * normal[2];
    sumSq += signed * signed;
    const absD = Math.abs(signed);
    if (absD > maxDev) {
      maxDev = absD;
    }
  }

  const planarityRmseM = Math.sqrt(sumSq / n);
  const rawMin = Math.max(0, e0 - ridgeEps);
  const rawSum = Math.max(ridgeEps, e0 + e1 + e2 - 3 * ridgeEps);
  const curvatureRatio = Math.min(1 / 3, Math.max(0, rawMin / rawSum));

  return {
    centroidM: [cx, cy, cz],
    normalUnit: normal,
    planarityRmseM,
    maxDeviationM: maxDev,
    curvatureRatio,
    degenerateRank: isTie,
  };
}

export function computeSpatialDrift(
  nominalPose: Pose6DoF,
  measuredPose: Pose6DoF,
  warnPosMm = 4.0,
  criticalPosMm = 8.0,
  warnAngleDeg = 1.5,
  criticalAngleDeg = 3.0,
): SpatialDriftReport {
  validatePose6DoF(nominalPose);
  validatePose6DoF(measuredPose);

  const dx = measuredPose.positionM[0] - nominalPose.positionM[0];
  const dy = measuredPose.positionM[1] - nominalPose.positionM[1];
  const dz = measuredPose.positionM[2] - nominalPose.positionM[2];
  const positionDriftMm = Math.sqrt(dx * dx + dy * dy + dz * dz) * 1000;
  const angularDriftDeg = quaternionAngleDeg(
    nominalPose.quaternionXYZW,
    measuredPose.quaternionXYZW,
  );

  let status: SpatialDriftReport['status'] = 'NOMINAL';
  if (positionDriftMm >= criticalPosMm || angularDriftDeg >= criticalAngleDeg) {
    status = 'DRIFT_CRITICAL';
  } else if (positionDriftMm >= warnPosMm || angularDriftDeg >= warnAngleDeg) {
    status = 'DRIFT_WARN';
  }

  return {
    positionDeltaM: [dx, dy, dz],
    positionDriftMm,
    angularDriftDeg,
    status,
  };
}

export function computeComponentClearance(
  anchorPointM: Vec3,
  targetComponentId: string,
  targetBox: BoundingBox3D,
  requiredMinMm: number,
): ClearanceReport {
  if (!isFiniteVec3(anchorPointM)) {
    throw new Error('anchorPointM must contain 3 finite coordinates');
  }
  if (!Number.isFinite(requiredMinMm) || requiredMinMm < 0) {
    throw new Error(`requiredMinMm must be finite and >= 0, got ${requiredMinMm}`);
  }

  const cx = Math.min(targetBox.max[0], Math.max(targetBox.min[0], anchorPointM[0]));
  const cy = Math.min(targetBox.max[1], Math.max(targetBox.min[1], anchorPointM[1]));
  const cz = Math.min(targetBox.max[2], Math.max(targetBox.min[2], anchorPointM[2]));

  const inside =
    anchorPointM[0] >= targetBox.min[0] &&
    anchorPointM[0] <= targetBox.max[0] &&
    anchorPointM[1] >= targetBox.min[1] &&
    anchorPointM[1] <= targetBox.max[1] &&
    anchorPointM[2] >= targetBox.min[2] &&
    anchorPointM[2] <= targetBox.max[2];

  let clearanceMm: number;
  if (inside) {
    const distToFaces = Math.min(
      anchorPointM[0] - targetBox.min[0],
      targetBox.max[0] - anchorPointM[0],
      anchorPointM[1] - targetBox.min[1],
      targetBox.max[1] - anchorPointM[1],
      anchorPointM[2] - targetBox.min[2],
      targetBox.max[2] - anchorPointM[2],
    );
    clearanceMm = -distToFaces * 1000;
  } else {
    clearanceMm = vec3Distance(anchorPointM, [cx, cy, cz]) * 1000;
  }

  const marginMm = clearanceMm - requiredMinMm;
  return {
    targetComponentId,
    closestPointM: [cx, cy, cz],
    clearanceMm,
    requiredMinMm,
    marginMm,
    breached: clearanceMm < requiredMinMm,
  };
}

export function rayIntersectsBox(
  ray: Ray3D,
  box: BoundingBox3D,
): { hit: boolean; distanceM: number; hitPointM: Vec3 | null } {
  const dir = normalizeVec3(ray.direction);
  let tMin = -Infinity;
  let tMax = Infinity;

  for (let axis = 0; axis < 3; axis++) {
    const originAxis = ray.origin[axis];
    const dirAxis = dir[axis];
    const minAxis = box.min[axis];
    const maxAxis = box.max[axis];

    if (Math.abs(dirAxis) < 1e-12) {
      if (originAxis < minAxis || originAxis > maxAxis) {
        return { hit: false, distanceM: Infinity, hitPointM: null };
      }
    } else {
      let t1 = (minAxis - originAxis) / dirAxis;
      let t2 = (maxAxis - originAxis) / dirAxis;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      tMin = Math.max(tMin, t1);
      tMax = Math.min(tMax, t2);
      if (tMin > tMax) {
        return { hit: false, distanceM: Infinity, hitPointM: null };
      }
    }
  }

  const hitT = tMin >= 0 ? tMin : tMax;
  if (hitT < 0) {
    return { hit: false, distanceM: Infinity, hitPointM: null };
  }

  return {
    hit: true,
    distanceM: hitT,
    hitPointM: [
      ray.origin[0] + dir[0] * hitT,
      ray.origin[1] + dir[1] * hitT,
      ray.origin[2] + dir[2] * hitT,
    ],
  };
}

export function rayIntersectsSphere(
  ray: Ray3D,
  centerM: Vec3,
  radiusM: number,
): { hit: boolean; distanceM: number; hitPointM: Vec3 | null } {
  if (!Number.isFinite(radiusM) || radiusM <= 0) {
    return { hit: false, distanceM: Infinity, hitPointM: null };
  }
  const dir = normalizeVec3(ray.direction);
  const ocx = ray.origin[0] - centerM[0];
  const ocy = ray.origin[1] - centerM[1];
  const ocz = ray.origin[2] - centerM[2];

  const b = ocx * dir[0] + ocy * dir[1] + ocz * dir[2];
  const c = ocx * ocx + ocy * ocy + ocz * ocz - radiusM * radiusM;
  const disc = b * b - c;
  if (disc < 0) {
    return { hit: false, distanceM: Infinity, hitPointM: null };
  }

  const sqrtDisc = Math.sqrt(disc);
  let t = -b - sqrtDisc;
  if (t < 0) {
    t = -b + sqrtDisc;
  }
  if (t < 0) {
    return { hit: false, distanceM: Infinity, hitPointM: null };
  }

  return {
    hit: true,
    distanceM: t,
    hitPointM: [
      ray.origin[0] + dir[0] * t,
      ray.origin[1] + dir[1] * t,
      ray.origin[2] + dir[2] * t,
    ],
  };
}

export function validateFrameCollection(frames: ReadonlyArray<SpatialFrame>): void {
  if (frames.length === 0) {
    throw new Error('frames collection must not be empty');
  }
  const seen = new Set<string>();
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (!f.frameId || !f.frameId.trim()) {
      throw new Error('frameId must be a non-empty string');
    }
    if (!f.sceneId || !f.sceneId.trim()) {
      throw new Error('sceneId must be a non-empty string');
    }
    if (seen.has(f.frameId)) {
      throw new Error(`Duplicate frameId detected: "${f.frameId}"`);
    }
    seen.add(f.frameId);
    validatePose6DoF(f.pose);
  }
}

export function extractFrameFeatures(
  frame: SpatialFrame,
  voxelSizeM = 0.02,
): FrameFeatureRow {
  validatePose6DoF(frame.pose);
  const totalPts = frame.localPointsM.length;
  const finiteLocal = filterFinitePoints(frame.localPointsM);
  const validPts = finiteLocal.length;
  const validPointRatio = totalPts > 0 ? validPts / totalPts : 0;

  const downsampledLocal = voxelDownsampleDeterministic(finiteLocal, voxelSizeM);
  const voxelDensityRatio = validPts > 0 ? downsampledLocal.length / validPts : 0;

  const planeLocal = fitRegularizedPlane(downsampledLocal);
  const worldPoints = transformPointsToWorld(downsampledLocal, frame.pose);

  let anchor: Vec3;
  if (worldPoints.length > 0) {
    let wx = 0;
    let wy = 0;
    let wz = 0;
    for (let i = 0; i < worldPoints.length; i++) {
      wx += worldPoints[i][0];
      wy += worldPoints[i][1];
      wz += worldPoints[i][2];
    }
    anchor = [wx / worldPoints.length, wy / worldPoints.length, wz / worldPoints.length];
  } else {
    anchor = frame.pose.positionM;
  }

  const cosTilt = Math.min(1, Math.max(0, Math.abs(planeLocal.normalUnit[2])));
  const surfaceTiltDeg = (Math.acos(cosTilt) * 180) / Math.PI;

  const thermalClean = Number.isFinite(frame.thermalDeltaC) ? frame.thermalDeltaC : 0;
  const illumClean = Number.isFinite(frame.illuminationScore)
    ? Math.min(1, Math.max(0, frame.illuminationScore))
    : 0;

  const features: TelemetryFeatureMap = {
    planarity_error_mm: planeLocal.planarityRmseM * 1000,
    max_protrusion_mm: planeLocal.maxDeviationM * 1000,
    surface_tilt_deg: surfaceTiltDeg,
    curvature_ratio: planeLocal.curvatureRatio,
    valid_point_ratio: validPointRatio,
    voxel_density_ratio: voxelDensityRatio,
    thermal_delta_c: thermalClean,
    illumination_score: illumClean,
  };

  const vector = FEATURE_NAMES.map((name) => features[name]);
  if (!vector.every((val) => Number.isFinite(val))) {
    throw new Error(`Non-finite feature extracted for frame "${frame.frameId}"`);
  }

  return {
    frameId: frame.frameId,
    sceneId: frame.sceneId,
    assetId: frame.assetId,
    worldAnchorM: anchor,
    surfaceNormalUnit: planeLocal.normalUnit,
    voxelCount: downsampledLocal.length,
    features,
    vector,
    defectLabel: frame.defectLabel,
  };
}

export function extractDatasetFeatures(
  frames: ReadonlyArray<SpatialFrame>,
  voxelSizeM = 0.02,
): FrameFeatureRow[] {
  validateFrameCollection(frames);
  return frames.map((frame) => extractFrameFeatures(frame, voxelSizeM));
}
