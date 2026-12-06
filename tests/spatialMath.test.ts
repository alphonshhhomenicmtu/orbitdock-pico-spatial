import { describe, expect, it } from 'vitest';
import {
  computeComponentClearance,
  computeSpatialDrift,
  eulerXYZToQuaternion,
  extractFrameFeatures,
  fitRegularizedPlane,
  normalizeQuaternion,
  quaternionAngleDeg,
  quaternionToRotationMatrix,
  rayIntersectsBox,
  rayIntersectsSphere,
  solveSymmetric3x3Eigen,
  transformPointsToWorld,
  validateFrameCollection,
  validatePose6DoF,
  voxelDownsampleDeterministic,
} from '../src/engine/spatialMath';
import { Pose6DoF, SpatialFrame, Vec3 } from '../src/engine/types';

describe('spatialMath — 3D pose, voxelization, plane fitting, drift, clearance & raycast', () => {
  it('normalizes non-unit quaternions with positive scalar convention', () => {
    const q = normalizeQuaternion([0, 0, 0, -2]);
    expect(q[0]).toBeCloseTo(0, 12);
    expect(q[1]).toBeCloseTo(0, 12);
    expect(q[2]).toBeCloseTo(0, 12);
    expect(q[3]).toBeCloseTo(1, 12);
  });

  it('rejects zero-norm and non-finite quaternions in Pose6DoF', () => {
    expect(() =>
      validatePose6DoF({ positionM: [0, 0, 0], quaternionXYZW: [0, 0, 0, 0] }),
    ).toThrow(/near zero/i);
    expect(() =>
      validatePose6DoF({ positionM: [Number.NaN, 0, 0], quaternionXYZW: [0, 0, 0, 1] }),
    ).toThrow(/finite/i);
  });

  it('produces an orthogonal rotation matrix (R^T R = I) from Euler angles', () => {
    const q = eulerXYZToQuaternion(0.35, -0.22, 0.78);
    const R = quaternionToRotationMatrix(q);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const dot = R[0][i] * R[0][j] + R[1][i] * R[1][j] + R[2][i] * R[2][j];
        expect(dot).toBeCloseTo(i === j ? 1 : 0, 10);
      }
    }
  });

  it('transforms local points into world coordinates and strips NaN/Inf rows', () => {
    const pose: Pose6DoF = {
      positionM: [1.0, 2.0, 3.0],
      quaternionXYZW: eulerXYZToQuaternion(0, 0, Math.PI / 2),
    };
    const pts: Vec3[] = [
      [1, 0, 0],
      [Number.NaN, 1, 2],
      [0, Number.POSITIVE_INFINITY, 0],
    ];
    const world = transformPointsToWorld(pts, pose);
    expect(world).toHaveLength(1);
    expect(world[0][0]).toBeCloseTo(1.0, 10);
    expect(world[0][1]).toBeCloseTo(3.0, 10);
    expect(world[0][2]).toBeCloseTo(3.0, 10);
  });

  it('voxelDownsampleDeterministic is strictly permutation-invariant and averages buckets', () => {
    const ptsA: Vec3[] = [
      [0.01, 0.01, 0.802],
      [0.05, 0.01, 0.802],
      [0.015, 0.015, 0.812],
    ];
    const ptsB: Vec3[] = [ptsA[2], ptsA[0], ptsA[1]];
    const voxA = voxelDownsampleDeterministic(ptsA, 0.02);
    const voxB = voxelDownsampleDeterministic(ptsB, 0.02);

    expect(voxA).toHaveLength(2);
    expect(voxB).toHaveLength(2);
    for (let i = 0; i < voxA.length; i++) {
      expect(voxA[i][0]).toBeCloseTo(voxB[i][0], 12);
      expect(voxA[i][1]).toBeCloseTo(voxB[i][1], 12);
      expect(voxA[i][2]).toBeCloseTo(voxB[i][2], 12);
    }
    expect(voxA[0][0]).toBeCloseTo(0.0125, 12);
    expect(voxA[0][2]).toBeCloseTo(0.807, 12);
  });

  it('rejects non-positive voxelSizeM', () => {
    expect(() => voxelDownsampleDeterministic([[0, 0, 0]], 0)).toThrow(/voxelSizeM/);
    expect(() => voxelDownsampleDeterministic([[0, 0, 0]], -0.01)).toThrow(/voxelSizeM/);
  });

  it('solves symmetric 3x3 eigendecomposition accurately with ascending eigenvalues', () => {
    const M: [Vec3, Vec3, Vec3] = [
      [4, 1, 0],
      [1, 4, 0],
      [0, 0, 2],
    ];
    const { eigenvalues, eigenvectors } = solveSymmetric3x3Eigen(M);
    expect(eigenvalues[0]).toBeCloseTo(2, 10);
    expect(eigenvalues[1]).toBeCloseTo(3, 10);
    expect(eigenvalues[2]).toBeCloseTo(5, 10);
    // Verify eigenvectors are unit length and mutually orthogonal
    for (let i = 0; i < 3; i++) {
      const v = eigenvectors[i];
      expect(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).toBeCloseTo(1, 10);
    }
  });

  it('fits flat and tilted 3D planes accurately', () => {
    const flat: Vec3[] = [
      [-0.3, -0.3, 0.8],
      [0.3, -0.3, 0.8],
      [-0.3, 0.3, 0.8],
      [0.3, 0.3, 0.8],
    ];
    const fitFlat = fitRegularizedPlane(flat);
    expect(fitFlat.planarityRmseM).toBeLessThan(1e-9);
    expect(fitFlat.normalUnit[2]).toBeCloseTo(1.0, 6);
    expect(fitFlat.degenerateRank).toBe(false);

    // 30-degree tilt around Y axis: z = 0.8 + tan(30 deg) * x
    const slope = Math.tan(Math.PI / 6);
    const tilted: Vec3[] = [
      [-0.3, -0.3, 0.8 + slope * -0.3],
      [0.3, -0.3, 0.8 + slope * 0.3],
      [-0.3, 0.3, 0.8 + slope * -0.3],
      [0.3, 0.3, 0.8 + slope * 0.3],
    ];
    const fitTilted = fitRegularizedPlane(tilted);
    const tiltDeg = (Math.acos(Math.abs(fitTilted.normalUnit[2])) * 180) / Math.PI;
    expect(tiltDeg).toBeCloseTo(30.0, 4);
    expect(fitTilted.planarityRmseM).toBeLessThan(1e-9);
  });

  it('guards empty, 2-point, and collinear (rank-1) clouds deterministically', () => {
    const emptyFit = fitRegularizedPlane([]);
    expect(emptyFit.degenerateRank).toBe(true);
    expect(emptyFit.normalUnit).toEqual([0, 0, 1]);

    const twoPtFit = fitRegularizedPlane([[0, 0, 0.8], [0.1, 0, 0.8]]);
    expect(twoPtFit.degenerateRank).toBe(true);
    expect(twoPtFit.centroidM[0]).toBeCloseTo(0.05, 10);

    const collinear: Vec3[] = [
      [0.0, 0.0, 0.8],
      [0.1, 0.0, 0.8],
      [0.2, 0.0, 0.8],
      [0.3, 0.0, 0.8],
      [Number.NaN, 0.0, 0.8],
    ];
    const colFit = fitRegularizedPlane(collinear);
    expect(colFit.degenerateRank).toBe(true);
    expect(colFit.normalUnit).toEqual([0, 0, 1]);
    expect(Number.isFinite(colFit.planarityRmseM)).toBe(true);
  });

  it('computes 6-DoF spatial drift and preserves q vs -q equivalence', () => {
    const nominal: Pose6DoF = { positionM: [0, 1, -2], quaternionXYZW: [0, 0, 0, 1] };
    const negQuat: Pose6DoF = { positionM: [0, 1, -2], quaternionXYZW: [0, 0, 0, -1] };
    expect(quaternionAngleDeg(nominal.quaternionXYZW, negQuat.quaternionXYZW)).toBeCloseTo(0, 10);

    const nominalDrift = computeSpatialDrift(nominal, negQuat);
    expect(nominalDrift.status).toBe('NOMINAL');
    expect(nominalDrift.positionDriftMm).toBeCloseTo(0, 10);

    const warnPose: Pose6DoF = {
      positionM: [0.005, 1, -2],
      quaternionXYZW: eulerXYZToQuaternion(0, (2.0 * Math.PI) / 180, 0),
    };
    const warnDrift = computeSpatialDrift(nominal, warnPose);
    expect(warnDrift.status).toBe('DRIFT_WARN');
    expect(warnDrift.positionDriftMm).toBeCloseTo(5.0, 5);
    expect(warnDrift.angularDriftDeg).toBeCloseTo(2.0, 4);

    const critPose: Pose6DoF = {
      positionM: [0.01, 1, -2],
      quaternionXYZW: eulerXYZToQuaternion(0, (4.2 * Math.PI) / 180, 0),
    };
    const critDrift = computeSpatialDrift(nominal, critPose);
    expect(critDrift.status).toBe('DRIFT_CRITICAL');
  });

  it('computes exact exterior and interior component clearance envelopes', () => {
    const box = { min: [0, 0, 0] as Vec3, max: [1, 1, 1] as Vec3 };
    const outside = computeComponentClearance([1.04, 0.5, 0.5], 'comp_a', box, 25);
    expect(outside.clearanceMm).toBeCloseTo(40, 6);
    expect(outside.marginMm).toBeCloseTo(15, 6);
    expect(outside.breached).toBe(false);

    const pinch = computeComponentClearance([1.015, 0.5, 0.5], 'comp_a', box, 25);
    expect(pinch.clearanceMm).toBeCloseTo(15, 6);
    expect(pinch.marginMm).toBeCloseTo(-10, 6);
    expect(pinch.breached).toBe(true);

    const inside = computeComponentClearance([0.5, 0.5, 0.1], 'comp_a', box, 25);
    expect(inside.clearanceMm).toBeCloseTo(-100, 6);
    expect(inside.breached).toBe(true);
  });

  it('performs deterministic 3D ray-box and ray-sphere intersection picking', () => {
    const box = { min: [-0.5, 1.0, -3.0] as Vec3, max: [0.5, 2.0, -2.0] as Vec3 };
    const hit = rayIntersectsBox({ origin: [0, 1.5, 0], direction: [0, 0, -1] }, box);
    expect(hit.hit).toBe(true);
    expect(hit.distanceM).toBeCloseTo(2.0, 10);
    expect(hit.hitPointM?.[2]).toBeCloseTo(-2.0, 10);

    const miss = rayIntersectsBox({ origin: [2, 1.5, 0], direction: [0, 0, -1] }, box);
    expect(miss.hit).toBe(false);

    const sphHit = rayIntersectsSphere({ origin: [0, 0, 2], direction: [0, 0, -1] }, [0, 0, 0], 0.5);
    expect(sphHit.hit).toBe(true);
    expect(sphHit.distanceM).toBeCloseTo(1.5, 10);

    const sphMiss = rayIntersectsSphere({ origin: [0, 0, 2], direction: [0, 1, 0] }, [0, 0, 0], 0.5);
    expect(sphMiss.hit).toBe(false);
  });

  it('preserves exact frameId strings, rejects duplicates, and sanitizes empty frames', () => {
    const pose: Pose6DoF = { positionM: [1, 2, 3], quaternionXYZW: [0, 0, 0, 1] };
    const f1: SpatialFrame = {
      frameId: 'ID_0001_alpha',
      sceneId: 'scene_a',
      assetId: 'asset_1',
      timestampS: 0,
      pose,
      localPointsM: [],
      thermalDeltaC: Number.NaN,
      illuminationScore: Number.POSITIVE_INFINITY,
      defectLabel: 0,
    };
    const row = extractFrameFeatures(f1, 0.02);
    expect(row.frameId).toBe('ID_0001_alpha');
    expect(row.worldAnchorM).toEqual([1, 2, 3]);
    expect(row.vector.every((v) => Number.isFinite(v))).toBe(true);
    expect(row.features.valid_point_ratio).toBe(0);

    const fDup: SpatialFrame = { ...f1, sceneId: 'scene_b' };
    expect(() => validateFrameCollection([f1, fDup])).toThrow(/Duplicate frameId/);
  });
});
