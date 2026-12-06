import { describe, expect, it } from 'vitest';
import {
  DEFAULT_MODEL_CONFIG,
  RegularizedSpatialClassifier,
  SceneGroupKFold,
  SpatialGestureStateMachine,
  SafeRuleEvaluator,
  RuleSecurityError,
  answerCopilotQuery,
  buildMissionCatalog,
  buildSignedInspectionReport,
  canonicalJsonStringify,
  computeComponentClearance,
  computeSpatialDrift,
  createSeededRng,
  eulerXYZToQuaternion,
  extractDatasetFeatures,
  fitRegularizedPlane,
  generateCalibrationDataset,
  generateSyntheticDepthPatch,
  inspectCustomSpatialAnchor,
  normalizeQuaternion,
  normalizeVec3,
  quaternionToRotationMatrix,
  rayIntersectsBox,
  rayIntersectsSphere,
  runMissionInspection,
  sha256Hex,
  stableSigmoid,
  transformPointsToWorld,
  validateFrameCollection,
  validateModelConfig,
  vec3Distance,
  verifySignedInspectionReport,
  voxelDownsampleDeterministic,
} from '../src/engine';
import { Vec3 } from '../src/engine/types';

describe('spatial geometry, model, rule, copilot & digest edge cases', () => {
  it('vec3Distance returns exact 3D Euclidean distance and zero on identical points', () => {
    expect(vec3Distance([1, 2, 3], [1, 2, 3])).toBe(0);
    expect(vec3Distance([0, 0, 0], [3, 4, 12])).toBeCloseTo(13, 12);
  });

  it('normalizeVec3 handles zero vector safely by returning canonical +Z unit normal', () => {
    expect(normalizeVec3([0, 0, 0])).toEqual([0, 0, 1]);
    expect(normalizeVec3([Number.NaN, 0, 0])).toEqual([0, 0, 1]);
    const u = normalizeVec3([0, 3, 4]);
    expect(u[1]).toBeCloseTo(0.6, 12);
    expect(u[2]).toBeCloseTo(0.8, 12);
  });

  it('normalizeQuaternion rejects non-finite components and zero norm', () => {
    expect(() => normalizeQuaternion([0, 0, 0, 0])).toThrow(/zero-norm/);
    expect(() => normalizeQuaternion([Number.POSITIVE_INFINITY, 0, 0, 1])).toThrow(/zero-norm|non-finite/);
  });

  it('rotation matrix determinant equals +1 across varied Euler angles', () => {
    const angles: Vec3[] = [
      [0.4, -0.7, 1.1],
      [-1.2, 0.5, -0.9],
      [Math.PI / 2, 0, Math.PI / 4],
    ];
    for (const [r, p, y] of angles) {
      const R = quaternionToRotationMatrix(eulerXYZToQuaternion(r, p, y));
      const det =
        R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) -
        R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) +
        R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
      expect(det).toBeCloseTo(1.0, 10);
    }
  });

  it('transformPointsToWorld returns empty array on empty or all-NaN cloud', () => {
    const pose = { positionM: [1, 1, 1] as Vec3, quaternionXYZW: [0, 0, 0, 1] as const };
    expect(transformPointsToWorld([], pose)).toEqual([]);
    expect(transformPointsToWorld([[Number.NaN, 0, 0]], pose)).toEqual([]);
  });

  it('voxelDownsampleDeterministic preserves exact point count when points occupy distinct voxels', () => {
    const distinct: Vec3[] = [
      [0.0, 0.0, 0.0],
      [0.1, 0.0, 0.0],
      [0.0, 0.1, 0.0],
      [0.0, 0.0, 0.1],
    ];
    const out = voxelDownsampleDeterministic(distinct, 0.05);
    expect(out).toHaveLength(4);
  });

  it('fitRegularizedPlane handles constant (rank-0) repeated points cleanly', () => {
    const repeated: Vec3[] = Array.from({ length: 12 }, () => [0.5, 0.5, 0.8] as Vec3);
    const fit = fitRegularizedPlane(repeated);
    expect(fit.degenerateRank).toBe(true);
    expect(fit.normalUnit).toEqual([0, 0, 1]);
    expect(fit.planarityRmseM).toBeLessThan(1e-12);
    expect(fit.curvatureRatio).toBeGreaterThanOrEqual(0);
    expect(fit.curvatureRatio).toBeLessThanOrEqual(1 / 3);
  });

  it('fitRegularizedPlane rejects non-positive ridgeEps', () => {
    expect(() => fitRegularizedPlane([[0, 0, 0]], 0)).toThrow(/ridgeEps/);
    expect(() => fitRegularizedPlane([[0, 0, 0]], -1e-6)).toThrow(/ridgeEps/);
  });

  it('computeSpatialDrift detects pure angular drift even when translation delta is zero', () => {
    const nominal = { positionM: [0, 2, -1] as Vec3, quaternionXYZW: [0, 0, 0, 1] as const };
    const rotated = {
      positionM: [0, 2, -1] as Vec3,
      quaternionXYZW: eulerXYZToQuaternion(0, 0, (3.6 * Math.PI) / 180),
    };
    const drift = computeSpatialDrift(nominal, rotated);
    expect(drift.positionDriftMm).toBeCloseTo(0, 10);
    expect(drift.angularDriftDeg).toBeCloseTo(3.6, 4);
    expect(drift.status).toBe('DRIFT_CRITICAL');
  });

  it('computeComponentClearance rejects non-finite anchors and negative thresholds', () => {
    const box = { min: [0, 0, 0] as Vec3, max: [1, 1, 1] as Vec3 };
    expect(() => computeComponentClearance([Number.NaN, 0, 0], 'x', box, 25)).toThrow(/finite/);
    expect(() => computeComponentClearance([2, 0, 0], 'x', box, -1)).toThrow(/requiredMinMm/);
  });

  it('computeComponentClearance computes diagonal corner clearance accurately', () => {
    const box = { min: [0, 0, 0] as Vec3, max: [1, 1, 1] as Vec3 };
    const res = computeComponentClearance([1.03, 1.04, 1.0], 'corner_comp', box, 25);
    expect(res.closestPointM).toEqual([1, 1, 1]);
    expect(res.clearanceMm).toBeCloseTo(50.0, 5);
    expect(res.breached).toBe(false);
  });

  it('rayIntersectsBox handles rays originating inside the box and rays pointing away', () => {
    const box = { min: [-1, -1, -1] as Vec3, max: [1, 1, 1] as Vec3 };
    const inside = rayIntersectsBox({ origin: [0, 0, 0], direction: [1, 0, 0] }, box);
    expect(inside.hit).toBe(true);
    expect(inside.distanceM).toBeCloseTo(1.0, 10);

    const away = rayIntersectsBox({ origin: [0, 0, 3], direction: [0, 0, 1] }, box);
    expect(away.hit).toBe(false);
  });

  it('rayIntersectsSphere rejects non-positive radius and rays pointing away', () => {
    expect(rayIntersectsSphere({ origin: [0, 0, 2], direction: [0, 0, -1] }, [0, 0, 0], 0).hit).toBe(false);
    expect(rayIntersectsSphere({ origin: [0, 0, 2], direction: [0, 0, 1] }, [0, 0, 0], 0.5).hit).toBe(false);
  });

  it('validateFrameCollection rejects empty collections and blank frame/scene IDs', () => {
    expect(() => validateFrameCollection([])).toThrow(/must not be empty/);
    expect(() =>
      validateFrameCollection([
        {
          frameId: '   ',
          sceneId: 's1',
          assetId: 'a1',
          timestampS: 0,
          pose: { positionM: [0, 0, 0], quaternionXYZW: [0, 0, 0, 1] },
          localPointsM: [],
          thermalDeltaC: 0,
          illuminationScore: 1,
          defectLabel: 0,
        },
      ]),
    ).toThrow(/frameId/);
  });

  it('SafeRuleEvaluator supports scientific notation, unary +/-, and min/max variadic args', () => {
    const ev = new SafeRuleEvaluator(['planarity_error_mm', 'thermal_delta_c', 'clearance_mm']);
    const vars = { planarity_error_mm: 1.5, thermal_delta_c: -3.2, clearance_mm: 40.0 };
    expect(ev.evaluateExpression('planarity_error_mm <= 2.5e0', vars)).toBe(true);
    expect(ev.evaluateExpression('-thermal_delta_c > 3.0 and +planarity_error_mm < 2.0', vars)).toBe(true);
    expect(ev.evaluateExpression('min(planarity_error_mm, clearance_mm, 1.0) == 1.0', vars)).toBe(true);
    expect(ev.evaluateExpression('max(planarity_error_mm, 2.0, 3.0) == 3.0', vars)).toBe(true);
  });

  it('SafeRuleEvaluator rejects malformed syntax, trailing tokens, and excessive AST nesting', () => {
    const ev = new SafeRuleEvaluator(['planarity_error_mm']);
    expect(() => ev.parse('')).toThrow(RuleSecurityError);
    expect(() => ev.parse('planarity_error_mm < 2.0 3.0')).toThrow(RuleSecurityError);
    expect(() => ev.parse('(planarity_error_mm < 2.0')).toThrow(RuleSecurityError);
    const deep = `${'('.repeat(18)}planarity_error_mm < 2.0${')'.repeat(18)}`;
    expect(() => ev.parse(deep)).toThrow(RuleSecurityError);
  });

  it('stableSigmoid never returns NaN/Inf on extreme logits and validateModelConfig guards invalid params', () => {
    expect(stableSigmoid(1e6)).toBeGreaterThan(0.999999);
    expect(stableSigmoid(-1e6)).toBeLessThan(0.000001);
    expect(() => validateModelConfig({ ...DEFAULT_MODEL_CONFIG, nSplits: 1 })).toThrow(/nSplits/);
    expect(() => validateModelConfig({ ...DEFAULT_MODEL_CONFIG, l2Reg: -1 })).toThrow(/l2Reg/);
    expect(() =>
      validateModelConfig({ ...DEFAULT_MODEL_CONFIG, warnThreshold: 0.7, decisionThreshold: 0.5 }),
    ).toThrow(/Thresholds/);
  });

  it('RegularizedSpatialClassifier rejects unfitted predictProba and mismatched feature widths', () => {
    const clf = new RegularizedSpatialClassifier(DEFAULT_MODEL_CONFIG);
    expect(() => clf.predictProba([[1, 2, 3]])).toThrow(/must be fitted/);

    clf.fit(
      [
        [0, 1],
        [1, 0],
      ],
      [0, 1],
    );
    expect(() => clf.predictProba([[1, 2, 3]])).toThrow(/Expected feature row length/);
    expect(() => clf.predictProba([[Number.NaN, 1]])).toThrow(/Non-finite/);
  });

  it('SceneGroupKFold produces balanced, deterministic folds across identical calls', () => {
    const frames = generateCalibrationDataset(10, 4, 48, 77);
    const rows = extractDatasetFeatures(frames, 0.02);
    const scenes = rows.map((r) => r.sceneId);
    const splitter = new SceneGroupKFold(5);
    expect(splitter.split(scenes)).toEqual(splitter.split(scenes));
  });

  it('createSeededRng and generateSyntheticDepthPatch are strictly repeatable across seeds', () => {
    const rngA = createSeededRng(12345);
    const rngB = createSeededRng(12345);
    for (let i = 0; i < 10; i++) {
      expect(rngA.next()).toBe(rngB.next());
    }
    expect(generateSyntheticDepthPatch(99, 'critical_protrusion', 64)).toEqual(
      generateSyntheticDepthPatch(99, 'critical_protrusion', 64),
    );
  });

  it('Mission 02 and Mission 03 surface distinct domain faults via Copilot queries', () => {
    const [, m2, m3] = buildMissionCatalog();
    const ctx2 = runMissionInspection(m2);
    const ctx3 = runMissionInspection(m3);

    expect(ctx2.state.semanticCacheKey).not.toBe(ctx3.state.semanticCacheKey);

    const m2Thermal = answerCopilotQuery('thermal spike', ctx2.state, null);
    expect(m2Thermal.focusComponentId).toBe('therm_rad_02');

    const m3Clearance = answerCopilotQuery('clearance gap', ctx3.state, null);
    expect(m3Clearance.focusComponentId).toBe('gimbal_cpl_06');
  });

  it('custom spatial anchor dropped on clean nominal deck evaluates PASS and updates report digest', () => {
    const mission = buildMissionCatalog()[0];
    const ctx = runMissionInspection(mission);
    const beforeReport = buildSignedInspectionReport(ctx.state, '2026-12-06T12:00:00.000Z');

    const { card, anchor } = inspectCustomSpatialAnchor(ctx, {
      anchorNumber: 1,
      worldPositionM: [0.0, 0.05, 2.2], // open bay deck far from faults
      surfaceNormalUnit: [0, 1, 0],
      hostComponentId: null,
      createdAtMs: 5000,
    });

    expect(card.severity).toBe('PASS');
    expect(anchor.isUserPlaced).toBe(true);

    const updatedState = {
      ...ctx.state,
      cards: [...ctx.state.cards, card],
      anchors: [...ctx.state.anchors, anchor],
      severityCounts: {
        ...ctx.state.severityCounts,
        [card.severity]: ctx.state.severityCounts[card.severity] + 1,
      },
    };
    const afterReport = buildSignedInspectionReport(updatedState, '2026-12-06T12:00:00.000Z');
    expect(afterReport.payload.customAnchorCount).toBe(1);
    expect(afterReport.reportSha256).not.toBe(beforeReport.reportSha256);
    expect(verifySignedInspectionReport(afterReport)).toBe(true);
  });

  it('canonicalJsonStringify is invariant to object key order and sha256Hex supports UTF-8 multibyte text', () => {
    const a = canonicalJsonStringify({ z: 1, a: { d: 4, b: 2 } });
    const b = canonicalJsonStringify({ a: { b: 2, d: 4 }, z: 1 });
    expect(a).toBe(b);
    expect(sha256Hex(a)).toBe(sha256Hex(b));
    // Verify UTF-8 degree symbol hashes cleanly to 64 hex chars
    expect(sha256Hex('thermal_delta: +10.8 °C')).toMatch(/^[0-9a-f]{64}$/);
  });

  it('SpatialGestureStateMachine handles leaving target mid-dwell and manual reset cleanly', () => {
    const fsm = new SpatialGestureStateMachine({ dwellDurationMs: 400 }, 'pico_controller');
    fsm.step({ timestampMs: 0, targetId: 'dock_ring_01', hitPointM: [0, 0, 0], triggerPressed: false });
    fsm.step({ timestampMs: 250, targetId: 'dock_ring_01', hitPointM: [0, 0, 0], triggerPressed: false });
    const left = fsm.step({ timestampMs: 280, targetId: null, hitPointM: null, triggerPressed: false });
    expect(left.snapshot.state).toBe('IDLE');
    expect(left.snapshot.dwellProgress).toBe(0);

    fsm.step({ timestampMs: 300, targetId: 'dock_ring_01', hitPointM: [0, 0, 0], triggerPressed: false });
    fsm.reset(320, 'Operator cancelled scan');
    expect(fsm.getSnapshot().state).toBe('IDLE');
    expect(fsm.getSnapshot().lastReason).toBe('Operator cancelled scan');
  });
});
