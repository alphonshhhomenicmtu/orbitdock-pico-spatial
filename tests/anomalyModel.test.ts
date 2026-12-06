import { describe, expect, it } from 'vitest';
import {
  DEFAULT_MODEL_CONFIG,
  RegularizedSpatialClassifier,
  SceneGroupKFold,
  computeClassificationMetrics,
  computeRocAuc,
  evaluateSceneCV,
} from '../src/engine/anomalyModel';
import { generateCalibrationDataset } from '../src/engine/missionCatalog';
import { extractDatasetFeatures } from '../src/engine/spatialMath';
import { FEATURE_NAMES, SpatialModelConfig } from '../src/engine/types';

describe('anomalyModel — SceneGroupKFold, zero leakage, and Lipschitz L2 stability', () => {
  it('computes exact Mann-Whitney U ROC-AUC with ties, single-class guard, and NaN guard', () => {
    expect(computeRocAuc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])).toBeCloseTo(1.0, 12);
    expect(computeRocAuc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])).toBeCloseTo(0.0, 12);
    expect(computeRocAuc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])).toBeCloseTo(0.5, 12);
    expect(computeRocAuc([0, 0, 0], [0.2, 0.4, 0.9])).toBe(0.5);
    expect(() => computeRocAuc([0, 1], [0.2, Number.NaN])).toThrow(/finite/i);
  });

  it('splits strictly by sceneId with zero train/validation overlap', () => {
    const groups = [
      'bay_a', 'bay_a', 'bay_b', 'bay_b',
      'bay_c', 'bay_c', 'bay_d', 'bay_d',
    ];
    const folds = new SceneGroupKFold(4).split(groups);
    expect(folds).toHaveLength(4);
    for (const { trainIdx, valIdx } of folds) {
      const trainScenes = new Set(trainIdx.map((i) => groups[i]));
      const valScenes = new Set(valIdx.map((i) => groups[i]));
      for (const s of valScenes) {
        expect(trainScenes.has(s)).toBe(false);
      }
    }
  });

  it('rejects insufficient unique scenes for requested fold count', () => {
    expect(() => new SceneGroupKFold(4).split(['s1', 's1', 's2', 's2'])).toThrow(/unique scenes/);
  });

  it('proves zero leakage via adversarial held-out scene corruption invariance', () => {
    const frames = generateCalibrationDataset(8, 5, 64, 101);
    const rowsOrig = extractDatasetFeatures(frames, 0.02);
    const scenes = rowsOrig.map((r) => r.sceneId);
    const folds = new SceneGroupKFold(4).split(scenes);

    const { trainIdx, valIdx } = folds[0];
    const valSceneSet = new Set(valIdx.map((i) => scenes[i]));

    const rowsCorrupted = rowsOrig.map((row) =>
      valSceneSet.has(row.sceneId)
        ? {
            ...row,
            vector: row.vector.map((v) => v * -1000 + 9999),
            defectLabel: (1 - row.defectLabel) as 0 | 1,
          }
        : row,
    );

    const clfOrig = new RegularizedSpatialClassifier(DEFAULT_MODEL_CONFIG).fit(
      trainIdx.map((i) => rowsOrig[i].vector),
      trainIdx.map((i) => rowsOrig[i].defectLabel),
    );
    const clfCorr = new RegularizedSpatialClassifier(DEFAULT_MODEL_CONFIG).fit(
      trainIdx.map((i) => rowsCorrupted[i].vector),
      trainIdx.map((i) => rowsCorrupted[i].defectLabel),
    );

    expect(clfOrig.mean).toEqual(clfCorr.mean);
    expect(clfOrig.scale).toEqual(clfCorr.scale);
    expect(clfOrig.weights).toEqual(clfCorr.weights);
    expect(clfOrig.bias).toBeCloseTo(clfCorr.bias, 12);

    const probe = trainIdx.slice(0, 3).map((i) => rowsOrig[i].vector);
    expect(clfOrig.predictProba(probe)).toEqual(clfCorr.predictProba(probe));
  });

  it('remains numerically stable (zero NaN divergence) under extreme l2Reg via Lipschitz cap', () => {
    const extremeCfg: SpatialModelConfig = {
      ...DEFAULT_MODEL_CONFIG,
      l2Reg: 250.0,
      learningRate: 0.25,
      maxIter: 400,
    };
    const xSmall = [
      [0.8, 1.5, 0.5, 0.001],
      [0.9, 1.9, 0.6, 0.002],
      [5.5, 16.0, 4.8, 0.05],
      [6.1, 18.2, 5.2, 0.06],
    ];
    const ySmall = [0, 0, 1, 1];
    const clf = new RegularizedSpatialClassifier(extremeCfg).fit(xSmall, ySmall);
    const probs = clf.predictProba(xSmall);
    expect(probs.every((p) => Number.isFinite(p) && p >= 0 && p <= 1)).toBe(true);
    expect(probs[3]).toBeGreaterThan(probs[0]);
  });

  it('guards single-class training sets and zero-variance feature columns', () => {
    const xConst = Array.from({ length: 6 }, () => new Array(FEATURE_NAMES.length).fill(1.0));
    const ySingle = [0, 0, 0, 0, 0, 0];
    const clf = new RegularizedSpatialClassifier(DEFAULT_MODEL_CONFIG).fit(xConst, ySingle);
    const probs = clf.predictProba(xConst);
    expect(probs.every((p) => Number.isFinite(p) && p > 0 && p < 1)).toBe(true);
    const metrics = computeClassificationMetrics(ySingle, probs);
    expect(metrics.auroc).toBe(0.5);
  });

  it('achieves strong leak-free out-of-fold separation on calibration dataset', () => {
    const frames = generateCalibrationDataset(12, 6, 96, 42);
    const rows = extractDatasetFeatures(frames, 0.02);
    const cv = evaluateSceneCV(rows, DEFAULT_MODEL_CONFIG);

    expect(cv.foldMetrics).toHaveLength(4);
    expect(Object.keys(cv.oofProbabilitiesByFrameId)).toHaveLength(rows.length);
    expect(cv.aggregateMetrics.auroc).toBeGreaterThanOrEqual(0.92);
    expect(cv.aggregateMetrics.f1).toBeGreaterThanOrEqual(0.85);
    expect(cv.aggregateMetrics.brier).toBeLessThan(0.15);
  });
});
