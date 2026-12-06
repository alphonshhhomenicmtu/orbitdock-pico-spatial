import {
  CVEvaluationResult,
  ClassificationMetrics,
  FoldMetrics,
  FrameFeatureRow,
  SpatialModelConfig,
} from './types';

const STD_EPS = 1e-8;
const LOGIT_CLIP = 30.0;

export const DEFAULT_MODEL_CONFIG: SpatialModelConfig = {
  nSplits: 4,
  l2Reg: 1.0,
  learningRate: 0.15,
  maxIter: 400,
  tol: 1e-7,
  decisionThreshold: 0.5,
  warnThreshold: 0.35,
  seed: 42,
};

export function validateModelConfig(cfg: SpatialModelConfig): void {
  if (!Number.isInteger(cfg.nSplits) || cfg.nSplits < 2) {
    throw new Error(`nSplits must be an integer >= 2, got ${cfg.nSplits}`);
  }
  if (!Number.isFinite(cfg.l2Reg) || cfg.l2Reg < 0) {
    throw new Error(`l2Reg must be finite and >= 0, got ${cfg.l2Reg}`);
  }
  if (!Number.isFinite(cfg.learningRate) || cfg.learningRate <= 0) {
    throw new Error(`learningRate must be finite and > 0, got ${cfg.learningRate}`);
  }
  if (!Number.isInteger(cfg.maxIter) || cfg.maxIter < 1) {
    throw new Error(`maxIter must be an integer >= 1, got ${cfg.maxIter}`);
  }
  if (!Number.isFinite(cfg.tol) || cfg.tol <= 0) {
    throw new Error(`tol must be finite and > 0, got ${cfg.tol}`);
  }
  if (!(cfg.warnThreshold > 0 && cfg.warnThreshold <= cfg.decisionThreshold && cfg.decisionThreshold < 1)) {
    throw new Error(
      `Thresholds must satisfy 0 < warnThreshold <= decisionThreshold < 1, got warn=${cfg.warnThreshold}, decision=${cfg.decisionThreshold}`,
    );
  }
}

export function stableSigmoid(logit: number): number {
  const clipped = Math.max(-LOGIT_CLIP, Math.min(LOGIT_CLIP, logit));
  return 1 / (1 + Math.exp(-clipped));
}

export function computeRocAuc(
  yTrue: ReadonlyArray<number>,
  yProb: ReadonlyArray<number>,
): number {
  if (yTrue.length !== yProb.length || yTrue.length === 0) {
    throw new Error(`Mismatched or empty arrays for ROC-AUC: ${yTrue.length} vs ${yProb.length}`);
  }
  for (let i = 0; i < yProb.length; i++) {
    if (!Number.isFinite(yProb[i])) {
      throw new Error(`yProb must contain only finite values; found ${yProb[i]} at index ${i}`);
    }
  }

  let nPos = 0;
  let nNeg = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === 1) nPos++;
    else if (yTrue[i] === 0) nNeg++;
  }
  if (nPos === 0 || nNeg === 0) {
    return 0.5;
  }

  const order = Array.from({ length: yProb.length }, (_, idx) => idx);
  order.sort((a, b) => {
    const diff = yProb[a] - yProb[b];
    return diff !== 0 ? diff : a - b;
  });

  const ranks = new Array<number>(order.length);
  let i = 0;
  while (i < order.length) {
    let j = i + 1;
    while (j < order.length && yProb[order[j]] === yProb[order[i]]) {
      j++;
    }
    const avgRank = 0.5 * (i + 1 + j);
    for (let k = i; k < j; k++) {
      ranks[k] = avgRank;
    }
    i = j;
  }

  let sumPosRanks = 0;
  for (let k = 0; k < order.length; k++) {
    if (yTrue[order[k]] === 1) {
      sumPosRanks += ranks[k];
    }
  }
  const auc = (sumPosRanks - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
  return Math.min(1, Math.max(0, auc));
}

export function computeClassificationMetrics(
  yTrue: ReadonlyArray<number>,
  yProb: ReadonlyArray<number>,
  threshold = 0.5,
): ClassificationMetrics {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let brierSum = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const t = yTrue[i];
    const p = yProb[i];
    const pred = p >= threshold ? 1 : 0;
    if (pred === 1 && t === 1) tp++;
    else if (pred === 1 && t === 0) fp++;
    else if (pred === 0 && t === 1) fn++;
    const diff = p - t;
    brierSum += diff * diff;
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const auroc = computeRocAuc(yTrue, yProb);
  const brier = yTrue.length > 0 ? brierSum / yTrue.length : 0;

  return { auroc, f1, precision, recall, brier };
}

export class SceneGroupKFold {
  constructor(public readonly nSplits = 4) {
    if (!Number.isInteger(nSplits) || nSplits < 2) {
      throw new Error(`nSplits must be an integer >= 2, got ${nSplits}`);
    }
  }

  public split(groups: ReadonlyArray<string>): Array<{ trainIdx: number[]; valIdx: number[] }> {
    if (groups.length === 0) {
      throw new Error('groups must not be empty');
    }

    const counts = new Map<string, number>();
    for (let i = 0; i < groups.length; i++) {
      const g = String(groups[i]);
      counts.set(g, (counts.get(g) ?? 0) + 1);
    }

    const uniqueGroups = Array.from(counts.keys());
    if (uniqueGroups.length < this.nSplits) {
      throw new Error(
        `Cannot form ${this.nSplits} scene folds with only ${uniqueGroups.length} unique scenes`,
      );
    }

    // Balanced greedy bin-packing by group size with lexicographic tie-breaking
    uniqueGroups.sort((a, b) => {
      const diff = (counts.get(b) ?? 0) - (counts.get(a) ?? 0);
      if (diff !== 0) return diff;
      return a < b ? -1 : a > b ? 1 : 0;
    });

    const foldGroups: string[][] = Array.from({ length: this.nSplits }, () => []);
    const foldSizes = new Array<number>(this.nSplits).fill(0);

    for (const g of uniqueGroups) {
      let targetFold = 0;
      for (let f = 1; f < this.nSplits; f++) {
        if (foldSizes[f] < foldSizes[targetFold]) {
          targetFold = f;
        }
      }
      foldGroups[targetFold].push(g);
      foldSizes[targetFold] += counts.get(g) ?? 0;
    }

    const splits: Array<{ trainIdx: number[]; valIdx: number[] }> = [];
    for (const valGroupList of foldGroups) {
      const valSet = new Set(valGroupList);
      const trainIdx: number[] = [];
      const valIdx: number[] = [];
      for (let i = 0; i < groups.length; i++) {
        if (valSet.has(groups[i])) {
          valIdx.push(i);
        } else {
          trainIdx.push(i);
        }
      }

      if (trainIdx.length === 0 || valIdx.length === 0) {
        throw new Error('Empty train or validation fold encountered');
      }

      // Hard scene disjointness assertion
      for (const ti of trainIdx) {
        if (valSet.has(groups[ti])) {
          throw new Error(`Scene leakage detected for scene "${groups[ti]}"`);
        }
      }

      splits.push({ trainIdx, valIdx });
    }

    return splits;
  }
}

export class RegularizedSpatialClassifier {
  public mean: number[] | null = null;
  public scale: number[] | null = null;
  public weights: number[] | null = null;
  public bias = 0;
  private constantProb: number | null = null;

  constructor(public readonly config: SpatialModelConfig = DEFAULT_MODEL_CONFIG) {
    validateModelConfig(config);
  }

  public fit(
    xTrain: ReadonlyArray<ReadonlyArray<number>>,
    yTrain: ReadonlyArray<number>,
  ): this {
    const nSamples = xTrain.length;
    if (nSamples === 0) {
      throw new Error('xTrain must not be empty');
    }
    if (yTrain.length !== nSamples) {
      throw new Error(`yTrain length (${yTrain.length}) does not match xTrain rows (${nSamples})`);
    }
    const nFeatures = xTrain[0].length;
    if (nFeatures === 0) {
      throw new Error('xTrain must have at least 1 feature column');
    }

    for (let i = 0; i < nSamples; i++) {
      if (xTrain[i].length !== nFeatures) {
        throw new Error(`Inconsistent feature length at row ${i}`);
      }
      if (!Number.isFinite(yTrain[i])) {
        throw new Error(`Non-finite target label at index ${i}`);
      }
      for (let j = 0; j < nFeatures; j++) {
        if (!Number.isFinite(xTrain[i][j])) {
          throw new Error(`Non-finite feature at [${i}, ${j}]`);
        }
      }
    }

    // Fold-isolated standardization
    const mean = new Array<number>(nFeatures).fill(0);
    for (let i = 0; i < nSamples; i++) {
      for (let j = 0; j < nFeatures; j++) {
        mean[j] += xTrain[i][j];
      }
    }
    for (let j = 0; j < nFeatures; j++) {
      mean[j] /= nSamples;
    }

    const variance = new Array<number>(nFeatures).fill(0);
    for (let i = 0; i < nSamples; i++) {
      for (let j = 0; j < nFeatures; j++) {
        const d = xTrain[i][j] - mean[j];
        variance[j] += d * d;
      }
    }
    const scale = new Array<number>(nFeatures);
    for (let j = 0; j < nFeatures; j++) {
      const std = Math.sqrt(variance[j] / nSamples);
      scale[j] = std < STD_EPS ? 1.0 : std;
    }

    this.mean = mean;
    this.scale = scale;

    const xStd: number[][] = new Array(nSamples);
    let sumNormSq = 0;
    let firstLabel = yTrain[0];
    let singleClass = true;
    for (let i = 0; i < nSamples; i++) {
      if (yTrain[i] !== firstLabel) {
        singleClass = false;
      }
      const row = new Array<number>(nFeatures);
      for (let j = 0; j < nFeatures; j++) {
        const z = (xTrain[i][j] - mean[j]) / scale[j];
        row[j] = z;
        sumNormSq += z * z;
      }
      xStd[i] = row;
    }

    if (singleClass) {
      this.weights = new Array<number>(nFeatures).fill(0);
      this.bias = 0;
      this.constantProb = Math.min(1 - 1e-4, Math.max(1e-4, firstLabel));
      return this;
    }

    this.constantProb = null;
    const weights = new Array<number>(nFeatures).fill(0);
    let bias = 0;

    // Lipschitz smoothness bound guarantees convergence even under very high l2Reg
    const dataLip = 0.25 * (sumNormSq / nSamples);
    const lipschitz = dataLip + this.config.l2Reg / nSamples;
    const effLr = Math.min(this.config.learningRate, 1.0 / Math.max(lipschitz, 1e-12));

    for (let iter = 0; iter < this.config.maxIter; iter++) {
      const gradW = new Array<number>(nFeatures).fill(0);
      let gradB = 0;

      for (let i = 0; i < nSamples; i++) {
        let logit = bias;
        const row = xStd[i];
        for (let j = 0; j < nFeatures; j++) {
          logit += row[j] * weights[j];
        }
        const err = stableSigmoid(logit) - yTrain[i];
        gradB += err;
        for (let j = 0; j < nFeatures; j++) {
          gradW[j] += row[j] * err;
        }
      }

      gradB /= nSamples;
      let maxStep = Math.abs(effLr * gradB);
      bias -= effLr * gradB;

      for (let j = 0; j < nFeatures; j++) {
        const gw = gradW[j] / nSamples + (this.config.l2Reg / nSamples) * weights[j];
        const step = effLr * gw;
        weights[j] -= step;
        const absStep = Math.abs(step);
        if (absStep > maxStep) {
          maxStep = absStep;
        }
      }

      if (maxStep < this.config.tol) {
        break;
      }
    }

    if (!Number.isFinite(bias) || !weights.every((w) => Number.isFinite(w))) {
      throw new Error('Classifier optimization produced non-finite parameters');
    }

    this.weights = weights;
    this.bias = bias;
    return this;
  }

  public predictProba(xEval: ReadonlyArray<ReadonlyArray<number>>): number[] {
    if (!this.mean || !this.scale || !this.weights) {
      throw new Error('RegularizedSpatialClassifier must be fitted before predictProba');
    }
    const nFeatures = this.weights.length;
    const probs = new Array<number>(xEval.length);

    for (let i = 0; i < xEval.length; i++) {
      const row = xEval[i];
      if (row.length !== nFeatures) {
        throw new Error(`Expected feature row length ${nFeatures}, got ${row.length}`);
      }
      for (let j = 0; j < nFeatures; j++) {
        if (!Number.isFinite(row[j])) {
          throw new Error(`Non-finite evaluation feature at [${i}, ${j}]`);
        }
      }

      if (this.constantProb !== null) {
        probs[i] = this.constantProb;
        continue;
      }

      let logit = this.bias;
      for (let j = 0; j < nFeatures; j++) {
        const z = (row[j] - this.mean[j]) / this.scale[j];
        logit += z * this.weights[j];
      }
      probs[i] = stableSigmoid(logit);
    }

    return probs;
  }
}

export function evaluateSceneCV(
  featureRows: ReadonlyArray<FrameFeatureRow>,
  config: SpatialModelConfig = DEFAULT_MODEL_CONFIG,
): CVEvaluationResult {
  if (featureRows.length === 0) {
    throw new Error('featureRows must not be empty');
  }
  validateModelConfig(config);

  const frameIds = featureRows.map((r) => r.frameId);
  if (new Set(frameIds).size !== frameIds.length) {
    throw new Error('Duplicate frameId detected in featureRows');
  }

  const scenes = featureRows.map((r) => r.sceneId);
  const xAll = featureRows.map((r) => r.vector);
  const yAll = featureRows.map((r) => r.defectLabel);

  const splitter = new SceneGroupKFold(config.nSplits);
  const folds = splitter.split(scenes);

  const oofProbs = new Array<number>(featureRows.length).fill(Number.NaN);
  const foldMetrics: FoldMetrics[] = [];

  for (let foldIdx = 0; foldIdx < folds.length; foldIdx++) {
    const { trainIdx, valIdx } = folds[foldIdx];
    const xTrain = trainIdx.map((i) => xAll[i]);
    const yTrain = trainIdx.map((i) => yAll[i]);
    const xVal = valIdx.map((i) => xAll[i]);
    const yVal = valIdx.map((i) => yAll[i]);

    const clf = new RegularizedSpatialClassifier(config).fit(xTrain, yTrain);
    const valProbs = clf.predictProba(xVal);

    for (let k = 0; k < valIdx.length; k++) {
      oofProbs[valIdx[k]] = valProbs[k];
    }

    const metrics = computeClassificationMetrics(yVal, valProbs, config.decisionThreshold);
    const valScenes = Array.from(new Set(valIdx.map((i) => scenes[i]))).sort();

    foldMetrics.push({
      foldIndex: foldIdx,
      valScenes,
      nTrain: trainIdx.length,
      nVal: valIdx.length,
      ...metrics,
    });
  }

  if (!oofProbs.every((p) => Number.isFinite(p))) {
    throw new Error('Out-of-fold predictions contain missing or non-finite values');
  }

  const aggregateMetrics = computeClassificationMetrics(
    yAll,
    oofProbs,
    config.decisionThreshold,
  );
  const oofMap: Record<string, number> = {};
  for (let i = 0; i < frameIds.length; i++) {
    oofMap[frameIds[i]] = oofProbs[i];
  }

  return {
    foldMetrics,
    aggregateMetrics,
    oofProbabilitiesByFrameId: oofMap,
  };
}
