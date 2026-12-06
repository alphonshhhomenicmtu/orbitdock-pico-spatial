import {
  DEFAULT_MODEL_CONFIG,
  RegularizedSpatialClassifier,
  evaluateSceneCV,
} from './anomalyModel';
import { PatchSignature, generateSyntheticDepthPatch } from './missionCatalog';
import { computeSemanticCacheKey } from './reportExport';
import { SafeRuleEvaluator, buildDefaultToleranceRules } from './ruleEngine';
import {
  computeComponentClearance,
  computeSpatialDrift,
  extractDatasetFeatures,
  extractFrameFeatures,
  normalizeVec3,
  vec3Distance,
} from './spatialMath';
import {
  CopilotAnswer,
  DiagnosticCard,
  HardwareComponentSpec,
  InspectionSeverity,
  MissionInspectionState,
  MissionScenario,
  RuleEvaluationResult,
  RuleMetricMap,
  SpatialAnchor,
  SpatialFrame,
  SpatialModelConfig,
  TelemetryReceipt,
  ToleranceRule,
  Vec3,
} from './types';

function fuseSeverity(
  anomalyProb: number,
  ruleResults: ReadonlyArray<RuleEvaluationResult>,
  config: SpatialModelConfig,
): InspectionSeverity {
  const failedCritical = ruleResults.some((r) => !r.passed && r.severity === 'CRITICAL');
  const failedWarn = ruleResults.some((r) => !r.passed && r.severity === 'WARN');
  if (failedCritical || anomalyProb >= config.decisionThreshold) {
    return 'CRITICAL';
  }
  if (failedWarn || anomalyProb >= config.warnThreshold) {
    return 'WARN';
  }
  return 'PASS';
}

function buildDiagnosticNarrative(
  compName: string,
  severity: InspectionSeverity,
  metrics: RuleMetricMap,
  failedRules: readonly RuleEvaluationResult[],
  anomalyProb: number,
  neighborId: string,
): { headline: string; summary: string; actions: string[] } {
  const failedIds = new Set(failedRules.map((r) => r.ruleId));

  if (severity === 'PASS') {
    return {
      headline: `${compName}: Nominal flight-ready geometry`,
      summary: `Planarity (${metrics.planarity_error_mm.toFixed(2)} mm), thermal delta (${metrics.thermal_delta_c >= 0 ? '+' : ''}${metrics.thermal_delta_c.toFixed(1)} C), and ${metrics.clearance_mm.toFixed(1)} mm clearance all stay inside engineering envelopes (ML risk ${(anomalyProb * 100).toFixed(1)}%).`,
      actions: [
        'Log spatial sign-off receipt into mission audit bundle.',
        'Proceed to next docking bay inspection waypoint.',
      ],
    };
  }

  const drivers: string[] = [];
  const actions: string[] = [];

  if (failedIds.has('TOL_PROTRUSION_MM')) {
    drivers.push(`localized protrusion of ${metrics.max_protrusion_mm.toFixed(1)} mm`);
    actions.push('Verify fastener torque and seat shear bolt flush below 10.0 mm ceiling.');
  }
  if (failedIds.has('TOL_PLANARITY_MM')) {
    drivers.push(`panel warp of ${metrics.planarity_error_mm.toFixed(2)} mm RMSE`);
    actions.push('Capture high-density 10 mm voxel rescan and inspect backing rib shims.');
  }
  if (failedIds.has('TOL_THERMAL_DELTA')) {
    drivers.push(
      `thermal delta of ${metrics.thermal_delta_c >= 0 ? '+' : ''}${metrics.thermal_delta_c.toFixed(1)} C`,
    );
    actions.push('Throttle adjacent coolant loop valve and re-verify IR delta below +/- 6.0 C.');
  }
  if (failedIds.has('TOL_CLEARANCE_MM')) {
    drivers.push(`clearance pinch (${metrics.clearance_mm.toFixed(1)} mm to ${neighborId})`);
    actions.push(`Halt berthing actuation and restore >= 25.0 mm envelope clearance to ${neighborId}.`);
  }
  if (failedIds.has('TOL_TILT_DEG')) {
    drivers.push(`surface tilt of ${metrics.surface_tilt_deg.toFixed(2)} deg`);
    actions.push('Re-index bracket alignment against forward docking datum.');
  }
  if (failedIds.has('TOL_DRIFT_ENVELOPE')) {
    drivers.push(
      `6-DoF pose drift (${metrics.pose_drift_mm.toFixed(1)} mm / ${metrics.angular_drift_deg.toFixed(2)} deg)`,
    );
    actions.push('Run PICO fiducial anchor recalibration before final clearance certification.');
  }

  if (drivers.length === 0) {
    drivers.push(`multimodal spatial anomaly probability ${(anomalyProb * 100).toFixed(1)}%`);
    actions.push('Inspect local depth patch manually and verify sensor illumination stability.');
  }

  const prefix = severity === 'CRITICAL' ? 'Critical fault' : 'Advisory warning';
  return {
    headline: `${prefix} on ${compName}: ${drivers[0]}`,
    summary: `Detected ${drivers.join(', ')} with scene-calibrated ML anomaly score ${(anomalyProb * 100).toFixed(1)}%. ${failedRules.length} of 6 engineering tolerance rules failed.`,
    actions,
  };
}

function buildTelemetryReceipts(
  frameId: string,
  metrics: RuleMetricMap,
  ruleResults: readonly RuleEvaluationResult[],
  voxelCount: number,
  anomalyProb: number,
  config: SpatialModelConfig,
): TelemetryReceipt[] {
  const ruleMap = new Map(ruleResults.map((r) => [r.ruleId, r]));

  const statusForRule = (ruleId: string): InspectionSeverity => {
    const r = ruleMap.get(ruleId);
    if (!r || r.passed) return 'PASS';
    return r.severity === 'CRITICAL' ? 'CRITICAL' : 'WARN';
  };

  return [
    {
      receiptId: 'RC-01',
      metricKey: 'planarity_error_mm',
      measuredDisplay: `${metrics.planarity_error_mm.toFixed(2)} mm (${voxelCount} voxels)`,
      thresholdDisplay: '<= 2.50 mm',
      status: statusForRule('TOL_PLANARITY_MM'),
      sourceFrameId: frameId,
      ruleId: 'TOL_PLANARITY_MM',
    },
    {
      receiptId: 'RC-02',
      metricKey: 'max_protrusion_mm',
      measuredDisplay: `${metrics.max_protrusion_mm.toFixed(2)} mm`,
      thresholdDisplay: '< 10.00 mm',
      status: statusForRule('TOL_PROTRUSION_MM'),
      sourceFrameId: frameId,
      ruleId: 'TOL_PROTRUSION_MM',
    },
    {
      receiptId: 'RC-03',
      metricKey: 'thermal_delta_c',
      measuredDisplay: `${metrics.thermal_delta_c >= 0 ? '+' : ''}${metrics.thermal_delta_c.toFixed(1)} C`,
      thresholdDisplay: '+/- 6.0 C',
      status: statusForRule('TOL_THERMAL_DELTA'),
      sourceFrameId: frameId,
      ruleId: 'TOL_THERMAL_DELTA',
    },
    {
      receiptId: 'RC-04',
      metricKey: 'clearance_mm',
      measuredDisplay: `${metrics.clearance_mm.toFixed(1)} mm`,
      thresholdDisplay: '>= 25.0 mm',
      status: statusForRule('TOL_CLEARANCE_MM'),
      sourceFrameId: frameId,
      ruleId: 'TOL_CLEARANCE_MM',
    },
    {
      receiptId: 'RC-05',
      metricKey: 'pose_drift_mm',
      measuredDisplay: `${metrics.pose_drift_mm.toFixed(2)} mm / ${metrics.angular_drift_deg.toFixed(2)} deg`,
      thresholdDisplay: '< 8.0 mm & < 3.0 deg',
      status: statusForRule('TOL_DRIFT_ENVELOPE'),
      sourceFrameId: frameId,
      ruleId: 'TOL_DRIFT_ENVELOPE',
    },
    {
      receiptId: 'RC-06',
      metricKey: 'ml_anomaly_prob',
      measuredDisplay: `${(anomalyProb * 100).toFixed(1)}%`,
      thresholdDisplay: `< ${(config.decisionThreshold * 100).toFixed(0)}% (warn ${(config.warnThreshold * 100).toFixed(0)}%)`,
      status:
        anomalyProb >= config.decisionThreshold
          ? 'CRITICAL'
          : anomalyProb >= config.warnThreshold
            ? 'WARN'
            : 'PASS',
      sourceFrameId: frameId,
    },
  ];
}

export interface MissionRuntimeContext {
  readonly scenario: MissionScenario;
  readonly modelConfig: SpatialModelConfig;
  readonly classifier: RegularizedSpatialClassifier;
  readonly evaluator: SafeRuleEvaluator;
  readonly rules: readonly ToleranceRule[];
  readonly state: MissionInspectionState;
}

export function runMissionInspection(
  scenario: MissionScenario,
  customRules?: readonly ToleranceRule[],
  modelConfig: SpatialModelConfig = DEFAULT_MODEL_CONFIG,
): MissionRuntimeContext {
  const rules = customRules ?? buildDefaultToleranceRules();
  const evaluator = new SafeRuleEvaluator();

  // 1. Run leak-free SceneGroupKFold CV on the multi-scene calibration dataset
  const calibrationRows = extractDatasetFeatures(
    scenario.calibrationFrames,
    scenario.voxelSizeM,
  );
  const cvResult = evaluateSceneCV(calibrationRows, modelConfig);

  // 2. Fit deployable regularized classifier on the calibration dataset to score live bay components
  const classifier = new RegularizedSpatialClassifier(modelConfig).fit(
    calibrationRows.map((r) => r.vector),
    calibrationRows.map((r) => r.defectLabel),
  );

  const cards: DiagnosticCard[] = [];
  const anchors: SpatialAnchor[] = [];
  const severityCounts: Record<InspectionSeverity, number> = {
    PASS: 0,
    WARN: 0,
    CRITICAL: 0,
  };

  for (let i = 0; i < scenario.components.length; i++) {
    const comp = scenario.components[i];
    const frame: SpatialFrame = {
      frameId: comp.frameId,
      sceneId: comp.sceneId,
      assetId: comp.id,
      timestampS: i * 1.25,
      pose: comp.measuredPose,
      localPointsM: comp.localPointsM,
      thermalDeltaC: comp.thermalDeltaC,
      illuminationScore: comp.illuminationScore,
      defectLabel: comp.expectedDefect,
    };

    const row = extractFrameFeatures(frame, scenario.voxelSizeM);
    const drift = computeSpatialDrift(comp.nominalPose, comp.measuredPose);
    const clearance = computeComponentClearance(
      comp.worldCenterM,
      comp.nearestNeighborId,
      comp.nearestNeighborBounds,
      comp.requiredClearanceMm,
    );

    const metrics: RuleMetricMap = {
      ...row.features,
      pose_drift_mm: drift.positionDriftMm,
      angular_drift_deg: drift.angularDriftDeg,
      clearance_mm: clearance.clearanceMm,
    };

    const [anomalyProb] = classifier.predictProba([row.vector]);
    const ruleResults = evaluator.evaluateRules(rules, metrics);
    const failedRules = ruleResults.filter((r) => !r.passed);
    const severity = fuseSeverity(anomalyProb, ruleResults, modelConfig);
    severityCounts[severity] += 1;

    const narrative = buildDiagnosticNarrative(
      comp.name,
      severity,
      metrics,
      failedRules,
      anomalyProb,
      comp.nearestNeighborId,
    );
    const receipts = buildTelemetryReceipts(
      comp.frameId,
      metrics,
      ruleResults,
      row.voxelCount,
      anomalyProb,
      modelConfig,
    );

    cards.push({
      componentId: comp.id,
      componentName: comp.name,
      bayZone: comp.bayZone,
      category: comp.category,
      frameId: comp.frameId,
      worldAnchorM: comp.worldCenterM,
      surfaceNormalUnit: row.surfaceNormalUnit,
      voxelCount: row.voxelCount,
      severity,
      anomalyProbability: anomalyProb,
      headline: narrative.headline,
      summary: narrative.summary,
      recommendedActions: narrative.actions,
      metrics,
      drift,
      clearance,
      ruleResults,
      receipts,
      isUserPlaced: false,
    });

    anchors.push({
      anchorId: `anchor_${comp.id}`,
      label: comp.name,
      componentId: comp.id,
      worldPositionM: comp.worldCenterM,
      surfaceNormalUnit: row.surfaceNormalUnit,
      severity,
      createdAtMs: i * 100,
      isUserPlaced: false,
    });
  }

  const semanticCacheKey = computeSemanticCacheKey({
    missionId: scenario.id,
    datasetFrameIds: [
      ...scenario.calibrationFrames.map((f) => f.frameId),
      ...scenario.components.map((c) => c.frameId),
    ],
    voxelSizeM: scenario.voxelSizeM,
    seed: scenario.seed,
    modelConfig,
    rules,
  });

  const state: MissionInspectionState = {
    missionId: scenario.id,
    missionName: scenario.name,
    stationBay: scenario.stationBay,
    voxelSizeM: scenario.voxelSizeM,
    semanticCacheKey,
    cvMetrics: cvResult.aggregateMetrics,
    foldMetrics: cvResult.foldMetrics,
    severityCounts,
    cards,
    anchors,
    rules,
  };

  return {
    scenario,
    modelConfig,
    classifier,
    evaluator,
    rules,
    state,
  };
}

export interface PlaceAnchorRequest {
  readonly anchorNumber: number;
  readonly worldPositionM: Vec3;
  readonly surfaceNormalUnit: Vec3;
  readonly hostComponentId?: string | null;
  readonly createdAtMs?: number;
}

/**
 * Deterministically inspect a user-dropped 3D spatial anchor on any surface in the scene.
 */
export function inspectCustomSpatialAnchor(
  ctx: MissionRuntimeContext,
  req: PlaceAnchorRequest,
): { card: DiagnosticCard; anchor: SpatialAnchor } {
  const anchorId = `custom_anchor_${String(req.anchorNumber).padStart(2, '0')}`;
  const frameId = `${ctx.scenario.id}__${anchorId}`;
  const cleanNormal = normalizeVec3(req.surfaceNormalUnit);

  // Determine nearest hardware component to measure clearance & contextual thermal coupling
  let nearestComp: HardwareComponentSpec = ctx.scenario.components[0];
  let nearestDistM = Infinity;
  for (const comp of ctx.scenario.components) {
    const d = vec3Distance(req.worldPositionM, comp.worldCenterM);
    if (d < nearestDistM) {
      nearestDistM = d;
      nearestComp = comp;
    }
  }

  const clearance = computeComponentClearance(
    req.worldPositionM,
    nearestComp.id,
    nearestComp.boundingBox,
    25.0,
  );

  // Derive deterministic seed from spatial coordinates so identical clicks produce identical telemetry
  const coordHash = Math.abs(
    Math.round(req.worldPositionM[0] * 1000) * 73856093 ^
      Math.round(req.worldPositionM[1] * 1000) * 19349663 ^
      Math.round(req.worldPositionM[2] * 1000) * 83492791,
  );

  // Inherit realistic defect severity if dropped directly onto a hot or damaged module
  const thermalProximity = Math.exp(-nearestDistM * 1.4);
  const thermalDeltaC = Number(
    (nearestComp.thermalDeltaC * thermalProximity + ((coordHash % 15) - 7) * 0.12).toFixed(2),
  );
  const signature: PatchSignature =
    nearestDistM < 0.75 && nearestComp.expectedDefect === 1
      ? Math.abs(thermalDeltaC) > 7
        ? 'critical_warp'
        : 'critical_protrusion'
      : nearestDistM < 0.9 && Math.abs(thermalDeltaC) > 3.5
        ? 'warn_tilt'
        : 'nominal';

  const localPointsM = generateSyntheticDepthPatch(coordHash + req.anchorNumber * 31, signature, 128);
  const nominalPose = {
    positionM: req.worldPositionM,
    quaternionXYZW: [0, 0, 0, 1] as const,
  };
  const driftMmOffset = ((coordHash % 24) - 12) * 0.18;
  const measuredPose = {
    positionM: [
      req.worldPositionM[0] + driftMmOffset / 1000,
      req.worldPositionM[1] + ((coordHash % 11) - 5) * 0.00025,
      req.worldPositionM[2],
    ] as const,
    quaternionXYZW: [0, 0, 0, 1] as const,
  };

  const frame: SpatialFrame = {
    frameId,
    sceneId: `${ctx.scenario.id}_custom_pin`,
    assetId: anchorId,
    timestampS: (req.createdAtMs ?? 0) / 1000,
    pose: measuredPose,
    localPointsM,
    thermalDeltaC,
    illuminationScore: 0.86,
    defectLabel: signature === 'nominal' ? 0 : 1,
  };

  const row = extractFrameFeatures(frame, ctx.scenario.voxelSizeM);
  const drift = computeSpatialDrift(nominalPose, measuredPose);

  // For a surface-mounted pin, use envelope clearance against the nearest non-host module
  // unless it was dropped strictly inside a hazard pinch zone
  const effectiveClearance =
    req.hostComponentId && req.hostComponentId === nearestComp.id
      ? computeComponentClearance(
          req.worldPositionM,
          nearestComp.nearestNeighborId,
          nearestComp.nearestNeighborBounds,
          25.0,
        )
      : clearance;

  const metrics: RuleMetricMap = {
    ...row.features,
    pose_drift_mm: drift.positionDriftMm,
    angular_drift_deg: drift.angularDriftDeg,
    clearance_mm: Math.max(0, effectiveClearance.clearanceMm),
  };

  const [anomalyProb] = ctx.classifier.predictProba([row.vector]);
  const ruleResults = ctx.evaluator.evaluateRules(ctx.rules, metrics);
  const failedRules = ruleResults.filter((r) => !r.passed);
  const severity = fuseSeverity(anomalyProb, ruleResults, ctx.modelConfig);

  const label = `Pinned Probe #${String(req.anchorNumber).padStart(2, '0')} (${nearestComp.bayZone})`;
  const narrative = buildDiagnosticNarrative(
    label,
    severity,
    metrics,
    failedRules,
    anomalyProb,
    effectiveClearance.targetComponentId,
  );
  const receipts = buildTelemetryReceipts(
    frameId,
    metrics,
    ruleResults,
    row.voxelCount,
    anomalyProb,
    ctx.modelConfig,
  );

  const card: DiagnosticCard = {
    componentId: anchorId,
    componentName: label,
    bayZone: nearestComp.bayZone,
    category: 'custom_anchor',
    frameId,
    worldAnchorM: req.worldPositionM,
    surfaceNormalUnit: cleanNormal,
    voxelCount: row.voxelCount,
    severity,
    anomalyProbability: anomalyProb,
    headline: narrative.headline,
    summary: narrative.summary,
    recommendedActions: narrative.actions,
    metrics,
    drift,
    clearance: effectiveClearance,
    ruleResults,
    receipts,
    isUserPlaced: true,
  };

  const anchor: SpatialAnchor = {
    anchorId,
    label,
    componentId: anchorId,
    worldPositionM: req.worldPositionM,
    surfaceNormalUnit: cleanNormal,
    severity,
    createdAtMs: req.createdAtMs ?? Date.now(),
    isUserPlaced: true,
  };

  return { card, anchor };
}

/**
 * Deterministic Spatial AI Copilot answering operator queries strictly from
 * verified telemetry receipts — zero fabricated numbers or speculation.
 */
export function answerCopilotQuery(
  query: string,
  state: MissionInspectionState,
  selectedComponentId: string | null,
): CopilotAnswer {
  const q = query.trim().toLowerCase();
  const cards = state.cards;
  const selected =
    cards.find((c) => c.componentId === selectedComponentId) ?? cards[0] ?? null;

  if (q.includes('thermal') || q.includes('heat') || q.includes('temp') || q.includes('hot')) {
    const sorted = [...cards].sort(
      (a, b) => Math.abs(b.metrics.thermal_delta_c) - Math.abs(a.metrics.thermal_delta_c),
    );
    const breaches = sorted.filter((c) => Math.abs(c.metrics.thermal_delta_c) > 6.0);
    const top = sorted[0];
    const cited = (breaches.length > 0 ? breaches : [top])
      .slice(0, 3)
      .flatMap((c) => c.receipts.filter((r) => r.metricKey === 'thermal_delta_c'));
    return {
      query,
      headline:
        breaches.length > 0
          ? `${breaches.length} thermal tolerance breach(es) detected across ${state.stationBay}`
          : `All ${cards.length} inspected modules are inside +/- 6.0 C thermal bounds`,
      body:
        breaches.length > 0
          ? `Highest thermal anomaly is ${top.componentName} at ${top.metrics.thermal_delta_c >= 0 ? '+' : ''}${top.metrics.thermal_delta_c.toFixed(1)} C (limit +/- 6.0 C). Focus viewport on ${top.bayZone} and inspect louver/coolant telemetry.`
          : `Peak thermal delta is ${top.componentName} at ${top.metrics.thermal_delta_c >= 0 ? '+' : ''}${top.metrics.thermal_delta_c.toFixed(1)} C, safely below the 6.0 C trip threshold.`,
      citedReceipts: cited,
      focusComponentId: top ? top.componentId : null,
    };
  }

  if (q.includes('clearance') || q.includes('collision') || q.includes('pinch') || q.includes('gap')) {
    const sorted = [...cards].sort((a, b) => a.metrics.clearance_mm - b.metrics.clearance_mm);
    const breaches = sorted.filter((c) => c.clearance.breached);
    const tightest = sorted[0];
    const cited = (breaches.length > 0 ? breaches : [tightest])
      .slice(0, 3)
      .flatMap((c) => c.receipts.filter((r) => r.metricKey === 'clearance_mm'));
    return {
      query,
      headline:
        breaches.length > 0
          ? `${breaches.length} clearance envelope breach(es) below 25.0 mm minimum`
          : `Clearance envelope verified across all ${cards.length} modules`,
      body:
        breaches.length > 0
          ? `Tightest envelope is ${tightest.componentName} at ${tightest.clearance.clearanceMm.toFixed(1)} mm to ${tightest.clearance.targetComponentId} (margin ${tightest.clearance.marginMm.toFixed(1)} mm). Hold automated docking latches until cleared.`
          : `Minimum measured clearance is ${tightest.clearance.clearanceMm.toFixed(1)} mm at ${tightest.componentName} (+${tightest.clearance.marginMm.toFixed(1)} mm safety margin).`,
      citedReceipts: cited,
      focusComponentId: tightest ? tightest.componentId : null,
    };
  }

  if (q.includes('drift') || q.includes('pose') || q.includes('6dof') || q.includes('6-dof') || q.includes('align')) {
    const sorted = [...cards].sort((a, b) => b.drift.positionDriftMm - a.drift.positionDriftMm);
    const drifted = sorted.filter((c) => c.drift.status !== 'NOMINAL');
    const worst = sorted[0];
    const cited = (drifted.length > 0 ? drifted : [worst])
      .slice(0, 3)
      .flatMap((c) => c.receipts.filter((r) => r.metricKey === 'pose_drift_mm'));
    return {
      query,
      headline:
        drifted.length > 0
          ? `${drifted.length} node(s) show 6-DoF pose drift above nominal`
          : `All ${cards.length} nodes maintain nominal 6-DoF alignment`,
      body: `Peak spatial drift is ${worst.componentName} at ${worst.drift.positionDriftMm.toFixed(2)} mm translation and ${worst.drift.angularDriftDeg.toFixed(2)} deg orientation error (${worst.drift.status}).`,
      citedReceipts: cited,
      focusComponentId: worst ? worst.componentId : null,
    };
  }

  if (q.includes('critical') || q.includes('fault') || q.includes('fail') || q.includes('summary') || q.includes('status')) {
    const criticals = cards.filter((c) => c.severity === 'CRITICAL');
    const warns = cards.filter((c) => c.severity === 'WARN');
    const top = criticals[0] ?? warns[0] ?? cards[0];
    const cited = (criticals.length > 0 ? criticals : [top])
      .slice(0, 2)
      .flatMap((c) => c.receipts.filter((r) => r.status !== 'PASS').slice(0, 2));
    return {
      query,
      headline: `Mission audit: ${state.severityCounts.CRITICAL} CRITICAL, ${state.severityCounts.WARN} WARN, ${state.severityCounts.PASS} PASS`,
      body:
        criticals.length > 0
          ? `Priority triage targets: ${criticals.map((c) => `${c.componentName} (${c.bayZone})`).join('; ')}. Scene-grouped CV model holds AUROC ${(state.cvMetrics.auroc * 100).toFixed(1)}% / F1 ${(state.cvMetrics.f1 * 100).toFixed(1)}% across ${state.foldMetrics.length} disjoint bay folds.`
          : `Zero critical faults detected across ${cards.length} inspected modules. Scene-grouped CV model AUROC is ${(state.cvMetrics.auroc * 100).toFixed(1)}%.`,
      citedReceipts: cited.length > 0 ? cited : top ? top.receipts.slice(0, 2) : [],
      focusComponentId: top ? top.componentId : null,
    };
  }

  if (selected) {
    return {
      query,
      headline: `Selected node diagnostic: ${selected.componentName} (${selected.severity})`,
      body: `${selected.summary} Next action: ${selected.recommendedActions[0]}`,
      citedReceipts: selected.receipts.slice(0, 4),
      focusComponentId: selected.componentId,
    };
  }

  return {
    query,
    headline: 'No spatial component currently selected',
    body: 'Select a 3D hardware beacon in the viewport or switch to Drop Anchor Mode to inspect any surface.',
    citedReceipts: [],
    focusComponentId: null,
  };
}
