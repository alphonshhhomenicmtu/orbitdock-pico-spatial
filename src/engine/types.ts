export type Vec3 = readonly [number, number, number];
export type QuatXYZW = readonly [number, number, number, number];

export interface Pose6DoF {
  readonly positionM: Vec3;
  readonly quaternionXYZW: QuatXYZW;
}

export interface BoundingBox3D {
  readonly min: Vec3;
  readonly max: Vec3;
}

export interface Ray3D {
  readonly origin: Vec3;
  readonly direction: Vec3;
}

export interface PlaneFitResult {
  readonly centroidM: Vec3;
  readonly normalUnit: Vec3;
  readonly planarityRmseM: number;
  readonly maxDeviationM: number;
  readonly curvatureRatio: number;
  readonly degenerateRank: boolean;
}

export type DriftStatus = 'NOMINAL' | 'DRIFT_WARN' | 'DRIFT_CRITICAL';

export interface SpatialDriftReport {
  readonly positionDeltaM: Vec3;
  readonly positionDriftMm: number;
  readonly angularDriftDeg: number;
  readonly status: DriftStatus;
}

export interface ClearanceReport {
  readonly targetComponentId: string;
  readonly closestPointM: Vec3;
  readonly clearanceMm: number;
  readonly requiredMinMm: number;
  readonly marginMm: number;
  readonly breached: boolean;
}

export const FEATURE_NAMES = [
  'planarity_error_mm',
  'max_protrusion_mm',
  'surface_tilt_deg',
  'curvature_ratio',
  'valid_point_ratio',
  'voxel_density_ratio',
  'thermal_delta_c',
  'illumination_score',
] as const;

export type FeatureName = (typeof FEATURE_NAMES)[number];

export type TelemetryFeatureMap = Record<FeatureName, number>;

export const EXTENDED_RULE_VARIABLES = [
  ...FEATURE_NAMES,
  'pose_drift_mm',
  'angular_drift_deg',
  'clearance_mm',
] as const;

export type RuleVariableName = (typeof EXTENDED_RULE_VARIABLES)[number];
export type RuleMetricMap = Record<RuleVariableName, number>;

export interface SpatialFrame {
  readonly frameId: string;
  readonly sceneId: string;
  readonly assetId: string;
  readonly timestampS: number;
  readonly pose: Pose6DoF;
  readonly localPointsM: ReadonlyArray<Vec3>;
  readonly thermalDeltaC: number;
  readonly illuminationScore: number;
  readonly defectLabel: 0 | 1;
}

export interface FrameFeatureRow {
  readonly frameId: string;
  readonly sceneId: string;
  readonly assetId: string;
  readonly worldAnchorM: Vec3;
  readonly surfaceNormalUnit: Vec3;
  readonly voxelCount: number;
  readonly features: TelemetryFeatureMap;
  readonly vector: readonly number[];
  readonly defectLabel: 0 | 1;
}

export type RuleSeverity = 'WARN' | 'CRITICAL';
export type InspectionSeverity = 'PASS' | 'WARN' | 'CRITICAL';

export interface ToleranceRule {
  readonly ruleId: string;
  readonly description: string;
  readonly expression: string;
  readonly severity: RuleSeverity;
}

export interface RuleEvaluationResult {
  readonly ruleId: string;
  readonly description: string;
  readonly passed: boolean;
  readonly severity: RuleSeverity;
  readonly expression: string;
}

export interface SpatialModelConfig {
  readonly nSplits: number;
  readonly l2Reg: number;
  readonly learningRate: number;
  readonly maxIter: number;
  readonly tol: number;
  readonly decisionThreshold: number;
  readonly warnThreshold: number;
  readonly seed: number;
}

export interface ClassificationMetrics {
  readonly auroc: number;
  readonly f1: number;
  readonly precision: number;
  readonly recall: number;
  readonly brier: number;
}

export interface FoldMetrics extends ClassificationMetrics {
  readonly foldIndex: number;
  readonly valScenes: readonly string[];
  readonly nTrain: number;
  readonly nVal: number;
}

export interface CVEvaluationResult {
  readonly foldMetrics: readonly FoldMetrics[];
  readonly aggregateMetrics: ClassificationMetrics;
  readonly oofProbabilitiesByFrameId: Readonly<Record<string, number>>;
}

export type InputMode =
  | 'emulator_mouse'
  | 'pico_controller'
  | 'hand_pinch'
  | 'gaze_dwell';

export type GestureState =
  | 'IDLE'
  | 'HOVERING'
  | 'DWELL_ARMING'
  | 'ARMED'
  | 'CONFIRMED'
  | 'COOLDOWN';

export interface GestureConfig {
  readonly dwellDurationMs: number;
  readonly cooldownMs: number;
  readonly jitterRadiusMm: number;
  readonly requireDwellForSelect: boolean;
}

export interface GestureTransition {
  readonly timestampMs: number;
  readonly from: GestureState;
  readonly to: GestureState;
  readonly reason: string;
  readonly targetId: string | null;
}

export interface GestureSnapshot {
  readonly state: GestureState;
  readonly inputMode: InputMode;
  readonly activeTargetId: string | null;
  readonly confirmedTargetId: string | null;
  readonly dwellProgress: number;
  readonly dwellElapsedMs: number;
  readonly jitterMm: number;
  readonly suppressedMisclicks: number;
  readonly confirmedSelections: number;
  readonly lastReason: string;
}

export type HardwareCategory =
  | 'docking_ring'
  | 'thermal_radiator'
  | 'coolant_manifold'
  | 'avionics_bay'
  | 'fastener_plate'
  | 'gimbal_coupling'
  | 'custom_anchor';

export interface HardwareComponentSpec {
  readonly id: string;
  readonly name: string;
  readonly bayZone: string;
  readonly category: HardwareCategory;
  readonly frameId: string;
  readonly sceneId: string;
  readonly nominalPose: Pose6DoF;
  readonly measuredPose: Pose6DoF;
  readonly worldCenterM: Vec3;
  readonly boundingBox: BoundingBox3D;
  readonly requiredClearanceMm: number;
  readonly nearestNeighborBounds: BoundingBox3D;
  readonly nearestNeighborId: string;
  readonly localPointsM: ReadonlyArray<Vec3>;
  readonly thermalDeltaC: number;
  readonly illuminationScore: number;
  readonly expectedDefect: 0 | 1;
  readonly cameraPresetPos: Vec3;
  readonly cameraPresetTarget: Vec3;
}

export interface TelemetryReceipt {
  readonly receiptId: string;
  readonly metricKey: string;
  readonly measuredDisplay: string;
  readonly thresholdDisplay: string;
  readonly status: InspectionSeverity;
  readonly sourceFrameId: string;
  readonly ruleId?: string;
}

export interface DiagnosticCard {
  readonly componentId: string;
  readonly componentName: string;
  readonly bayZone: string;
  readonly category: HardwareCategory;
  readonly frameId: string;
  readonly worldAnchorM: Vec3;
  readonly surfaceNormalUnit: Vec3;
  readonly voxelCount: number;
  readonly severity: InspectionSeverity;
  readonly anomalyProbability: number;
  readonly headline: string;
  readonly summary: string;
  readonly recommendedActions: readonly string[];
  readonly metrics: RuleMetricMap;
  readonly drift: SpatialDriftReport;
  readonly clearance: ClearanceReport;
  readonly ruleResults: readonly RuleEvaluationResult[];
  readonly receipts: readonly TelemetryReceipt[];
  readonly isUserPlaced: boolean;
}

export interface SpatialAnchor {
  readonly anchorId: string;
  readonly label: string;
  readonly componentId: string;
  readonly worldPositionM: Vec3;
  readonly surfaceNormalUnit: Vec3;
  readonly severity: InspectionSeverity;
  readonly createdAtMs: number;
  readonly isUserPlaced: boolean;
}

export interface MissionScenario {
  readonly id: string;
  readonly name: string;
  readonly subtitle: string;
  readonly stationBay: string;
  readonly voxelSizeM: number;
  readonly seed: number;
  readonly components: readonly HardwareComponentSpec[];
  readonly calibrationFrames: readonly SpatialFrame[];
}

export interface CopilotAnswer {
  readonly query: string;
  readonly headline: string;
  readonly body: string;
  readonly citedReceipts: readonly TelemetryReceipt[];
  readonly focusComponentId: string | null;
}

export interface MissionInspectionState {
  readonly missionId: string;
  readonly missionName: string;
  readonly stationBay: string;
  readonly voxelSizeM: number;
  readonly semanticCacheKey: string;
  readonly cvMetrics: ClassificationMetrics;
  readonly foldMetrics: readonly FoldMetrics[];
  readonly severityCounts: Readonly<Record<InspectionSeverity, number>>;
  readonly cards: readonly DiagnosticCard[];
  readonly anchors: readonly SpatialAnchor[];
  readonly rules: readonly ToleranceRule[];
}

export interface PicoOverlayAnchorManifest {
  readonly anchorId: string;
  readonly frameId: string;
  readonly componentId: string;
  readonly label: string;
  readonly worldAnchorM: Vec3;
  readonly surfaceNormalUnit: Vec3;
  readonly severity: InspectionSeverity;
  readonly anomalyProbability: number;
  readonly failedRuleIds: readonly string[];
  readonly isUserPlaced: boolean;
}

export interface InspectionReportPayload {
  readonly schemaVersion: string;
  readonly generatedAtIso: string;
  readonly missionId: string;
  readonly missionName: string;
  readonly stationBay: string;
  readonly semanticCacheKey: string;
  readonly totalInspectedNodes: number;
  readonly customAnchorCount: number;
  readonly severityCounts: Readonly<Record<InspectionSeverity, number>>;
  readonly cvAggregateMetrics: ClassificationMetrics;
  readonly rules: readonly ToleranceRule[];
  readonly overlays: readonly PicoOverlayAnchorManifest[];
  readonly diagnostics: readonly DiagnosticCard[];
}

export interface SignedInspectionReport {
  readonly reportSha256: string;
  readonly payload: InspectionReportPayload;
}
