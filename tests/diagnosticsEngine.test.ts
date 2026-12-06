import { describe, expect, it } from 'vitest';
import {
  answerCopilotQuery,
  inspectCustomSpatialAnchor,
  runMissionInspection,
} from '../src/engine/diagnosticsEngine';
import { buildMissionCatalog } from '../src/engine/missionCatalog';

describe('diagnosticsEngine — mission inspection, custom anchors & cited AI copilot', () => {
  const catalog = buildMissionCatalog();

  it('runs all 3 orbital missions deterministically with calibrated CV metrics', () => {
    expect(catalog).toHaveLength(3);
    for (const mission of catalog) {
      const runA = runMissionInspection(mission);
      const runB = runMissionInspection(mission);
      expect(runA.state.semanticCacheKey).toBe(runB.state.semanticCacheKey);
      expect(runA.state.cards).toHaveLength(6);
      expect(runA.state.anchors).toHaveLength(6);
      expect(runA.state.cvMetrics.auroc).toBeGreaterThanOrEqual(0.9);
      const totalSev =
        runA.state.severityCounts.PASS +
        runA.state.severityCounts.WARN +
        runA.state.severityCounts.CRITICAL;
      expect(totalSev).toBe(6);
    }
  });

  it('produces exact severity triage and 6 cited telemetry receipts per component on Mission 01', () => {
    const ctx = runMissionInspection(catalog[0]);
    expect(ctx.state.severityCounts.CRITICAL).toBe(3);
    expect(ctx.state.severityCounts.WARN).toBe(1);
    expect(ctx.state.severityCounts.PASS).toBe(2);

    for (const card of ctx.state.cards) {
      expect(card.receipts).toHaveLength(6);
      expect(card.recommendedActions.length).toBeGreaterThan(0);
      expect(card.receipts.map((r) => r.receiptId)).toEqual([
        'RC-01',
        'RC-02',
        'RC-03',
        'RC-04',
        'RC-05',
        'RC-06',
      ]);
      expect(card.receipts.every((r) => r.sourceFrameId === card.frameId)).toBe(true);
    }
  });

  it('inspects user-placed 3D spatial anchors deterministically based on hit coordinates', () => {
    const ctx = runMissionInspection(catalog[0]);
    const hotPoint = [-2.42, 2.02, -1.02] as const; // directly on hot port radiator
    const pinA = inspectCustomSpatialAnchor(ctx, {
      anchorNumber: 1,
      worldPositionM: hotPoint,
      surfaceNormalUnit: [1, 0, 0],
      hostComponentId: 'therm_rad_02',
      createdAtMs: 1000,
    });
    const pinB = inspectCustomSpatialAnchor(ctx, {
      anchorNumber: 1,
      worldPositionM: hotPoint,
      surfaceNormalUnit: [1, 0, 0],
      hostComponentId: 'therm_rad_02',
      createdAtMs: 1000,
    });

    expect(pinA.card.isUserPlaced).toBe(true);
    expect(pinA.card.severity).toBe('CRITICAL');
    expect(pinA.card.metrics).toEqual(pinB.card.metrics);
    expect(pinA.anchor.anchorId).toBe('custom_anchor_01');
  });

  it('answers thermal, clearance, drift, and critical summary copilot queries with cited receipts', () => {
    const ctx = runMissionInspection(catalog[0]);

    const thermal = answerCopilotQuery('Show thermal breaches', ctx.state, 'dock_ring_01');
    expect(thermal.focusComponentId).toBe('therm_rad_02');
    expect(thermal.citedReceipts.length).toBeGreaterThan(0);
    expect(thermal.citedReceipts[0].metricKey).toBe('thermal_delta_c');

    const clearance = answerCopilotQuery('Verify clearance pinch', ctx.state, 'dock_ring_01');
    expect(clearance.focusComponentId).toBe('fastener_plt_05');
    expect(clearance.citedReceipts[0].metricKey).toBe('clearance_mm');

    const drift = answerCopilotQuery('Summarize 6-DoF pose drift', ctx.state, 'dock_ring_01');
    expect(drift.citedReceipts.length).toBeGreaterThan(0);
    expect(drift.citedReceipts[0].metricKey).toBe('pose_drift_mm');

    const summary = answerCopilotQuery('Critical fault summary', ctx.state, 'dock_ring_01');
    expect(summary.headline).toContain('3 CRITICAL');
    expect(summary.citedReceipts.length).toBeGreaterThan(0);

    const selected = answerCopilotQuery('Inspect active module', ctx.state, 'avionics_bay_04');
    expect(selected.focusComponentId).toBe('avionics_bay_04');
    expect(selected.headline).toContain('PASS');
  });
});
