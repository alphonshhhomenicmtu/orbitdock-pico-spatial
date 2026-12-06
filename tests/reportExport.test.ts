import { describe, expect, it } from 'vitest';
import { DEFAULT_MODEL_CONFIG } from '../src/engine/anomalyModel';
import { runMissionInspection } from '../src/engine/diagnosticsEngine';
import { buildMissionCatalog } from '../src/engine/missionCatalog';
import {
  buildSignedInspectionReport,
  computeSemanticCacheKey,
  sha256Hex,
  verifySignedInspectionReport,
} from '../src/engine/reportExport';
import { buildDefaultToleranceRules } from '../src/engine/ruleEngine';

describe('reportExport — RFC 6234 SHA-256, semantic cache keys & signed manifests', () => {
  it('matches official NIST FIPS 180-4 SHA-256 test vectors exactly', () => {
    expect(sha256Hex('')).toBe(
      'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    );
    expect(sha256Hex('abc')).toBe(
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    );
    expect(sha256Hex('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq')).toBe(
      '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
    );
  });

  it('produces distinct semantic cache keys for distinct datasets, rules, and hyperparameters', () => {
    const rules = buildDefaultToleranceRules();
    const base = {
      missionId: 'orbitdock-ring-alpha',
      datasetFrameIds: ['f_01', 'f_02'],
      voxelSizeM: 0.02,
      seed: 42,
      modelConfig: DEFAULT_MODEL_CONFIG,
      rules,
    };
    const keyBase = computeSemanticCacheKey(base);
    expect(keyBase).toMatch(/^[0-9a-f]{64}$/);

    // Same inputs -> identical key
    expect(computeSemanticCacheKey(base)).toBe(keyBase);

    // Changing any semantic field MUST alter the digest (prevents dataset collision)
    expect(computeSemanticCacheKey({ ...base, missionId: 'orbitdock-thermal-beta' })).not.toBe(keyBase);
    expect(computeSemanticCacheKey({ ...base, datasetFrameIds: ['f_01', 'f_03'] })).not.toBe(keyBase);
    expect(computeSemanticCacheKey({ ...base, voxelSizeM: 0.04 })).not.toBe(keyBase);
    expect(computeSemanticCacheKey({ ...base, seed: 99 })).not.toBe(keyBase);
    expect(
      computeSemanticCacheKey({
        ...base,
        modelConfig: { ...DEFAULT_MODEL_CONFIG, l2Reg: 2.5 },
      }),
    ).not.toBe(keyBase);
    expect(
      computeSemanticCacheKey({
        ...base,
        rules: [{ ...rules[0], severity: 'WARN' }, ...rules.slice(1)],
      }),
    ).not.toBe(keyBase);
  });

  it('rejects top-level and nested runtime-only parameters inside semantic cache keys', () => {
    const base = {
      missionId: 'orbitdock-ring-alpha',
      datasetFrameIds: ['f_01'],
      voxelSizeM: 0.02,
      seed: 42,
      modelConfig: DEFAULT_MODEL_CONFIG,
      rules: buildDefaultToleranceRules(),
    };

    expect(() =>
      computeSemanticCacheKey({ ...base, extraSemantic: { batch_size: 32 } }),
    ).toThrow(/Runtime-only/);
    expect(() =>
      computeSemanticCacheKey({ ...base, extraSemantic: { device: 'mps' } }),
    ).toThrow(/Runtime-only/);
    expect(() =>
      computeSemanticCacheKey({ ...base, extraSemantic: { nested: { num_workers: 4 } } }),
    ).toThrow(/Runtime-only/);
    expect(() =>
      computeSemanticCacheKey({ ...base, extraSemantic: { nested: { fps: 90 } } }),
    ).toThrow(/Runtime-only/);
  });

  it('signs and verifies inspection reports and detects any post-export tampering', () => {
    const mission = buildMissionCatalog()[0];
    const ctx = runMissionInspection(mission);
    const fixedTime = '2026-12-06T12:00:00.000Z';

    const reportA = buildSignedInspectionReport(ctx.state, fixedTime);
    const reportB = buildSignedInspectionReport(ctx.state, fixedTime);

    expect(reportA.reportSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(reportA.reportSha256).toBe(reportB.reportSha256);
    expect(verifySignedInspectionReport(reportA)).toBe(true);
    expect(reportA.payload.overlays).toHaveLength(6);

    // Tamper with a single severity count -> verification must fail
    const tampered = {
      ...reportA,
      payload: {
        ...reportA.payload,
        severityCounts: {
          ...reportA.payload.severityCounts,
          CRITICAL: 0,
        },
      },
    };
    expect(verifySignedInspectionReport(tampered)).toBe(false);
  });
});
