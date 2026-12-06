import { describe, expect, it } from 'vitest';
import {
  RuleSecurityError,
  SafeRuleEvaluator,
  buildDefaultToleranceRules,
} from '../src/engine/ruleEngine';
import { RuleMetricMap } from '../src/engine/types';

const NOMINAL_METRICS: RuleMetricMap = {
  planarity_error_mm: 0.9,
  max_protrusion_mm: 2.2,
  surface_tilt_deg: 0.7,
  curvature_ratio: 0.002,
  valid_point_ratio: 1.0,
  voxel_density_ratio: 0.75,
  thermal_delta_c: 1.2,
  illumination_score: 0.88,
  pose_drift_mm: 1.4,
  angular_drift_deg: 0.4,
  clearance_mm: 48.0,
};

describe('ruleEngine — AST-whitelisted zero-eval tolerance rule parser', () => {
  const evaluator = new SafeRuleEvaluator();

  it('passes all default aerospace tolerance rules on nominal metrics', () => {
    const rules = buildDefaultToleranceRules();
    const results = evaluator.evaluateRules(rules, NOMINAL_METRICS);
    expect(results).toHaveLength(6);
    expect(results.every((r) => r.passed)).toBe(true);
  });

  it('flags breached planarity, thermal, and clearance rules accurately', () => {
    const faulty: RuleMetricMap = {
      ...NOMINAL_METRICS,
      planarity_error_mm: 4.1,
      thermal_delta_c: -9.5,
      clearance_mm: 14.0,
    };
    const results = evaluator.evaluateRules(buildDefaultToleranceRules(), faulty);
    const failedIds = results.filter((r) => !r.passed).map((r) => r.ruleId);
    expect(failedIds).toContain('TOL_PLANARITY_MM');
    expect(failedIds).toContain('TOL_THERMAL_DELTA');
    expect(failedIds).toContain('TOL_CLEARANCE_MM');
  });

  it('supports chained comparisons, arithmetic, unary ops, and whitelisted math calls', () => {
    expect(evaluator.evaluateExpression('0.0 <= thermal_delta_c <= 6.0', NOMINAL_METRICS)).toBe(true);
    expect(evaluator.evaluateExpression('5.0 <= thermal_delta_c <= 6.0', NOMINAL_METRICS)).toBe(false);
    expect(
      evaluator.evaluateExpression(
        'sqrt(planarity_error_mm * 4.0) < max(2.0, round(max_protrusion_mm, 1))',
        NOMINAL_METRICS,
      ),
    ).toBe(true);
    expect(
      evaluator.evaluateExpression('not (abs(-thermal_delta_c) > 6.0)', NOMINAL_METRICS),
    ).toBe(true);
  });

  it('blocks code injection, dunder access, attribute traversal, and arbitrary functions', () => {
    const malicious = [
      "eval('1 + 1') == 2",
      "Function('return 1')() == 1",
      "__import__('os').system('id')",
      'process.exit(1)',
      '_private_var < 1',
      'planarity_error_mm <= 2.5; alert(1)',
      'window[0] == 1',
      'unknown_metric < 5.0',
      '1 + 2',
    ];
    for (const expr of malicious) {
      expect(() => evaluator.evaluateExpression(expr, NOMINAL_METRICS)).toThrow(
        RuleSecurityError,
      );
    }
  });

  it('blocks short-circuited unknown variables at parse time', () => {
    const bypassVectors = [
      'planarity_error_mm <= 2.5 or ghost_var < 1.0',
      'planarity_error_mm > 999.0 and ghost_var < 1.0',
      '1.0 < 0.0 < ghost_var',
      'abs(planarity_error_mm) <= 5.0 or abs(disallowed_metric) < 2.0',
    ];
    for (const expr of bypassVectors) {
      expect(() => evaluator.parse(expr)).toThrow(RuleSecurityError);
      expect(() => evaluator.evaluateExpression(expr, NOMINAL_METRICS)).toThrow(
        RuleSecurityError,
      );
    }
  });

  it('enforces per-function arity and round() digit bounds at parse/eval time', () => {
    expect(() => evaluator.parse('abs(planarity_error_mm, 2.0) < 5.0')).toThrow(RuleSecurityError);
    expect(() => evaluator.parse('sqrt() < 1.0')).toThrow(RuleSecurityError);
    expect(() => evaluator.parse('round(planarity_error_mm, 1, 2) < 5.0')).toThrow(RuleSecurityError);
    expect(() =>
      evaluator.evaluateExpression('round(planarity_error_mm, 25) < 5.0', NOMINAL_METRICS),
    ).toThrow(RuleSecurityError);
  });

  it('guards division by zero, negative sqrt domain, and expression/AST size caps', () => {
    expect(() =>
      evaluator.evaluateExpression('planarity_error_mm / 0.0 < 1.0', NOMINAL_METRICS),
    ).toThrow(RangeError);
    expect(() =>
      evaluator.evaluateExpression('sqrt(-planarity_error_mm) < 1.0', NOMINAL_METRICS),
    ).toThrow(RangeError);

    const tooLong = `planarity_error_mm < ${'1 + '.repeat(90)}1`;
    expect(() => evaluator.parse(tooLong)).toThrow(RuleSecurityError);

    const tooManyNodes = `planarity_error_mm < ${Array.from({ length: 40 }, () => '1').join('+')}`;
    expect(() => evaluator.parse(tooManyNodes)).toThrow(RuleSecurityError);
  });
});
