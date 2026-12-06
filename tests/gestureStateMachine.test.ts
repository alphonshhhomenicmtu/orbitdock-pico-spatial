import { describe, expect, it } from 'vitest';
import { SpatialGestureStateMachine } from '../src/engine/gestureStateMachine';

describe('gestureStateMachine — PICO spatial input & anti-misclick dwell gating', () => {
  it('completes IDLE -> HOVERING -> DWELL_ARMING -> ARMED -> CONFIRMED -> COOLDOWN -> IDLE lifecycle', () => {
    const fsm = new SpatialGestureStateMachine(
      { dwellDurationMs: 400, cooldownMs: 250, jitterRadiusMm: 20, requireDwellForSelect: true },
      'pico_controller',
    );
    const pt = [0, 1.8, -2.5] as const;

    const r1 = fsm.step({ timestampMs: 100, targetId: 'dock_ring_01', hitPointM: pt, triggerPressed: false });
    expect(r1.snapshot.state).toBe('HOVERING');
    expect(r1.confirmedId).toBeNull();

    const r2 = fsm.step({ timestampMs: 300, targetId: 'dock_ring_01', hitPointM: pt, triggerPressed: false });
    expect(r2.snapshot.state).toBe('DWELL_ARMING');
    expect(r2.snapshot.dwellProgress).toBeCloseTo(0.5, 5);

    const r3 = fsm.step({ timestampMs: 520, targetId: 'dock_ring_01', hitPointM: pt, triggerPressed: false });
    expect(r3.snapshot.state).toBe('ARMED');
    expect(r3.confirmedId).toBeNull();

    const r4 = fsm.step({ timestampMs: 550, targetId: 'dock_ring_01', hitPointM: pt, triggerPressed: true });
    expect(r4.confirmedId).toBe('dock_ring_01');
    expect(r4.snapshot.state).toBe('COOLDOWN');
    expect(r4.snapshot.confirmedSelections).toBe(1);

    const r5 = fsm.step({ timestampMs: 850, targetId: null, hitPointM: null, triggerPressed: false });
    expect(r5.snapshot.state).toBe('IDLE');
  });

  it('blocks premature trigger clicks before dwell completion and logs suppressed misclicks', () => {
    const fsm = new SpatialGestureStateMachine({ dwellDurationMs: 450 }, 'pico_controller');
    const pt = [0, 1.8, -2.5] as const;

    const r1 = fsm.step({ timestampMs: 0, targetId: 'therm_rad_02', hitPointM: pt, triggerPressed: true });
    expect(r1.confirmedId).toBeNull();
    expect(r1.snapshot.suppressedMisclicks).toBe(1);

    const r2 = fsm.step({ timestampMs: 200, targetId: 'therm_rad_02', hitPointM: pt, triggerPressed: true });
    expect(r2.confirmedId).toBeNull();
    expect(r2.snapshot.suppressedMisclicks).toBe(2);
  });

  it('resets dwell timer when ray jitter exceeds jitterRadiusMm', () => {
    const fsm = new SpatialGestureStateMachine(
      { dwellDurationMs: 400, jitterRadiusMm: 15 },
      'pico_controller',
    );
    fsm.step({ timestampMs: 0, targetId: 'dock_ring_01', hitPointM: [0, 0, 0], triggerPressed: false });
    const mid = fsm.step({ timestampMs: 300, targetId: 'dock_ring_01', hitPointM: [0.005, 0, 0], triggerPressed: false });
    expect(mid.snapshot.state).toBe('DWELL_ARMING');

    // Jump 35 mm (> 15 mm jitter cap)
    const jittered = fsm.step({ timestampMs: 350, targetId: 'dock_ring_01', hitPointM: [0.035, 0, 0], triggerPressed: false });
    expect(jittered.snapshot.state).toBe('HOVERING');
    expect(jittered.snapshot.dwellElapsedMs).toBe(0);
    expect(jittered.snapshot.suppressedMisclicks).toBe(1);
  });

  it('resets dwell cleanly when ray switches between adjacent 3D components', () => {
    const fsm = new SpatialGestureStateMachine({ dwellDurationMs: 400 }, 'pico_controller');
    fsm.step({ timestampMs: 0, targetId: 'dock_ring_01', hitPointM: [0, 0, 0], triggerPressed: false });
    fsm.step({ timestampMs: 350, targetId: 'dock_ring_01', hitPointM: [0, 0, 0], triggerPressed: false });
    const switched = fsm.step({ timestampMs: 360, targetId: 'fastener_plt_05', hitPointM: [1, 0, 0], triggerPressed: false });
    expect(switched.snapshot.activeTargetId).toBe('fastener_plt_05');
    expect(switched.snapshot.dwellElapsedMs).toBe(0);
    expect(switched.snapshot.state).toBe('HOVERING');
  });

  it('suppresses rapid re-trigger chatter during refractory cooldown', () => {
    const fsm = new SpatialGestureStateMachine(
      { dwellDurationMs: 200, cooldownMs: 300 },
      'pico_controller',
    );
    const pt = [0, 0, 0] as const;
    fsm.step({ timestampMs: 0, targetId: 'avionics_bay_04', hitPointM: pt, triggerPressed: false });
    const conf = fsm.step({ timestampMs: 220, targetId: 'avionics_bay_04', hitPointM: pt, triggerPressed: true });
    expect(conf.confirmedId).toBe('avionics_bay_04');

    const bounce = fsm.step({ timestampMs: 350, targetId: 'avionics_bay_04', hitPointM: pt, triggerPressed: true });
    expect(bounce.confirmedId).toBeNull();
    expect(bounce.snapshot.state).toBe('COOLDOWN');
    expect(bounce.snapshot.suppressedMisclicks).toBe(1);
  });

  it('supports PICO hand_pinch threshold confirmation (>= 0.78) and gaze_dwell auto-confirm', () => {
    const pinchFsm = new SpatialGestureStateMachine({ dwellDurationMs: 200 }, 'hand_pinch');
    const pt = [0, 1, -1] as const;
    pinchFsm.step({ timestampMs: 0, targetId: 'coolant_man_03', hitPointM: pt, triggerPressed: false, pinchStrength: 0.2 });
    const weakPinch = pinchFsm.step({ timestampMs: 250, targetId: 'coolant_man_03', hitPointM: pt, triggerPressed: false, pinchStrength: 0.5 });
    expect(weakPinch.confirmedId).toBeNull();
    expect(weakPinch.snapshot.state).toBe('ARMED');

    const strongPinch = pinchFsm.step({ timestampMs: 260, targetId: 'coolant_man_03', hitPointM: pt, triggerPressed: false, pinchStrength: 0.85 });
    expect(strongPinch.confirmedId).toBe('coolant_man_03');

    const gazeFsm = new SpatialGestureStateMachine({ dwellDurationMs: 300 }, 'gaze_dwell');
    gazeFsm.step({ timestampMs: 0, targetId: 'gimbal_cpl_06', hitPointM: pt, triggerPressed: false });
    const autoLock = gazeFsm.step({ timestampMs: 310, targetId: 'gimbal_cpl_06', hitPointM: pt, triggerPressed: false });
    expect(autoLock.confirmedId).toBe('gimbal_cpl_06');
  });

  it('allows immediate selection in emulator_mouse mode when dwell gate is disabled', () => {
    const fsm = new SpatialGestureStateMachine({ requireDwellForSelect: false }, 'emulator_mouse');
    const pt = [0, 1, -2] as const;
    fsm.step({ timestampMs: 0, targetId: 'dock_ring_01', hitPointM: pt, triggerPressed: false });
    const click = fsm.step({ timestampMs: 16, targetId: 'dock_ring_01', hitPointM: pt, triggerPressed: true });
    expect(click.confirmedId).toBe('dock_ring_01');
  });

  it('validates config bounds and maintains transition history', () => {
    const fsm = new SpatialGestureStateMachine();
    expect(() => fsm.updateConfig({ dwellDurationMs: 10 })).toThrow(/dwellDurationMs/);
    expect(() => fsm.updateConfig({ jitterRadiusMm: -5 })).toThrow(/jitterRadiusMm/);

    fsm.step({ timestampMs: 10, targetId: 'dock_ring_01', hitPointM: [0, 0, 0], triggerPressed: false });
    fsm.setInputMode('hand_pinch', 20);
    expect(fsm.getHistory().length).toBeGreaterThanOrEqual(2);
  });
});
