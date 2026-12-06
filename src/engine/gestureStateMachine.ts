import { vec3Distance } from './spatialMath';
import {
  GestureConfig,
  GestureSnapshot,
  GestureState,
  GestureTransition,
  InputMode,
  Vec3,
} from './types';

export const DEFAULT_GESTURE_CONFIG: GestureConfig = {
  dwellDurationMs: 450,
  cooldownMs: 300,
  jitterRadiusMm: 22,
  requireDwellForSelect: true,
};

export interface PointerFrameInput {
  readonly timestampMs: number;
  readonly targetId: string | null;
  readonly hitPointM: Vec3 | null;
  readonly triggerPressed: boolean;
  readonly pinchStrength?: number; // 0..1 for PICO hand tracking
}

/**
 * Deterministic PICO Spatial Input & Anti-Misclick Dwell-Gating State Machine.
 * Guards against accidental hand-pinch bounces, controller trigger chatter,
 * and ray drift across adjacent 3D hardware anchors.
 */
export class SpatialGestureStateMachine {
  private state: GestureState = 'IDLE';
  private inputMode: InputMode = 'pico_controller';
  private activeTargetId: string | null = null;
  private confirmedTargetId: string | null = null;
  private dwellStartMs = 0;
  private dwellElapsedMs = 0;
  private cooldownUntilMs = 0;
  private anchorHitPointM: Vec3 | null = null;
  private jitterMm = 0;
  private suppressedMisclicks = 0;
  private confirmedSelections = 0;
  private lastReason = 'Ready for spatial ray input';
  private readonly transitions: GestureTransition[] = [];
  private config: GestureConfig;

  constructor(config: Partial<GestureConfig> = {}, initialMode: InputMode = 'pico_controller') {
    this.config = { ...DEFAULT_GESTURE_CONFIG, ...config };
    this.inputMode = initialMode;
  }

  public getConfig(): GestureConfig {
    return { ...this.config };
  }

  public updateConfig(patch: Partial<GestureConfig>): void {
    const next = { ...this.config, ...patch };
    if (!Number.isFinite(next.dwellDurationMs) || next.dwellDurationMs < 50) {
      throw new Error(`dwellDurationMs must be >= 50, got ${next.dwellDurationMs}`);
    }
    if (!Number.isFinite(next.cooldownMs) || next.cooldownMs < 0) {
      throw new Error(`cooldownMs must be >= 0, got ${next.cooldownMs}`);
    }
    if (!Number.isFinite(next.jitterRadiusMm) || next.jitterRadiusMm <= 0) {
      throw new Error(`jitterRadiusMm must be > 0, got ${next.jitterRadiusMm}`);
    }
    this.config = next;
  }

  public setInputMode(mode: InputMode, timestampMs = 0): void {
    if (this.inputMode === mode) return;
    this.inputMode = mode;
    this.reset(timestampMs, `Switched input mode to ${mode}`);
  }

  public reset(timestampMs = 0, reason = 'Manual state reset'): void {
    this.transitionTo('IDLE', timestampMs, reason, null);
    this.activeTargetId = null;
    this.dwellElapsedMs = 0;
    this.dwellStartMs = timestampMs;
    this.anchorHitPointM = null;
    this.jitterMm = 0;
  }

  public getHistory(): readonly GestureTransition[] {
    return this.transitions;
  }

  public getSnapshot(): GestureSnapshot {
    const dwellProgress =
      this.config.dwellDurationMs > 0
        ? Math.min(1, Math.max(0, this.dwellElapsedMs / this.config.dwellDurationMs))
        : 1;
    return {
      state: this.state,
      inputMode: this.inputMode,
      activeTargetId: this.activeTargetId,
      confirmedTargetId: this.confirmedTargetId,
      dwellProgress,
      dwellElapsedMs: this.dwellElapsedMs,
      jitterMm: this.jitterMm,
      suppressedMisclicks: this.suppressedMisclicks,
      confirmedSelections: this.confirmedSelections,
      lastReason: this.lastReason,
    };
  }

  private transitionTo(
    next: GestureState,
    timestampMs: number,
    reason: string,
    targetId: string | null,
  ): void {
    if (this.state !== next) {
      this.transitions.push({
        timestampMs,
        from: this.state,
        to: next,
        reason,
        targetId,
      });
      if (this.transitions.length > 64) {
        this.transitions.shift();
      }
      this.state = next;
    }
    this.lastReason = reason;
  }

  /**
   * Advance the gesture state machine by one frame.
   * Returns the newly confirmed targetId on the exact confirmation tick, else null.
   */
  public step(input: PointerFrameInput): { confirmedId: string | null; snapshot: GestureSnapshot } {
    const { timestampMs, targetId, hitPointM } = input;
    const pinchActive = (input.pinchStrength ?? 0) >= 0.78;
    const isActuated = input.triggerPressed || pinchActive;

    // 1. Handle refractory cooldown preventing trigger chatter / pinch bounce
    if (this.state === 'COOLDOWN') {
      if (timestampMs < this.cooldownUntilMs) {
        if (isActuated) {
          this.suppressedMisclicks += 1;
          this.lastReason = 'Suppressed rapid re-trigger during refractory cooldown';
        }
        return { confirmedId: null, snapshot: this.getSnapshot() };
      }
      this.transitionTo('IDLE', timestampMs, 'Cooldown complete', null);
      this.activeTargetId = null;
      this.dwellElapsedMs = 0;
      this.anchorHitPointM = null;
      this.jitterMm = 0;
    }

    // 2. No ray intersection -> return to IDLE
    if (!targetId) {
      if (this.state !== 'IDLE') {
        this.transitionTo('IDLE', timestampMs, 'Spatial ray left target', null);
      }
      this.activeTargetId = null;
      this.dwellElapsedMs = 0;
      this.anchorHitPointM = null;
      this.jitterMm = 0;
      return { confirmedId: null, snapshot: this.getSnapshot() };
    }

    // 3. Target switch -> reset dwell progress cleanly
    if (targetId !== this.activeTargetId) {
      this.activeTargetId = targetId;
      this.dwellStartMs = timestampMs;
      this.dwellElapsedMs = 0;
      this.anchorHitPointM = hitPointM;
      this.jitterMm = 0;
      this.transitionTo(
        'HOVERING',
        timestampMs,
        `Ray acquired ${targetId}`,
        targetId,
      );
      if (isActuated && this.config.requireDwellForSelect && this.inputMode !== 'emulator_mouse') {
        this.suppressedMisclicks += 1;
        this.lastReason = `Blocked premature trigger on ${targetId} before dwell lock`;
      }
      return { confirmedId: null, snapshot: this.getSnapshot() };
    }

    // 4. Measure spatial ray jitter against anchor point
    if (hitPointM && this.anchorHitPointM) {
      this.jitterMm = vec3Distance(hitPointM, this.anchorHitPointM) * 1000;
      if (this.jitterMm > this.config.jitterRadiusMm) {
        this.anchorHitPointM = hitPointM;
        this.dwellStartMs = timestampMs;
        this.dwellElapsedMs = 0;
        this.suppressedMisclicks += 1;
        this.transitionTo(
          'HOVERING',
          timestampMs,
          `Ray jitter (${this.jitterMm.toFixed(1)} mm > ${this.config.jitterRadiusMm} mm) reset dwell`,
          targetId,
        );
        return { confirmedId: null, snapshot: this.getSnapshot() };
      }
    } else if (hitPointM) {
      this.anchorHitPointM = hitPointM;
      this.jitterMm = 0;
    }

    // 5. Emulator mouse allows immediate direct click when dwell gate is bypassed
    if (this.inputMode === 'emulator_mouse' && isActuated && !this.config.requireDwellForSelect) {
      return this.confirmSelection(targetId, timestampMs, 'Direct emulator selection');
    }

    // 6. Advance dwell timer
    this.dwellElapsedMs = Math.max(0, timestampMs - this.dwellStartMs);

    if (this.dwellElapsedMs < this.config.dwellDurationMs) {
      this.transitionTo(
        'DWELL_ARMING',
        timestampMs,
        `Dwell arming on ${targetId} (${Math.round((this.dwellElapsedMs / this.config.dwellDurationMs) * 100)}%)`,
        targetId,
      );
      if (isActuated && this.config.requireDwellForSelect) {
        this.suppressedMisclicks += 1;
        this.lastReason = `Anti-misclick gate held ${targetId} until dwell completes`;
      }
      return { confirmedId: null, snapshot: this.getSnapshot() };
    }

    // 7. Dwell threshold reached -> ARMED (or immediate confirm in gaze_dwell mode)
    if (this.inputMode === 'gaze_dwell') {
      return this.confirmSelection(targetId, timestampMs, 'Gaze dwell threshold locked');
    }

    this.transitionTo(
      'ARMED',
      timestampMs,
      `Target ${targetId} armed — press trigger or pinch to inspect`,
      targetId,
    );

    if (isActuated) {
      return this.confirmSelection(
        targetId,
        timestampMs,
        pinchActive ? 'Hand-pinch confirmed armed target' : 'PICO trigger confirmed armed target',
      );
    }

    return { confirmedId: null, snapshot: this.getSnapshot() };
  }

  private confirmSelection(
    targetId: string,
    timestampMs: number,
    reason: string,
  ): { confirmedId: string; snapshot: GestureSnapshot } {
    this.confirmedTargetId = targetId;
    this.confirmedSelections += 1;
    this.transitionTo('CONFIRMED', timestampMs, reason, targetId);
    this.cooldownUntilMs = timestampMs + this.config.cooldownMs;
    if (this.config.cooldownMs > 0) {
      this.transitionTo('COOLDOWN', timestampMs, `${reason}; entering cooldown`, targetId);
    }
    return { confirmedId: targetId, snapshot: this.getSnapshot() };
  }
}
