import * as THREE from 'three';

export type XRCapabilityStatus =
  | 'pico-xr-ready'
  | 'xr-vr-ready'
  | 'xr-ar-ready'
  | 'emulator-fallback';

export interface WebXRStateSnapshot {
  readonly supportedVR: boolean;
  readonly supportedAR: boolean;
  readonly isPicoBrowser: boolean;
  readonly capability: XRCapabilityStatus;
  readonly activeSessionMode: 'immersive-vr' | 'immersive-ar' | null;
  readonly statusMessage: string;
}

export interface XRControllerCallbacks {
  onSelectStart: (handIndex: number, controller: THREE.XRTargetRaySpace) => void;
  onSelectEnd: (handIndex: number, controller: THREE.XRTargetRaySpace) => void;
  onSqueezeStart: (handIndex: number, controller: THREE.XRTargetRaySpace) => void;
  onSessionChange: (snapshot: WebXRStateSnapshot) => void;
}

/**
 * Manages navigator.xr capability detection, PICO Browser WebXR sessions,
 * and dual 6-DoF controller ray spaces with clean fallback to Desktop/Emulator 6-DoF mode.
 */
export class WebXRBridge {
  private supportedVR = false;
  private supportedAR = false;
  private isPicoBrowser = false;
  private activeSession: XRSession | null = null;
  private activeSessionMode: 'immersive-vr' | 'immersive-ar' | null = null;
  private statusMessage = 'Probing WebXR runtime...';
  private controllers: THREE.XRTargetRaySpace[] = [];

  constructor(
    private readonly renderer: THREE.WebGLRenderer,
    private readonly scene: THREE.Scene,
    private readonly callbacks: XRControllerCallbacks,
  ) {
    if (typeof navigator !== 'undefined') {
      const ua = navigator.userAgent || '';
      this.isPicoBrowser = /Pico|PICO|ByteDance.*VR|PicoBrowser/i.test(ua);
    }
    this.setupXRControllers();
  }

  private setupXRControllers(): void {
    for (let i = 0; i < 2; i++) {
      const controller = this.renderer.xr.getController(i);
      const rayGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, 0, -4.5),
      ]);
      const rayMat = new THREE.LineBasicMaterial({
        color: i === 0 ? 0x38bdf8 : 0x22d3ee,
        transparent: true,
        opacity: 0.85,
      });
      const rayLine = new THREE.Line(rayGeo, rayMat);
      rayLine.name = `xr_controller_ray_${i}`;
      controller.add(rayLine);

      controller.addEventListener('selectstart', () => {
        this.callbacks.onSelectStart(i, controller);
      });
      controller.addEventListener('selectend', () => {
        this.callbacks.onSelectEnd(i, controller);
      });
      controller.addEventListener('squeezestart', () => {
        this.callbacks.onSqueezeStart(i, controller);
      });

      this.scene.add(controller);
      this.controllers.push(controller);
    }
  }

  public getControllers(): readonly THREE.XRTargetRaySpace[] {
    return this.controllers;
  }

  public async probeCapabilities(): Promise<WebXRStateSnapshot> {
    const xr = typeof navigator !== 'undefined' ? navigator.xr : undefined;
    if (!xr || typeof xr.isSessionSupported !== 'function') {
      this.supportedVR = false;
      this.supportedAR = false;
      this.statusMessage =
        'Desktop / PICO Emulator 6-DoF Mode active (navigator.xr not present in this browser)';
      const snap = this.getSnapshot();
      this.callbacks.onSessionChange(snap);
      return snap;
    }

    try {
      const [vr, ar] = await Promise.all([
        xr.isSessionSupported('immersive-vr').catch(() => false),
        xr.isSessionSupported('immersive-ar').catch(() => false),
      ]);
      this.supportedVR = Boolean(vr);
      this.supportedAR = Boolean(ar);

      if (this.isPicoBrowser && (this.supportedVR || this.supportedAR)) {
        this.statusMessage = 'PICO Browser WebXR ready (immersive spatial session available)';
      } else if (this.supportedAR) {
        this.statusMessage = 'WebXR Passthrough AR & VR sessions ready';
      } else if (this.supportedVR) {
        this.statusMessage = 'WebXR Immersive VR session ready (PICO / OpenXR compatible)';
      } else {
        this.statusMessage =
          'PICO Emulator 6-DoF Fallback active (WebXR API detected, no active XR runtime)';
      }
    } catch {
      this.supportedVR = false;
      this.supportedAR = false;
      this.statusMessage = 'PICO Emulator 6-DoF Fallback active';
    }

    const snap = this.getSnapshot();
    this.callbacks.onSessionChange(snap);
    return snap;
  }

  public async toggleXRSession(): Promise<WebXRStateSnapshot> {
    if (this.activeSession) {
      await this.exitXR();
      return this.getSnapshot();
    }

    const xr = typeof navigator !== 'undefined' ? navigator.xr : undefined;
    if (!xr || (!this.supportedVR && !this.supportedAR)) {
      this.statusMessage =
        'No active WebXR headset runtime detected — staying in PICO Emulator 6-DoF Workspace';
      const snap = this.getSnapshot();
      this.callbacks.onSessionChange(snap);
      return snap;
    }

    const mode: 'immersive-vr' | 'immersive-ar' = this.supportedAR
      ? 'immersive-ar'
      : 'immersive-vr';

    try {
      const session = await xr.requestSession(mode, {
        optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking'],
      });
      this.activeSession = session;
      this.activeSessionMode = mode;
      session.addEventListener('end', () => {
        this.activeSession = null;
        this.activeSessionMode = null;
        this.statusMessage = 'Exited WebXR session — returned to PICO Emulator 6-DoF View';
        this.callbacks.onSessionChange(this.getSnapshot());
      });
      await this.renderer.xr.setSession(session);
      this.statusMessage = `Live WebXR ${mode} session active`;
    } catch {
      this.activeSession = null;
      this.activeSessionMode = null;
      this.statusMessage =
        'WebXR session request declined or unavailable — Emulator 6-DoF Mode remains active';
    }

    const snap = this.getSnapshot();
    this.callbacks.onSessionChange(snap);
    return snap;
  }

  public async exitXR(): Promise<void> {
    if (this.activeSession) {
      try {
        await this.activeSession.end();
      } catch {
        // Ignore teardown errors if session already ended
      }
      this.activeSession = null;
      this.activeSessionMode = null;
    }
  }

  public getSnapshot(): WebXRStateSnapshot {
    let capability: XRCapabilityStatus = 'emulator-fallback';
    if (this.isPicoBrowser && (this.supportedVR || this.supportedAR)) {
      capability = 'pico-xr-ready';
    } else if (this.supportedAR) {
      capability = 'xr-ar-ready';
    } else if (this.supportedVR) {
      capability = 'xr-vr-ready';
    }

    return {
      supportedVR: this.supportedVR,
      supportedAR: this.supportedAR,
      isPicoBrowser: this.isPicoBrowser,
      capability,
      activeSessionMode: this.activeSessionMode,
      statusMessage: this.statusMessage,
    };
  }
}
