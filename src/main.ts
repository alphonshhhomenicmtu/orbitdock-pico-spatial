import './styles.css';
import {
  CopilotAnswer,
  DiagnosticCard,
  GestureSnapshot,
  InputMode,
  MissionInspectionState,
  MissionRuntimeContext,
  MissionScenario,
  Pose6DoF,
  RuleSecurityError,
  SafeRuleEvaluator,
  Vec3,
  answerCopilotQuery,
  buildMissionCatalog,
  buildSignedInspectionReport,
  inspectCustomSpatialAnchor,
  runMissionInspection,
  verifySignedInspectionReport,
} from './engine';
import { OrbitDockScene } from './spatial/OrbitDockScene';
import { WebXRStateSnapshot } from './spatial/webxrBridge';

function escapeHtml(raw: string): string {
  return raw
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function formatVec3(v: Vec3): string {
  return `[${v[0].toFixed(2)}, ${v[1].toFixed(2)}, ${v[2].toFixed(2)}]`;
}

class OrbitDockApp {
  private readonly scenarios: readonly MissionScenario[];
  private runtimeCtx: MissionRuntimeContext;
  private missionState: MissionInspectionState;
  private selectedComponentId: string;
  private customAnchorCounter = 0;
  private lastSandboxOutput: { kind: 'ok' | 'fail' | 'blocked'; message: string } | null = null;
  private lastSandboxExpr = 'planarity_error_mm <= 2.5 and abs(thermal_delta_c) <= 6.0';
  private lastCopilotAnswer: CopilotAnswer;
  private lastGestureSnapshot: GestureSnapshot | null = null;
  private scene: OrbitDockScene | null = null;
  private toastTimer: number | null = null;

  constructor() {
    this.scenarios = buildMissionCatalog();
    this.runtimeCtx = runMissionInspection(this.scenarios[0]);
    this.missionState = this.runtimeCtx.state;
    this.selectedComponentId = this.missionState.cards[0]?.componentId ?? '';
    this.lastCopilotAnswer = answerCopilotQuery(
      'Give me a critical fault summary',
      this.missionState,
      this.selectedComponentId,
    );

    this.initHeaderControls();
    this.initTabs();
    this.initScene();
    this.renderViewpointChips();
    this.renderAllPanels();
  }

  private showToast(message: string): void {
    const el = document.getElementById('toast-banner');
    if (!el) return;
    el.textContent = message;
    el.classList.remove('hidden');
    if (this.toastTimer !== null) {
      window.clearTimeout(this.toastTimer);
    }
    this.toastTimer = window.setTimeout(() => {
      el.classList.add('hidden');
    }, 3200);
  }

  private initHeaderControls(): void {
    const select = document.getElementById('mission-select') as HTMLSelectElement | null;
    if (select) {
      select.innerHTML = this.scenarios
        .map((s) => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name)}</option>`)
        .join('');
      select.addEventListener('change', () => {
        const chosen = this.scenarios.find((s) => s.id === select.value);
        if (chosen) {
          this.switchMission(chosen);
        }
      });
    }

    document.getElementById('btn-enter-xr')?.addEventListener('click', () => {
      void this.scene?.toggleWebXR().then((snap) => {
        this.showToast(snap.statusMessage);
      });
    });

    document.getElementById('btn-export-top')?.addEventListener('click', () => {
      this.downloadSignedReport();
    });

    document.getElementById('toggle-pointcloud')?.addEventListener('click', (e) => {
      if (!this.scene) return;
      const next = !this.scene.getLayers().showPointCloud;
      this.scene.setLayers({ showPointCloud: next });
      (e.currentTarget as HTMLButtonElement).classList.toggle('active', next);
    });

    document.getElementById('toggle-thermal')?.addEventListener('click', (e) => {
      if (!this.scene) return;
      const next = !this.scene.getLayers().showThermalHeatmap;
      this.scene.setLayers({ showThermalHeatmap: next });
      (e.currentTarget as HTMLButtonElement).classList.toggle('active', next);
    });

    document.getElementById('toggle-clearance')?.addEventListener('click', (e) => {
      if (!this.scene) return;
      const next = !this.scene.getLayers().showClearanceEnvelopes;
      this.scene.setLayers({ showClearanceEnvelopes: next });
      (e.currentTarget as HTMLButtonElement).classList.toggle('active', next);
    });

    document.getElementById('toggle-drop-anchor')?.addEventListener('click', (e) => {
      if (!this.scene) return;
      const next = !this.scene.getLayers().dropAnchorMode;
      this.scene.setLayers({ dropAnchorMode: next });
      (e.currentTarget as HTMLButtonElement).classList.toggle('active', next);
      document.getElementById('drop-mode-banner')?.classList.toggle('hidden', !next);
    });

    document.getElementById('btn-reset-view')?.addEventListener('click', () => {
      this.scene?.resetCameraView();
    });

    document.querySelectorAll<HTMLButtonElement>('[data-input-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.inputMode as InputMode;
        document
          .querySelectorAll<HTMLButtonElement>('[data-input-mode]')
          .forEach((b) => b.classList.toggle('active', b === btn));
        this.scene?.setInputMode(mode);
        this.showToast(`Spatial input switched to ${mode.replace('_', ' ')}`);
      });
    });

    document.getElementById('btn-sim-trigger')?.addEventListener('click', () => {
      this.scene?.simulatePicoTriggerPulse();
      this.showToast('Simulated PICO dwell-gated trigger inspection pulse');
    });
  }

  private initTabs(): void {
    document.querySelectorAll<HTMLButtonElement>('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab as 'inspector' | 'anchors' | 'copilot';
        this.setActiveTab(target);
      });
    });
  }

  private setActiveTab(tab: 'inspector' | 'anchors' | 'copilot'): void {
    document.querySelectorAll<HTMLButtonElement>('.tab-btn').forEach((b) => {
      const isMatch = b.dataset.tab === tab;
      b.classList.toggle('active', isMatch);
      b.setAttribute('aria-selected', String(isMatch));
    });
    (['inspector', 'anchors', 'copilot'] as const).forEach((name) => {
      document.getElementById(`tab-${name}`)?.classList.toggle('active', name === tab);
    });
  }

  private initScene(): void {
    const container = document.getElementById('spatial-viewport');
    if (!container) return;

    try {
      this.scene = new OrbitDockScene(container, {
        onSelectComponent: (componentId) => this.selectComponent(componentId, false),
        onPlaceAnchor: (worldPos, normal, hostId) =>
          this.handlePlaceAnchor(worldPos, normal, hostId),
        onPoseUpdate: (pose) => this.updatePoseHud(pose),
        onGestureUpdate: (snap) => this.updateGestureHud(snap),
        onXRUpdate: (snap) => this.updateXRHud(snap),
      });
      this.scene.loadMissionScene(
        this.runtimeCtx.scenario,
        this.missionState.cards,
        this.missionState.anchors,
      );
      this.scene.setSelectedComponent(this.selectedComponentId);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'WebGL initialization error';
      container.innerHTML = `<div style="padding:24px;color:#98aec9;">3D Viewport fallback: ${escapeHtml(msg)}</div>`;
    }
  }

  private switchMission(scenario: MissionScenario): void {
    this.runtimeCtx = runMissionInspection(scenario);
    this.missionState = this.runtimeCtx.state;
    this.customAnchorCounter = 0;
    this.selectedComponentId = this.missionState.cards[0]?.componentId ?? '';
    this.lastCopilotAnswer = answerCopilotQuery(
      'Give me a critical fault summary',
      this.missionState,
      this.selectedComponentId,
    );

    this.scene?.loadMissionScene(scenario, this.missionState.cards, this.missionState.anchors);
    this.scene?.setSelectedComponent(this.selectedComponentId);
    this.scene?.resetCameraView();
    this.renderViewpointChips();
    this.renderAllPanels();
    this.showToast(`Loaded ${scenario.stationBay}`);
  }

  private selectComponent(componentId: string, focusCamera = true): void {
    const card = this.missionState.cards.find((c) => c.componentId === componentId);
    if (!card) return;
    this.selectedComponentId = componentId;
    this.scene?.setSelectedComponent(componentId);

    if (focusCamera) {
      const compSpec = this.runtimeCtx.scenario.components.find((c) => c.id === componentId);
      if (compSpec) {
        this.scene?.focusCameraOn(compSpec.cameraPresetPos, compSpec.cameraPresetTarget);
      } else {
        const p = card.worldAnchorM;
        this.scene?.focusCameraOn([p[0] + 1.15, p[1] + 0.55, p[2] + 1.45], p);
      }
    }

    this.renderViewpointChips();
    this.renderInspectorTab();
    this.renderAnchorsTab();
  }

  private handlePlaceAnchor(
    worldPositionM: Vec3,
    surfaceNormalUnit: Vec3,
    hostComponentId: string | null,
  ): void {
    this.customAnchorCounter += 1;
    const { card, anchor } = inspectCustomSpatialAnchor(this.runtimeCtx, {
      anchorNumber: this.customAnchorCounter,
      worldPositionM,
      surfaceNormalUnit,
      hostComponentId,
      createdAtMs: Date.now(),
    });

    const nextCounts = {
      ...this.missionState.severityCounts,
      [card.severity]: this.missionState.severityCounts[card.severity] + 1,
    };
    this.missionState = {
      ...this.missionState,
      severityCounts: nextCounts,
      cards: [...this.missionState.cards, card],
      anchors: [...this.missionState.anchors, anchor],
    };

    this.scene?.addOrUpdateAnchorPin(anchor);
    this.selectedComponentId = card.componentId;
    this.scene?.setSelectedComponent(card.componentId);
    this.renderAllPanels();
    this.showToast(`Pinned ${anchor.label} [${card.severity}] at ${formatVec3(worldPositionM)} m`);
  }

  private updatePoseHud(pose: Pose6DoF): void {
    const el = document.getElementById('hud-pose-readout');
    if (!el) return;
    const p = pose.positionM;
    const q = pose.quaternionXYZW;
    el.textContent = `POS [${p[0].toFixed(2)}, ${p[1].toFixed(2)}, ${p[2].toFixed(2)}] m · QUAT [${q[0].toFixed(2)}, ${q[1].toFixed(2)}, ${q[2].toFixed(2)}, ${q[3].toFixed(2)}]`;
  }

  private updateGestureHud(snap: GestureSnapshot): void {
    this.lastGestureSnapshot = snap;
    const badge = document.getElementById('fsm-state-badge');
    const fill = document.getElementById('dwell-bar-fill');
    const stats = document.getElementById('fsm-stats-text');
    if (badge) badge.textContent = snap.state;
    if (fill) fill.style.width = `${Math.round(snap.dwellProgress * 100)}%`;
    if (stats) {
      stats.textContent = `${snap.confirmedSelections} selected · ${snap.suppressedMisclicks} misclicks blocked`;
    }
  }

  private updateXRHud(snap: WebXRStateSnapshot): void {
    const pill = document.getElementById('xr-status-pill');
    const btn = document.getElementById('btn-enter-xr') as HTMLButtonElement | null;
    if (pill) {
      pill.classList.remove('status-neutral', 'status-xr', 'status-fallback');
      if (snap.activeSessionMode) {
        pill.textContent = `WebXR Live (${snap.activeSessionMode})`;
        pill.classList.add('status-xr');
      } else if (snap.supportedVR || snap.supportedAR) {
        pill.textContent = snap.isPicoBrowser ? 'PICO WebXR Ready' : 'WebXR Ready';
        pill.classList.add('status-xr');
      } else {
        pill.textContent = 'PICO 6-DoF Emulator';
        pill.classList.add('status-fallback');
      }
    }
    if (btn) {
      btn.textContent = snap.activeSessionMode
        ? 'Exit WebXR'
        : snap.supportedVR || snap.supportedAR
          ? 'Enter WebXR'
          : '6-DoF Emulator Active';
    }
  }

  private renderViewpointChips(): void {
    const host = document.getElementById('viewpoint-chips');
    if (!host) return;

    const overviewChip = `<button class="view-chip" data-view-overview="1" type="button">Bay Overview</button>`;
    const compChips = this.runtimeCtx.scenario.components
      .map((c) => {
        const active = c.id === this.selectedComponentId ? ' active' : '';
        const shortName = c.name.split(' ').slice(0, 2).join(' ');
        return `<button class="view-chip${active}" data-focus-comp="${escapeHtml(c.id)}" type="button">${escapeHtml(shortName)}</button>`;
      })
      .join('');
    host.innerHTML = overviewChip + compChips;

    host.querySelector('[data-view-overview]')?.addEventListener('click', () => {
      this.scene?.resetCameraView();
    });

    host.querySelectorAll<HTMLButtonElement>('[data-focus-comp]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.focusComp;
        if (id) this.selectComponent(id, true);
      });
    });
  }

  private renderAllPanels(): void {
    this.renderKpiStrip();
    this.renderInspectorTab();
    this.renderAnchorsTab();
    this.renderCopilotTab();
  }

  private renderKpiStrip(): void {
    const host = document.getElementById('kpi-strip');
    if (!host) return;
    const c = this.missionState.severityCounts;
    const aurocPct = (this.missionState.cvMetrics.auroc * 100).toFixed(1);
    host.innerHTML = `
      <div class="kpi-tile">
        <div class="kpi-title">Critical</div>
        <div class="kpi-value kpi-crit">${c.CRITICAL}</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-title">Warnings</div>
        <div class="kpi-value kpi-warn">${c.WARN}</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-title">Nominal Pass</div>
        <div class="kpi-value kpi-pass">${c.PASS}</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-title">Scene-CV AUROC</div>
        <div class="kpi-value kpi-cyan">${aurocPct}%</div>
      </div>
    `;
  }

  private getSelectedCard(): DiagnosticCard | null {
    return (
      this.missionState.cards.find((c) => c.componentId === this.selectedComponentId) ??
      this.missionState.cards[0] ??
      null
    );
  }

  private renderInspectorTab(): void {
    const host = document.getElementById('tab-inspector');
    if (!host) return;
    const card = this.getSelectedCard();
    if (!card) {
      host.innerHTML = `<p class="diag-summary">Select a 3D hardware module to view spatial diagnostics.</p>`;
      return;
    }

    const m = card.metrics;
    const receiptsHtml = card.receipts
      .map(
        (r) => `
        <div class="receipt-item">
          <div class="receipt-left">
            <span class="receipt-code">[${escapeHtml(r.receiptId)}] ${escapeHtml(r.metricKey)}</span>
            <span class="receipt-detail">${escapeHtml(r.measuredDisplay)} · limit ${escapeHtml(r.thresholdDisplay)} · frame ${escapeHtml(r.sourceFrameId)}</span>
          </div>
          <span class="sev-badge sev-${r.status}">${r.status}</span>
        </div>`,
      )
      .join('');

    const rulesHtml = card.ruleResults
      .map((r) => {
        const badgeClass = r.passed ? 'sev-PASS' : r.severity === 'CRITICAL' ? 'sev-CRITICAL' : 'sev-WARN';
        const badgeText = r.passed ? 'PASS' : 'FAIL';
        return `
          <div class="rule-row">
            <div class="rule-info">
              <span class="rule-id">${escapeHtml(r.ruleId)}</span>
              <span class="rule-expr">${escapeHtml(r.expression)}</span>
            </div>
            <span class="sev-badge ${badgeClass}">${badgeText}</span>
          </div>`;
      })
      .join('');

    const sandboxResultHtml = this.lastSandboxOutput
      ? `<div class="sandbox-result sandbox-${this.lastSandboxOutput.kind}">${escapeHtml(this.lastSandboxOutput.message)}</div>`
      : '';

    host.innerHTML = `
      <div class="comp-header">
        <div>
          <h2 class="comp-title">${escapeHtml(card.componentName)}</h2>
          <div class="comp-meta">${escapeHtml(card.bayZone)} · Anchor ${formatVec3(card.worldAnchorM)} m · ${card.voxelCount} voxels</div>
        </div>
        <span class="sev-badge sev-${card.severity}">${card.severity}</span>
      </div>

      <div class="metric-grid">
        <div class="metric-box">
          <div class="metric-box-label">Planarity RMSE</div>
          <div class="metric-box-val">${m.planarity_error_mm.toFixed(2)} mm</div>
        </div>
        <div class="metric-box">
          <div class="metric-box-label">Max Protrusion</div>
          <div class="metric-box-val">${m.max_protrusion_mm.toFixed(2)} mm</div>
        </div>
        <div class="metric-box">
          <div class="metric-box-label">Thermal Delta</div>
          <div class="metric-box-val">${m.thermal_delta_c >= 0 ? '+' : ''}${m.thermal_delta_c.toFixed(1)} °C</div>
        </div>
        <div class="metric-box">
          <div class="metric-box-label">Clearance</div>
          <div class="metric-box-val">${m.clearance_mm.toFixed(1)} mm</div>
        </div>
        <div class="metric-box">
          <div class="metric-box-label">6-DoF Drift</div>
          <div class="metric-box-val">${m.pose_drift_mm.toFixed(1)} mm / ${m.angular_drift_deg.toFixed(1)}°</div>
        </div>
        <div class="metric-box">
          <div class="metric-box-label">ML Defect Risk</div>
          <div class="metric-box-val">${(card.anomalyProbability * 100).toFixed(1)}%</div>
        </div>
      </div>

      <div class="section-block">
        <h3 class="section-heading">AI Diagnostic Card &amp; Cited Receipts</h3>
        <p class="diag-headline">${escapeHtml(card.headline)}</p>
        <p class="diag-summary">${escapeHtml(card.summary)}</p>
        <ul class="action-list">
          ${card.recommendedActions.map((a) => `<li>${escapeHtml(a)}</li>`).join('')}
        </ul>
        <div class="receipt-list">${receiptsHtml}</div>
      </div>

      <div class="section-block">
        <h3 class="section-heading">AST-Whitelisted Tolerance Rules (Zero Eval)</h3>
        <div class="rule-list">${rulesHtml}</div>
        <form id="rule-sandbox-form" class="sandbox-form">
          <input id="rule-sandbox-input" type="text" value="${escapeHtml(this.lastSandboxExpr)}" aria-label="Test safe tolerance rule expression" />
          <button class="btn btn-accent btn-sm" type="submit">Evaluate AST</button>
        </form>
        <div class="copilot-prompts">
          <button class="view-chip" data-rule-preset="planarity_error_mm <= 2.5 and clearance_mm >= 25.0" type="button">Safe Combined Rule</button>
          <button class="view-chip" data-rule-preset="eval('1+1') == 2" type="button">Test Eval Block</button>
          <button class="view-chip" data-rule-preset="planarity_error_mm <= 5.0 or ghost_var < 1.0" type="button">Test Short-Circuit Guard</button>
        </div>
        ${sandboxResultHtml}
      </div>
    `;

    const form = host.querySelector('#rule-sandbox-form') as HTMLFormElement | null;
    const input = host.querySelector('#rule-sandbox-input') as HTMLInputElement | null;
    form?.addEventListener('submit', (e) => {
      e.preventDefault();
      if (!input) return;
      this.evaluateSandboxRule(input.value, card);
    });

    host.querySelectorAll<HTMLButtonElement>('[data-rule-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const expr = btn.dataset.rulePreset ?? '';
        this.evaluateSandboxRule(expr, card);
      });
    });
  }

  private evaluateSandboxRule(expression: string, card: DiagnosticCard): void {
    this.lastSandboxExpr = expression;
    const evaluator = new SafeRuleEvaluator();
    try {
      const passed = evaluator.evaluateExpression(expression, card.metrics);
      this.lastSandboxOutput = {
        kind: passed ? 'ok' : 'fail',
        message: passed
          ? `PASS: "${expression}" evaluated TRUE on ${card.componentId}`
          : `FAIL: "${expression}" evaluated FALSE on ${card.componentId}`,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.lastSandboxOutput = {
        kind: err instanceof RuleSecurityError ? 'blocked' : 'fail',
        message: `BLOCKED (${err instanceof RuleSecurityError ? 'AST Security Policy' : 'Error'}): ${msg}`,
      };
    }
    this.renderInspectorTab();
  }

  private renderAnchorsTab(): void {
    const host = document.getElementById('tab-anchors');
    if (!host) return;

    const snap = this.lastGestureSnapshot ?? this.scene?.getGestureSnapshot();
    const listHtml = this.missionState.cards
      .map((c) => {
        const sel = c.componentId === this.selectedComponentId ? ' selected' : '';
        const tag = c.isUserPlaced ? 'PIN' : 'BAY';
        return `
          <button class="anchor-item${sel}" data-anchor-select="${escapeHtml(c.componentId)}" type="button">
            <div>
              <div class="anchor-name">[${tag}] ${escapeHtml(c.componentName)}</div>
              <div class="anchor-coords">${escapeHtml(c.bayZone)} · ${formatVec3(c.worldAnchorM)} m · Risk ${(c.anomalyProbability * 100).toFixed(0)}%</div>
            </div>
            <span class="sev-badge sev-${c.severity}">${c.severity}</span>
          </button>`;
      })
      .join('');

    host.innerHTML = `
      <div class="section-block">
        <h3 class="section-heading">3D Spatial Anchor Queue (${this.missionState.anchors.length})</h3>
        <div class="copilot-prompts">
          <button id="btn-drop-sample-anchor" class="btn btn-accent btn-sm" type="button">
            + Pin Surface Probe on Active Module
          </button>
        </div>
        <div class="anchor-list">${listHtml}</div>
      </div>

      <div class="section-block">
        <h3 class="section-heading">PICO Anti-Misclick Dwell State Machine</h3>
        <div class="metric-grid">
          <div class="metric-box">
            <div class="metric-box-label">FSM State</div>
            <div class="metric-box-val">${escapeHtml(snap?.state ?? 'IDLE')}</div>
          </div>
          <div class="metric-box">
            <div class="metric-box-label">Confirmed Picks</div>
            <div class="metric-box-val">${snap?.confirmedSelections ?? 0}</div>
          </div>
          <div class="metric-box">
            <div class="metric-box-label">Misclicks Blocked</div>
            <div class="metric-box-val">${snap?.suppressedMisclicks ?? 0}</div>
          </div>
        </div>
        <p class="diag-summary">${escapeHtml(snap?.lastReason ?? 'Hover any 3D module to engage anti-misclick dwell lock.')}</p>
      </div>
    `;

    host.querySelectorAll<HTMLButtonElement>('[data-anchor-select]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.anchorSelect;
        if (id) {
          this.selectComponent(id, true);
          this.setActiveTab('inspector');
        }
      });
    });

    host.querySelector('#btn-drop-sample-anchor')?.addEventListener('click', () => {
      const card = this.getSelectedCard();
      const base = card ? card.worldAnchorM : ([0, 1.85, -2.55] as Vec3);
      const offset = (this.customAnchorCounter + 1) * 0.18;
      // Offset probe outward toward bay interior along the module's inward-facing normal
      let normal: Vec3 = [0, 0, 1];
      let pos: Vec3 = [base[0] + Math.sin(offset) * 0.22, base[1] + 0.08, base[2] + 0.34];
      if (base[0] < -1.5) {
        normal = [1, 0, 0];
        pos = [base[0] + 0.36, base[1] + 0.14, base[2] + Math.sin(offset) * 0.25];
      } else if (base[0] > 1.5) {
        normal = [-1, 0, 0];
        pos = [base[0] - 0.36, base[1] + 0.14, base[2] + Math.sin(offset) * 0.25];
      }
      this.handlePlaceAnchor(pos, normal, card?.componentId ?? null);
    });
  }

  private renderCopilotTab(): void {
    const host = document.getElementById('tab-copilot');
    if (!host) return;

    const signed = buildSignedInspectionReport(
      this.missionState,
      '2026-12-06T12:00:00.000Z',
    );
    const verified = verifySignedInspectionReport(signed);
    const ans = this.lastCopilotAnswer;

    const receiptsHtml = ans.citedReceipts
      .map(
        (r) => `
        <div class="receipt-item">
          <div class="receipt-left">
            <span class="receipt-code">[${escapeHtml(r.receiptId)}] ${escapeHtml(r.metricKey)}</span>
            <span class="receipt-detail">${escapeHtml(r.measuredDisplay)} vs ${escapeHtml(r.thresholdDisplay)} (${escapeHtml(r.sourceFrameId)})</span>
          </div>
          <span class="sev-badge sev-${r.status}">${r.status}</span>
        </div>`,
      )
      .join('');

    const manifestPreview = JSON.stringify(
      {
        reportSha256: signed.reportSha256,
        semanticCacheKey: signed.payload.semanticCacheKey,
        missionId: signed.payload.missionId,
        severityCounts: signed.payload.severityCounts,
        cvAggregateMetrics: {
          auroc: Number(signed.payload.cvAggregateMetrics.auroc.toFixed(4)),
          f1: Number(signed.payload.cvAggregateMetrics.f1.toFixed(4)),
        },
        overlays: signed.payload.overlays.slice(0, 3),
      },
      null,
      2,
    );

    host.innerHTML = `
      <div class="section-block">
        <h3 class="section-heading">Spatial AI Mission Copilot (Cited Telemetry Only)</h3>
        <form id="copilot-form" class="sandbox-form">
          <input id="copilot-input" type="text" placeholder="Ask about thermal, clearance, drift, or critical faults..." aria-label="Ask spatial copilot" />
          <button class="btn btn-primary btn-sm" type="submit">Query</button>
        </form>
        <div class="copilot-prompts">
          <button class="view-chip" data-copilot-q="Critical fault summary" type="button">Critical Faults</button>
          <button class="view-chip" data-copilot-q="Show thermal breaches" type="button">Thermal Breaches</button>
          <button class="view-chip" data-copilot-q="Verify clearance envelope" type="button">Clearance Pinch</button>
          <button class="view-chip" data-copilot-q="Summarize 6-DoF pose drift" type="button">6-DoF Drift</button>
        </div>
        <p class="diag-headline">${escapeHtml(ans.headline)}</p>
        <p class="diag-summary">${escapeHtml(ans.body)}</p>
        <div class="receipt-list">${receiptsHtml}</div>
        ${
          ans.focusComponentId
            ? `<button id="btn-copilot-focus" class="btn btn-accent btn-sm" type="button">Focus 3D Viewport on Target</button>`
            : ''
        }
      </div>

      <div class="section-block">
        <h3 class="section-heading">SHA-256 Inspection Report &amp; PICO Overlay Manifest</h3>
        <div class="digest-box">
          <strong>Semantic Cache Key:</strong> ${escapeHtml(signed.payload.semanticCacheKey)}<br />
          <strong>Report SHA-256 (${verified ? 'VERIFIED' : 'MISMATCH'}):</strong> ${escapeHtml(signed.reportSha256)}
        </div>
        <div class="copilot-prompts">
          <button id="btn-download-json" class="btn btn-primary btn-sm" type="button">Download Signed JSON</button>
          <button id="btn-copy-sha" class="btn btn-outline btn-sm" type="button">Copy SHA-256</button>
        </div>
        <pre class="json-preview">${escapeHtml(manifestPreview)}</pre>
      </div>
    `;

    const form = host.querySelector('#copilot-form') as HTMLFormElement | null;
    const input = host.querySelector('#copilot-input') as HTMLInputElement | null;
    form?.addEventListener('submit', (e) => {
      e.preventDefault();
      const q = input?.value.trim() || 'Critical fault summary';
      this.runCopilotQuery(q);
    });

    host.querySelectorAll<HTMLButtonElement>('[data-copilot-q]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const q = btn.dataset.copilotQ ?? 'Critical fault summary';
        this.runCopilotQuery(q);
      });
    });

    host.querySelector('#btn-copilot-focus')?.addEventListener('click', () => {
      if (ans.focusComponentId) {
        this.selectComponent(ans.focusComponentId, true);
      }
    });

    host.querySelector('#btn-download-json')?.addEventListener('click', () => {
      this.downloadSignedReport();
    });

    host.querySelector('#btn-copy-sha')?.addEventListener('click', () => {
      this.copyTextSafe(signed.reportSha256);
    });
  }

  private runCopilotQuery(query: string): void {
    this.lastCopilotAnswer = answerCopilotQuery(
      query,
      this.missionState,
      this.selectedComponentId,
    );
    if (this.lastCopilotAnswer.focusComponentId) {
      this.selectComponent(this.lastCopilotAnswer.focusComponentId, true);
    }
    this.renderCopilotTab();
  }

  private downloadSignedReport(): void {
    const signed = buildSignedInspectionReport(this.missionState);
    const json = JSON.stringify(signed, null, 2);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `orbitdock-report-${this.missionState.missionId}-${signed.reportSha256.slice(0, 8)}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    this.showToast(`Exported signed JSON report (SHA-256 ${signed.reportSha256.slice(0, 12)}...)`);
  }

  private copyTextSafe(text: string): void {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      void navigator.clipboard
        .writeText(text)
        .then(() => this.showToast('SHA-256 digest copied to clipboard'))
        .catch(() => this.fallbackCopy(text));
    } else {
      this.fallbackCopy(text);
    }
  }

  private fallbackCopy(text: string): void {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      this.showToast('SHA-256 digest copied');
    } catch {
      this.showToast('Clipboard unavailable in this sandbox');
    }
  }
}

window.addEventListener('DOMContentLoaded', () => {
  new OrbitDockApp();
});
