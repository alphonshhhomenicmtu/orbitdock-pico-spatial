# OrbitDock Spatial

**WebXR & Three.js Spatial AI Mission and Hardware Inspection Assistant with PICO Emulator 6-DoF Controller Support**

- **Live WebXR & 6-DoF Emulator Demo**: https://alphonshhhomenicmtu.github.io/orbitdock-pico-spatial/
- **Source Repository**: https://github.com/alphonshhhomenicmtu/orbitdock-pico-spatial

OrbitDock Spatial runs directly in PICO Browser (via WebXR `immersive-vr` / `immersive-ar` sessions) and falls back immediately to a 6-DoF desktop and emulator workspace (`Orbit` + `WASD`/`QE` flight + simulated PICO ray, hand-pinch, and gaze-dwell controls). Any reviewer can inspect a 3D orbital docking bay, drop surface probes, test engineering tolerance rules, query cited telemetry diagnostics, and export a SHA-256-verified inspection manifest in one click without needing a physical headset.

---

## Visual Walkthrough

### 1. 3D Orbital Docking Bay & Cited Telemetry Diagnostics

![OrbitDock Spatial 3D Orbital Docking Bay Overview](docs/screenshots/01-orbital-bay-overview.png)

*Full 3D WebGL docking bay featuring six inspectable hardware assemblies, voxelized depth point-cloud overlays, clearance envelope wireframes, live 6-DoF camera pose telemetry, and cited `[RC-01]`..`[RC-06]` diagnostic receipts.*

### 2. Thermal Heatmap Overlay, Pinned 3D Surface Probes & PICO Dwell State Machine

![Thermal Heatmap Overlay and 3D Spatial Anchors](docs/screenshots/02-thermal-heatmap-anchors.png)

*Calibrated FLIR-style thermal shading mapped from component thermal deltas, an operator-pinned 3D probe with surface-normal vector on the port radiator bank, and the PICO anti-misclick dwell state machine.*

### 3. Cited Spatial AI Copilot & SHA-256 Verified PICO Overlay Manifest

![Spatial AI Copilot and SHA-256 Signed Manifest](docs/screenshots/03-copilot-sha256-manifest.png)

*Close-up inspection of a protruding shear bolt on the forward docking ring flange, paired with deterministic cited Copilot answers and a canonical SHA-256 inspection manifest.*

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
|  WebXR + Three.js 3D Spatial Viewport (src/spatial/)                        |
|  - navigator.xr probe & dual XR controller rays (PICO Browser WebXR)        |
|  - Zero-headset 6-DoF fallback: Orbit, Pan, Zoom, WASD/QE, Hand-Ray laser   |
|  - Procedural 3D orbital bay, depth point clouds, thermal map, 3D pins      |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  Deterministic Spatial Inspection Engine (src/engine/)                      |
|  1. spatialMath.ts        : Unit-quaternion 6-DoF transforms, permutation-  |
|                             invariant voxel downsampling, Jacobi 3x3        |
|                             Tikhonov-regularized PCA plane fit, 6-DoF drift |
|                             math, AABB clearance envelopes, 3D raycasting   |
|  2. ruleEngine.ts         : Zero-eval recursive-descent AST tolerance       |
|                             parser with parse-time variable allowlist       |
|  3. anomalyModel.ts       : Scene-grouped leak-free SceneGroupKFold CV +    |
|                             fold-isolated L2 logistic scorer (Lipschitz cap)|
|  4. gestureStateMachine.ts: PICO Controller / Hand-Pinch / Gaze-Dwell FSM   |
|                             with jitter rejection & refractory cooldown     |
|  5. diagnosticsEngine.ts  : Cited diagnostic cards ([RC-01]..[RC-06]),      |
|                             user-dropped 3D anchor inspection, AI Copilot   |
|  6. reportExport.ts       : Pure-TS RFC 6234 SHA-256, semantic-only cache   |
|                             keys (runtime knobs excluded), tamper detection |
+-----------------------------------------------------------------------------+
```

## Engineering Invariants

- **Deterministic 3D Spatial Geometry**: Voxel downsampling sorts occupied voxel buckets lexicographically so output is invariant to point permutation. Plane fitting uses a pure TypeScript symmetric 3x3 Jacobi eigensolver with Tikhonov ridge regularization and an explicit eigenvalue-tie guard for collinear or constant clouds.
- **Zero-`eval` Tolerance Rule Security**: Engineering tolerance rules (such as `planarity_error_mm <= 2.5 and abs(thermal_delta_c) <= 6.0`) are tokenized and parsed into a bounded AST (`<= 256` chars, `<= 64` nodes, `<= 14` depth). Every variable is validated against the metric allowlist at parse time, blocking short-circuit bypasses (`planarity_error_mm <= 2.5 or ghost_var < 1.0`), attribute traversal, private `_` identifiers, and arbitrary function calls.
- **Leak-Free Scene-Grouped Scoring**: Calibration splits strictly by `sceneId` via `SceneGroupKFold` with train/validation disjointness checks and fold-local standardization. Logistic optimization caps effective step size by the Lipschitz smoothness bound (`0.25 * mean(||x||^2) + l2Reg / n`) so high regularization never diverges.
- **Anti-Misclick Spatial Input**: The PICO input state machine enforces dwell arming (`450 ms`), spatial ray jitter reset (`22 mm` default radius), target-switch reset, and post-selection refractory cooldown (`300 ms`) across controller ray, hand-pinch (`>= 0.78`), and gaze-dwell modes.
- **Verifiable Inspection Manifests**: Semantic cache keys hash mission identity, dataset frame IDs, voxel size, model hyperparameters, and rule specs while rejecting runtime-only knobs (`batch_size`, `device`, `num_workers`, `fps`). Exported JSON bundles carry a canonical RFC 6234 SHA-256 digest checked via `verifySignedInspectionReport()`.

---

## Quick Start

```bash
npm install
npm run typecheck
npm test
npm run build
npm run dev
```

Open the local URL printed by Vite (default `http://localhost:5173`).

### Controls in the 3D Viewport

| Action | Desktop / Emulator Fallback | PICO Browser / WebXR |
| --- | --- | --- |
| Orbit / Pan / Zoom | Left-drag / Right-drag / Scroll | 6-DoF head movement |
| 6-DoF Translation | `W` `A` `S` `D` + `Q` / `E` | Room-scale / local-floor walk |
| Inspect Component | Hover + click (or dwell-gated trigger) | Point XR ray + Trigger or Hand Pinch |
| Drop 3D Spatial Anchor | Toggle **Drop Anchor** + click any 3D surface | Press XR Controller Squeeze (Grip) |
| Visual Layers | Toggle **Point Cloud**, **Thermal Map**, **Clearance** | HUD buttons |

See [docs/PICO_EMULATOR_GUIDE.md](docs/PICO_EMULATOR_GUIDE.md) for PICO Browser WebXR session notes and overlay manifest integration details.

---

## Verification Summary

- **TypeScript Strict Check**: `npm run typecheck` (`tsc --noEmit` — 0 errors).
- **Automated Test Suite**: `npm test` — **67 Vitest unit and 3D spatial-geometry tests across 7 files (`100% PASS`)**, covering quaternion transforms, permutation-invariant voxelization, rank-0/rank-1 plane fitting, 6-DoF drift, AABB clearance envelopes, 3D raycasting, zero-`eval` AST security & short-circuit guards, leak-free `SceneGroupKFold` mutation invariance, Lipschitz L2 stability, PICO anti-misclick dwell gating, cited Copilot answers, NIST FIPS 180-4 SHA-256 vectors, and report tamper detection.
- **Production Bundle**: `npm run build` (`vite build --base=./`) producing standalone static assets for GitHub Pages and offline review.
- **Headless Chrome QA (`1440x900` & `390x844`)**: 0 console errors, 0 page errors, 0 horizontal overflow on desktop and mobile, verified WebGL 3D rendering (`233+` color buckets), interactive AST block test, custom 3D anchor pinning, and SHA-256 manifest verification.
- **Secret Scan**: `gitleaks detect --source . --redact` — `0` leaks.

## License

MIT License — see [LICENSE](LICENSE).
