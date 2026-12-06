# PICO Emulator & WebXR Integration Guide

OrbitDock Spatial is built to run both inside a WebXR-capable PICO Browser / PICO Emulator runtime and directly inside any desktop or mobile browser via a 6-DoF fallback workspace.

## 1. WebXR Session Lifecycle (`src/spatial/webxrBridge.ts`)

At startup, `WebXRBridge.probeCapabilities()` inspects `navigator.xr`:

1. Queries `isSessionSupported('immersive-ar')` and `isSessionSupported('immersive-vr')`.
2. Detects PICO Browser user-agent strings to surface `PICO WebXR Ready` status.
3. When **Enter WebXR** is clicked on a supported device or emulator WebXR runtime, requests a session with optional features `['local-floor', 'bounded-floor', 'hand-tracking']` and attaches it via `renderer.xr.setSession(session)`.
4. Binds dual XR target-ray controller spaces (`renderer.xr.getController(0)` and `getController(1)`):
   - `selectstart` / `selectend`: casts a 3D ray against hardware assemblies and routes hits through `SpatialGestureStateMachine`.
   - `squeezestart`: drops a persistent 3D spatial probe anchor at the exact raycast surface point and face normal.

When `navigator.xr` is absent or no XR headset runtime is attached, OrbitDock stays in **PICO 6-DoF Emulator Mode** with mouse orbit, `WASD`/`QE` 6-DoF camera flight, simulated right-hand laser ray, and interactive PICO input mode buttons (`Emulator`, `PICO Ray`, `Hand Pinch`, `Gaze Dwell`).

## 2. PICO Spatial Overlay Manifest Schema

Every exported inspection report (`Export SHA-256 JSON`) embeds a canonical `overlays[]` array aligned by unique string `frameId`:

```json
{
  "anchorId": "anchor_dock_ring_01",
  "frameId": "bay_alpha__dock_ring_01",
  "componentId": "dock_ring_01",
  "label": "Forward Docking Ring Flange",
  "worldAnchorM": [0.0, 1.85, -2.55],
  "surfaceNormalUnit": [0.0, 0.0, 1.0],
  "severity": "CRITICAL",
  "anomalyProbability": 0.999124,
  "failedRuleIds": ["TOL_PLANARITY_MM", "TOL_PROTRUSION_MM", "TOL_TILT_DEG"],
  "isUserPlaced": false
}
```

Native PICO Android (Kotlin + PICO Spatial SDK) or Unity (PICO Unity Integration SDK) shells can consume this exact JSON manifest or embed the static `dist/` WebXR bundle directly inside a spatial WebView / WebXR host activity.

## 3. Running Headless QA Locally

```bash
npm run build
CHROME_BIN="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" node scripts/qa-headless.mjs
```

The QA runner verifies zero console/page errors, zero horizontal overflow at `1440x900` and `390x844`, non-blank WebGL pixel coverage, AST rule security rejection, 3D anchor pinning, and SHA-256 digest verification.
