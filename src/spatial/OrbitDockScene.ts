import * as THREE from 'three';
import {
  DiagnosticCard,
  GestureSnapshot,
  HardwareComponentSpec,
  InputMode,
  InspectionSeverity,
  MissionScenario,
  Pose6DoF,
  SpatialAnchor,
  SpatialGestureStateMachine,
  Vec3,
} from '../engine';
import { WebXRBridge, WebXRStateSnapshot } from './webxrBridge';

export interface SceneCallbacks {
  onSelectComponent: (componentId: string) => void;
  onPlaceAnchor: (worldPos: Vec3, surfaceNormal: Vec3, hostComponentId: string | null) => void;
  onPoseUpdate: (pose: Pose6DoF) => void;
  onGestureUpdate: (snapshot: GestureSnapshot) => void;
  onXRUpdate: (snapshot: WebXRStateSnapshot) => void;
}

export interface SceneLayerFlags {
  showPointCloud: boolean;
  showThermalHeatmap: boolean;
  showClearanceEnvelopes: boolean;
  dropAnchorMode: boolean;
}

const SEVERITY_COLORS: Record<InspectionSeverity, number> = {
  PASS: 0x10b981,
  WARN: 0xf59e0b,
  CRITICAL: 0xef4444,
};

function thermalColor(deltaC: number): THREE.Color {
  // Calibrated FLIR-inspired color ramp: <=0C cool blue, ~3C cyan/green, ~6C amber, >=10C crimson
  const t = Math.min(1, Math.max(0, (deltaC + 2) / 14));
  const c = new THREE.Color();
  if (t < 0.33) {
    c.lerpColors(new THREE.Color(0x0ea5e9), new THREE.Color(0x10b981), t / 0.33);
  } else if (t < 0.66) {
    c.lerpColors(new THREE.Color(0x10b981), new THREE.Color(0xf59e0b), (t - 0.33) / 0.33);
  } else {
    c.lerpColors(new THREE.Color(0xf59e0b), new THREE.Color(0xef4444), (t - 0.66) / 0.34);
  }
  return c;
}

export class OrbitDockScene {
  private readonly container: HTMLElement;
  private readonly callbacks: SceneCallbacks;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly xrBridge: WebXRBridge;
  private readonly gestureFSM: SpatialGestureStateMachine;

  private readonly bayGroup = new THREE.Group();
  private readonly moduleGroup = new THREE.Group();
  private readonly anchorGroup = new THREE.Group();
  private readonly pointCloudGroup = new THREE.Group();
  private readonly clearanceGroup = new THREE.Group();
  private readonly interactiveMeshes: THREE.Object3D[] = [];
  private readonly moduleMaterials = new Map<
    string,
    { meshes: THREE.Mesh[]; baseColors: number[]; thermalDeltaC: number; severity: InspectionSeverity }
  >();
  private readonly anchorMeshes = new Map<string, THREE.Group>();

  // Raycast laser & surface reticle
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2(0, 0);
  private readonly laserLine: THREE.Line;
  private readonly reticleGroup = new THREE.Group();
  private readonly reticleRing: THREE.Mesh;
  private readonly dwellArcMesh: THREE.Mesh;
  private readonly scanPlaneMesh: THREE.Mesh;

  // 6-DoF Orbit + WASD camera controller state
  private cameraTarget = new THREE.Vector3(0, 1.75, -1.0);
  private desiredCamPos = new THREE.Vector3(3.35, 2.55, 3.65);
  private desiredTarget = new THREE.Vector3(0, 1.75, -1.0);
  private camTransitionActive = false;
  private spherical = new THREE.Spherical();
  private isDragging = false;
  private isPanning = false;
  private pointerDownPos = { x: 0, y: 0 };
  private lastPointerPos = { x: 0, y: 0 };
  private pointerInside = false;
  private triggerPressed = false;
  private simulatedPinchStrength = 0;
  private readonly pressedKeys = new Set<string>();

  private selectedComponentId: string | null = null;
  private hoveredHit: {
    componentId: string | null;
    point: THREE.Vector3;
    normal: THREE.Vector3;
  } | null = null;

  private layers: SceneLayerFlags = {
    showPointCloud: true,
    showThermalHeatmap: false,
    showClearanceEnvelopes: true,
    dropAnchorMode: false,
  };

  private clock = new THREE.Clock();
  private lastPoseEmitMs = 0;
  private lastGestureEmitMs = 0;
  private disposed = false;
  private resizeObserver: ResizeObserver | null = null;

  constructor(container: HTMLElement, callbacks: SceneCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x060b14);
    this.scene.fog = new THREE.FogExp2(0x060b14, 0.042);

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 240);
    this.camera = new THREE.PerspectiveCamera(50, width / height, 0.08, 90);
    this.camera.position.copy(this.desiredCamPos);
    this.camera.lookAt(this.cameraTarget);
    this.syncSphericalFromCamera();

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.22;
    this.renderer.xr.enabled = true;
    this.renderer.domElement.className = 'spatial-webgl-canvas';
    this.renderer.domElement.setAttribute(
      'aria-label',
      'OrbitDock 3D Orbital Hardware Inspection Viewport',
    );
    container.innerHTML = '';
    container.appendChild(this.renderer.domElement);

    this.gestureFSM = new SpatialGestureStateMachine(
      {
        dwellDurationMs: 450,
        cooldownMs: 280,
        jitterRadiusMm: 26,
        requireDwellForSelect: false,
      },
      'emulator_mouse',
    );

    this.xrBridge = new WebXRBridge(this.renderer, this.scene, {
      onSelectStart: (_idx, ctrl) => this.handleXRControllerSelect(ctrl, true),
      onSelectEnd: () => {
        this.triggerPressed = false;
      },
      onSqueezeStart: (_idx, ctrl) => this.handleXRControllerAnchorDrop(ctrl),
      onSessionChange: (snap) => this.callbacks.onXRUpdate(snap),
    });

    this.setupLighting();
    this.buildOrbitalBayArchitecture();

    this.scene.add(this.bayGroup);
    this.scene.add(this.moduleGroup);
    this.scene.add(this.anchorGroup);
    this.scene.add(this.pointCloudGroup);
    this.scene.add(this.clearanceGroup);

    // Inspection laser ray beam
    const laserGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0, -1),
    ]);
    const laserMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.72,
    });
    this.laserLine = new THREE.Line(laserGeo, laserMat);
    this.laserLine.visible = false;
    this.scene.add(this.laserLine);

    // Reticle ring + dwell ring on hovered 3D surface
    this.reticleRing = new THREE.Mesh(
      new THREE.RingGeometry(0.055, 0.075, 28),
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
      }),
    );
    this.dwellArcMesh = new THREE.Mesh(
      new THREE.RingGeometry(0.082, 0.11, 28),
      new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.95,
      }),
    );
    this.dwellArcMesh.scale.setScalar(0.01);
    this.reticleGroup.add(this.reticleRing);
    this.reticleGroup.add(this.dwellArcMesh);
    this.reticleGroup.visible = false;
    this.scene.add(this.reticleGroup);

    // Subtle volumetric LIDAR sweep plane passing through bay
    this.scanPlaneMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(6.8, 0.04),
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.18,
        side: THREE.DoubleSide,
      }),
    );
    this.scanPlaneMesh.rotation.x = Math.PI / 2;
    this.scanPlaneMesh.position.set(0, 0.05, -0.5);
    this.scene.add(this.scanPlaneMesh);

    this.bindEvents();
    void this.xrBridge.probeCapabilities();
    this.renderer.setAnimationLoop(() => this.tick());
  }

  private setupLighting(): void {
    const hemi = new THREE.HemisphereLight(0xbae6fd, 0x1e293b, 1.35);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xf0f9ff, 1.75);
    keyLight.position.set(4.2, 6.2, 5.0);
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 1.05);
    rimLight.position.set(-4.8, 3.4, -2.5);
    this.scene.add(rimLight);

    const bayGlow = new THREE.PointLight(0x38bdf8, 1.6, 16);
    bayGlow.position.set(0, 3.1, -0.6);
    this.scene.add(bayGlow);

    const starboardFill = new THREE.PointLight(0x93c5fd, 1.2, 12);
    starboardFill.position.set(0.6, 1.8, 1.2);
    this.scene.add(starboardFill);
  }

  private buildOrbitalBayArchitecture(): void {
    // 1. Deep-space starfield surrounding the docking station
    const starCount = 420;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const r = 16 + ((i * 73) % 28);
      const theta = ((i * 137.5) * Math.PI) / 180;
      const phi = Math.acos(1 - 2 * (((i * 29) % starCount) / starCount));
      starPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      starPos[i * 3 + 1] = Math.abs(r * Math.cos(phi)) - 2;
      starPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0xbae6fd,
      size: 0.09,
      transparent: true,
      opacity: 0.72,
    });
    this.bayGroup.add(new THREE.Points(starGeo, starMat));

    // 2. Orbital bay deck plate + precision metric floor grid
    const deckMat = new THREE.MeshStandardMaterial({
      color: 0x0b1322,
      metalness: 0.65,
      roughness: 0.48,
    });
    const deck = new THREE.Mesh(new THREE.BoxGeometry(8.2, 0.14, 8.2), deckMat);
    deck.position.set(0, -0.07, -0.6);
    deck.userData = { surfaceTag: 'orbital_deck' };
    this.bayGroup.add(deck);
    this.interactiveMeshes.push(deck);

    const grid = new THREE.GridHelper(8.0, 16, 0x1d4ed8, 0x16243a);
    grid.position.set(0, 0.005, -0.6);
    this.bayGroup.add(grid);

    // 3. Forward pressurized bulkhead wall
    const hullMat = new THREE.MeshStandardMaterial({
      color: 0x162235,
      metalness: 0.72,
      roughness: 0.36,
    });
    const fwdWall = new THREE.Mesh(new THREE.BoxGeometry(6.4, 3.8, 0.24), hullMat);
    fwdWall.position.set(0, 1.9, -2.92);
    fwdWall.userData = { surfaceTag: 'forward_bulkhead' };
    this.bayGroup.add(fwdWall);
    this.interactiveMeshes.push(fwdWall);

    // 4. Structural rib arches framing the bay
    const ribMat = new THREE.MeshStandardMaterial({
      color: 0x24344d,
      metalness: 0.78,
      roughness: 0.32,
    });
    const ribZPositions = [-2.55, -1.1, 0.45];
    for (const rz of ribZPositions) {
      const leftCol = new THREE.Mesh(new THREE.BoxGeometry(0.18, 3.65, 0.22), ribMat);
      leftCol.position.set(-3.12, 1.82, rz);
      this.bayGroup.add(leftCol);

      const rightCol = new THREE.Mesh(new THREE.BoxGeometry(0.18, 3.65, 0.22), ribMat);
      rightCol.position.set(3.12, 1.82, rz);
      this.bayGroup.add(rightCol);

      const topBeam = new THREE.Mesh(new THREE.BoxGeometry(6.42, 0.16, 0.22), ribMat);
      topBeam.position.set(0, 3.62, rz);
      this.bayGroup.add(topBeam);

      // Recessed overhead cyan telemetry light strip
      const strip = new THREE.Mesh(
        new THREE.BoxGeometry(4.6, 0.03, 0.05),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8 }),
      );
      strip.position.set(0, 3.52, rz);
      this.bayGroup.add(strip);
    }

    // 5. Side service wall panels
    const sideWallMat = new THREE.MeshStandardMaterial({
      color: 0x101a2b,
      metalness: 0.6,
      roughness: 0.45,
    });
    const portWall = new THREE.Mesh(new THREE.BoxGeometry(0.16, 3.5, 4.6), sideWallMat);
    portWall.position.set(-3.15, 1.75, -0.65);
    portWall.userData = { surfaceTag: 'port_bulkhead' };
    this.bayGroup.add(portWall);
    this.interactiveMeshes.push(portWall);

    const stbdWall = new THREE.Mesh(new THREE.BoxGeometry(0.16, 3.5, 4.6), sideWallMat);
    stbdWall.position.set(3.15, 1.75, -0.65);
    stbdWall.userData = { surfaceTag: 'starboard_bulkhead' };
    this.bayGroup.add(stbdWall);
    this.interactiveMeshes.push(stbdWall);
  }

  public loadMissionScene(
    scenario: MissionScenario,
    cards: readonly DiagnosticCard[],
    anchors: readonly SpatialAnchor[],
  ): void {
    // Clear previous mission meshes while keeping static bay architecture
    this.clearGroup(this.moduleGroup);
    this.clearGroup(this.anchorGroup);
    this.clearGroup(this.pointCloudGroup);
    this.clearGroup(this.clearanceGroup);
    this.moduleMaterials.clear();
    this.anchorMeshes.clear();

    // Keep only static bay surfaces in interactiveMeshes
    const staticSurfaces = this.interactiveMeshes.filter((o) => Boolean(o.userData?.surfaceTag));
    this.interactiveMeshes.length = 0;
    this.interactiveMeshes.push(...staticSurfaces);

    const cardById = new Map(cards.map((c) => [c.componentId, c]));

    for (const comp of scenario.components) {
      const card = cardById.get(comp.id);
      const severity: InspectionSeverity = card?.severity ?? 'PASS';
      this.buildHardwareModule(comp, severity);
      this.buildComponentPointCloud(comp);
      if (card) {
        this.buildClearanceEnvelope(comp, card);
      }
    }

    for (const anchor of anchors) {
      this.addOrUpdateAnchorPin(anchor);
    }

    this.applyLayerVisibility();
    if (!this.selectedComponentId && cards.length > 0) {
      this.selectedComponentId = cards[0].componentId;
    }
    this.highlightSelectedAnchor();
  }

  public addOrUpdateAnchorPin(anchor: SpatialAnchor): void {
    const existing = this.anchorMeshes.get(anchor.anchorId);
    if (existing) {
      this.anchorGroup.remove(existing);
    }

    const color = SEVERITY_COLORS[anchor.severity];
    const group = new THREE.Group();
    group.position.set(
      anchor.worldPositionM[0],
      anchor.worldPositionM[1],
      anchor.worldPositionM[2],
    );
    group.userData = {
      componentId: anchor.componentId,
      anchorId: anchor.anchorId,
      baseY: anchor.worldPositionM[1],
    };

    const stemHeight = anchor.isUserPlaced ? 0.34 : 0.42;
    const stemMat = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.75,
    });
    const stem = new THREE.Mesh(
      new THREE.CylinderGeometry(0.012, 0.012, stemHeight, 8),
      stemMat,
    );
    stem.position.y = stemHeight * 0.5;
    stem.userData = { componentId: anchor.componentId };
    group.add(stem);

    const beaconGeo = anchor.isUserPlaced
      ? new THREE.DodecahedronGeometry(0.085, 0)
      : new THREE.OctahedronGeometry(0.11, 0);
    const beaconMat = new THREE.MeshStandardMaterial({
      color,
      emissive: color,
      emissiveIntensity: anchor.severity === 'CRITICAL' ? 0.95 : 0.65,
      roughness: 0.25,
      metalness: 0.3,
    });
    const beacon = new THREE.Mesh(beaconGeo, beaconMat);
    beacon.position.y = stemHeight + 0.08;
    beacon.name = 'beacon_head';
    beacon.userData = { componentId: anchor.componentId };
    group.add(beacon);
    this.interactiveMeshes.push(beacon);

    const halo = new THREE.Mesh(
      new THREE.RingGeometry(0.13, 0.175, 28),
      new THREE.MeshBasicMaterial({
        color,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.85,
      }),
    );
    halo.rotation.x = -Math.PI / 2;
    halo.position.y = 0.02;
    halo.name = 'beacon_halo';
    group.add(halo);

    // Surface normal indicator arrow for user-placed spatial anchors
    if (anchor.isUserPlaced) {
      const nVec = new THREE.Vector3(
        anchor.surfaceNormalUnit[0],
        anchor.surfaceNormalUnit[1],
        anchor.surfaceNormalUnit[2],
      ).normalize();
      const arrow = new THREE.ArrowHelper(nVec, new THREE.Vector3(0, 0, 0), 0.28, 0x38bdf8, 0.07, 0.045);
      group.add(arrow);
    }

    this.anchorGroup.add(group);
    this.anchorMeshes.set(anchor.anchorId, group);
    this.highlightSelectedAnchor();
  }

  private buildHardwareModule(comp: HardwareComponentSpec, severity: InspectionSeverity): void {
    const group = new THREE.Group();
    group.position.set(comp.worldCenterM[0], comp.worldCenterM[1], comp.worldCenterM[2]);
    const meshes: THREE.Mesh[] = [];
    const baseColors: number[] = [];

    const registerMesh = (mesh: THREE.Mesh, hex: number) => {
      mesh.userData = { componentId: comp.id };
      group.add(mesh);
      meshes.push(mesh);
      baseColors.push(hex);
      this.interactiveMeshes.push(mesh);
    };

    const accentColor = SEVERITY_COLORS[severity];

    if (comp.category === 'docking_ring') {
      const ringMat = new THREE.MeshStandardMaterial({
        color: 0x64748b,
        metalness: 0.84,
        roughness: 0.26,
      });
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.86, 0.14, 20, 44), ringMat);
      registerMesh(ring, 0x64748b);

      const hatchMat = new THREE.MeshStandardMaterial({
        color: 0x1e293b,
        metalness: 0.72,
        roughness: 0.35,
      });
      const hatch = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.72, 0.12, 32), hatchMat);
      hatch.rotation.x = Math.PI / 2;
      registerMesh(hatch, 0x1e293b);

      // Perimeter shear bolts (highlight protruding fault bolt if critical)
      for (let i = 0; i < 12; i++) {
        const ang = (i / 12) * Math.PI * 2;
        const isFaultBolt = severity === 'CRITICAL' && i === 2;
        const boltHex = isFaultBolt ? 0xef4444 : 0x94a3b8;
        const bolt = new THREE.Mesh(
          new THREE.CylinderGeometry(0.036, 0.036, isFaultBolt ? 0.22 : 0.1, 10),
          new THREE.MeshStandardMaterial({
            color: boltHex,
            emissive: isFaultBolt ? 0xef4444 : 0x000000,
            emissiveIntensity: isFaultBolt ? 0.8 : 0,
            metalness: 0.8,
            roughness: 0.25,
          }),
        );
        bolt.rotation.x = Math.PI / 2;
        bolt.position.set(Math.cos(ang) * 0.86, Math.sin(ang) * 0.86, isFaultBolt ? 0.15 : 0.09);
        registerMesh(bolt, boltHex);
      }
    } else if (comp.category === 'thermal_radiator') {
      const frame = new THREE.Mesh(
        new THREE.BoxGeometry(0.24, 1.38, 1.76),
        new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.75, roughness: 0.35 }),
      );
      registerMesh(frame, 0x334155);

      for (let i = 0; i < 7; i++) {
        const finHex = severity === 'CRITICAL' && i >= 2 && i <= 4 ? 0xf97316 : 0x475569;
        const fin = new THREE.Mesh(
          new THREE.BoxGeometry(0.32, 0.11, 1.6),
          new THREE.MeshStandardMaterial({
            color: finHex,
            emissive: severity === 'CRITICAL' && i >= 2 && i <= 4 ? 0xea580c : 0x000000,
            emissiveIntensity: severity === 'CRITICAL' ? 0.45 : 0,
            metalness: 0.7,
            roughness: 0.28,
          }),
        );
        fin.position.set(0.08, -0.54 + i * 0.18, 0);
        fin.rotation.z = 0.22;
        registerMesh(fin, finHex);
      }
    } else if (comp.category === 'coolant_manifold') {
      const block = new THREE.Mesh(
        new THREE.BoxGeometry(0.56, 0.48, 0.96),
        new THREE.MeshStandardMaterial({ color: 0x1e3a5f, metalness: 0.72, roughness: 0.34 }),
      );
      registerMesh(block, 0x1e3a5f);

      for (const offsetY of [-0.14, 0.14]) {
        const pipe = new THREE.Mesh(
          new THREE.CylinderGeometry(0.065, 0.065, 1.15, 16),
          new THREE.MeshStandardMaterial({ color: 0x38bdf8, metalness: 0.82, roughness: 0.22 }),
        );
        pipe.rotation.x = Math.PI / 2;
        pipe.position.set(0.24, offsetY, 0);
        registerMesh(pipe, 0x38bdf8);
      }
      const wheel = new THREE.Mesh(
        new THREE.TorusGeometry(0.14, 0.025, 10, 20),
        new THREE.MeshStandardMaterial({
          color: accentColor,
          emissive: accentColor,
          emissiveIntensity: 0.35,
          metalness: 0.6,
          roughness: 0.3,
        }),
      );
      wheel.rotation.y = Math.PI / 2;
      wheel.position.set(0.34, 0.02, 0.22);
      registerMesh(wheel, accentColor);
    } else if (comp.category === 'avionics_bay') {
      const chassis = new THREE.Mesh(
        new THREE.BoxGeometry(0.46, 1.44, 1.38),
        new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.74, roughness: 0.35 }),
      );
      registerMesh(chassis, 0x1e293b);

      for (let slot = 0; slot < 4; slot++) {
        const blade = new THREE.Mesh(
          new THREE.BoxGeometry(0.12, 0.24, 1.16),
          new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.65, roughness: 0.32 }),
        );
        blade.position.set(-0.24, -0.45 + slot * 0.3, 0);
        registerMesh(blade, 0x334155);

        const led = new THREE.Mesh(
          new THREE.BoxGeometry(0.03, 0.04, 0.26),
          new THREE.MeshBasicMaterial({ color: slot === 1 ? accentColor : 0x38bdf8 }),
        );
        led.position.set(-0.31, -0.45 + slot * 0.3, -0.35);
        group.add(led);
      }
    } else if (comp.category === 'fastener_plate') {
      const plate = new THREE.Mesh(
        new THREE.BoxGeometry(0.88, 0.78, 0.14),
        new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.8, roughness: 0.28 }),
      );
      registerMesh(plate, 0x475569);

      for (let gx = -1; gx <= 1; gx += 2) {
        for (let gy = -1; gy <= 1; gy += 2) {
          const rivet = new THREE.Mesh(
            new THREE.CylinderGeometry(0.045, 0.045, 0.12, 6),
            new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.85, roughness: 0.2 }),
          );
          rivet.rotation.x = Math.PI / 2;
          rivet.position.set(gx * 0.28, gy * 0.24, 0.08);
          registerMesh(rivet, 0xcbd5e1);
        }
      }
    } else {
      // Dorsal solar gimbal coupling
      const yoke = new THREE.Mesh(
        new THREE.CylinderGeometry(0.46, 0.52, 0.26, 24),
        new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.82, roughness: 0.28 }),
      );
      registerMesh(yoke, 0x475569);

      const arm = new THREE.Mesh(
        new THREE.BoxGeometry(1.26, 0.16, 0.22),
        new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.78, roughness: 0.3 }),
      );
      arm.position.y = -0.18;
      registerMesh(arm, 0x64748b);

      const collar = new THREE.Mesh(
        new THREE.TorusGeometry(0.32, 0.04, 12, 24),
        new THREE.MeshStandardMaterial({
          color: accentColor,
          emissive: accentColor,
          emissiveIntensity: 0.45,
        }),
      );
      collar.rotation.x = Math.PI / 2;
      collar.position.y = -0.14;
      registerMesh(collar, accentColor);
    }

    this.moduleGroup.add(group);
    this.moduleMaterials.set(comp.id, {
      meshes,
      baseColors,
      thermalDeltaC: comp.thermalDeltaC,
      severity,
    });
  }

  private buildComponentPointCloud(comp: HardwareComponentSpec): void {
    const pts = comp.localPointsM;
    const positions = new Float32Array(pts.length * 3);
    const colors = new Float32Array(pts.length * 3);
    const baseThermal = thermalColor(comp.thermalDeltaC);

    for (let i = 0; i < pts.length; i++) {
      const [lx, ly, lz] = pts[i];
      // Project local sensor patch onto component surface envelope
      const zOffset = (lz - 0.8) * 3.8;
      positions[i * 3] = comp.worldCenterM[0] + lx * 1.15;
      positions[i * 3 + 1] = comp.worldCenterM[1] + ly * 1.15;
      positions[i * 3 + 2] = comp.worldCenterM[2] + 0.28 + zOffset;

      const deviationBoost = Math.min(1, Math.abs(lz - 0.8) / 0.018);
      const c = baseThermal.clone().lerp(new THREE.Color(0xfef08a), deviationBoost * 0.55);
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const mat = new THREE.PointsMaterial({
      size: 0.042,
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
    });
    this.pointCloudGroup.add(new THREE.Points(geo, mat));
  }

  private buildClearanceEnvelope(comp: HardwareComponentSpec, card: DiagnosticCard): void {
    const box = comp.boundingBox;
    const size = new THREE.Vector3(
      box.max[0] - box.min[0],
      box.max[1] - box.min[1],
      box.max[2] - box.min[2],
    );
    const center = new THREE.Vector3(
      (box.min[0] + box.max[0]) * 0.5,
      (box.min[1] + box.max[1]) * 0.5,
      (box.min[2] + box.max[2]) * 0.5,
    );

    const color = card.clearance.breached
      ? 0xef4444
      : card.severity === 'WARN'
        ? 0xf59e0b
        : 0x38bdf8;
    const wire = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z)),
      new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: card.clearance.breached ? 0.9 : 0.34,
      }),
    );
    wire.position.copy(center);
    this.clearanceGroup.add(wire);

    // Draw clearance gap vector line to nearest neighbor envelope
    const gapGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(...comp.worldCenterM),
      new THREE.Vector3(...card.clearance.closestPointM),
    ]);
    const gapLine = new THREE.Line(
      gapGeo,
      new THREE.LineBasicMaterial({
        color: card.clearance.breached ? 0xef4444 : 0x10b981,
        transparent: true,
        opacity: 0.85,
      }),
    );
    this.clearanceGroup.add(gapLine);
  }

  public setLayers(patch: Partial<SceneLayerFlags>): void {
    this.layers = { ...this.layers, ...patch };
    this.applyLayerVisibility();
  }

  public getLayers(): SceneLayerFlags {
    return { ...this.layers };
  }

  private applyLayerVisibility(): void {
    this.pointCloudGroup.visible = this.layers.showPointCloud;
    this.clearanceGroup.visible = this.layers.showClearanceEnvelopes;

    for (const entry of this.moduleMaterials.values()) {
      const tCol = thermalColor(entry.thermalDeltaC);
      entry.meshes.forEach((mesh, idx) => {
        const mat = mesh.material as THREE.MeshStandardMaterial;
        if (!mat || !('color' in mat)) return;
        if (this.layers.showThermalHeatmap) {
          mat.color.copy(tCol);
          mat.emissive.copy(tCol);
          mat.emissiveIntensity = Math.min(0.85, Math.max(0.18, Math.abs(entry.thermalDeltaC) / 14));
        } else {
          mat.color.setHex(entry.baseColors[idx]);
          if (entry.severity === 'CRITICAL' && entry.baseColors[idx] === 0xef4444) {
            mat.emissive.setHex(0xef4444);
            mat.emissiveIntensity = 0.75;
          } else if (entry.severity === 'CRITICAL' && entry.baseColors[idx] === 0xf97316) {
            mat.emissive.setHex(0xea580c);
            mat.emissiveIntensity = 0.45;
          } else {
            mat.emissive.setHex(0x000000);
            mat.emissiveIntensity = 0;
          }
        }
      });
    }
  }

  public setSelectedComponent(componentId: string | null): void {
    this.selectedComponentId = componentId;
    this.highlightSelectedAnchor();
  }

  private highlightSelectedAnchor(): void {
    for (const group of this.anchorMeshes.values()) {
      const isSelected = group.userData.componentId === this.selectedComponentId;
      const halo = group.getObjectByName('beacon_halo') as THREE.Mesh | undefined;
      if (halo) {
        halo.scale.setScalar(isSelected ? 1.55 : 1.0);
      }
    }
  }

  public focusCameraOn(position: Vec3, target: Vec3): void {
    this.desiredCamPos.set(position[0], position[1], position[2]);
    this.desiredTarget.set(target[0], target[1], target[2]);
    this.camTransitionActive = true;
  }

  public resetCameraView(): void {
    this.focusCameraOn([3.35, 2.55, 3.65], [0, 1.75, -1.0]);
  }

  public setInputMode(mode: InputMode): void {
    const requireDwell = mode !== 'emulator_mouse';
    this.gestureFSM.updateConfig({ requireDwellForSelect: requireDwell });
    this.gestureFSM.setInputMode(mode, performance.now());
    this.callbacks.onGestureUpdate(this.gestureFSM.getSnapshot());
  }

  public simulatePicoTriggerPulse(): void {
    const targetId = this.hoveredHit?.componentId ?? this.selectedComponentId;
    if (!targetId) return;
    const now = performance.now();
    const hitPoint: Vec3 = this.hoveredHit
      ? [this.hoveredHit.point.x, this.hoveredHit.point.y, this.hoveredHit.point.z]
      : [0, 1.8, -2.5];

    // Run deterministic hover + full dwell arming + confirmation pulse for emulator testing
    this.gestureFSM.step({ timestampMs: now, targetId, hitPointM: hitPoint, triggerPressed: false });
    const armedTime = now + this.gestureFSM.getConfig().dwellDurationMs + 20;
    const res = this.gestureFSM.step({
      timestampMs: armedTime,
      targetId,
      hitPointM: hitPoint,
      triggerPressed: true,
      pinchStrength: 0.92,
    });
    this.callbacks.onGestureUpdate(res.snapshot);
    if (res.confirmedId) {
      this.callbacks.onSelectComponent(res.confirmedId);
    }
  }

  public async toggleWebXR(): Promise<WebXRStateSnapshot> {
    return this.xrBridge.toggleXRSession();
  }

  public getGestureSnapshot(): GestureSnapshot {
    return this.gestureFSM.getSnapshot();
  }

  private handleXRControllerSelect(controller: THREE.XRTargetRaySpace, pressed: boolean): void {
    this.triggerPressed = pressed;
    const tempMatrix = new THREE.Matrix4().identity().extractRotation(controller.matrixWorld);
    this.raycaster.ray.origin.setFromMatrixPosition(controller.matrixWorld);
    this.raycaster.ray.direction.set(0, 0, -1).applyMatrix4(tempMatrix);
    const hits = this.raycaster.intersectObjects(this.interactiveMeshes, false);
    if (hits.length > 0) {
      const hit = hits[0];
      const compId = (hit.object.userData?.componentId as string) ?? null;
      if (this.layers.dropAnchorMode) {
        const n = hit.face ? hit.face.normal.clone().transformDirection(hit.object.matrixWorld) : new THREE.Vector3(0, 1, 0);
        this.callbacks.onPlaceAnchor(
          [hit.point.x, hit.point.y, hit.point.z],
          [n.x, n.y, n.z],
          compId,
        );
      } else if (compId) {
        this.callbacks.onSelectComponent(compId);
      }
    }
  }

  private handleXRControllerAnchorDrop(controller: THREE.XRTargetRaySpace): void {
    const tempMatrix = new THREE.Matrix4().identity().extractRotation(controller.matrixWorld);
    this.raycaster.ray.origin.setFromMatrixPosition(controller.matrixWorld);
    this.raycaster.ray.direction.set(0, 0, -1).applyMatrix4(tempMatrix);
    const hits = this.raycaster.intersectObjects(this.interactiveMeshes, false);
    if (hits.length > 0) {
      const hit = hits[0];
      const compId = (hit.object.userData?.componentId as string) ?? null;
      const n = hit.face ? hit.face.normal.clone().transformDirection(hit.object.matrixWorld) : new THREE.Vector3(0, 1, 0);
      this.callbacks.onPlaceAnchor(
        [hit.point.x, hit.point.y, hit.point.z],
        [n.x, n.y, n.z],
        compId,
      );
    }
  }

  private syncSphericalFromCamera(): void {
    const offset = this.camera.position.clone().sub(this.cameraTarget);
    this.spherical.setFromVector3(offset);
  }

  private bindEvents(): void {
    const dom = this.renderer.domElement;

    dom.addEventListener('contextmenu', (e) => e.preventDefault());

    dom.addEventListener('pointerdown', (e) => {
      this.camTransitionActive = false;
      this.isDragging = true;
      this.isPanning = e.button === 2 || e.shiftKey;
      this.pointerDownPos = { x: e.clientX, y: e.clientY };
      this.lastPointerPos = { x: e.clientX, y: e.clientY };
      this.updatePointerNdc(e);
    });

    window.addEventListener('pointermove', (e) => {
      const rect = dom.getBoundingClientRect();
      this.pointerInside =
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom;
      if (this.pointerInside) {
        this.updatePointerNdc(e);
      }
      if (!this.isDragging) return;

      const dx = e.clientX - this.lastPointerPos.x;
      const dy = e.clientY - this.lastPointerPos.y;
      this.lastPointerPos = { x: e.clientX, y: e.clientY };

      if (this.isPanning) {
        const panScale = 0.0045 * Math.max(1.2, this.spherical.radius);
        const right = new THREE.Vector3(1, 0, 0).applyQuaternion(this.camera.quaternion);
        const up = new THREE.Vector3(0, 1, 0).applyQuaternion(this.camera.quaternion);
        const delta = right.multiplyScalar(-dx * panScale).add(up.multiplyScalar(dy * panScale));
        this.camera.position.add(delta);
        this.cameraTarget.add(delta);
      } else {
        this.syncSphericalFromCamera();
        this.spherical.theta -= dx * 0.0065;
        this.spherical.phi = Math.min(
          Math.PI * 0.48,
          Math.max(0.18, this.spherical.phi - dy * 0.0065),
        );
        const offset = new THREE.Vector3().setFromSpherical(this.spherical);
        this.camera.position.copy(this.cameraTarget).add(offset);
        this.camera.lookAt(this.cameraTarget);
      }
    });

    window.addEventListener('pointerup', (e) => {
      if (!this.isDragging) return;
      this.isDragging = false;
      this.isPanning = false;
      const moved = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
      if (moved < 6 && this.pointerInside) {
        this.handleCanvasClick();
      }
    });

    dom.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        this.camTransitionActive = false;
        this.syncSphericalFromCamera();
        this.spherical.radius = Math.min(9.5, Math.max(1.1, this.spherical.radius * (1 + e.deltaY * 0.001)));
        const offset = new THREE.Vector3().setFromSpherical(this.spherical);
        this.camera.position.copy(this.cameraTarget).add(offset);
        this.camera.lookAt(this.cameraTarget);
      },
      { passive: false },
    );

    window.addEventListener('keydown', (e) => {
      const activeTag = document.activeElement?.tagName;
      if (activeTag === 'INPUT' || activeTag === 'TEXTAREA' || activeTag === 'SELECT') return;
      const key = e.key.toLowerCase();
      if (['w', 'a', 's', 'd', 'q', 'e'].includes(key)) {
        this.pressedKeys.add(key);
        this.camTransitionActive = false;
      }
    });

    window.addEventListener('keyup', (e) => {
      this.pressedKeys.delete(e.key.toLowerCase());
    });

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.handleResize());
      this.resizeObserver.observe(this.container);
    } else {
      window.addEventListener('resize', () => this.handleResize());
    }
  }

  private updatePointerNdc(e: PointerEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  }

  private handleCanvasClick(): void {
    this.updateRaycastHover();
    if (!this.hoveredHit) return;

    if (this.layers.dropAnchorMode) {
      this.callbacks.onPlaceAnchor(
        [this.hoveredHit.point.x, this.hoveredHit.point.y, this.hoveredHit.point.z],
        [this.hoveredHit.normal.x, this.hoveredHit.normal.y, this.hoveredHit.normal.z],
        this.hoveredHit.componentId,
      );
      return;
    }

    if (this.hoveredHit.componentId) {
      const now = performance.now();
      const res = this.gestureFSM.step({
        timestampMs: now,
        targetId: this.hoveredHit.componentId,
        hitPointM: [this.hoveredHit.point.x, this.hoveredHit.point.y, this.hoveredHit.point.z],
        triggerPressed: true,
        pinchStrength: this.simulatedPinchStrength,
      });
      this.callbacks.onGestureUpdate(res.snapshot);
      if (res.confirmedId) {
        this.callbacks.onSelectComponent(res.confirmedId);
      } else if (this.gestureFSM.getSnapshot().inputMode === 'emulator_mouse') {
        this.callbacks.onSelectComponent(this.hoveredHit.componentId);
      }
    }
  }

  private updateRaycastHover(): void {
    if (!this.pointerInside && !this.renderer.xr.isPresenting) {
      this.laserLine.visible = false;
      this.reticleGroup.visible = false;
      this.hoveredHit = null;
      return;
    }

    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const hits = this.raycaster.intersectObjects(this.interactiveMeshes, false);

    if (hits.length === 0) {
      this.laserLine.visible = false;
      this.reticleGroup.visible = false;
      this.hoveredHit = null;
      return;
    }

    const hit = hits[0];
    const compId = (hit.object.userData?.componentId as string) ?? null;
    const worldNormal = hit.face
      ? hit.face.normal.clone().transformDirection(hit.object.matrixWorld).normalize()
      : new THREE.Vector3(0, 1, 0);

    this.hoveredHit = {
      componentId: compId,
      point: hit.point.clone(),
      normal: worldNormal,
    };

    // Position simulated right-hand PICO ray origin slightly lower-right of camera
    const handOffset = new THREE.Vector3(0.32, -0.26, -0.45).applyQuaternion(this.camera.quaternion);
    const rayStart = this.camera.position.clone().add(handOffset);
    const posAttr = this.laserLine.geometry.getAttribute('position') as THREE.BufferAttribute;
    posAttr.setXYZ(0, rayStart.x, rayStart.y, rayStart.z);
    posAttr.setXYZ(1, hit.point.x, hit.point.y, hit.point.z);
    posAttr.needsUpdate = true;
    this.laserLine.visible = true;

    const laserMat = this.laserLine.material as THREE.LineBasicMaterial;
    laserMat.color.setHex(
      this.layers.dropAnchorMode ? 0xf59e0b : compId ? 0x38bdf8 : 0x64748b,
    );

    this.reticleGroup.position.copy(hit.point).addScaledVector(worldNormal, 0.015);
    this.reticleGroup.lookAt(hit.point.clone().add(worldNormal));
    this.reticleGroup.visible = true;
  }

  private tick(): void {
    if (this.disposed) return;

    const dt = Math.min(0.05, this.clock.getDelta());
    const elapsed = this.clock.elapsedTime;
    const nowMs = performance.now();

    // 1. Smooth camera preset transitions
    if (this.camTransitionActive && !this.renderer.xr.isPresenting) {
      const alpha = Math.min(1, dt * 6.5);
      this.camera.position.lerp(this.desiredCamPos, alpha);
      this.cameraTarget.lerp(this.desiredTarget, alpha);
      this.camera.lookAt(this.cameraTarget);
      if (this.camera.position.distanceTo(this.desiredCamPos) < 0.015) {
        this.camTransitionActive = false;
        this.syncSphericalFromCamera();
      }
    }

    // 2. 6-DoF WASD + Q/E spatial flight controls
    if (this.pressedKeys.size > 0 && !this.renderer.xr.isPresenting) {
      const speed = 2.4 * dt;
      const forward = new THREE.Vector3();
      this.camera.getWorldDirection(forward);
      const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();
      const move = new THREE.Vector3();

      if (this.pressedKeys.has('w')) move.addScaledVector(forward, speed);
      if (this.pressedKeys.has('s')) move.addScaledVector(forward, -speed);
      if (this.pressedKeys.has('d')) move.addScaledVector(right, speed);
      if (this.pressedKeys.has('a')) move.addScaledVector(right, -speed);
      if (this.pressedKeys.has('e')) move.y += speed;
      if (this.pressedKeys.has('q')) move.y -= speed;

      this.camera.position.add(move);
      this.cameraTarget.add(move);
      this.camera.position.y = Math.max(0.25, Math.min(4.2, this.camera.position.y));
    }

    // 3. Animate 3D anchor beacons & LIDAR sweep plane
    this.scanPlaneMesh.position.y = 0.25 + ((elapsed * 0.55) % 3.15);
    for (const group of this.anchorMeshes.values()) {
      const head = group.getObjectByName('beacon_head');
      if (head) {
        head.rotation.y = elapsed * 1.4;
      }
    }

    // 4. Update raycast + PICO anti-misclick dwell state machine
    this.updateRaycastHover();
    const fsmRes = this.gestureFSM.step({
      timestampMs: nowMs,
      targetId: this.hoveredHit?.componentId ?? null,
      hitPointM: this.hoveredHit
        ? [this.hoveredHit.point.x, this.hoveredHit.point.y, this.hoveredHit.point.z]
        : null,
      triggerPressed: this.triggerPressed,
      pinchStrength: this.simulatedPinchStrength,
    });

    if (fsmRes.confirmedId) {
      this.callbacks.onSelectComponent(fsmRes.confirmedId);
    }

    const dwellScale = Math.max(0.01, fsmRes.snapshot.dwellProgress);
    this.dwellArcMesh.scale.setScalar(dwellScale);

    if (nowMs - this.lastGestureEmitMs >= 80) {
      this.lastGestureEmitMs = nowMs;
      this.callbacks.onGestureUpdate(fsmRes.snapshot);
    }

    // 5. Emit 6-DoF camera pose readout to HUD (~15 Hz)
    if (nowMs - this.lastPoseEmitMs >= 66) {
      this.lastPoseEmitMs = nowMs;
      const p = this.camera.position;
      const q = this.camera.quaternion;
      this.callbacks.onPoseUpdate({
        positionM: [p.x, p.y, p.z],
        quaternionXYZW: [q.x, q.y, q.z, q.w],
      });
    }

    this.renderer.render(this.scene, this.camera);
  }

  public handleResize(): void {
    const width = Math.max(this.container.clientWidth, 280);
    const height = Math.max(this.container.clientHeight, 240);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  private clearGroup(group: THREE.Group): void {
    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
    }
  }

  public dispose(): void {
    this.disposed = true;
    this.renderer.setAnimationLoop(null);
    this.resizeObserver?.disconnect();
    this.renderer.dispose();
  }
}
