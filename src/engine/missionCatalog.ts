import { eulerXYZToQuaternion } from './spatialMath';
import {
  BoundingBox3D,
  HardwareCategory,
  HardwareComponentSpec,
  MissionScenario,
  Pose6DoF,
  SpatialFrame,
  Vec3,
} from './types';

export interface SeededRng {
  next(): number;
  uniform(min: number, max: number): number;
  normal(mean?: number, std?: number): number;
  choice<T>(items: readonly T[]): T;
}

/**
 * Deterministic Mulberry32 PRNG with Box-Muller Gaussian sampling.
 */
export function createSeededRng(seed: number): SeededRng {
  let state = seed >>> 0;
  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const uniform = (min: number, max: number): number => min + (max - min) * next();

  const normal = (mean = 0, std = 1): number => {
    const u1 = Math.max(1e-12, next());
    const u2 = next();
    const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    return mean + z0 * std;
  };

  const choice = <T,>(items: readonly T[]): T => {
    const idx = Math.floor(next() * items.length);
    return items[Math.min(items.length - 1, idx)];
  };

  return { next, uniform, normal, choice };
}

export type PatchSignature = 'nominal' | 'warn_tilt' | 'critical_warp' | 'critical_protrusion';

export function generateSyntheticDepthPatch(
  seed: number,
  signature: PatchSignature,
  pointCount = 144,
): Vec3[] {
  const rng = createSeededRng(seed);
  const points: Vec3[] = [];
  const nominalZ = 0.8;

  for (let i = 0; i < pointCount; i++) {
    const x = rng.uniform(-0.32, 0.32);
    const y = rng.uniform(-0.32, 0.32);
    let z = nominalZ;

    if (signature === 'nominal') {
      z += 0.009 * x + rng.normal(0, 0.00075);
    } else if (signature === 'warn_tilt') {
      // ~4.1 deg tilt (tan(4.1 deg) ≈ 0.0717) with tight planarity
      z += 0.072 * x + rng.normal(0, 0.0011);
    } else if (signature === 'critical_warp') {
      // Significant structural bow + mild tilt
      z += 0.065 * x + 0.0095 * Math.sin(7.2 * x) + 0.004 * Math.cos(6.0 * y) + rng.normal(0, 0.0024);
    } else {
      // Localized shear bolt / flange protrusion on 10% of points + warp
      z += 0.08 * x + 0.0075 * Math.sin(6.5 * x) + rng.normal(0, 0.0022);
      if (i < Math.max(4, Math.floor(pointCount * 0.1))) {
        z += rng.uniform(0.014, 0.022);
      }
    }

    points.push([x, y, z]);
  }
  return points;
}

export function generateCalibrationDataset(
  nScenes = 12,
  framesPerScene = 6,
  pointsPerFrame = 96,
  seed = 42,
): SpatialFrame[] {
  const rng = createSeededRng(seed);
  const defectScenes = new Set<number>();
  const targetDefectScenes = Math.max(2, Math.round(nScenes * 0.45));
  const indices = Array.from({ length: nScenes }, (_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng.next() * (i + 1));
    const tmp = indices[i];
    indices[i] = indices[j];
    indices[j] = tmp;
  }
  for (let i = 0; i < targetDefectScenes; i++) {
    defectScenes.add(indices[i]);
  }

  const frames: SpatialFrame[] = [];
  for (let s = 0; s < nScenes; s++) {
    const sceneId = `pico_bay_${String(s).padStart(3, '0')}`;
    const assetId = `bulkhead_panel_${String(s).padStart(3, '0')}`;
    const sceneHasDefect = defectScenes.has(s);
    const basePos: Vec3 = [rng.uniform(-1.5, 1.5), rng.uniform(0.8, 1.8), rng.uniform(-1.5, 1.5)];
    const thermalBias = rng.normal(0, 0.55);

    for (let f = 0; f < framesPerScene; f++) {
      const frameId = `${sceneId}__frame_${String(f).padStart(4, '0')}`;
      const isDefect: 0 | 1 = sceneHasDefect && (f % 4 !== 0 || framesPerScene === 1) ? 1 : 0;

      const pose: Pose6DoF = {
        positionM: [
          basePos[0] + f * 0.07,
          basePos[1] + Math.sin(f * 0.4) * 0.04,
          basePos[2] + f * 0.03,
        ],
        quaternionXYZW: eulerXYZToQuaternion(
          rng.normal(0, 0.03),
          rng.normal(0, 0.03),
          rng.uniform(-0.3, 0.3),
        ),
      };

      const sig: PatchSignature =
        isDefect === 1
          ? f % 2 === 0
            ? 'critical_protrusion'
            : 'critical_warp'
          : 'nominal';
      const localPointsM = generateSyntheticDepthPatch(
        seed * 997 + s * 131 + f * 17,
        sig,
        pointsPerFrame,
      );

      const thermalDeltaC =
        isDefect === 1
          ? thermalBias + rng.uniform(6.8, 13.8)
          : thermalBias + rng.normal(0.4, 1.1);
      const illuminationScore = Math.min(
        1,
        Math.max(0.25, isDefect === 1 ? rng.normal(0.75, 0.07) : rng.normal(0.85, 0.05)),
      );

      frames.push({
        frameId,
        sceneId,
        assetId,
        timestampS: s * 100 + f * 0.5,
        pose,
        localPointsM,
        thermalDeltaC,
        illuminationScore,
        defectLabel: isDefect,
      });
    }
  }
  return frames;
}

interface ModuleGeometryAnchor {
  id: string;
  name: string;
  bayZone: string;
  category: HardwareCategory;
  worldCenterM: Vec3;
  halfExtents: Vec3;
  cameraPresetPos: Vec3;
  cameraPresetTarget: Vec3;
  neighborId: string;
}

const STATION_MODULES: readonly ModuleGeometryAnchor[] = [
  {
    id: 'dock_ring_01',
    name: 'Forward Docking Ring Flange',
    bayZone: 'FWD-BULKHEAD-01',
    category: 'docking_ring',
    worldCenterM: [0.0, 1.85, -2.55],
    halfExtents: [0.95, 0.95, 0.22],
    cameraPresetPos: [0.35, 2.05, -0.15],
    cameraPresetTarget: [0.0, 1.85, -2.55],
    neighborId: 'berth_latch_rail',
  },
  {
    id: 'therm_rad_02',
    name: 'Port Thermal Radiator Louver B-04',
    bayZone: 'PORT-WING-02',
    category: 'thermal_radiator',
    worldCenterM: [-2.45, 2.05, -1.05],
    halfExtents: [0.22, 0.72, 0.92],
    cameraPresetPos: [0.55, 2.15, 1.45],
    cameraPresetTarget: [-2.25, 2.0, -1.0],
    neighborId: 'port_truss_strut',
  },
  {
    id: 'coolant_man_03',
    name: 'Cryo Coolant Manifold Valve C-02',
    bayZone: 'PORT-LOWER-03',
    category: 'coolant_manifold',
    worldCenterM: [-2.05, 0.92, 0.62],
    halfExtents: [0.34, 0.36, 0.58],
    cameraPresetPos: [-0.25, 1.55, 2.25],
    cameraPresetTarget: [-2.05, 0.92, 0.62],
    neighborId: 'cryo_return_conduit',
  },
  {
    id: 'avionics_bay_04',
    name: 'Starboard Avionics Telemetry Rack',
    bayZone: 'STBD-BAY-04',
    category: 'avionics_bay',
    worldCenterM: [2.38, 1.75, -0.88],
    halfExtents: [0.28, 0.75, 0.72],
    cameraPresetPos: [0.3, 1.95, 0.85],
    cameraPresetTarget: [2.38, 1.75, -0.88],
    neighborId: 'starboard_bus_shield',
  },
  {
    id: 'fastener_plt_05',
    name: 'Starboard Bulkhead Shear Plate S-09',
    bayZone: 'FWD-STBD-05',
    category: 'fastener_plate',
    worldCenterM: [1.62, 1.02, -2.28],
    halfExtents: [0.46, 0.42, 0.16],
    cameraPresetPos: [1.15, 1.48, -0.35],
    cameraPresetTarget: [1.62, 1.02, -2.28],
    neighborId: 'stbd_dock_clamp',
  },
  {
    id: 'gimbal_cpl_06',
    name: 'Dorsal Solar Gimbal Coupling G-01',
    bayZone: 'DORSAL-TRUSS-06',
    category: 'gimbal_coupling',
    worldCenterM: [0.1, 3.12, -0.45],
    halfExtents: [0.68, 0.28, 0.55],
    cameraPresetPos: [1.35, 2.35, 1.75],
    cameraPresetTarget: [0.1, 3.12, -0.45],
    neighborId: 'dorsal_cable_tray',
  },
];

interface ModuleFaultProfile {
  signature: PatchSignature;
  thermalDeltaC: number;
  illuminationScore: number;
  driftOffsetMm: Vec3;
  driftAngleDeg: Vec3;
  clearanceDistanceMm: number;
  expectedDefect: 0 | 1;
}

function makeBoxAround(center: Vec3, half: Vec3): BoundingBox3D {
  return {
    min: [center[0] - half[0], center[1] - half[1], center[2] - half[2]],
    max: [center[0] + half[0], center[1] + half[1], center[2] + half[2]],
  };
}

function makeNeighborBoxAtDistance(center: Vec3, clearanceMm: number): BoundingBox3D {
  // Position neighbor envelope along +X at exact surface distance = clearanceMm from center
  const gapM = clearanceMm / 1000;
  return {
    min: [center[0] + gapM, center[1] - 0.18, center[2] - 0.18],
    max: [center[0] + gapM + 0.24, center[1] + 0.18, center[2] + 0.18],
  };
}

function buildScenarioComponents(
  missionPrefix: string,
  seed: number,
  profiles: Record<string, ModuleFaultProfile>,
): HardwareComponentSpec[] {
  return STATION_MODULES.map((mod, idx) => {
    const prof = profiles[mod.id];
    const nominalPose: Pose6DoF = {
      positionM: mod.worldCenterM,
      quaternionXYZW: [0, 0, 0, 1],
    };
    const deg2rad = Math.PI / 180;
    const measuredPose: Pose6DoF = {
      positionM: [
        mod.worldCenterM[0] + prof.driftOffsetMm[0] / 1000,
        mod.worldCenterM[1] + prof.driftOffsetMm[1] / 1000,
        mod.worldCenterM[2] + prof.driftOffsetMm[2] / 1000,
      ],
      quaternionXYZW: eulerXYZToQuaternion(
        prof.driftAngleDeg[0] * deg2rad,
        prof.driftAngleDeg[1] * deg2rad,
        prof.driftAngleDeg[2] * deg2rad,
      ),
    };

    const localPointsM = generateSyntheticDepthPatch(
      seed * 313 + idx * 71 + 19,
      prof.signature,
      144,
    );

    return {
      id: mod.id,
      name: mod.name,
      bayZone: mod.bayZone,
      category: mod.category,
      frameId: `${missionPrefix}__${mod.id}`,
      sceneId: `${missionPrefix}_bay_${String(idx + 1).padStart(2, '0')}`,
      nominalPose,
      measuredPose,
      worldCenterM: mod.worldCenterM,
      boundingBox: makeBoxAround(mod.worldCenterM, mod.halfExtents),
      requiredClearanceMm: 25.0,
      nearestNeighborBounds: makeNeighborBoxAtDistance(mod.worldCenterM, prof.clearanceDistanceMm),
      nearestNeighborId: mod.neighborId,
      localPointsM,
      thermalDeltaC: prof.thermalDeltaC,
      illuminationScore: prof.illuminationScore,
      expectedDefect: prof.expectedDefect,
      cameraPresetPos: mod.cameraPresetPos,
      cameraPresetTarget: mod.cameraPresetTarget,
    };
  });
}

export function buildMissionCatalog(): readonly MissionScenario[] {
  const mission1: MissionScenario = {
    id: 'orbitdock-ring-alpha',
    name: 'Mission 01 — Pressurized Docking Ring Pre-Berth Audit',
    subtitle: 'Inspect docking flange bolt flushness, port radiator thermal bloom, and shear-plate berth clearance.',
    stationBay: 'Node-2 Orbital Docking Bay Alpha',
    voxelSizeM: 0.02,
    seed: 42,
    components: buildScenarioComponents('bay_alpha', 42, {
      dock_ring_01: {
        signature: 'critical_protrusion',
        thermalDeltaC: 4.1,
        illuminationScore: 0.86,
        driftOffsetMm: [2.1, -1.4, 0.8],
        driftAngleDeg: [0.4, 0.5, 0.3],
        clearanceDistanceMm: 42.0,
        expectedDefect: 1,
      },
      therm_rad_02: {
        signature: 'critical_warp',
        thermalDeltaC: 10.8,
        illuminationScore: 0.78,
        driftOffsetMm: [1.8, 2.2, -1.1],
        driftAngleDeg: [0.6, 0.9, 0.4],
        clearanceDistanceMm: 54.0,
        expectedDefect: 1,
      },
      coolant_man_03: {
        signature: 'warn_tilt',
        thermalDeltaC: 3.6,
        illuminationScore: 0.82,
        driftOffsetMm: [4.2, -3.5, 1.9],
        driftAngleDeg: [0.8, 2.0, 0.6],
        clearanceDistanceMm: 38.0,
        expectedDefect: 0,
      },
      avionics_bay_04: {
        signature: 'nominal',
        thermalDeltaC: 1.4,
        illuminationScore: 0.91,
        driftOffsetMm: [0.8, -0.5, 0.4],
        driftAngleDeg: [0.2, 0.3, 0.1],
        clearanceDistanceMm: 62.0,
        expectedDefect: 0,
      },
      fastener_plt_05: {
        signature: 'critical_protrusion',
        thermalDeltaC: 2.8,
        illuminationScore: 0.84,
        driftOffsetMm: [6.4, 5.1, -2.0],
        driftAngleDeg: [1.1, 2.2, 1.9],
        clearanceDistanceMm: 16.5,
        expectedDefect: 1,
      },
      gimbal_cpl_06: {
        signature: 'nominal',
        thermalDeltaC: -0.9,
        illuminationScore: 0.88,
        driftOffsetMm: [1.1, 0.9, -0.6],
        driftAngleDeg: [0.3, 0.2, 0.2],
        clearanceDistanceMm: 78.0,
        expectedDefect: 0,
      },
    }),
    calibrationFrames: generateCalibrationDataset(12, 6, 96, 42),
  };

  const mission2: MissionScenario = {
    id: 'orbitdock-thermal-beta',
    name: 'Mission 02 — Thermal Radiator & Coolant Loop Sweep',
    subtitle: 'Isolate port coolant loop thermal spikes, manifold clearance pinch, and gimbal sensor drift.',
    stationBay: 'Node-3 Thermal Control Wing Beta',
    voxelSizeM: 0.02,
    seed: 108,
    components: buildScenarioComponents('bay_beta', 108, {
      dock_ring_01: {
        signature: 'nominal',
        thermalDeltaC: 0.8,
        illuminationScore: 0.9,
        driftOffsetMm: [0.9, 0.6, -0.5],
        driftAngleDeg: [0.2, 0.2, 0.1],
        clearanceDistanceMm: 58.0,
        expectedDefect: 0,
      },
      therm_rad_02: {
        signature: 'critical_warp',
        thermalDeltaC: 13.4,
        illuminationScore: 0.74,
        driftOffsetMm: [3.4, -2.1, 1.5],
        driftAngleDeg: [1.2, 1.4, 0.7],
        clearanceDistanceMm: 46.0,
        expectedDefect: 1,
      },
      coolant_man_03: {
        signature: 'critical_protrusion',
        thermalDeltaC: 8.9,
        illuminationScore: 0.79,
        driftOffsetMm: [5.5, 6.2, -1.8],
        driftAngleDeg: [1.5, 2.4, 1.4],
        clearanceDistanceMm: 14.0,
        expectedDefect: 1,
      },
      avionics_bay_04: {
        signature: 'warn_tilt',
        thermalDeltaC: 5.2,
        illuminationScore: 0.85,
        driftOffsetMm: [2.2, 1.8, -1.0],
        driftAngleDeg: [0.6, 0.9, 0.5],
        clearanceDistanceMm: 49.0,
        expectedDefect: 0,
      },
      fastener_plt_05: {
        signature: 'nominal',
        thermalDeltaC: 1.1,
        illuminationScore: 0.89,
        driftOffsetMm: [0.7, -0.4, 0.3],
        driftAngleDeg: [0.1, 0.2, 0.2],
        clearanceDistanceMm: 64.0,
        expectedDefect: 0,
      },
      gimbal_cpl_06: {
        signature: 'warn_tilt',
        thermalDeltaC: 2.3,
        illuminationScore: 0.83,
        driftOffsetMm: [5.2, -3.6, 1.8],
        driftAngleDeg: [1.1, 1.8, 0.6],
        clearanceDistanceMm: 41.0,
        expectedDefect: 0,
      },
    }),
    calibrationFrames: generateCalibrationDataset(12, 6, 96, 108),
  };

  const mission3: MissionScenario = {
    id: 'orbitdock-avionics-gamma',
    name: 'Mission 03 — Avionics Bulkhead & Post-Docking Survey',
    subtitle: 'Verify starboard avionics backplane torque, dorsal truss clearance envelope, and shear-plate alignment.',
    stationBay: 'Node-4 Avionics & Power Spine Gamma',
    voxelSizeM: 0.02,
    seed: 215,
    components: buildScenarioComponents('bay_gamma', 215, {
      dock_ring_01: {
        signature: 'nominal',
        thermalDeltaC: 0.6,
        illuminationScore: 0.92,
        driftOffsetMm: [0.5, 0.7, -0.3],
        driftAngleDeg: [0.2, 0.1, 0.2],
        clearanceDistanceMm: 60.0,
        expectedDefect: 0,
      },
      therm_rad_02: {
        signature: 'nominal',
        thermalDeltaC: 1.3,
        illuminationScore: 0.88,
        driftOffsetMm: [1.0, -0.8, 0.5],
        driftAngleDeg: [0.3, 0.2, 0.1],
        clearanceDistanceMm: 52.0,
        expectedDefect: 0,
      },
      coolant_man_03: {
        signature: 'nominal',
        thermalDeltaC: -0.7,
        illuminationScore: 0.86,
        driftOffsetMm: [1.2, 0.9, -0.4],
        driftAngleDeg: [0.2, 0.4, 0.2],
        clearanceDistanceMm: 47.0,
        expectedDefect: 0,
      },
      avionics_bay_04: {
        signature: 'critical_protrusion',
        thermalDeltaC: 9.7,
        illuminationScore: 0.77,
        driftOffsetMm: [3.8, 2.5, -1.6],
        driftAngleDeg: [0.9, 1.2, 0.7],
        clearanceDistanceMm: 35.0,
        expectedDefect: 1,
      },
      fastener_plt_05: {
        signature: 'warn_tilt',
        thermalDeltaC: 2.9,
        illuminationScore: 0.84,
        driftOffsetMm: [4.6, -2.8, 1.7],
        driftAngleDeg: [0.7, 1.7, 0.6],
        clearanceDistanceMm: 33.0,
        expectedDefect: 0,
      },
      gimbal_cpl_06: {
        signature: 'critical_warp',
        thermalDeltaC: 7.4,
        illuminationScore: 0.8,
        driftOffsetMm: [7.1, 4.4, -2.6],
        driftAngleDeg: [1.6, 2.5, 1.2],
        clearanceDistanceMm: 18.0,
        expectedDefect: 1,
      },
    }),
    calibrationFrames: generateCalibrationDataset(12, 6, 96, 215),
  };

  return [mission1, mission2, mission3];
}
