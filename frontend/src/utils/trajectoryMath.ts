import type { ReferenceOrbitSpec, Vector3AU, Vector3KmPerSec } from '../types/astronomy';
import type { TrajectorySample } from '../types/prediction';

export const AU_TO_KM = 149_597_870.7;
export const SCENE_UNITS_PER_AU = 14;

/**
 * Converts astronomical ICRF/Ecliptic J2000 coordinates (x, y in ecliptic plane, +z ecliptic north)
 * into Three.js right-handed coordinates (+Y up) using a uniform linear scale.
 */
/**
 * Observatory display projection. It preserves each vector's direction but
 * compresses radial distance so the inner and outer planets remain legible in
 * one viewport. This is strictly a visual transform: all displayed numerical
 * values and all backend calculations remain in real AU.
 */
export function observatoryRadiusFromAU(distanceAU: number): number {
  const radius = Math.max(0, distanceAU);
  return radius === 0 ? 0 : 11.5 + Math.pow(radius, 0.56) * 26.5;
}

export function eclipticToThreePosition(
  v: Vector3AU,
  _unitsPerAu: number = SCENE_UNITS_PER_AU
): [number, number, number] {
  const rAU = Math.hypot(v.x, v.y, v.z);
  if (rAU < 1e-12) return [0, 0, 0];
  const displayRadius = observatoryRadiusFromAU(rAU);
  const scale = displayRadius / rAU;
  return [v.x * scale, v.z * scale, -v.y * scale];
}

export function vectorMagnitude(v: Vector3AU): number {
  return Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

export function velocityMagnitude(v: Vector3KmPerSec): number {
  return Math.sqrt(v.vx * v.vx + v.vy * v.vy + v.vz * v.vz);
}

export function distanceAU(a: Vector3AU, b: Vector3AU): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function lerpVector3AU(a: Vector3AU, b: Vector3AU, t: number): Vector3AU {
  return {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    z: a.z + (b.z - a.z) * t,
  };
}

export interface InterpolatedSampleView {
  indexLow: number;
  indexHigh: number;
  alpha: number;
  time_utc: string;
  jd_tdb: number;
  target_position_au: Vector3AU;
  target_velocity_km_s: Vector3KmPerSec | null;
  planetary_positions_au: Record<string, Vector3AU>;
}

/**
 * Interpolates linearly between discrete backend trajectory samples for timeline scrubbing.
 * Does not compute new orbital mechanics; strictly visualizes supplied discrete samples.
 */
export function interpolateTrajectorySamples(
  samples: TrajectorySample[],
  normalizedProgress: number
): InterpolatedSampleView | null {
  if (!samples || samples.length === 0) return null;
  if (samples.length === 1) {
    const s = samples[0];
    return {
      indexLow: 0,
      indexHigh: 0,
      alpha: 0,
      time_utc: s.time_utc,
      jd_tdb: s.jd_tdb,
      target_position_au: s.target_position_au,
      target_velocity_km_s: s.target_velocity_km_s ?? null,
      planetary_positions_au: s.planetary_positions_au ?? {},
    };
  }

  const clamped = Math.max(0, Math.min(1, normalizedProgress));
  const exactIdx = clamped * (samples.length - 1);
  const low = Math.floor(exactIdx);
  const high = Math.min(samples.length - 1, low + 1);
  const alpha = exactIdx - low;

  const sLow = samples[low];
  const sHigh = samples[high];

  const planetary_positions_au: Record<string, Vector3AU> = {};
  const lowPlanets = sLow.planetary_positions_au ?? {};
  const highPlanets = sHigh.planetary_positions_au ?? {};
  for (const key of Object.keys(lowPlanets)) {
    const pA = lowPlanets[key];
    const pB = highPlanets[key];
    planetary_positions_au[key] = pB ? lerpVector3AU(pA, pB, alpha) : pA;
  }

  let vel: Vector3KmPerSec | null = null;
  if (sLow.target_velocity_km_s && sHigh.target_velocity_km_s) {
    vel = {
      vx: sLow.target_velocity_km_s.vx + (sHigh.target_velocity_km_s.vx - sLow.target_velocity_km_s.vx) * alpha,
      vy: sLow.target_velocity_km_s.vy + (sHigh.target_velocity_km_s.vy - sLow.target_velocity_km_s.vy) * alpha,
      vz: sLow.target_velocity_km_s.vz + (sHigh.target_velocity_km_s.vz - sLow.target_velocity_km_s.vz) * alpha,
    };
  } else {
    vel = sLow.target_velocity_km_s ?? null;
  }

  return {
    indexLow: low,
    indexHigh: high,
    alpha,
    time_utc: alpha < 0.5 ? sLow.time_utc : sHigh.time_utc,
    jd_tdb: sLow.jd_tdb + (sHigh.jd_tdb - sLow.jd_tdb) * alpha,
    target_position_au: lerpVector3AU(sLow.target_position_au, sHigh.target_position_au, alpha),
    target_velocity_km_s: vel,
    planetary_positions_au,
  };
}

/**
 * Generates visual reference guide loop points in Three.js coordinates for planetary orbit context.
 * Strictly a static geometric reference guide, clearly distinct from ephemeris state vectors.
 */
export function buildReferenceOrbitPoints(
  spec: ReferenceOrbitSpec,
  segments: number = 128,
  unitsPerAu: number = SCENE_UNITS_PER_AU
): Array<[number, number, number]> {
  const pts: Array<[number, number, number]> = [];
  const a = spec.semi_major_axis_au;
  const e = spec.eccentricity;
  const incRad = (spec.inclination_deg * Math.PI) / 180;
  const nodeRad = ((spec.longitude_ascending_node_deg ?? 0) * Math.PI) / 180;
  const periRad = ((spec.argument_perihelion_deg ?? 0) * Math.PI) / 180;
  const cosNode = Math.cos(nodeRad);
  const sinNode = Math.sin(nodeRad);
  const cosPeri = Math.cos(periRad);
  const sinPeri = Math.sin(periRad);
  const cosI = Math.cos(incRad);
  const sinI = Math.sin(incRad);
  const rotateX = cosNode * cosPeri - sinNode * sinPeri * cosI;
  const rotateY = -cosNode * sinPeri - sinNode * cosPeri * cosI;
  const rotateZ = sinPeri * sinI;
  const secondX = sinNode * cosPeri + cosNode * sinPeri * cosI;
  const secondY = -sinNode * sinPeri + cosNode * cosPeri * cosI;
  const secondZ = cosPeri * sinI;
  void unitsPerAu;

  for (let i = 0; i <= segments; i++) {
    const E = (i / segments) * Math.PI * 2;
    const xOrb = a * (Math.cos(E) - e);
    const yOrb = a * Math.sqrt(1 - e * e) * Math.sin(E);
    const ecliptic: Vector3AU = {
      x: rotateX * xOrb + rotateY * yOrb,
      y: secondX * xOrb + secondY * yOrb,
      z: rotateZ * xOrb + secondZ * yOrb,
    };
    pts.push(eclipticToThreePosition(ecliptic, unitsPerAu));
  }
  return pts;
}

export function buildReferenceOrbitPositionAtEpoch(
  spec: ReferenceOrbitSpec,
): Vector3AU {
  const a = spec.semi_major_axis_au;
  const e = spec.eccentricity;
  const Mdeg = spec.mean_anomaly_deg ?? 0;
  const M = ((Mdeg * Math.PI) / 180) % (Math.PI * 2);
  let E = M;
  for (let iteration = 0; iteration < 12; iteration += 1) {
    E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
  }
  const xOrb = a * (Math.cos(E) - e);
  const yOrb = a * Math.sqrt(1 - e * e) * Math.sin(E);
  const i = ((spec.inclination_deg * Math.PI) / 180);
  const node = ((spec.longitude_ascending_node_deg ?? 0) * Math.PI) / 180;
  const peri = ((spec.argument_perihelion_deg ?? 0) * Math.PI) / 180;
  const cosNode = Math.cos(node);
  const sinNode = Math.sin(node);
  const cosPeri = Math.cos(peri);
  const sinPeri = Math.sin(peri);
  const cosI = Math.cos(i);
  const sinI = Math.sin(i);
  return {
    x: (cosNode * cosPeri - sinNode * sinPeri * cosI) * xOrb
      + (-cosNode * sinPeri - sinNode * cosPeri * cosI) * yOrb,
    y: (sinNode * cosPeri + cosNode * sinPeri * cosI) * xOrb
      + (-sinNode * sinPeri + cosNode * cosPeri * cosI) * yOrb,
    z: (sinPeri * sinI) * xOrb + (cosPeri * sinI) * yOrb,
  };
}
