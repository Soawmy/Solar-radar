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
  unitsPerAu: number = SCENE_UNITS_PER_AU,
  epochJdTdb: number = 2451545.0,
): Array<[number, number, number]> | null {
  const elements = planetaryElementsAtEpoch(spec, epochJdTdb);
  if (!elements) return null;
  const pts: Array<[number, number, number]> = [];

  for (let i = 0; i <= segments; i++) {
    const E = (i / segments) * Math.PI * 2;
    const ecliptic = rotateOrbitalPlaneToEcliptic(
      elements,
      elements.semi_major_axis_au * (Math.cos(E) - elements.eccentricity),
      elements.semi_major_axis_au
        * Math.sqrt(1 - elements.eccentricity ** 2)
        * Math.sin(E),
    );
    pts.push(eclipticToThreePosition(ecliptic, unitsPerAu));
  }
  return pts;
}

export function buildReferenceOrbitPositionAtEpoch(
  spec: ReferenceOrbitSpec,
  epochJdTdb: number = 2451545.0,
): Vector3AU | null {
  const elements = planetaryElementsAtEpoch(spec, epochJdTdb);
  if (!elements) return null;
  const meanAnomaly = elements.mean_anomaly_deg * Math.PI / 180;
  const eccentricAnomaly = solveKeplerEquation(meanAnomaly, elements.eccentricity);
  const xOrb = elements.semi_major_axis_au
    * (Math.cos(eccentricAnomaly) - elements.eccentricity);
  const yOrb = elements.semi_major_axis_au
    * Math.sqrt(1 - elements.eccentricity ** 2)
    * Math.sin(eccentricAnomaly);
  return rotateOrbitalPlaneToEcliptic(elements, xOrb, yOrb);
}

interface EpochElements {
  semi_major_axis_au: number;
  eccentricity: number;
  inclination_deg: number;
  argument_perihelion_deg: number;
  longitude_ascending_node_deg: number;
  mean_anomaly_deg: number;
}

const DEGREES_TO_RADIANS = Math.PI / 180;

export function planetaryElementsAtEpoch(
  spec: ReferenceOrbitSpec,
  epochJdTdb: number,
): EpochElements | null {
  const T = (epochJdTdb - 2451545.0) / 36525.0;
  if (!Number.isFinite(T) || T < -50 || T > 10) return null;

  const jpl = spec.jpl_elements;
  const a = spec.semi_major_axis_au
    + jpl.semi_major_axis_rate_au_per_century * T;
  const e = spec.eccentricity + jpl.eccentricity_rate_per_century * T;
  const inclination = spec.inclination_deg
    + jpl.inclination_rate_deg_per_century * T;
  const longitudePerihelion = jpl.longitude_perihelion_deg
    + jpl.longitude_perihelion_rate_deg_per_century * T;
  const node = jpl.longitude_ascending_node_deg
    + jpl.longitude_ascending_node_rate_deg_per_century * T;
  const meanLongitude = jpl.mean_longitude_deg
    + jpl.mean_longitude_rate_deg_per_century * T;
  let meanAnomaly = meanLongitude - longitudePerihelion;
  const correction = jpl.mean_anomaly_correction;
  if (correction) {
    const fT = correction.f_deg_per_century * T * DEGREES_TO_RADIANS;
    meanAnomaly += correction.b_deg * T ** 2
      + correction.c_deg * Math.cos(fT)
      + correction.s_deg * Math.sin(fT);
  }
  meanAnomaly = ((meanAnomaly + 180) % 360 + 360) % 360 - 180;
  return {
    semi_major_axis_au: a,
    eccentricity: e,
    inclination_deg: inclination,
    argument_perihelion_deg: longitudePerihelion - node,
    longitude_ascending_node_deg: node,
    mean_anomaly_deg: meanAnomaly,
  };
}

function solveKeplerEquation(meanAnomaly: number, eccentricity: number): number {
  let eccentricAnomaly = meanAnomaly + eccentricity * Math.sin(meanAnomaly);
  for (let iteration = 0; iteration < 100; iteration += 1) {
    const deltaMean = meanAnomaly
      - (eccentricAnomaly - eccentricity * Math.sin(eccentricAnomaly));
    const deltaEccentric = deltaMean
      / (1 - eccentricity * Math.cos(eccentricAnomaly));
    eccentricAnomaly += deltaEccentric;
    if (Math.abs(deltaEccentric) <= 1e-6 * DEGREES_TO_RADIANS) {
      return eccentricAnomaly;
    }
  }
  throw new Error(`Kepler equation did not converge for ${eccentricity}.`);
}

function rotateOrbitalPlaneToEcliptic(
  elements: EpochElements,
  xOrb: number,
  yOrb: number,
): Vector3AU {
  const inclination = elements.inclination_deg * DEGREES_TO_RADIANS;
  const node = elements.longitude_ascending_node_deg * DEGREES_TO_RADIANS;
  const perihelion = elements.argument_perihelion_deg * DEGREES_TO_RADIANS;
  const cosI = Math.cos(inclination);
  const sinI = Math.sin(inclination);
  const cosNode = Math.cos(node);
  const sinNode = Math.sin(node);
  const cosPeri = Math.cos(perihelion);
  const sinPeri = Math.sin(perihelion);
  return {
    x: (cosPeri * cosNode - sinPeri * sinNode * cosI) * xOrb
      + (-sinPeri * cosNode - cosPeri * sinNode * cosI) * yOrb,
    y: (cosPeri * sinNode + sinPeri * cosNode * cosI) * xOrb
      + (-sinPeri * sinNode + cosPeri * cosNode * cosI) * yOrb,
    z: sinPeri * sinI * xOrb + cosPeri * sinI * yOrb,
  };
}
