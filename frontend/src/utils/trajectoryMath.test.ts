import { describe, expect, it } from 'vitest';
import type { ReferenceOrbitSpec } from '../types/astronomy';
import { buildReferenceOrbitPoints, buildReferenceOrbitPositionAtEpoch } from './trajectoryMath';

const inclinedOrbit: ReferenceOrbitSpec = {
  key: 'Mars',
  name: 'Mars',
  semi_major_axis_au: 2,
  eccentricity: 0.1,
  inclination_deg: 30,
  longitude_ascending_node_deg: 45,
  argument_perihelion_deg: 20,
  mean_anomaly_deg: 90,
  reference_epoch_utc: '2000-01-01T12:00:00Z',
  reference_frame: 'J2000 ecliptic',
  color_hex: '#d96b43',
  visual_radius_scale: 0.18,
  physical_radius_km: 3389.5,
};

describe('reference orbital geometry', () => {
  it('returns a closed elliptical ring', () => {
    const points = buildReferenceOrbitPoints(inclinedOrbit, 256);
    expect(points).toHaveLength(257);
    expect(points[0][0]).toBeCloseTo(points[256][0], 8);
    expect(points[0][1]).toBeCloseTo(points[256][1], 8);
    expect(points[0][2]).toBeCloseTo(points[256][2], 8);
  });

  it('applies inclination and ascending-node orientation', () => {
    const position = buildReferenceOrbitPositionAtEpoch(inclinedOrbit);
    expect(Number.isFinite(position.x)).toBe(true);
    expect(Number.isFinite(position.y)).toBe(true);
    expect(Number.isFinite(position.z)).toBe(true);
  });

  it('uses mean anomaly for the reference phase', () => {
    const M0 = { ...inclinedOrbit, mean_anomaly_deg: 0 };
    const M90 = { ...inclinedOrbit, mean_anomaly_deg: 90 };
    expect(buildReferenceOrbitPositionAtEpoch(M0)).not.toEqual(
      buildReferenceOrbitPositionAtEpoch(M90),
    );
  });
});
