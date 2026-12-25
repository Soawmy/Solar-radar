import { describe, expect, it } from 'vitest';
import { PLANET_REFERENCE_SPECS } from '../services/referenceOrbitSpecs';
import {
  buildReferenceOrbitPoints,
  buildReferenceOrbitPositionAtEpoch,
  planetaryElementsAtEpoch,
} from './trajectoryMath';

const mercury = PLANET_REFERENCE_SPECS.find((planet) => planet.key === 'Mercury')!;
const venus = PLANET_REFERENCE_SPECS.find((planet) => planet.key === 'Venus')!;
const saturn = PLANET_REFERENCE_SPECS.find((planet) => planet.key === 'Saturn')!;

describe('JPL planetary reference orbit geometry', () => {
  it('converts JPL longitude elements to argument of perihelion and mean anomaly', () => {
    const mercuryElements = planetaryElementsAtEpoch(mercury, 2451545);
    const venusElements = planetaryElementsAtEpoch(venus, 2451545);
    expect(mercuryElements?.argument_perihelion_deg).toBeCloseTo(29.11810076, 8);
    expect(mercuryElements?.mean_anomaly_deg).toBeCloseTo(174.79394829, 8);
    expect(venusElements?.argument_perihelion_deg).toBeCloseTo(55.09494217, 8);
    expect(venusElements?.mean_anomaly_deg).toBeCloseTo(50.21215137, 8);
  });

  it('applies epoch rates and JPL periodic corrections to outer-planet mean anomaly', () => {
    const saturnJ2000 = planetaryElementsAtEpoch(saturn, 2451545)!;
    const saturnAtTPlusOneCentury = planetaryElementsAtEpoch(saturn, 2488070)!;
    expect(saturnJ2000.mean_anomaly_deg).toBeCloseTo(-42.91999203, 7);
    expect(saturnAtTPlusOneCentury.semi_major_axis_au).toBeCloseTo(
      saturn.semi_major_axis_au - 0.00003065,
      10,
    );
    expect(saturnAtTPlusOneCentury.mean_anomaly_deg).not.toBeCloseTo(
      saturnJ2000.mean_anomaly_deg,
      4,
    );
  });

  it('matches an independent JPL Horizons Mercury vector at J2000', () => {
    const position = buildReferenceOrbitPositionAtEpoch(mercury, 2451545)!;
    // Horizons geometric heliocentric ecliptic J2000 vector, 2000-01-01 TDB.
    expect(position.x).toBeCloseTo(-0.1300936053754522, 4);
    expect(position.y).toBeCloseTo(-0.4472876181353563, 4);
    expect(position.z).toBeCloseTo(-0.02459830695805179, 4);
  });

  it('rotates the orbit into the inclined ecliptic plane and closes the reference ring', () => {
    const mars = PLANET_REFERENCE_SPECS.find((planet) => planet.key === 'Mars')!;
    const position = buildReferenceOrbitPositionAtEpoch(mars, 2451545)!;
    expect(Math.abs(position.z)).toBeGreaterThan(0.001);

    const points = buildReferenceOrbitPoints(mars, 256, undefined, 2451545)!;
    expect(points).toHaveLength(257);
    points[0].forEach((value, index) => {
      expect(value).toBeCloseTo(points[256][index], 8);
    });
  });

  it('does not draw JPL guide rings outside the published element validity interval', () => {
    expect(planetaryElementsAtEpoch(mercury, 2451545 + 11 * 36525)).toBeNull();
    expect(buildReferenceOrbitPoints(mercury, 64, undefined, 2451545 + 11 * 36525)).toBeNull();
  });
});
