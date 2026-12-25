import { Line } from '@react-three/drei';
import { useMemo } from 'react';
import type { ReferenceOrbitSpec } from '../../types/astronomy';
import type { TrajectorySample } from '../../types/prediction';
import {
  buildReferenceOrbitPoints,
  eclipticToThreePosition,
  SCENE_UNITS_PER_AU,
} from '../../utils/trajectoryMath';

interface ReferenceOrbitLineProps {
  spec: ReferenceOrbitSpec;
  epochJdTdb: number;
}

export function ReferenceOrbitLine({ spec, epochJdTdb }: ReferenceOrbitLineProps) {
  const points = useMemo(
    () => buildReferenceOrbitPoints(spec, 192, SCENE_UNITS_PER_AU, epochJdTdb),
    [spec, epochJdTdb],
  );
  if (!points) return null;
  return <Line points={points} color="#33485c" lineWidth={1} transparent opacity={0.38} dashed dashSize={1.2} gapSize={0.7} />;
}

interface SimulatedTrajectoryPathProps {
  samples: TrajectorySample[];
  currentIndexLow: number;
}

/**
 * Draws the entire backend-returned forecast at all timeline positions.
 * The future path stays visible while playback advances; only the already
 * traversed segment changes emphasis. No orbital mechanics are calculated here.
 */
export function SimulatedTrajectoryPath({ samples, currentIndexLow }: SimulatedTrajectoryPathProps) {
  const points = useMemo(() => samples
    .filter((sample) => sample.target_position_au && [sample.target_position_au.x, sample.target_position_au.y, sample.target_position_au.z].every(Number.isFinite))
    .map((sample) => eclipticToThreePosition(sample.target_position_au, SCENE_UNITS_PER_AU)), [samples]);

  const split = Math.max(1, Math.min(points.length - 1, currentIndexLow + 1));
  const elapsed = points.slice(0, split + 1);
  if (points.length < 2) return null;

  return <group>
    {/* Soft outer stroke keeps the future path readable against space. */}
    <Line points={points} color="#00cfff" lineWidth={6} transparent opacity={0.24} />
    {/* Full forecast: always visible, including the not-yet-played segment. */}
    <Line points={points} color="#25d9ff" lineWidth={2.8} transparent opacity={0.98} />
    {/* The path already traversed is highlighted more brightly. */}
    {elapsed.length >= 2 && <Line points={elapsed} color="#d7fbff" lineWidth={2.4} transparent opacity={0.95} />}
  </group>;
}
