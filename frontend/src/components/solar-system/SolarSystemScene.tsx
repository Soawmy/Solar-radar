import { Line, OrbitControls, Stars } from '@react-three/drei';
import { useFrame, useThree } from '@react-three/fiber';
import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import type { PlanetKey, ReferenceOrbitSpec, Vector3AU } from '../../types/astronomy';
import type { PredictionResult } from '../../types/prediction';
import {
  eclipticToThreePosition,
  interpolateTrajectorySamples,
  observatoryRadiusFromAU,
  SCENE_UNITS_PER_AU,
} from '../../utils/trajectoryMath';
import { CelestialBodyMesh } from './CelestialBodyMesh';
import { ReferenceOrbitLine, SimulatedTrajectoryPath } from './TrajectoryPath';

export type CameraPreset =
  | 'inner'
  | 'full'
  | 'top'
  | 'side'
  | 'target'
  | 'reset';

export interface ExplorerSceneState {
  prediction: PredictionResult | null;
  planetarySnapshot?: Record<string, Vector3AU> | null;
  referenceSpecs: ReferenceOrbitSpec[];
  referenceEpochJdTdb: number;
  timelineProgress: number;
  showOrbits: boolean;
  showPlanets: boolean;
  showTrajectory: boolean;
  showLabels: boolean;
  showEclipticGrid: boolean;
  planetScaleMode: 'exaggerated' | 'compact';
  selectedBodyId: string | null;
  focusBodyId: string | null;
  cameraPresetRequest: { preset: CameraPreset; nonce: number } | null;
  isSoftwareGl: boolean;
  onSelectBody: (id: string | null) => void;
  onClearFocusRequest: () => void;
}

const _desiredCamPos = new THREE.Vector3();
const _desiredTarget = new THREE.Vector3();

function EnvironmentRig() {
  const { gl, scene } = useThree();
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    return () => {
      scene.environment = null;
      envTex.dispose();
      pmrem.dispose();
    };
  }, [gl, scene]);
  return null;
}

function EclipticGridOverlay() {
  const rings = [1, 2, 5, 10, 20, 30];
  const circlePoints = useMemo(() => {
    return rings.map((au) => {
      const pts: Array<[number, number, number]> = [];
      const r = observatoryRadiusFromAU(au);
      for (let i = 0; i <= 96; i++) {
        const theta = (i / 96) * Math.PI * 2;
        pts.push([Math.cos(theta) * r, -0.05, Math.sin(theta) * r]);
      }
      return { au, pts };
    });
  }, []);

  return (
    <group>
      {circlePoints.map((ring) => (
        <Line
          key={ring.au}
          points={ring.pts}
          color="#1e293b"
          lineWidth={1}
          transparent
          opacity={0.45}
        />
      ))}
      <Line
        points={[
          [-observatoryRadiusFromAU(32) * 1.08, -0.05, 0],
          [observatoryRadiusFromAU(32) * 1.08, -0.05, 0],
        ]}
        color="#1e293b"
        lineWidth={1}
        transparent
        opacity={0.35}
      />
      <Line
        points={[
          [0, -0.05, -observatoryRadiusFromAU(32) * 1.08],
          [0, -0.05, observatoryRadiusFromAU(32) * 1.08],
        ]}
        color="#1e293b"
        lineWidth={1}
        transparent
        opacity={0.35}
      />
    </group>
  );
}

export function SolarSystemScene({
  prediction,
  planetarySnapshot = null,
  referenceSpecs,
  referenceEpochJdTdb,
  timelineProgress,
  showOrbits,
  showPlanets,
  showTrajectory,
  showLabels,
  showEclipticGrid,
  planetScaleMode,
  selectedBodyId,
  focusBodyId,
  cameraPresetRequest,
  isSoftwareGl,
  onSelectBody,
  onClearFocusRequest,
}: ExplorerSceneState) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { camera, invalidate } = useThree();
  const transitionActiveRef = useRef(false);

  const interpolated = useMemo(
    () =>
      prediction
        ? interpolateTrajectorySamples(prediction.samples, timelineProgress)
        : null,
    [prediction, timelineProgress]
  );

  const planetPositionsMap = useMemo(() => {
    const out: Record<string, [number, number, number]> = {};
    const rawMap: Record<string, Vector3AU> =
      interpolated?.planetary_positions_au ?? planetarySnapshot ?? {};
    for (const [k, vec] of Object.entries(rawMap)) {
      out[k] = eclipticToThreePosition(vec, SCENE_UNITS_PER_AU);
    }
    return out;
  }, [interpolated, planetarySnapshot]);

  const targetThreePos = useMemo<[number, number, number] | null>(() => {
    if (!interpolated) return null;
    return eclipticToThreePosition(interpolated.target_position_au, SCENE_UNITS_PER_AU);
  }, [interpolated]);


  useEffect(() => {
    const displayRadii: number[] = [];
    for (const position of Object.values(planetarySnapshot ?? {})) {
      const p = eclipticToThreePosition(position);
      displayRadii.push(Math.hypot(p[0], p[1], p[2]));
    }
    if (prediction) {
      for (const sample of prediction.samples) {
        const p = eclipticToThreePosition(sample.target_position_au);
        displayRadii.push(Math.hypot(p[0], p[1], p[2]));
      }
    }
    const maxRadius = Math.max(190, ...displayRadii);
    const cameraDistance = Math.max(455, maxRadius * 2.6);
    _desiredTarget.set(0, 0, 0);
    _desiredCamPos.set(0, cameraDistance * 0.42, cameraDistance);
    transitionActiveRef.current = true;
    invalidate();
  }, [prediction?.prediction_id, planetarySnapshot, invalidate]);

  // Trigger camera transition on preset request
  useEffect(() => {
    if (!cameraPresetRequest) return;
    const { preset } = cameraPresetRequest;
    if (preset === 'inner') {
      _desiredTarget.set(0, 0, 0);
      _desiredCamPos.set(34, 28, 44);
      transitionActiveRef.current = true;
    } else if (preset === 'full' || preset === 'reset') {
      _desiredTarget.set(0, 0, 0);
      _desiredCamPos.set(0, 190, 450);
      transitionActiveRef.current = true;
    } else if (preset === 'top') {
      _desiredTarget.set(0, 0, 0);
      _desiredCamPos.set(0, 480, 0.1);
      transitionActiveRef.current = true;
    } else if (preset === 'side') {
      _desiredTarget.set(0, 0, 0);
      _desiredCamPos.set(0, 2.5, 480);
      transitionActiveRef.current = true;
    } else if (preset === 'target' && targetThreePos) {
      _desiredTarget.set(targetThreePos[0], targetThreePos[1], targetThreePos[2]);
      _desiredCamPos.set(
        targetThreePos[0] + 6,
        targetThreePos[1] + 4.5,
        targetThreePos[2] + 8
      );
      transitionActiveRef.current = true;
    }
    invalidate();
  }, [cameraPresetRequest, targetThreePos, invalidate]);

  // Trigger camera focus when user picks a specific body
  useEffect(() => {
    if (!focusBodyId) return;
    let focusPos: [number, number, number] | null = null;
    if (focusBodyId === 'Sun') {
      focusPos = [0, 0, 0];
    } else if (focusBodyId === 'Target' && targetThreePos) {
      focusPos = targetThreePos;
    } else if (planetPositionsMap[focusBodyId]) {
      focusPos = planetPositionsMap[focusBodyId];
    }

    if (focusPos) {
      _desiredTarget.set(focusPos[0], focusPos[1], focusPos[2]);
      const offsetDist = focusBodyId === 'Sun' ? 16 : 6.5;
      _desiredCamPos.set(
        focusPos[0] + offsetDist,
        focusPos[1] + offsetDist * 0.65,
        focusPos[2] + offsetDist
      );
      transitionActiveRef.current = true;
      invalidate();
    }
  }, [focusBodyId, targetThreePos, planetPositionsMap, invalidate]);

  // Invalidate demand renderer whenever scene props change
  useEffect(() => {
    invalidate();
  }, [
    timelineProgress,
    showOrbits,
    showPlanets,
    showTrajectory,
    showLabels,
    showEclipticGrid,
    planetScaleMode,
    selectedBodyId,
    prediction,
    planetarySnapshot,
    invalidate,
  ]);

  useFrame((_, delta) => {
    if (!transitionActiveRef.current || !controlsRef.current) return;
    if (isSoftwareGl) {
      camera.position.copy(_desiredCamPos);
      controlsRef.current.target.copy(_desiredTarget);
      controlsRef.current.update();
      transitionActiveRef.current = false;
      onClearFocusRequest();
      return;
    }
    const lambda = 7;
    camera.position.x = THREE.MathUtils.damp(camera.position.x, _desiredCamPos.x, lambda, delta);
    camera.position.y = THREE.MathUtils.damp(camera.position.y, _desiredCamPos.y, lambda, delta);
    camera.position.z = THREE.MathUtils.damp(camera.position.z, _desiredCamPos.z, lambda, delta);

    controlsRef.current.target.x = THREE.MathUtils.damp(
      controlsRef.current.target.x,
      _desiredTarget.x,
      lambda,
      delta
    );
    controlsRef.current.target.y = THREE.MathUtils.damp(
      controlsRef.current.target.y,
      _desiredTarget.y,
      lambda,
      delta
    );
    controlsRef.current.target.z = THREE.MathUtils.damp(
      controlsRef.current.target.z,
      _desiredTarget.z,
      lambda,
      delta
    );
    controlsRef.current.update();

    if (
      camera.position.distanceTo(_desiredCamPos) < 0.08 &&
      controlsRef.current.target.distanceTo(_desiredTarget) < 0.08
    ) {
      transitionActiveRef.current = false;
      onClearFocusRequest();
    } else {
      invalidate();
    }
  });

  // Display radii are intentionally exaggerated; all orbital coordinates remain unchanged.
  const scaleMult = planetScaleMode === 'exaggerated' ? 9.0 : 6.0;

  return (
    <>
      <color attach="background" args={['#04070e']} />
      <EnvironmentRig />

      {/* Warm heliocentric solar illumination + cool space hemisphere fill */}
      <pointLight position={[0, 0, 0]} intensity={3.2} distance={0} decay={0} color="#fff4d6" />
      <hemisphereLight args={['#6ea8fe', '#090d16', 0.36]} />
      <directionalLight position={[120, 80, 100]} intensity={0.45} color="#cbd5e1" />

      <Stars radius={680} depth={80} count={isSoftwareGl ? 900 : 2400} factor={3.2} saturation={0.15} fade={false} />

      {showEclipticGrid && <EclipticGridOverlay />}

      {/* Sun at heliocentric origin (0,0,0) */}
      <CelestialBodyMesh
        id="Sun"
        label="Sun"
        planetKey="Sun"
        position={[0, 0, 0]}
        radius={1.15 * (planetScaleMode === 'exaggerated' ? 5.4 : 3.8)}
        isSun
        selected={selectedBodyId === 'Sun'}
        showLabel={showLabels}
        onSelect={(id) => onSelectBody(id)}
      />

      {/* Visual reference orbit guides */}
      {showOrbits &&
        referenceSpecs.map((spec) => <ReferenceOrbitLine key={spec.key} spec={spec} epochJdTdb={referenceEpochJdTdb} />)}

      {/* Ephemeris-derived planetary positions */}
      {showPlanets &&
        referenceSpecs.map((spec) => {
          const pos = planetPositionsMap[spec.key];
          if (!pos) return null;
          return (
            <CelestialBodyMesh
              key={spec.key}
              id={spec.key}
              label={spec.name}
              planetKey={spec.key as PlanetKey}
              position={pos}
              radius={spec.visual_radius_scale * scaleMult}
              hasRings={spec.has_rings}
              selected={selectedBodyId === spec.key}
              showLabel={showLabels}
              onSelect={(id) => onSelectBody(id)}
            />
          );
        })}

      {/* Actual simulated target trajectory & body */}
      {showTrajectory && prediction && (
        <SimulatedTrajectoryPath
          samples={prediction.samples}
          currentIndexLow={interpolated?.indexLow ?? 0}
        />
      )}

      {targetThreePos && prediction && (
        <CelestialBodyMesh
          id="Target"
          label={prediction.designation}
          position={targetThreePos}
          radius={0.28 * (planetScaleMode === 'exaggerated' ? 1.15 : 0.85)}
          isTarget
          selected={selectedBodyId === 'Target'}
          showLabel={showLabels}
          onSelect={(id) => onSelectBody(id)}
        />
      )}

      <OrbitControls
        ref={controlsRef}
        makeDefault
        enableDamping={!isSoftwareGl}
        dampingFactor={0.07}
        minDistance={1.5}
        maxDistance={6000}
        onStart={() => {
          transitionActiveRef.current = false;
        }}
        onChange={() => invalidate()}
      />
    </>
  );
}
