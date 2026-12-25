import { Canvas } from '@react-three/fiber';
import { useEffect, useMemo, useState } from 'react';
import * as THREE from 'three';
import { AlertTriangle } from 'lucide-react';
import type { ReferenceOrbitSpec, Vector3AU } from '../../types/astronomy';
import type { PredictionResult } from '../../types/prediction';
import { detectSoftwareWebGL } from '../../utils/webglDetect';
import { SolarSystemScene, type CameraPreset } from './SolarSystemScene';

interface SolarSystemCanvasProps {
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
  onSelectBody: (id: string | null) => void;
  onClearFocusRequest: () => void;
}

export function SolarSystemCanvas({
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
  onSelectBody,
  onClearFocusRequest,
}: SolarSystemCanvasProps) {
  const isSoftwareGl = useMemo(() => detectSoftwareWebGL(), []);
  const [contextLost, setContextLost] = useState(false);
  const [canvasElement, setCanvasElement] = useState<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!canvasElement) return;
    const onLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onRestored = () => setContextLost(false);
    canvasElement.addEventListener('webglcontextlost', onLost);
    canvasElement.addEventListener('webglcontextrestored', onRestored);
    return () => {
      canvasElement.removeEventListener('webglcontextlost', onLost);
      canvasElement.removeEventListener('webglcontextrestored', onRestored);
    };
  }, [canvasElement]);

  if (contextLost) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center bg-[#04070e] text-slate-300 p-6 text-center">
        <AlertTriangle className="w-8 h-8 text-amber-400 mb-3" aria-hidden="true" />
        <h3 className="text-sm font-semibold text-slate-100">WebGL Context Suspended</h3>
        <p className="text-xs text-slate-400 mt-1 max-w-md">
          The browser GPU context was lost. Reload the viewport to re-initialize the 3D Solar System renderer.
        </p>
      </div>
    );
  }

  return (
    <div
      className="solar-system-canvas-root"
      data-testid="solar-system-canvas-wrap"
      data-selected-body={selectedBodyId ?? 'none'}
      data-software-gl={isSoftwareGl ? 'true' : 'false'}
    >
      <Canvas
        style={{ width: '100%', height: '100%', display: 'block' }}
        dpr={isSoftwareGl ? 1 : [1, 2]}
        frameloop={isSoftwareGl ? 'demand' : 'always'}
        camera={{ position: [0, 190, 450], fov: 46, near: 0.1, far: 6000 }}
        gl={{
          antialias: !isSoftwareGl,
          powerPreference: 'high-performance',
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.1,
        }}
        onCreated={({ gl }) => {
          setCanvasElement(gl.domElement);
        }}
        onPointerMissed={() => onSelectBody(null)}
      >
        <SolarSystemScene
          prediction={prediction}
          planetarySnapshot={planetarySnapshot}
          referenceSpecs={referenceSpecs}
          referenceEpochJdTdb={referenceEpochJdTdb}
          timelineProgress={timelineProgress}
          showOrbits={showOrbits}
          showPlanets={showPlanets}
          showTrajectory={showTrajectory}
          showLabels={showLabels}
          showEclipticGrid={showEclipticGrid}
          planetScaleMode={planetScaleMode}
          selectedBodyId={selectedBodyId}
          focusBodyId={focusBodyId}
          cameraPresetRequest={cameraPresetRequest}
          isSoftwareGl={isSoftwareGl}
          onSelectBody={onSelectBody}
          onClearFocusRequest={onClearFocusRequest}
        />
      </Canvas>
    </div>
  );
}
