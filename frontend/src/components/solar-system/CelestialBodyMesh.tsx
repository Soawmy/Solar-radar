import { useEffect, useMemo, useRef, useState } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import type { PlanetKey } from '../../types/astronomy';
import {
  getAsteroidTextureSet,
  getBodyLabelTexture,
  getPlanetTextureSet,
  getSaturnRingTexture,
} from './planetTextures';

interface CelestialBodyMeshProps {
  id: string;
  label: string;
  position: [number, number, number];
  radius: number;
  isSun?: boolean;
  isTarget?: boolean;
  hasRings?: boolean;
  planetKey?: PlanetKey;
  selected: boolean;
  showLabel: boolean;
  onSelect: (id: string) => void;
}

const TEXTURE_PATHS: Partial<Record<PlanetKey, string>> = {
  Sun: '/textures/2k_sun.jpg',
  Mercury: '/textures/2k_mercury.jpg',
  Venus: '/textures/2k_venus_atmosphere.jpg',
  Earth: '/textures/2k_earth_daymap.jpg',
  Mars: '/textures/2k_mars.jpg',
  Jupiter: '/textures/2k_jupiter.jpg',
  Saturn: '/textures/2k_saturn.jpg',
  Uranus: '/textures/2k_uranus.jpg',
  Neptune: '/textures/2k_neptune.jpg',
};

function useLocalTexture(path: string | null) {
  const [texture, setTexture] = useState<THREE.Texture | null>(null);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    if (!path) {
      setTexture(null);
      setLoaded(true);
      return;
    }
    setLoaded(false);
    let active = true;
    const loader = new THREE.TextureLoader();
    const loaded = loader.load(
      path,
      (asset) => {
        asset.colorSpace = THREE.SRGBColorSpace;
        asset.wrapS = THREE.RepeatWrapping;
        asset.wrapT = THREE.ClampToEdgeWrapping;
        asset.anisotropy = 8;
        asset.generateMipmaps = true;
        asset.minFilter = THREE.LinearMipmapLinearFilter;
        asset.magFilter = THREE.LinearFilter;
        asset.needsUpdate = true;
        if (active) {
          setTexture(asset);
          setLoaded(true);
        }
      },
      undefined,
      () => {
        if (active) {
          setTexture(null);
          setLoaded(true);
        }
        console.warn(`[Solar Radar] Optional visual texture unavailable: ${path}`);
      },
    );
    return () => {
      active = false;
      loaded.dispose();
    };
  }, [path]);
  return { texture, loaded };
}

export function CelestialBodyMesh({
  id,
  label,
  position,
  radius,
  isSun = false,
  isTarget = false,
  hasRings = false,
  planetKey,
  selected,
  showLabel,
  onSelect,
}: CelestialBodyMeshProps) {
  const localMapState = useLocalTexture(planetKey ? TEXTURE_PATHS[planetKey] ?? null : null);
  const cloudMapState = useLocalTexture(planetKey === 'Earth' ? '/textures/2k_earth_clouds.jpg' : null);
  const saturnRingMapState = useLocalTexture(hasRings && planetKey === 'Saturn' ? '/textures/2k_saturn_ring_alpha.png' : null);
  const localMap = localMapState.texture;
  const cloudMap = cloudMapState.texture;
  const saturnRingMap = saturnRingMapState.texture;
  const textureSet = useMemo(
    () => {
      if (!localMapState.loaded || localMap) return null;
      return isTarget
        ? getAsteroidTextureSet()
        : getPlanetTextureSet(planetKey ?? 'Mercury');
    },
    [isTarget, localMap, localMapState.loaded, planetKey],
  );
  const ringTexture = useMemo(
    () => (hasRings && !saturnRingMap ? getSaturnRingTexture(planetKey === 'Uranus' ? 'uranus' : 'saturn') : null),
    [hasRings, planetKey, saturnRingMap],
  );
  const labelTexture = useMemo(
    () => (showLabel ? getBodyLabelTexture(label, isTarget, selected) : null),
    [showLabel, label, isTarget, selected],
  );
  const map = localMap ?? textureSet?.map ?? null;

  const planetMaterial = useMemo(() => {
    if (isSun || isTarget) return null;
    const material = new THREE.MeshStandardMaterial({
      map,
      bumpMap: localMap ? undefined : textureSet?.bumpMap,
      bumpScale: localMap ? 0 : (planetKey === 'Mercury' || planetKey === 'Mars' ? 0.055 : 0.018),
      roughnessMap: localMap ? undefined : textureSet?.roughnessMap,
      roughness: planetKey === 'Earth' ? 0.78 : 0.88,
      metalness: 0.0,
    });
    return material;
  }, [isSun, isTarget, map, textureSet, planetKey]);

  const atmosphereMaterial = useMemo(() => {
    const color = planetKey === 'Earth' ? '#58aaff' : planetKey === 'Venus' ? '#e5c27c' : planetKey === 'Mars' ? '#d8754e' : null;
    if (!color || isTarget || isSun) return null;
    return new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: planetKey === 'Earth' ? 0.12 : 0.075,
      side: THREE.BackSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
  }, [planetKey, isTarget, isSun]);

  const sunGlowMaterials = useMemo(() => [
    new THREE.MeshBasicMaterial({ color: '#ff9d38', transparent: true, opacity: 0.12, side: THREE.BackSide, depthWrite: false, toneMapped: false }),
    new THREE.MeshBasicMaterial({ color: '#ff6b22', transparent: true, opacity: 0.045, side: THREE.BackSide, depthWrite: false, toneMapped: false }),
  ], []);

  const sunGroupRef = useRef<THREE.Group>(null);
  useFrame((_, delta) => {
    if (isSun && sunGroupRef.current) sunGroupRef.current.rotation.y += delta * 0.012;
  });

  useEffect(() => () => {
    planetMaterial?.dispose();
    atmosphereMaterial?.dispose();
    sunGlowMaterials.forEach((material) => material.dispose());
  }, [planetMaterial, atmosphereMaterial, sunGlowMaterials]);

  const pick = (event: { stopPropagation: () => void }) => {
    event.stopPropagation();
    onSelect(id);
  };

  return (
    <group position={position}>
      {isSun ? (
        <group ref={sunGroupRef} onClick={pick}>
          <mesh rotation={[0.08, 0, 0]}>
            <sphereGeometry args={[radius, 96, 64]} />
            <meshBasicMaterial map={map} toneMapped={false} color="#fff3d4" />
          </mesh>
          <mesh>
            <sphereGeometry args={[radius * 1.14, 64, 40]} />
            <primitive object={sunGlowMaterials[0]} attach="material" />
          </mesh>
          <mesh>
            <sphereGeometry args={[radius * 1.36, 64, 40]} />
            <primitive object={sunGlowMaterials[1]} attach="material" />
          </mesh>
        </group>
      ) : isTarget ? (
        <group onClick={pick}>
          <mesh scale={[1.25, 0.85, 1]}>
            <dodecahedronGeometry args={[radius, 2]} />
            <meshStandardMaterial map={map} bumpMap={textureSet?.bumpMap} bumpScale={0.08} roughness={0.96} metalness={0.02} />
          </mesh>
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <ringGeometry args={[radius * 2.15, radius * 2.42, 64]} />
            <meshBasicMaterial color="#43c9ed" side={THREE.DoubleSide} transparent opacity={0.86} toneMapped={false} />
          </mesh>
        </group>
      ) : (
        <group onClick={pick}>
          <mesh castShadow={false} receiveShadow={false}>
            <sphereGeometry args={[radius, 96, 64]} />
            {planetMaterial ? <primitive object={planetMaterial} attach="material" /> : <meshStandardMaterial map={map} roughness={0.88} />}
          </mesh>
          {planetKey === 'Earth' && cloudMap && (
            <mesh scale={[1.012, 1.012, 1.012]}>
              <sphereGeometry args={[radius, 80, 56]} />
              <meshBasicMaterial alphaMap={cloudMap} color="#ffffff" transparent opacity={0.36} depthWrite={false} side={THREE.DoubleSide} />
            </mesh>
          )}
          {atmosphereMaterial && (
            <mesh scale={[1.055, 1.055, 1.055]}>
              <sphereGeometry args={[radius, 64, 48]} />
              <primitive object={atmosphereMaterial} attach="material" />
            </mesh>
          )}
          {hasRings && ringTexture && (
            <mesh rotation={[Math.PI / 2 - (planetKey === 'Uranus' ? 1.2 : 0.45), 0, 0]}>
              <ringGeometry args={[radius * 1.35, radius * (planetKey === 'Saturn' ? 2.65 : 1.8), 128]} />
              <meshStandardMaterial
                map={saturnRingMap ?? ringTexture}
                transparent
                opacity={planetKey === 'Saturn' ? 0.92 : 0.30}
                roughness={0.92}
                side={THREE.DoubleSide}
                depthWrite={false}
              />
            </mesh>
          )}
          {selected && (
            <mesh rotation={[Math.PI / 2, 0, 0]}>
              <ringGeometry args={[radius * 1.72, radius * 1.82, 64]} />
              <meshBasicMaterial color="#54d8f5" side={THREE.DoubleSide} toneMapped={false} />
            </mesh>
          )}
        </group>
      )}

      {showLabel && labelTexture && (
        <sprite position={[0, radius * 1.7 + 0.8, 0]} scale={[4.0, 1.0, 1]}>
          <spriteMaterial map={labelTexture} transparent depthTest={false} />
        </sprite>
      )}
    </group>
  );
}
