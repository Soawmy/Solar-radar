import * as THREE from 'three';
import type { PlanetKey } from '../../types/astronomy';
import {
  createCrateredPlanetTextures,
  createEarthTextureSet,
  createGasGiantTextures,
  createPlanetaryRingTexture,
  createVenusTextureSet,
  type PlanetTextureSet,
} from './proceduralTextures';

const textureSets = new Map<string, PlanetTextureSet>();
const ringTextures = new Map<string, THREE.CanvasTexture>();
const labelTextures = new Map<string, THREE.CanvasTexture>();

function makeSunTexture(): PlanetTextureSet {
  const canvas = document.createElement('canvas');
  canvas.width = 768;
  canvas.height = 384;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context is unavailable for solar texture generation.');

  const image = ctx.createImageData(canvas.width, canvas.height);
  let seed = 1931;
  const random = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let y = 0; y < canvas.height; y += 1) {
    const latitude = Math.cos((y / canvas.height) * Math.PI);
    for (let x = 0; x < canvas.width; x += 1) {
      const n = random();
      const grain = (n - 0.5) * 58;
      const wave = Math.sin(x * 0.09 + Math.sin(y * 0.11) * 3) * 13;
      const polar = Math.abs(latitude) * 18;
      const index = (y * canvas.width + x) * 4;
      image.data[index] = Math.max(0, Math.min(255, 255 + grain + wave));
      image.data[index + 1] = Math.max(0, Math.min(255, 126 + grain * 0.55 + wave - polar));
      image.data[index + 2] = Math.max(0, Math.min(255, 20 + grain * 0.2 - polar));
      image.data[index + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  map.needsUpdate = true;
  return { map };
}

export function getPlanetTextureSet(key: PlanetKey): PlanetTextureSet {
  const cached = textureSets.get(key);
  if (cached) return cached;

  let set: PlanetTextureSet;
  switch (key) {
    case 'Sun':
      set = makeSunTexture();
      break;
    case 'Earth':
      set = createEarthTextureSet(4);
      break;
    case 'Venus':
      set = createVenusTextureSet(4);
      break;
    case 'Mercury':
      set = createCrateredPlanetTextures({ baseDark: [74, 72, 70], baseLight: [176, 169, 157], seed: 101, craterCount: 86 }, 4);
      break;
    case 'Mars':
      set = createCrateredPlanetTextures({ baseDark: [92, 40, 26], baseLight: [207, 119, 76], seed: 204, craterCount: 52, polarIce: true, marsBasins: true }, 4);
      break;
    case 'Jupiter':
      set = createGasGiantTextures(
        [[104, 65, 45], [202, 166, 128], [235, 218, 191], [160, 113, 80], [224, 194, 157], [119, 75, 58]],
        301,
        { bandFrequency: 18, turbulence: 0.82, greatRedSpot: true },
        4,
      );
      break;
    case 'Saturn':
      set = createGasGiantTextures(
        [[130, 110, 75], [226, 205, 157], [244, 229, 194], [185, 157, 111], [218, 194, 147]],
        402,
        { bandFrequency: 15, turbulence: 0.42 },
        4,
      );
      break;
    case 'Uranus':
      set = createGasGiantTextures(
        [[74, 143, 166], [136, 203, 213], [180, 224, 227], [95, 169, 190]],
        503,
        { bandFrequency: 11, turbulence: 0.22 },
        4,
      );
      break;
    case 'Neptune':
      set = createGasGiantTextures(
        [[20, 45, 122], [36, 89, 190], [77, 145, 216], [28, 67, 151]],
        604,
        { bandFrequency: 13, turbulence: 0.54, darkSpot: true },
        4,
      );
      break;
    default:
      set = createCrateredPlanetTextures({ baseDark: [70, 70, 70], baseLight: [170, 170, 170], seed: 901, craterCount: 50 }, 4);
  }

  textureSets.set(key, set);
  return set;
}

export function getAsteroidTextureSet(): PlanetTextureSet {
  const cached = textureSets.get('__asteroid__');
  if (cached) return cached;
  const set = createCrateredPlanetTextures(
    { baseDark: [55, 55, 58], baseLight: [154, 148, 139], seed: 733, craterCount: 74 },
    4,
  );
  textureSets.set('__asteroid__', set);
  return set;
}

export function getSaturnRingTexture(key: 'saturn' | 'uranus' = 'saturn'): THREE.CanvasTexture {
  const cached = ringTextures.get(key);
  if (cached) return cached;
  const texture = createPlanetaryRingTexture(key, 4);
  ringTextures.set(key, texture);
  return texture;
}

export function getBodyLabelTexture(label: string, isTarget: boolean, selected: boolean): THREE.CanvasTexture {
  const cacheKey = `${label}:${isTarget ? 'target' : 'body'}:${selected ? 'selected' : 'normal'}`;
  const cached = labelTextures.get(cacheKey);
  if (cached) return cached;

  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context is unavailable for label rendering.');
  ctx.font = '600 22px "IBM Plex Mono", monospace';
  const metrics = ctx.measureText(label);
  const pillWidth = Math.min(244, Math.max(76, metrics.width + 28));
  const x = (256 - pillWidth) / 2;
  ctx.fillStyle = isTarget ? 'rgba(5, 23, 36, 0.94)' : 'rgba(6, 11, 19, 0.88)';
  ctx.strokeStyle = isTarget ? '#27c7ed' : selected ? '#80ddf5' : '#304055';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(x, 13, pillWidth, 38, 6);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = isTarget ? '#76e2fa' : '#e5edf5';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, 128, 33);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  labelTextures.set(cacheKey, texture);
  return texture;
}
