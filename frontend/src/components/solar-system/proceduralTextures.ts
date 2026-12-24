import * as THREE from 'three';

export interface PlanetTextureSet {
  map: THREE.CanvasTexture;
  bumpMap?: THREE.CanvasTexture;
  roughnessMap?: THREE.CanvasTexture;
  emissiveMap?: THREE.CanvasTexture;
  cloudsMap?: THREE.CanvasTexture;
}

// Deterministic hash & 3D value noise so spherical textures have ZERO UV seams
function fract(x: number): number {
  return x - Math.floor(x);
}

function hash3(ix: number, iy: number, iz: number, seed: number): number {
  let h = (Math.imul(ix | 0, 374761393) + Math.imul(iy | 0, 668265263) + Math.imul(iz | 0, 2147483647) + Math.imul((seed * 101) | 0, 1274126177)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) * 2.3283064365386963e-10;
}

function smooth(t: number): number {
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function noise3(x: number, y: number, z: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = smooth(x - ix);
  const fy = smooth(y - iy);
  const fz = smooth(z - iz);

  const n000 = hash3(ix, iy, iz, seed);
  const n100 = hash3(ix + 1, iy, iz, seed);
  const n010 = hash3(ix, iy + 1, iz, seed);
  const n110 = hash3(ix + 1, iy + 1, iz, seed);
  const n001 = hash3(ix, iy, iz + 1, seed);
  const n101 = hash3(ix + 1, iy, iz + 1, seed);
  const n011 = hash3(ix, iy + 1, iz + 1, seed);
  const n111 = hash3(ix + 1, iy + 1, iz + 1, seed);

  const nx00 = lerp(n000, n100, fx);
  const nx10 = lerp(n010, n110, fx);
  const nx01 = lerp(n001, n101, fx);
  const nx11 = lerp(n011, n111, fx);

  const nxy0 = lerp(nx00, nx10, fy);
  const nxy1 = lerp(nx01, nx11, fy);

  return lerp(nxy0, nxy1, fz);
}

function fbm3(x: number, y: number, z: number, seed: number, octaves = 5): number {
  let value = 0;
  let amp = 0.5;
  let freq = 1.0;
  for (let i = 0; i < octaves; i++) {
    value += amp * noise3(x * freq, y * freq, z * freq, seed + i * 19.3);
    freq *= 2.07;
    amp *= 0.5;
  }
  return value;
}

function clampByte(v: number): number {
  return Math.max(0, Math.min(255, Math.round(v)));
}

function makeCanvasTexture(
  canvas: HTMLCanvasElement,
  isColor: boolean,
  maxAnisotropy: number
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.anisotropy = maxAnisotropy;
  tex.needsUpdate = true;
  return tex;
}

interface Crater {
  x: number;
  y: number;
  z: number;
  radius: number;
  depth: number;
}

function generateCraterList(count: number, seed: number): Crater[] {
  const craters: Crater[] = [];
  for (let i = 0; i < count; i++) {
    const u = hash3(i, 1, 2, seed);
    const v = hash3(i, 3, 4, seed);
    const theta = u * Math.PI * 2;
    const phi = Math.acos(2 * v - 1);
    const sinPhi = Math.sin(phi);
    craters.push({
      x: sinPhi * Math.cos(theta),
      y: Math.cos(phi),
      z: sinPhi * Math.sin(theta),
      radius: 0.04 + Math.pow(hash3(i, 5, 6, seed), 2.4) * 0.22,
      depth: 0.4 + hash3(i, 7, 8, seed) * 0.6,
    });
  }
  return craters;
}

function evaluateCraters(nx: number, ny: number, nz: number, craters: Crater[]): number {
  let delta = 0;
  for (let i = 0; i < craters.length; i++) {
    const c = craters[i];
    const dx = nx - c.x;
    const dy = ny - c.y;
    const dz = nz - c.z;
    const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (d < c.radius * 1.4) {
      const rNorm = d / c.radius;
      if (rNorm < 0.85) {
        // Bowl depression
        const bowl = (rNorm / 0.85) ** 2 - 1.0;
        delta += bowl * 0.35 * c.depth;
      } else if (rNorm < 1.35) {
        // Raised ejecta rim
        const rim = Math.sin(((rNorm - 0.85) / 0.5) * Math.PI);
        delta += rim * 0.22 * c.depth;
      }
    }
  }
  return delta;
}

function buildSphereTextureLoop(
  width: number,
  height: number,
  pixelFn: (
    nx: number,
    ny: number,
    nz: number,
    lat: number,
    lon: number
  ) => [number, number, number]
): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(width, height);
  const data = img.data;

  for (let py = 0; py < height; py++) {
    const v = py / (height - 1);
    const phi = v * Math.PI; // 0 (north pole) -> PI (south pole)
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);
    const lat = 0.5 * Math.PI - phi;

    for (let px = 0; px < width; px++) {
      const u = px / width;
      const lon = u * Math.PI * 2;
      const nx = sinPhi * Math.cos(lon);
      const ny = cosPhi;
      const nz = sinPhi * Math.sin(lon);

      const [r, g, b] = pixelFn(nx, ny, nz, lat, lon);
      const idx = (py * width + px) * 4;
      data[idx] = clampByte(r);
      data[idx + 1] = clampByte(g);
      data[idx + 2] = clampByte(b);
      data[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return canvas;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

export function createEarthTextureSet(maxAnisotropy: number): PlanetTextureSet {
  const width = 640;
  const height = 320;

  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = width;
  colorCanvas.height = height;
  const colorCtx = colorCanvas.getContext('2d')!;
  const colorImg = colorCtx.createImageData(width, height);

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = width;
  bumpCanvas.height = height;
  const bumpCtx = bumpCanvas.getContext('2d')!;
  const bumpImg = bumpCtx.createImageData(width, height);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = width;
  roughCanvas.height = height;
  const roughCtx = roughCanvas.getContext('2d')!;
  const roughImg = roughCtx.createImageData(width, height);

  const nightCanvas = document.createElement('canvas');
  nightCanvas.width = width;
  nightCanvas.height = height;
  const nightCtx = nightCanvas.getContext('2d')!;
  const nightImg = nightCtx.createImageData(width, height);

  const cloudCanvas = document.createElement('canvas');
  cloudCanvas.width = width;
  cloudCanvas.height = height;
  const cloudCtx = cloudCanvas.getContext('2d')!;
  const cloudImg = cloudCtx.createImageData(width, height);

  for (let py = 0; py < height; py++) {
    const phi = (py / (height - 1)) * Math.PI;
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);
    const absLat = Math.abs(cosPhi);

    for (let px = 0; px < width; px++) {
      const lon = (px / width) * Math.PI * 2;
      const nx = sinPhi * Math.cos(lon);
      const ny = cosPhi;
      const nz = sinPhi * Math.sin(lon);

      // Domain-warped continental FBM
      const warpX = fbm3(nx * 2.0, ny * 2.0, nz * 2.0, 11, 2) * 0.46;
      const warpZ = fbm3(nx * 2.0 + 5.2, ny * 2.0, nz * 2.0 - 3.1, 23, 2) * 0.46;
      const elevation = fbm3(nx * 2.25 + warpX, ny * 2.25, nz * 2.25 + warpZ, 42, 4);
      const detail = fbm3(nx * 9.5, ny * 9.5, nz * 9.5, 91, 3);

      const idx = (py * width + px) * 4;
      const seaLevel = 0.518;

      // Ocean color with smooth continental shelf transition
      const oceanDepth = Math.max(0, (seaLevel - elevation) / seaLevel);
      const shelfMix = smoothstep(0.0, 0.24, oceanDepth);
      const oceanR = lerp(24, 9, shelfMix);
      const oceanG = lerp(92, 32, shelfMix);
      const oceanB = lerp(146, 82, shelfMix);

      // Land biome color with smooth moisture & arid blending
      const alt = Math.max(0, (elevation - seaLevel) / (1 - seaLevel));
      const moisture = fbm3(nx * 4.4, ny * 4.4, nz * 4.4, 137, 4);
      const aridBelt = Math.exp(-Math.pow((absLat - 0.34) / 0.17, 2));
      const desertWeight = smoothstep(0.32, 0.62, aridBelt * (1.12 - moisture));
      const mountainWeight = smoothstep(0.36, 0.68, alt);

      const forestR = lerp(34, 82, moisture * 0.6 + detail * 0.4);
      const forestG = lerp(78, 124, moisture * 0.65 + detail * 0.35);
      const forestB = lerp(38, 56, detail);

      const desertR = lerp(172, 204, detail);
      const desertG = lerp(146, 170, detail);
      const desertB = lerp(98, 122, detail);

      let landR = lerp(forestR, desertR, desertWeight);
      let landG = lerp(forestG, desertG, desertWeight);
      let landB = lerp(forestB, desertB, desertWeight);

      // Smooth alpine rock & snow peaks
      const snowR = lerp(130, 226, detail);
      const snowG = lerp(128, 232, detail);
      const snowB = lerp(126, 240, detail);
      landR = lerp(landR, snowR, mountainWeight);
      landG = lerp(landG, snowG, mountainWeight);
      landB = lerp(landB, snowB, mountainWeight);

      // Smooth coastline blend
      const coastMix = smoothstep(seaLevel - 0.008, seaLevel + 0.012, elevation);
      let r = lerp(oceanR, landR, coastMix);
      let g = lerp(oceanG, landG, coastMix);
      let b = lerp(oceanB, landB, coastMix);
      let bumpVal = lerp(118, 136 + alt * 98, coastMix);
      let roughVal = lerp(46, 220, coastMix);

      // Smooth organic polar ice cap transition (zero jagged pixel edge)
      const iceEdge = 0.875 - detail * 0.095 - alt * 0.06;
      const iceMix = smoothstep(iceEdge - 0.045, iceEdge + 0.035, absLat);
      r = lerp(r, 232, iceMix);
      g = lerp(g, 240, iceMix);
      b = lerp(b, 248, iceMix);
      bumpVal = lerp(bumpVal, 148 + detail * 18, iceMix);
      roughVal = lerp(roughVal, 170, iceMix);

      // Night-side city lights on habitable coastal lowlands
      let nightR = 0;
      let nightG = 0;
      let nightB = 0;
      if (coastMix > 0.65 && alt < 0.24 && absLat < 0.72 && iceMix < 0.2) {
        const urban = fbm3(nx * 16.0, ny * 16.0, nz * 16.0, 311, 3);
        const coastBias = alt < 0.07 ? 0.1 : 0.0;
        if (urban + coastBias > 0.71) {
          const strength = Math.min(1, (urban + coastBias - 0.71) * 5.0);
          nightR = 255 * strength;
          nightG = 198 * strength;
          nightB = 112 * strength;
        }
      }

      colorImg.data[idx] = clampByte(r);
      colorImg.data[idx + 1] = clampByte(g);
      colorImg.data[idx + 2] = clampByte(b);
      colorImg.data[idx + 3] = 255;

      const bByte = clampByte(bumpVal);
      bumpImg.data[idx] = bByte;
      bumpImg.data[idx + 1] = bByte;
      bumpImg.data[idx + 2] = bByte;
      bumpImg.data[idx + 3] = 255;

      const rByte = clampByte(roughVal);
      roughImg.data[idx] = rByte;
      roughImg.data[idx + 1] = rByte;
      roughImg.data[idx + 2] = rByte;
      roughImg.data[idx + 3] = 255;

      nightImg.data[idx] = clampByte(nightR);
      nightImg.data[idx + 1] = clampByte(nightG);
      nightImg.data[idx + 2] = clampByte(nightB);
      nightImg.data[idx + 3] = 255;

      // Cyclone-swirled cloud layer
      const swirl = fbm3(nx * 3.4, ny * 5.2, nz * 3.4, 503, 2);
      const cloud = fbm3(nx * 5.8 + swirl * 0.65, ny * 7.4, nz * 5.8 - swirl * 0.65, 541, 3);
      const cloudAlpha = smoothstep(0.49, 0.76, cloud);
      cloudImg.data[idx] = 248;
      cloudImg.data[idx + 1] = 251;
      cloudImg.data[idx + 2] = 255;
      cloudImg.data[idx + 3] = clampByte(cloudAlpha * 230);
    }
  }

  colorCtx.putImageData(colorImg, 0, 0);
  bumpCtx.putImageData(bumpImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);
  nightCtx.putImageData(nightImg, 0, 0);
  cloudCtx.putImageData(cloudImg, 0, 0);

  return {
    map: makeCanvasTexture(colorCanvas, true, maxAnisotropy),
    bumpMap: makeCanvasTexture(bumpCanvas, false, maxAnisotropy),
    roughnessMap: makeCanvasTexture(roughCanvas, false, maxAnisotropy),
    emissiveMap: makeCanvasTexture(nightCanvas, true, maxAnisotropy),
    cloudsMap: makeCanvasTexture(cloudCanvas, true, maxAnisotropy),
  };
}

export function createCrateredPlanetTextures(
  options: {
    baseDark: [number, number, number];
    baseLight: [number, number, number];
    seed: number;
    craterCount: number;
    polarIce?: boolean;
    marsBasins?: boolean;
  },
  maxAnisotropy: number
): PlanetTextureSet {
  const width = 512;
  const height = 256;
  const craters = generateCraterList(options.craterCount, options.seed);

  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = width;
  colorCanvas.height = height;
  const colorCtx = colorCanvas.getContext('2d')!;
  const colorImg = colorCtx.createImageData(width, height);

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = width;
  bumpCanvas.height = height;
  const bumpCtx = bumpCanvas.getContext('2d')!;
  const bumpImg = bumpCtx.createImageData(width, height);

  for (let py = 0; py < height; py++) {
    const phi = (py / (height - 1)) * Math.PI;
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);
    const absLat = Math.abs(cosPhi);

    for (let px = 0; px < width; px++) {
      const lon = (px / width) * Math.PI * 2;
      const nx = sinPhi * Math.cos(lon);
      const ny = cosPhi;
      const nz = sinPhi * Math.sin(lon);

      const n = fbm3(nx * 3.4, ny * 3.4, nz * 3.4, options.seed, 3);
      const fine = fbm3(nx * 10.5, ny * 10.5, nz * 10.5, options.seed + 71, 2);
      const craterHeight = evaluateCraters(nx, ny, nz, craters);

      let t = Math.max(0, Math.min(1, n * 0.72 + fine * 0.28 + craterHeight * 0.55));
      if (options.marsBasins) {
        const darkReg = fbm3(nx * 2.1, ny * 2.1, nz * 2.1, options.seed + 11, 3);
        if (darkReg < 0.44) t *= 0.62;
      }

      let r = lerp(options.baseDark[0], options.baseLight[0], t);
      let g = lerp(options.baseDark[1], options.baseLight[1], t);
      let b = lerp(options.baseDark[2], options.baseLight[2], t);

      if (options.polarIce && absLat > 0.91 - fine * 0.04) {
        r = 238;
        g = 236;
        b = 232;
      }

      const idx = (py * width + px) * 4;
      colorImg.data[idx] = clampByte(r);
      colorImg.data[idx + 1] = clampByte(g);
      colorImg.data[idx + 2] = clampByte(b);
      colorImg.data[idx + 3] = 255;

      const bump = clampByte(128 + craterHeight * 190 + (fine - 0.5) * 65);
      bumpImg.data[idx] = bump;
      bumpImg.data[idx + 1] = bump;
      bumpImg.data[idx + 2] = bump;
      bumpImg.data[idx + 3] = 255;
    }
  }

  colorCtx.putImageData(colorImg, 0, 0);
  bumpCtx.putImageData(bumpImg, 0, 0);

  return {
    map: makeCanvasTexture(colorCanvas, true, maxAnisotropy),
    bumpMap: makeCanvasTexture(bumpCanvas, false, maxAnisotropy),
  };
}

export function createGasGiantTextures(
  palette: [number, number, number][],
  seed: number,
  options: {
    bandFrequency: number;
    turbulence: number;
    greatRedSpot?: boolean;
    darkSpot?: boolean;
  },
  maxAnisotropy: number
): PlanetTextureSet {
  const width = 640;
  const height = 320;

  const canvas = buildSphereTextureLoop(width, height, (nx, ny, nz, lat, lon) => {
    const shear = fbm3(nx * 4.5, ny * 9.0, nz * 4.5, seed, 3) * options.turbulence;
    const fineEddy = fbm3(nx * 11.0, ny * 18.0, nz * 11.0, seed + 53, 2) * (options.turbulence * 0.45);
    const bandCoord = (ny + shear + fineEddy) * options.bandFrequency;
    const wave = 0.5 + 0.5 * Math.sin(bandCoord * Math.PI);
    const idxFloat = Math.max(0, Math.min(palette.length - 1.001, wave * (palette.length - 1)));
    const i0 = Math.floor(idxFloat);
    const frac = idxFloat - i0;

    let r = lerp(palette[i0][0], palette[i0 + 1][0], frac);
    let g = lerp(palette[i0][1], palette[i0 + 1][1], frac);
    let b = lerp(palette[i0][2], palette[i0 + 1][2], frac);

    // Subtle zonal contrast modulation
    const cloudStreak = fbm3(nx * 6.0, ny * 16.0, nz * 6.0, seed + 99, 3);
    const mod = 0.9 + cloudStreak * 0.2;
    r *= mod;
    g *= mod;
    b *= mod;

    // Great Red Spot at ~22°S
    if (options.greatRedSpot) {
      const dLat = (lat + 0.38) / 0.13;
      const dLon = (((lon - 2.2 + Math.PI) % (Math.PI * 2)) - Math.PI) / 0.24;
      const distSq = dLat * dLat + dLon * dLon;
      if (distSq < 1.3) {
        const spot = Math.exp(-distSq * 2.2);
        const swirlRing = 0.85 + 0.15 * Math.sin(Math.sqrt(distSq) * 14.0);
        r = lerp(r, 206 * swirlRing, spot * 0.92);
        g = lerp(g, 92 * swirlRing, spot * 0.92);
        b = lerp(b, 64 * swirlRing, spot * 0.92);
      }
    }

    // Neptune Great Dark Spot & bright methane cirrus
    if (options.darkSpot) {
      const dLat = (lat + 0.34) / 0.12;
      const dLon = (((lon - 3.6 + Math.PI) % (Math.PI * 2)) - Math.PI) / 0.22;
      const distSq = dLat * dLat + dLon * dLon;
      if (distSq < 1.2) {
        const spot = Math.exp(-distSq * 2.5);
        r = lerp(r, 26, spot * 0.72);
        g = lerp(g, 48, spot * 0.72);
        b = lerp(b, 128, spot * 0.72);
      }
      if (cloudStreak > 0.72) {
        const cirrus = (cloudStreak - 0.72) * 2.8;
        r = lerp(r, 215, cirrus * 0.65);
        g = lerp(g, 232, cirrus * 0.65);
        b = lerp(b, 255, cirrus * 0.65);
      }
    }

    return [r, g, b];
  });

  return {
    map: makeCanvasTexture(canvas, true, maxAnisotropy),
  };
}

export function createVenusTextureSet(maxAnisotropy: number): PlanetTextureSet {
  const canvas = buildSphereTextureLoop(192, 96, (nx, ny, nz) => {
    const swirl = fbm3(nx * 3.0, ny * 6.5, nz * 3.0, 201, 3);
    const chevron = fbm3(nx * 5.2 + swirl * 0.7, ny * 9.0, nz * 5.2 - swirl * 0.7, 217, 3);
    const t = Math.max(0, Math.min(1, swirl * 0.55 + chevron * 0.45));
    return [lerp(182, 238, t), lerp(142, 204, t), lerp(82, 138, t)];
  });
  return {
    map: makeCanvasTexture(canvas, true, maxAnisotropy),
  };
}

export function createPlutoTextureSet(maxAnisotropy: number): PlanetTextureSet {
  const canvas = buildSphereTextureLoop(192, 96, (nx, ny, nz, lat, lon) => {
    const n = fbm3(nx * 3.5, ny * 3.5, nz * 3.5, 409, 3);
    // Tombaugh Regio bright nitrogen glacier basin
    const dLat = (lat - 0.15) / 0.35;
    const dLon = (((lon - 1.8 + Math.PI) % (Math.PI * 2)) - Math.PI) / 0.45;
    const heart = Math.exp(-(dLat * dLat + dLon * dLon) * 2.4);
    let r = lerp(112, 198, n);
    let g = lerp(84, 174, n);
    let b = lerp(68, 154, n);
    r = lerp(r, 232, heart * 0.85);
    g = lerp(g, 224, heart * 0.85);
    b = lerp(b, 210, heart * 0.85);
    return [r, g, b];
  });
  return {
    map: makeCanvasTexture(canvas, true, maxAnisotropy),
  };
}

export function createPlanetaryRingTexture(
  style: 'saturn' | 'uranus',
  maxAnisotropy: number
): THREE.CanvasTexture {
  const width = 1024;
  const height = 24;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(width, height);

  for (let x = 0; x < width; x++) {
    const u = x / (width - 1); // 0 = inner edge, 1 = outer edge
    let r = 218;
    let g = 198;
    let b = 158;
    let alpha = 0;

    if (style === 'saturn') {
      const fine = 0.82 + 0.18 * Math.sin(u * 210.0) * Math.cos(u * 77.0);
      if (u < 0.18) {
        // C Ring (faint translucent crepe ring)
        alpha = lerp(0.05, 0.24, u / 0.18) * fine;
        r = 165;
        g = 148;
        b = 126;
      } else if (u < 0.56) {
        // B Ring (bright dense icy ringlets)
        alpha = lerp(0.68, 0.94, Math.sin(((u - 0.18) / 0.38) * Math.PI)) * fine;
        r = 228;
        g = 208;
        b = 168;
      } else if (u < 0.635) {
        // Cassini Division (sharp dark gap)
        alpha = 0.04;
      } else if (u < 0.91) {
        // A Ring with Encke gap around 0.84
        const enckeGap = Math.abs(u - 0.84) < 0.012 ? 0.08 : 1.0;
        alpha = 0.62 * fine * enckeGap;
        r = 208;
        g = 192;
        b = 162;
      } else if (u > 0.955 && u < 0.985) {
        // Narrow F Ring
        alpha = 0.42;
      }
    } else {
      // Uranus narrow dusty ice rings
      const bands =
        Math.exp(-Math.pow((u - 0.22) / 0.03, 2)) * 0.28 +
        Math.exp(-Math.pow((u - 0.48) / 0.025, 2)) * 0.35 +
        Math.exp(-Math.pow((u - 0.82) / 0.04, 2)) * 0.45;
      r = 168;
      g = 212;
      b = 224;
      alpha = bands;
    }

    const aByte = clampByte(alpha * 255);
    for (let y = 0; y < height; y++) {
      const idx = (y * width + x) * 4;
      img.data[idx] = r;
      img.data[idx + 1] = g;
      img.data[idx + 2] = b;
      img.data[idx + 3] = aByte;
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

export function createMoonTextureSet(id: string, maxAnisotropy: number): PlanetTextureSet {
  switch (id) {
    case 'io': {
      const canvas = buildSphereTextureLoop(256, 128, (nx, ny, nz) => {
        const sulfur = fbm3(nx * 4.2, ny * 4.2, nz * 4.2, 601, 4);
        const caldera = fbm3(nx * 11.0, ny * 11.0, nz * 11.0, 617, 3);
        if (caldera > 0.76) return [42, 24, 14]; // Dark volcanic caldera
        return [lerp(195, 245, sulfur), lerp(140, 212, sulfur), lerp(35, 72, sulfur)];
      });
      return { map: makeCanvasTexture(canvas, true, maxAnisotropy) };
    }
    case 'europa': {
      const canvas = buildSphereTextureLoop(256, 128, (nx, ny, nz) => {
        const ice = fbm3(nx * 3.8, ny * 3.8, nz * 3.8, 701, 4);
        const crack = Math.abs(fbm3(nx * 8.0, ny * 8.0, nz * 8.0, 719, 3) - 0.5);
        const lineae = crack < 0.03 ? 1.0 - crack / 0.03 : 0;
        const r = lerp(lerp(198, 232, ice), 156, lineae * 0.75);
        const g = lerp(lerp(205, 238, ice), 124, lineae * 0.75);
        const b = lerp(lerp(212, 244, ice), 104, lineae * 0.75);
        return [r, g, b];
      });
      return { map: makeCanvasTexture(canvas, true, maxAnisotropy) };
    }
    case 'titan': {
      const canvas = buildSphereTextureLoop(256, 128, (nx, ny, nz) => {
        const haze = fbm3(nx * 2.8, ny * 5.0, nz * 2.8, 809, 4);
        return [lerp(198, 228, haze), lerp(136, 168, haze), lerp(64, 92, haze)];
      });
      return { map: makeCanvasTexture(canvas, true, maxAnisotropy) };
    }
    case 'triton': {
      const canvas = buildSphereTextureLoop(256, 128, (nx, ny, nz) => {
        const frost = fbm3(nx * 5.5, ny * 5.5, nz * 5.5, 907, 4);
        return [lerp(186, 224, frost), lerp(178, 218, frost), lerp(182, 224, frost)];
      });
      return { map: makeCanvasTexture(canvas, true, maxAnisotropy) };
    }
    case 'ganymede':
    case 'callisto':
    case 'moon':
    default: {
      const dark: [number, number, number] =
        id === 'callisto' ? [56, 54, 52] : id === 'ganymede' ? [92, 88, 84] : [88, 90, 95];
      const light: [number, number, number] =
        id === 'callisto' ? [128, 122, 114] : id === 'ganymede' ? [178, 174, 168] : [196, 198, 202];
      return createCrateredPlanetTextures(
        {
          baseDark: dark,
          baseLight: light,
          seed: id === 'callisto' ? 331 : id === 'ganymede' ? 277 : 109,
          craterCount: 42,
        },
        maxAnisotropy
      );
    }
  }
}

/**
 * Generates radial UV-mapped RingGeometry so 1D concentric ring texture maps from innerRadius (u=0) to outerRadius (u=1).
 */
export function createRadialRingGeometry(
  innerRadius: number,
  outerRadius: number,
  thetaSegments = 128
): THREE.RingGeometry {
  const geo = new THREE.RingGeometry(innerRadius, outerRadius, thetaSegments, 1);
  const pos = geo.attributes.position;
  const uv = geo.attributes.uv;
  const v3 = new THREE.Vector3();
  const span = Math.max(0.0001, outerRadius - innerRadius);

  for (let i = 0; i < pos.count; i++) {
    v3.fromBufferAttribute(pos, i);
    const r = Math.sqrt(v3.x * v3.x + v3.y * v3.y);
    const u = (r - innerRadius) / span;
    uv.setXY(i, u, 0.5);
  }
  uv.needsUpdate = true;
  return geo;
}
