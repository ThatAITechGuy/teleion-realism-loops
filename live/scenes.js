// Three scenes that share one set of adjustable settings.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Sky } from 'three/addons/objects/Sky.js';
import { randomFrom } from '../loop/loop.js';

// Every scene starts as the usual first draft: flat light, clean plastic surfaces, no camera.
export const PARAMS = {
  sunHeight: { min: 5, max: 65, start: 58, unit: '°' },
  sunSide: { min: -75, max: 75, start: 5, unit: '°' },
  sunPower: { min: 0.5, max: 14, start: 2 },
  sunWarmth: { min: 0, max: 1, start: 0 },
  skyPower: { min: 0.05, max: 1.6, start: 1.3 },
  haze: { min: 0, max: 0.05, start: 0 },
  roughness: { min: 0.35, max: 1.5, start: 0.6 },
  relief: { min: 0, max: 3, start: 0 },
  wear: { min: 0, max: 1, start: 0 },
  exposure: { min: 0.25, max: 2.2, start: 1.5 },
  contact: { min: 0, max: 1.6, start: 0 },
  glow: { min: 0, max: 0.2, start: 0 },
  contrast: { min: 0, max: 0.8, start: 0 },
  saturation: { min: 0.5, max: 1.5, start: 1.4 },
  vignette: { min: 0, max: 0.8, start: 0 },
  grain: { min: 0, max: 0.05, start: 0 },
};
// Moderate ranges for the restraint critic, set by hand. The critics can't see these mistakes in the pixels.
export const CRAFT = {
  sunSide: [-50, 50], sunPower: [3, 10], skyPower: [0.4, 1], haze: [0, 0.015], roughness: [0.75, 1.25], relief: [0.5, 1.5], wear: [0.35, 0.8],
  exposure: [0.5, 1.4], contact: [0.7, 1.2], glow: [0.02, 0.09], contrast: [0.15, 0.55], saturation: [0.8, 1.15], vignette: [0.05, 0.35], grain: [0.004, 0.02],
};
export const GROUPS = {
  name: 'whole image',
  children: [
    { name: 'scene', children: [
      { name: 'light', params: ['sunHeight', 'sunSide', 'sunPower', 'sunWarmth', 'skyPower', 'haze'] },
      { name: 'surfaces', params: ['roughness', 'relief', 'wear'] },
    ] },
    { name: 'camera', children: [
      { name: 'exposure', params: ['exposure', 'contrast', 'saturation'] },
      { name: 'lens', params: ['contact', 'glow', 'vignette', 'grain'] },
    ] },
  ],
};

// Repeating noise, built once. R: broad stains, G: fine grain, B: cracks and pits, A: height.
function noiseTexture(size = 512) {
  const rnd = randomFrom(7), grids = {};
  const lattice = (n, id) => (grids[`${n}_${id}`] ??= Float32Array.from({ length: n * n }, rnd));
  const value = (x, y, n, id) => {
    const g = lattice(n, id), fx = x * n, fy = y * n, x0 = Math.floor(fx), y0 = Math.floor(fy);
    const s = (t) => t * t * (3 - 2 * t), u = s(fx - x0), v = s(fy - y0), at = (i, j) => g[((j + n) % n) * n + ((i + n) % n)];
    return (at(x0, y0) * (1 - u) + at(x0 + 1, y0) * u) * (1 - v) + (at(x0, y0 + 1) * (1 - u) + at(x0 + 1, y0 + 1) * u) * v;
  };
  const fbm = (x, y, n, oct, id) => { let s = 0, a = 0.5, t = 0; for (let o = 0; o < oct; o++) { s += a * value(x, y, n << o, id + o); t += a; a *= 0.55; } return s / t; };
  const d = new Uint8Array(size * size * 4), H = new Float32Array(size * size);
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    const x = i / size, y = j / size, stain = fbm(x, y, 4, 5, 0), fine = fbm(x, y, 48, 3, 20);
    const ridge = 1 - Math.abs(2 * fbm((x + 0.06 * stain) % 1, (y + 0.06 * fine) % 1, 6, 4, 40) - 1);
    const crack = Math.max(0, (ridge - 0.965) / 0.035), pit = Math.max(0, fbm(x, y, 64, 2, 60) - 0.72) * 3;
    const h = 0.45 * stain + 0.4 * fine - 0.5 * crack - 0.4 * pit;
    H[j * size + i] = h;
    d.set([stain * 255, fine * 255, Math.min(1, crack + pit) * 255, Math.min(1, Math.max(0, h + 0.25)) * 255], (j * size + i) * 4);
  }
  const t = new THREE.DataTexture(d, size, size);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true; t.anisotropy = 8; t.needsUpdate = true;
  return t;
}

// World-space stone, metal or plaster: the noise is projected from three sides, so nothing stretches.
function surface(shared, { color, rough = 0.7, metal = 0, scale = 0.35, amount = 1, joints = null, puddles = 0, bump = 1, ...rest }) {
  const m = new THREE.MeshPhysicalMaterial({ color, roughness: rough, metalness: metal, ...rest });
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, { uNoise: shared.noise, uRough: shared.roughness, uRelief: shared.relief, uWear: shared.wear, uScale: { value: scale }, uAmount: { value: amount }, uPuddles: { value: puddles }, uBump: { value: bump }, uJoints: { value: joints ? new THREE.Vector3(...joints) : new THREE.Vector3() } });
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vWp; varying vec3 vWn;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvWp = (modelMatrix * vec4(transformed, 1.0)).xyz; vWn = normalize(mat3(modelMatrix) * objectNormal);');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
      varying vec3 vWp; varying vec3 vWn; uniform sampler2D uNoise; uniform vec3 uJoints;
      uniform float uRough, uRelief, uWear, uScale, uAmount, uPuddles, uBump;
      vec4 tri(float k){ vec3 b = pow(abs(normalize(vWn)), vec3(6.0)); b /= b.x + b.y + b.z;
        return texture2D(uNoise, vWp.zy * k) * b.x + texture2D(uNoise, vWp.xz * k) * b.y + texture2D(uNoise, vWp.xy * k) * b.z; }
      float joint(){ if (uJoints.x == 0.0) return 0.0; vec3 a = abs(vWn);
        vec2 p = a.y > 0.7 ? vWp.xz / uJoints.xz : (a.x > a.z ? vWp.zy / uJoints.zy : vWp.xy / uJoints.xy);
        p.x += 0.5 * mod(floor(p.y), 2.0); vec2 f = abs(fract(p) - 0.5); vec2 w = fwidth(p) * 0.7;
        return max(smoothstep(0.492 - w.x, 0.499, f.x), smoothstep(0.485 - w.y, 0.497, f.y)); }`)
      .replace('#include <map_fragment>', `#include <map_fragment>
      vec4 nA = tri(uScale), nB = tri(uScale * 4.7), nC = tri(uScale * 0.21);
      float jn = joint(), wet = uPuddles * uWear * smoothstep(0.52, 0.6, nC.r) * step(0.7, vWn.y);
      float tone = (nA.r - 0.5) * 0.9 + (nB.g - 0.5) * 0.55 + (nC.r - 0.5) * 0.8;
      diffuseColor.rgb *= 1.0 + tone * uWear * uAmount;
      diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.62, 0.55, 0.47), uWear * uAmount * smoothstep(0.5, 0.75, nC.r) * 0.6);
      diffuseColor.rgb *= 1.0 - 0.6 * uWear * uAmount * max(nA.b, 0.6 * nB.b);
      diffuseColor.rgb *= 1.0 - 0.55 * jn * (0.35 + 0.65 * uWear);
      diffuseColor.rgb *= 1.0 - 0.55 * wet;`)
      .replace('#include <roughnessmap_fragment>', `float roughnessFactor = roughness * uRough;
      roughnessFactor += ((nA.r - 0.5) * 0.35 + (nB.g - 0.5) * 0.4) * uWear * uAmount;
      roughnessFactor = clamp(mix(roughnessFactor, 0.04, wet), 0.03, 1.0);`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
      { float hgt = (nA.a * 0.02 + nB.a * 0.006) * uRelief * uBump * (1.0 - wet) - jn * 0.006 * (0.4 + uRelief);
        vec3 sx = dFdx(-vViewPosition), sy = dFdy(-vViewPosition); vec3 r1 = cross(sy, normal), r2 = cross(normal, sx);
        float det = dot(sx, r1) * faceDirection; vec3 g = sign(det) * (dFdx(hgt) * r1 + dFdy(hgt) * r2);
        normal = normalize(abs(det) * normal - g); }`);
  };
  return m;
}

const shadow = (o) => { o.traverse((c) => { if (c.isMesh) { c.castShadow = !c.material.transmission; c.receiveShadow = true; } }); return o; };
const box = (w, h, d, m, x = 0, y = 0, z = 0) => { const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); b.position.set(x, y, z); return b; };
const lathe = (pts, m, seg = 96) => new THREE.Mesh(new THREE.LatheGeometry(new THREE.SplineCurve(pts.map((p) => new THREE.Vector2(...p))).getPoints(80), seg), m);

function arcade(count, span, height, depth, m) {
  const w = count * span, s = new THREE.Shape([[-w / 2, 0], [w / 2, 0], [w / 2, height], [-w / 2, height]].map((p) => new THREE.Vector2(...p)));
  for (let i = 0; i < count; i++) {
    const c = (i + 0.5) * span - w / 2, r = span * 0.36, top = height * 0.56, p = new THREE.Path();
    p.moveTo(c - r, 0.001); p.lineTo(c - r, top); p.absarc(c, top, r, Math.PI, 0, true); p.lineTo(c + r, 0.001); p.closePath();
    s.holes.push(p);
  }
  const g = new THREE.ExtrudeGeometry(s, { depth, bevelEnabled: true, bevelSize: 0.03, bevelThickness: 0.03, bevelSegments: 2, curveSegments: 40 });
  return new THREE.Mesh(g, m);
}

function courtyard(sh) {
  const g = new THREE.Group(), stone = surface(sh, { color: 0xb9a083, rough: 0.85, joints: [1.3, 0.55, 1.3] }), plain = surface(sh, { color: 0xc3ad90, rough: 0.8, scale: 0.5, bump: 0.45 });
  const paving = surface(sh, { color: 0x9c8b75, rough: 0.75, joints: [1.1, 1, 1.1], puddles: 0.8 }), clay = surface(sh, { color: 0x9a5434, rough: 0.8, scale: 1.4, bump: 0.3 });
  g.add(box(60, 0.4, 60, paving, 0, -0.2, 0));
  const back = arcade(6, 3.2, 6, 0.9, stone); back.position.set(0, 0, -9); g.add(back);
  const side = arcade(6, 3.2, 6, 0.9, stone); side.rotation.y = Math.PI / 2; side.position.set(-9.6, 0, 1); g.add(side);
  g.add(box(0.9, 6.6, 30, stone, 11.2, 3.3, 0), box(60, 7, 0.4, stone, 0, 3.5, -13), box(0.4, 7, 26, stone, -13.8, 3.5, 0));
  g.add(box(20, 0.35, 1.5, plain, 0, 6.2, -8.5), box(1.5, 0.35, 20, plain, -9.1, 6.2, 1));
  g.add(box(22, 0.25, 5, plain, 0, 6.45, -11), box(5, 0.25, 22, plain, -11.6, 6.45, 0));
  for (let i = 0; i < 3; i++) g.add(box(7 - i * 1.1, 0.22, 7 - i * 1.1, plain, 0.6, 0.11 + i * 0.22, -1.4));
  const basin = lathe([[0, 0.05], [0.55, 0.05], [0.4, 0.35], [0.3, 0.9], [0.55, 1.1], [1.5, 1.35], [1.72, 1.62], [1.6, 1.66], [1.4, 1.45], [0, 1.35]], plain); basin.position.set(0.6, 0.66, -1.4); g.add(basin);
  const water = new THREE.Mesh(new THREE.CircleGeometry(1.5, 64), new THREE.MeshPhysicalMaterial({ color: 0x0b1614, roughness: 0.04 })); water.rotation.x = -Math.PI / 2; water.position.set(0.6, 2.2, -1.4); g.add(water);
  const pot = [[0, 0], [0.22, 0], [0.26, 0.1], [0.46, 0.55], [0.5, 0.85], [0.3, 1.2], [0.2, 1.32], [0.27, 1.42], [0.24, 1.43], [0.16, 1.32], [0, 1.2]];
  for (const [x, z, s] of [[4.6, -5.6, 1.15], [5.5, -4.9, 0.8], [-5.6, -5.9, 1.3], [-6.2, 2.3, 1], [3.4, 1.9, 0.75]]) { const p = lathe(pot, clay); p.position.set(x, 0, z); p.scale.setScalar(s); g.add(p); }
  return { group: g, fov: 42, sunBase: -40, views: [
    { at: [7.5, 1.9, 8.5], to: [-1.5, 2.2, -4] }, { at: [-3.5, 1.6, 6.5], to: [2, 2, -5] }, { at: [5.2, 1.3, 2.6], to: [-5, 2.6, -6] },
    { at: [2.5, 3.2, 9.5], to: [-3, 1.8, -5], held: true }, { at: [8.2, 1.5, -2], to: [-4, 2.2, -5.5], held: true }] };
}

async function bay(sh) {
  const g = new THREE.Group(), load = async (n) => (await new GLTFLoader().loadAsync(new URL(`./models/${n}.glb`, import.meta.url).href)).scene;
  const [crate, wall, turret, pad, pillar, core] = await Promise.all(['01_Armored_SciFi_Crate', '02_Ribbed_Bulkhead_Wall', '03_Orbital_Turret_Mount', '04_Hex_Landing_Pad', '05_Brutalist_Arch_Pillar', '06_Crystal_Power_Core'].map(load));
  for (const m of [crate, wall, turret, pad, pillar, core]) m.traverse((c) => { if (c.isMesh) { const o = c.material; c.material = surface(sh, { color: o.color.clone().lerp(new THREE.Color(0x8b8d8a), 0.45), rough: Math.max(0.45, o.roughness), metal: Math.min(0.55, o.metalness), scale: 0.8, bump: 0.12, emissive: o.emissive, emissiveIntensity: Math.min(3, o.emissiveIntensity) }); } });
  const put = (m, x, y, z, ry = 0, s = 1) => { const c = m.clone(); const b = new THREE.Box3().setFromObject(c); const h = new THREE.Group(); c.position.y -= b.min.y; h.add(c); h.position.set(x, y, z); h.rotation.y = ry; h.scale.setScalar(s); g.add(h); };
  const floor = surface(sh, { color: 0x74726c, rough: 0.8, joints: [3, 1, 3], puddles: 1 }), concrete = surface(sh, { color: 0x8a8780, rough: 0.85, joints: [2.4, 1.2, 2.4] }), steel = surface(sh, { color: 0x4a4f54, rough: 0.55, metal: 0.8 });
  g.add(box(40, 0.4, 40, floor, 0, -0.2, 0));
  for (let i = 0; i < 6; i++) { put(wall, -8.6 + i * 3.45, 0, -7.4, 0, 1.17); put(wall, -8.6 + i * 3.45, 2.95, -7.4, 0, 1.17); }
  g.add(box(24, 1.6, 0.8, concrete, 0, 6.6, -7.4), box(0.6, 7.4, 16, concrete, -10.6, 3.7, 0.5));
  for (let i = 0; i < 5; i++) { put(pillar, 8.6, 0, -6 + i * 3.4, Math.PI / 2, 2.4); g.add(box(22, 0.42, 0.3, steel, -0.6, 7.1, -6 + i * 3.4), box(22, 0.08, 0.7, steel, -0.6, 6.88, -6 + i * 3.4)); }
  g.add(box(21, 0.25, 7, concrete, 0, 7.45, -4));
  put(pad, 1, 0, -0.6, 0, 1.5); put(core, 1, 0.93, -0.6, 0.4, 0.95);
  for (const [x, y, z, r, s] of [[-6.4, 0, -4.6, 0.1, 1.2], [-4.4, 0, -5, -0.08, 1.2], [-5.5, 1.36, -4.8, 0.25, 1.1], [-7.6, 0, -1.8, 1.3, 1.25], [5.6, 0, -4.9, 0.4, 1.2], [-3.4, 0, 2.8, 0.7, 0.9], [6, 0, 1.4, -0.4, 1]]) put(crate, x, y, z, r, s);
  put(turret, -6.6, 0, 1.6, 0.8, 1.1);
  return { group: g, fov: 44, sunBase: 62, views: [
    { at: [5.4, 1.7, 7.4], to: [-1.8, 1.7, -3.5] }, { at: [-2.4, 1.3, 6.6], to: [1.8, 1.7, -4] }, { at: [6.4, 2.6, 3.4], to: [-5, 1.3, -4] },
    { at: [1.4, 2.2, 8.4], to: [-1.6, 2, -4], held: true }, { at: [-0.6, 1.1, 4.4], to: [-6.6, 1.5, -4.6], held: true }] };
}

function still(sh) {
  const g = new THREE.Group(), wood = surface(sh, { color: 0x6b4a31, rough: 0.6, scale: 1.1, bump: 0.2, joints: [3, 1, 0.55] }), plaster = surface(sh, { color: 0x9b9285, rough: 0.95, scale: 0.25, amount: 0.45, bump: 0.35 });
  const glaze = surface(sh, { color: 0x41564f, rough: 0.35, scale: 2.2, amount: 0.5, bump: 0.05, clearcoat: 0.8, clearcoatRoughness: 0.12 }), clay = surface(sh, { color: 0xb77a55, rough: 0.85, scale: 2.4, bump: 0.12 }), brass = surface(sh, { color: 0xb98b4a, rough: 0.35, metal: 1, scale: 2.4, amount: 0.35, bump: 0.015 });
  const pear = surface(sh, { color: 0x9a8f3c, rough: 0.55, scale: 3.2, amount: 0.7, bump: 0.05, clearcoat: 0.25 }), cloth = surface(sh, { color: 0xc9beac, rough: 1, scale: 3, amount: 0.25, bump: 0.08, side: THREE.DoubleSide, sheen: 0.4 });
  const glass = new THREE.MeshPhysicalMaterial({ color: 0xe8f2ec, roughness: 0.04, transmission: 1, thickness: 0.25, ior: 1.5, attenuationColor: 0x7fa58c, attenuationDistance: 1.6 });
  g.add(box(9, 0.3, 4.2, wood, 0, -0.15, 0), box(30, 12, 0.3, plaster, 0, 2.5, -2.6));
  const put = (m, x, z, s = 1, y = 0) => { m.position.set(x, y, z); m.scale.setScalar(s); g.add(m); return m; };
  put(lathe([[0, 0.02], [0.4, 0.02], [0.44, 0.1], [0.45, 1.2], [0.4, 1.45], [0.17, 1.75], [0.14, 2.3], [0.19, 2.36], [0.17, 2.42], [0.1, 2.36], [0.1, 1.8], [0.34, 1.42], [0.39, 1.2], [0.38, 0.14], [0, 0.1]], glass), -1.05, -0.45);
  put(lathe([[0, 0], [0.36, 0], [0.4, 0.08], [0.66, 0.6], [0.7, 1], [0.5, 1.5], [0.24, 1.75], [0.3, 1.95], [0.26, 1.97], [0.18, 1.76], [0, 1.6]], glaze), 0.35, -0.75, 1.05);
  put(lathe([[0, 0], [0.34, 0], [0.36, 0.08], [0.75, 0.3], [0.98, 0.62], [0.94, 0.65], [0.7, 0.36], [0, 0.16]], clay), 1.75, 0.1);
  put(new THREE.Mesh(new THREE.SphereGeometry(0.33, 64, 48), brass), -0.25, 0.75, 1, 0.33);
  const body = [[0, 0], [0.16, 0.01], [0.31, 0.16], [0.33, 0.3], [0.24, 0.5], [0.13, 0.66], [0.09, 0.76], [0, 0.79]];
  for (const [x, z, s, y, t] of [[1.6, 0.1, 0.85, 0.24, 0.35], [2, -0.05, 0.8, 0.27, -0.4], [0.7, 0.8, 0.95, 0, 0.08], [1.72, 0.4, 0.75, 0.3, 1.1]]) { const p = put(lathe(body, pear), x, z, s, y); p.rotation.z = t; const st = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.018, 0.2, 8), wood); st.position.y = 0.85; st.rotation.z = 0.2; p.add(st); }
  const cg = new THREE.PlaneGeometry(3, 2.6, 160, 140), cp = cg.attributes.position;
  for (let i = 0; i < cp.count; i++) { const x = cp.getX(i), y = cp.getY(i), drop = Math.max(0, y + 0.1); cp.setZ(i, 0.03 + 0.05 * Math.sin(x * 5 + y * 2.4) * Math.sin(y * 3 + x) ** 2 + 0.035 * Math.sin(x * 11 - y * 4) * (0.4 + drop * 0.3)); }
  cg.computeVertexNormals(); const c = new THREE.Mesh(cg, cloth); c.rotation.set(-Math.PI / 2, 0, 0.35); c.position.set(-2.2, 0.03, 0.35); g.add(c);
  return { group: g, fov: 28, sunBase: -58, views: [
    { at: [0.4, 1.7, 6.6], to: [0.35, 0.95, 0] }, { at: [-2.8, 1.35, 5.6], to: [0.1, 0.85, 0] }, { at: [2.6, 2.3, 5.2], to: [0.4, 0.75, 0] },
    { at: [-0.9, 2.5, 5.9], to: [0.4, 0.8, 0], held: true }, { at: [1.5, 1.05, 4.9], to: [0.35, 0.85, -0.2], held: true }] };
}

export const SCENES = { courtyard: 'Stone courtyard', bay: 'Loading bay', still: 'Still life' };

export async function createScene(name, renderer) {
  const shared = { noise: { value: noiseTexture() }, roughness: { value: 1 }, relief: { value: 0 }, wear: { value: 0 } };
  const { group, fov, sunBase, views } = await { courtyard, bay, still }[name](shared);
  const scene = new THREE.Scene(); scene.add(shadow(group));
  const size = name === 'still' ? 4.5 : 16;
  const sun = new THREE.DirectionalLight(0xffffff, 1); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -size, right: size, top: size, bottom: -size, near: 1, far: 90 }); sun.shadow.bias = -0.0004; sun.shadow.normalBias = name === 'still' ? 0.006 : 0.025; sun.shadow.radius = name === 'still' ? 5 : 2.5;
  scene.add(sun, sun.target);
  const sky = new Sky(); sky.scale.setScalar(400); const skyScene = new THREE.Scene(); skyScene.add(sky);
  const ground = new THREE.Mesh(new THREE.CircleGeometry(300, 32), new THREE.MeshBasicMaterial({ color: 0x4a4238 })); ground.rotation.x = -Math.PI / 2; ground.position.y = -2; skyScene.add(ground);
  const pmrem = new THREE.PMREMGenerator(renderer), indoors = name !== 'courtyard';
  // Indoors, light comes from a room with one bright opening, not from an open sky.
  const room = new THREE.Scene(), lit = (c, p) => new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(p), side: THREE.DoubleSide });
  const shell = new THREE.Mesh(new THREE.BoxGeometry(12, 7, 12), [0x8b8377, 0x8b8377, 0xa39c90, 0x5a4a3c, 0x8b8377, 0x8b8377].map((c) => lit(c, 0.55))), opening = new THREE.Mesh(new THREE.PlaneGeometry(5, 4.4), lit(0xdfe8f2, 7)), lamp = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 3), lit(0xffd9ab, 2.2));
  const bars = new THREE.Group(); for (const x of [-0.85, 0.85]) bars.add(box(0.12, 4.4, 0.05, lit(0x3a332c, 0.6), x, 0, 0.05)); bars.add(box(5, 0.12, 0.05, lit(0x3a332c, 0.6), 0, 0.3, 0.05)); opening.add(bars);
  room.add(shell, opening, lamp);
  let envKey = '', env = null;
  const cameras = views.map((v) => { const c = new THREE.PerspectiveCamera(fov, 16 / 9, 0.1, 300); c.position.set(...v.at); c.lookAt(...v.to); c.held = !!v.held; return c; });
  const dir = new THREE.Vector3(), warm = new THREE.Color();
  function apply(p) {
    shared.roughness.value = p.roughness; shared.relief.value = p.relief; shared.wear.value = p.wear;
    dir.setFromSphericalCoords(1, THREE.MathUtils.degToRad(90 - p.sunHeight), THREE.MathUtils.degToRad(sunBase + p.sunSide + 90));
    sun.position.copy(dir).multiplyScalar(45); sun.intensity = p.sunPower;
    sun.color.set(0xffffff).lerp(warm.set(0xffa55e), p.sunWarmth);
    const key = `${p.sunHeight.toFixed(1)},${p.sunSide.toFixed(1)},${p.sunWarmth.toFixed(2)}`;
    if (key !== envKey) {
      const u = sky.material.uniforms; u.rayleigh.value = 1 + 1.6 * p.sunWarmth; u.mieCoefficient.value = 0.004 * (1 + 3.5 * p.sunWarmth); u.mieDirectionalG.value = 0.75; u.sunPosition.value.copy(dir);
      opening.position.set(dir.x, 0, dir.z).normalize().multiplyScalar(5.6).setY(0.9); opening.lookAt(0, 0.4, 0); opening.material.color.set(0xdfe8f2).lerp(warm.set(0xffcf9c), p.sunWarmth * 0.7).multiplyScalar(7); lamp.position.set(-dir.x * 5, 1.5, -dir.z * 4 + 2); lamp.lookAt(0, 0, 0);
      const next = pmrem.fromScene(indoors ? room : skyScene, 0, 0.1, 1000); env?.dispose(); env = next; envKey = key; scene.environment = env.texture;
    }
    scene.environmentRotation.y = 0; scene.environmentIntensity = p.skyPower * (indoors ? 0.75 : 0.55);
    // The sky you see is the sky that lights the scene, so the loop can't dim one without the other.
    scene.background = env.texture; scene.backgroundIntensity = scene.environmentIntensity;
    const fog = new THREE.Color(0x8d97a3).lerp(warm.set(0xc79a72), p.sunWarmth * 0.8).multiplyScalar(0.35 + 0.05 * p.sunPower);
    scene.fog = p.haze > 0 ? new THREE.FogExp2(fog, p.haze) : null;
  }
  return { scene, cameras, apply };
}
