// Image critics. They read pixels only, so they can judge light, colour and texture,
// but not whether an object has the right size, shape or meaning.

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const toLinear = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  toLinear[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function blur(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h), n = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    let s = 0;
    for (let k = -r; k <= r; k++) s += src[y * w + clamp(k, 0, w - 1)];
    for (let x = 0; x < w; x++) {
      tmp[y * w + x] = s / n;
      s += src[y * w + Math.min(w - 1, x + r + 1)] - src[y * w + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let k = -r; k <= r; k++) s += tmp[clamp(k, 0, h - 1) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = s / n;
      s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
  return out;
}

const rmsDiff = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s / a.length);
};

/** Measure an RGBA byte image. Use the same size for renders and reference photos. */
export function measure(rgba, w, h) {
  const n = w * h, luma = new Float32Array(n), chroma = new Float32Array(n);
  const hist = new Uint32Array(256);
  let clip = 0, crush = 0;
  for (let i = 0; i < n; i++) {
    const R = rgba[i * 4], G = rgba[i * 4 + 1], B = rgba[i * 4 + 2];
    const y = (0.2126 * R + 0.7152 * G + 0.0722 * B) / 255;
    luma[i] = y;
    hist[Math.min(255, Math.round(y * 255))]++;
    if (y > 0.98) clip++;
    if (y < 0.012) crush++;
    const r = toLinear[R], g = toLinear[G], b = toLinear[B];
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    const A = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
    const C = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
    chroma[i] = Math.hypot(A, C);
  }
  const q = (f) => {
    let c = 0;
    for (let v = 0; v < 256; v++) if ((c += hist[v]) >= f * n) return v / 255;
    return 1;
  };
  let entropy = 0;
  for (const c of hist) if (c) entropy -= (c / n) * Math.log2(c / n);
  const b1 = blur(luma, w, h, 1), b3 = blur(luma, w, h, 3), b10 = blur(luma, w, h, 10);
  let flat = 0, edge = 0, count = 0;
  const angles = new Float64Array(8);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, gx = luma[i + 1] - luma[i - 1], gy = luma[i + w] - luma[i - w], g = Math.hypot(gx, gy);
    count++;
    if (g > 0.08) { edge++; angles[Math.floor(((Math.atan2(gy, gx) + Math.PI) % Math.PI) / Math.PI * 8) % 8] += g; }
    if (g < 0.006 && Math.abs(luma[i] - b3[i]) < 0.004) flat++;
  }
  const total = angles.reduce((a, b) => a + b, 0) || 1;
  let direction = 0;
  for (const a of angles) if (a) direction -= (a / total) * Math.log2(a / total);
  chroma.sort();
  return {
    shadow: q(0.05), mid: q(0.5), highlight: q(0.99), clip: clip / n, crush: crush / n,
    colorMid: chroma[Math.floor(n * 0.5)], colorHigh: chroma[Math.floor(n * 0.9)],
    fine: rmsDiff(luma, b1), medium: rmsDiff(b1, b3), coarse: rmsDiff(b3, b10),
    edges: edge / count, flat: flat / count, entropy, direction,
  };
}

export const COUNCIL = {
  light: ['shadow', 'mid', 'highlight', 'clip', 'crush'],
  color: ['colorMid', 'colorHigh'],
  texture: ['fine', 'medium', 'edges', 'flat'],
  depth: ['coarse', 'entropy'],
};
// Measured and shown, but never used to choose or accept a change.
export const AUDIT = ['direction'];

/** 100 inside the middle 60% of the photos, falling off smoothly outside. */
export function bandScore(value, [low, mid, high]) {
  const half = Math.max(value < mid ? mid - low : high - mid, 1e-4 + Math.abs(mid) * 0.05);
  const over = Math.max(0, Math.abs(value - mid) / half - 1);
  return 100 * Math.exp(-0.5 * over * over * 0.6);
}

/** How far a picture is from the usual combination of values. 1 is typical for a real place. */
export function oddness(view, { keys, mean, spread, inverse, typical }) {
  const z = keys.map((k, i) => Math.min(5, Math.max(-5, (view[k] - mean[i]) / spread[i])));
  let d = 0;
  for (let i = 0; i < z.length; i++) for (let j = 0; j < z.length; j++) d += z[i] * inverse[i][j] * z[j];
  return Math.sqrt(Math.max(0, d)) / typical;
}

/** 100 when settings are moderate, falling as they are pushed to extremes. Ranges are set by hand. */
export function restraint(values, craft) {
  const pull = Object.entries(craft).map(([k, [low, high]]) => Math.max(0, Math.abs(values[k] - (low + high) / 2) / ((high - low) / 2) - 1) ** 2);
  // A long tail, not a cliff: even a very extreme setting still shows the loop which way is better.
  return 100 / (1 + 0.8 * Math.sqrt(pull.reduce((a, b) => a + b, 0) / pull.length) ** 1.5);
}

/**
 * Judge one or more measured views against photo ranges.
 * combo adds the "combination" critic, craft (with values) adds the "restraint" critic.
 */
export function judge(views, bands, { combo, craft, values } = {}) {
  const facets = {}, vetoes = [];
  for (const [name, keys] of Object.entries(COUNCIL)) {
    let s = 0;
    for (const v of views) for (const k of keys) s += bandScore(v[k], bands[k]);
    facets[name] = s / (views.length * keys.length);
  }
  for (const v of views) {
    if (v.clip > Math.max(0.05, bands.clip[2] * 2)) vetoes.push('blown highlights');
    if (v.crush > Math.max(0.12, bands.crush[2] * 2)) vetoes.push('crushed shadows');
    if (v.colorHigh > Math.max(0.16, bands.colorHigh[2] * 1.5)) vetoes.push('neon color');
  }
  if (combo) facets.combination = views.reduce((s, v) => s + 100 * Math.exp(-0.7 * Math.max(0, oddness(v, combo) - 1) ** 2), 0) / views.length;
  if (craft) facets.restraint = restraint(values, craft);
  const f = Object.values(facets);
  // Half average, half weakest critic, so one strong area cannot hide a weak one.
  const score = 0.5 * (f.reduce((a, b) => a + b, 0) / f.length) + 0.5 * Math.min(...f);
  let audit = 0;
  for (const v of views) for (const k of AUDIT) audit += bandScore(v[k], bands[k]);
  return { score, facets, vetoes: [...new Set(vetoes)], audit: audit / (views.length * AUDIT.length) };
}
