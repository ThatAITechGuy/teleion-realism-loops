// A style critic for one chosen look: warm and cool light together, clear shapes, a reflective floor.
// Ported from the Python art director of 27 December 2026. It judges taste, not realism.
const bell = (v, target, width) => Math.exp(-0.5 * ((v - target) / width) ** 2);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const mean = (a) => { let s = 0; for (const v of a) s += v; return s / a.length; };
const deviation = (a, m = mean(a)) => { let s = 0; for (const v of a) s += (v - m) ** 2; return Math.sqrt(s / a.length); };
const pick = (sorted, f) => sorted[Math.round(f * (sorted.length - 1))];
const lin = Float32Array.from({ length: 256 }, (_, i) => { const c = i / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);

export function judgeStyle(rgba, w, h) {
  const n = w * h, y = new Float32Array(n);
  let crushed = 0, clipped = 0;
  for (let i = 0; i < n; i++) { y[i] = 0.2126 * rgba[i * 4] + 0.7152 * rgba[i * 4 + 1] + 0.0722 * rgba[i * 4 + 2]; if (y[i] < 15) crushed++; if (y[i] > 245) clipped++; }
  const ys = y.slice().sort(), my = mean(y), sy = deviation(y, my), p05 = pick(ys, 0.05), p95 = pick(ys, 0.95);
  const light = clamp(25 * (0.36 * bell(my, 98, 26) + 0.34 * bell(sy, 56, 16) + 0.3 * bell(pick(ys, 0.9) - pick(ys, 0.1), 152, 42)) - 9.5 * clamp((crushed / n - 0.025) * 4.5, 0, 1) - 9.5 * clamp((clipped / n - 0.03) * 5, 0, 1), 0, 25);

  const W = w >> 1, H = h >> 1, c = new Float32Array(W * H);
  let warm = 0, cool = 0, accent = 0, neon = 0;
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const k = (j * 2 * w + i * 2) * 4, r = lin[rgba[k]], g = lin[rgba[k + 1]], b = lin[rgba[k + 2]];
    const X = f((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047), Y = f(0.2126729 * r + 0.7151522 * g + 0.072175 * b), Z = f((0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883);
    const A = 500 * (X - Y), B = 200 * (Y - Z), q = Math.hypot(A, B);
    c[j * W + i] = q; if (q > 92) neon++; if (A > 7 && B > 8) warm++; if (A < -4 && B < -6) cool++; if (A > 14 && B < -3) accent++;
  }
  const N = W * H, cs = c.slice().sort(), mc = pick(cs, 0.5);
  const pair = Math.min(1, (2 * Math.sqrt(Math.min(warm / N, 0.35) * Math.min(cool / N, 0.35))) / 0.22);
  const color = clamp(25 * (0.38 * pair + 0.16 * Math.min(1, accent / N / 0.08) + 0.26 * bell(mc, 23, 10.5) + 0.2 * bell(pick(cs, 0.85), 46, 17)) - 8 * clamp((neon / N - 0.05) * 5, 0, 1), 0, 25);

  const e = new Float32Array(n), ex = new Float32Array(n), ey = new Float32Array(n), at = (i, j) => y[clamp(j, 0, h - 1) * w + clamp(i, 0, w - 1)];
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const gx = at(i + 1, j - 1) + 2 * at(i + 1, j) + at(i + 1, j + 1) - at(i - 1, j - 1) - 2 * at(i - 1, j) - at(i - 1, j + 1);
    const gy = at(i - 1, j + 1) + 2 * at(i, j + 1) + at(i + 1, j + 1) - at(i - 1, j - 1) - 2 * at(i, j - 1) - at(i + 1, j - 1);
    const k = j * w + i; ex[k] = Math.abs(gx); ey[k] = Math.abs(gy); e[k] = Math.hypot(gx, gy) / 4;
  }
  // The original took tiles as an 8 by 8 grid over the whole picture, so this does the same.
  const th = h >> 3, tw = w >> 3; let local = 0;
  for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) { const t = []; for (let j = 0; j < th; j++) for (let i = 0; i < tw; i++) t.push(y[(a * th + j) * w + b * tw + i]); local += deviation(t) / 64; }
  const shape = clamp(20 * (0.38 * bell(mean(e), 13.5, 5.2) + 0.34 * bell(pick(e.slice().sort(), 0.9), 36, 14) + 0.28 * bell(local, 32, 12)), 0, 20);

  let es = 0; for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) es += e[j * 2 * w + i * 2];
  const em = es / N + 1e-4, cm = mean(c) + 1e-4; let ts = 0, tw2 = 0, bs = 0, bn = 0;
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const s = 0.55 * (e[j * 2 * w + i * 2] / em) + 0.45 * (c[j * W + i] / cm), u = i / W, v = j / H; let m = 0;
    for (const a of [1 / 3, 2 / 3]) for (const b of [1 / 3, 2 / 3]) m = Math.max(m, Math.exp(-(((u - a) / 0.16) ** 2 + ((v - b) / 0.18) ** 2)));
    ts += s * m; tw2 += m; if (u < 0.08 || u > 0.92 || v < 0.08 || v > 0.92) { bs += s; bn++; }
  }
  const row = (k) => Math.floor(h * k), top = y.subarray(0, row(0.28) * w), mid = y.subarray(row(0.28) * w, row(0.7) * w), low = y.subarray(row(0.7) * w);
  const gx = [], gy = [], oc = [];
  for (let j = row(0.74); j < h; j++) for (let i = 0; i < w; i++) if (i < w * 0.32 || i >= w * 0.68) { gx.push(ex[j * w + i]); gy.push(ey[j * w + i]); }
  for (let j = Math.floor(H * 0.74); j < H; j++) for (let i = 0; i < W; i++) if (i < W * 0.32 || i >= W * 0.68) oc.push(c[j * W + i]);
  const mirror = pick(Float32Array.from(gx).sort(), 0.95) / Math.max(mean(gy) + 5, 5);
  const layout = clamp(20 * (0.28 * bell(ts / tw2 / Math.max(bs / bn, 0.25), 1.38, 0.36) + 0.16 * bell(mean(mid) - 0.5 * (mean(top) + mean(low)), 15, 14) + 0.22 * bell(deviation(low), 48, 14) + 0.34 * clamp((mirror - 0.85) / 2.25, 0, 1) * bell(pick(Float32Array.from(oc).sort(), 0.9), 52, 22)), 0, 20);

  const clean = clamp(10 - Math.max(0, 120 - (p95 - p05)) * 0.06 - Math.max(0, p05 - 42) * 0.14 - Math.max(0, 46 - my) * 0.18 - Math.max(0, my - 162) * 0.18 - Math.max(0, 30 - sy) * 0.22 - Math.max(0, 9 - mc) * 0.45, 0, 10);
  return { score: light + color + shape + layout + clean, facets: { light: light * 4, color: color * 4, shape: shape * 5, layout: layout * 5, clean: clean * 10 }, vetoes: [], audit: 0,
    seen: { mean: my, spread: sy, black: p05, edges: mean(e), color: mc, warm: warm / N, cool: cool / N, mirror } };
}
