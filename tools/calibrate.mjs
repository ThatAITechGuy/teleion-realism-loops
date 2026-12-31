// Turn measurements of real places into target ranges, and test the judge on places it has not seen.
import { readFileSync, writeFileSync } from 'node:fs';
import { judge, oddness } from '../loop/critics.js';

const places = JSON.parse(readFileSync(new URL('../data/places.json', import.meta.url)));
const round = (x) => Math.round(x * 1e4) / 1e4;
export function ranges(views) {
  const keys = Object.keys(views[0]).filter((k) => k !== 'place' && k !== 'view'), b = {};
  for (const k of keys) {
    const s = views.map((v) => v[k]).sort((a, z) => a - z), q = (f) => round(s[Math.round(f * (s.length - 1))]);
    b[k] = [q(0.2), q(0.5), q(0.8)];
  }
  b.mid = [0.3, 0.42, 0.54]; // set by hand: automatic exposure fixes this value in the photos
  return b;
}
// Usual combinations of values: mean, spread and correlations, softened because the sample is small.
export function combination(views) {
  const keys = ['shadow', 'highlight', 'colorMid', 'colorHigh', 'fine', 'medium', 'coarse', 'edges', 'flat', 'entropy'], n = views.length;
  const mean = keys.map((k) => views.reduce((s, v) => s + v[k], 0) / n), spread = keys.map((k, i) => Math.sqrt(views.reduce((s, v) => s + (v[k] - mean[i]) ** 2, 0) / n) + 1e-6);
  const z = views.map((v) => keys.map((k, i) => (v[k] - mean[i]) / spread[i])), m = keys.length;
  const a = keys.map((_, i) => keys.map((_, j) => (i === j ? 1 : 0.8 * z.reduce((s, r) => s + r[i] * r[j], 0) / n)));
  const inv = a.map((_, i) => a.map((_, j) => +(i === j)));
  for (let c = 0; c < m; c++) {
    const p = a[c][c];
    for (let j = 0; j < m; j++) { a[c][j] /= p; inv[c][j] /= p; }
    for (let r = 0; r < m; r++) if (r !== c) { const f = a[r][c]; for (let j = 0; j < m; j++) { a[r][j] -= f * a[c][j]; inv[r][j] -= f * inv[c][j]; } }
  }
  const model = { keys, mean: mean.map(round), spread: spread.map((x) => Math.round(x * 1e6) / 1e6), inverse: inv.map((r) => r.map(round)), typical: 1 };
  model.typical = round(views.map((v) => oddness(v, model)).sort((x, y) => x - y)[Math.floor(n / 2)]);
  return model;
}
const bands = Object.fromEntries(Object.entries(places).map(([s, v]) => [s, ranges(v)]));
const combos = Object.fromEntries(Object.entries(places).map(([s, v]) => [s, combination(v)]));
const unseen = Object.fromEntries(Object.entries(places).map(([s, v]) => {
  const names = [...new Set(v.map((x) => x.place))];
  const scores = names.map((n) => judge(v.filter((x) => x.place === n), ranges(v.filter((x) => x.place !== n)), { combo: combination(v.filter((x) => x.place !== n)) }).score).sort((a, b) => a - b);
  return [s, { places: names.length, lowest: round(scores[0]), median: round(scores[Math.floor(scores.length / 2)]), highest: round(scores.at(-1)) }];
}));
writeFileSync(new URL('../data/bands.json', import.meta.url), JSON.stringify({ about: 'Low, middle and high values (20th, 50th and 80th percentile) measured from real places.', bands, combos, unseen, sources: Object.fromEntries(Object.entries(places).map(([s, v]) => [s, [...new Set(v.map((x) => x.place))].map((n) => `https://polyhaven.com/a/${n}`)])) }, null, 1));
console.log(unseen);
