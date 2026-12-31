import { judgeStyle } from './critic.js';
import { improve } from '../loop/loop.js';

export const PARAMS = { keyAzimuth: { min: 0, max: 360, start: 165, wraps: true }, keyElevation: { min: 10, max: 72, start: 66 }, neonHueShift: { min: -180, max: 180, start: 115, wraps: true }, giBounceGain: { min: 0.2, max: 3.1, start: 0.3 }, floorRoughness: { min: 0.04, max: 0.76, start: 0.68 }, fogDensity: { min: 0.002, max: 0.062, start: 0.056 }, acesExposure: { min: 0.48, max: 2.05, start: 0.56 }, cameraFov: { min: 30, max: 68, start: 64 } };
export const GROUP = { name: 'whole look', children: [{ name: 'air and exposure', params: ['fogDensity', 'acesExposure', 'cameraFov'] }, { name: 'light', params: ['keyAzimuth', 'keyElevation', 'giBounceGain', 'neonHueShift'] }, { name: 'floor', params: ['floorRoughness'] }] };
// The best settings the original one-view art director found on 27 December 2026.
export const ORIGINAL = { keyAzimuth: 210.5753, keyElevation: 24.0988, neonHueShift: -12.8892, giBounceGain: 2.4162, floorRoughness: 0.1179, fogDensity: 0.002, acesExposure: 1.6383, cameraFov: 41.6081 };
export const VIEWS = [{ camYaw: -0.14, camPitch: 0.2, camDist: 13.8 }, { camYaw: 0.34, camPitch: 0.17, camDist: 12.6 }, { camYaw: -0.52, camPitch: 0.24, camDist: 14.6, held: true }, { camYaw: 0.1, camPitch: 0.3, camDist: 11.4, held: true }];

// Critique turned into directions. These rules come from the original art director.
export function hint(v, { seen: s }) {
  const h = {};
  if (s.mean < 96) h.acesExposure = (0.32 * (98 - s.mean)) / 40;
  else if (s.mean > 114) h.acesExposure = (-0.32 * (s.mean - 108)) / 40;
  if (s.black > 22 || s.edges < 13) h.fogDensity = -0.016;
  if (s.color < 23 || s.warm < 0.14 || s.cool < 0.12) { h.giBounceGain = 0.65; h.neonHueShift = -0.55 * v.neonHueShift; }
  if (s.mirror < 2.85 || v.floorRoughness > 0.18) h.floorRoughness = -0.28;
  if (s.spread < 55) h.keyElevation = 0.4 * (31 - v.keyElevation);
  if (v.cameraFov > 48 || v.cameraFov < 40) h.cameraFov = 0.48 * (44 - v.cameraFov);
  return h;
}

export function connect(frame, W = 960, H = 540) {
  const small = Object.assign(document.createElement('canvas'), { width: W, height: H }), ctx = small.getContext('2d', { willReadFrequently: true });
  const shoot = (values, view) => { frame.contentWindow.__setGenome({ ...values, ...view, layer: 6, timeSec: 1.35, cameraShot: 'hero', hideHud: true, showLayerPill: false, orbitLights: true }); const c = frame.contentDocument.querySelector('canvas'); ctx.drawImage(c, 0, 0, W, H); return small; };
  const score = (values, view) => { shoot(values, view); return judgeStyle(ctx.getImageData(0, 0, W, H).data, W, H); };
  const evaluate = async (values, split) => {
    const all = VIEWS.filter((v) => !!v.held === (split === 'held')).map((v) => score(values, v)), avg = (g) => all.reduce((s, r) => s + g(r), 0) / all.length;
    return { score: avg((r) => r.score), facets: Object.fromEntries(Object.keys(all[0].facets).map((k) => [k, avg((r) => r.facets[k])])), vetoes: [], audit: 0, seen: Object.fromEntries(Object.keys(all[0].seen).map((k) => [k, avg((r) => r.seen[k])])) };
  };
  return { shoot, score, evaluate, learn: (options) => improve({ params: PARAMS, group: GROUP, evaluate, hint, rounds: 2, passes: 2, enough: 90, ...options }) };
}
