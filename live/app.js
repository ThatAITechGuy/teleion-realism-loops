import { PhotoCamera } from './camera.js';
import { createScene, CRAFT, GROUPS, PARAMS, SCENES } from './scenes.js';
import { judge, measure } from '../loop/critics.js';
import { improve, newMemory, verifyLedger } from '../loop/loop.js';

const $ = (id) => document.getElementById(id), W = 320, H = 180, BIG = [1280, 720];
const { bands, combos, unseen } = await (await fetch(new URL('../data/bands.json', import.meta.url))).json();
const cam = new PhotoCamera(document.createElement('canvas')), source = cam.renderer.domElement;
const cache = {}, start = Object.fromEntries(Object.entries(PARAMS).map(([k, p]) => [k, p.start]));
let name = 'courtyard', view = 0, memory = newMemory(), run = 0, paused = false, wake = null, best = start, running = false;

const load = async (n) => (cache[n] ??= await createScene(n, cam.renderer));
const judged = async (n, values, split) => {
  const s = await load(n); s.apply(values);
  const views = s.cameras.filter((c) => c.held === (split === 'held')).map((c) => measure(cam.shoot(s.scene, c, values, W, H, { read: true }), W, H));
  return judge(views, bands[n], { combo: combos[n], craft: CRAFT, values });
};
async function show(canvas, values) {
  const s = await load(name); s.apply(values);
  cam.shoot(s.scene, s.cameras[view], values, ...BIG);
  canvas.getContext('2d').drawImage(source, 0, 0);
}
const pause = () => new Promise((r) => (document.hidden ? setTimeout(r) : requestAnimationFrame(() => setTimeout(r))));

function drawChart(ledger) {
  const kept = ledger, X = (i) => 36 + (i / Math.max(20, kept.length - 1)) * 590, Y = (v) => 150 - (v / 100) * 136;
  const line = (k, dash) => `<polyline fill="none" stroke="currentColor" stroke-width="2.5" ${dash ? 'stroke-dasharray="6 5"' : ''} points="${kept.map((e, i) => `${X(i).toFixed(1)},${Y(e[k]).toFixed(1)}`).join(' ')}"/>`;
  const real = unseen[name];
  $('chart').innerHTML = `<rect x="36" width="590" y="${Y(real.highest)}" height="${Y(real.lowest) - Y(real.highest)}" class="band"/>${[0, 50, 100].map((v) => `<text x="28" y="${Y(v) + 4}" text-anchor="end">${v}</text><line x1="36" x2="626" y1="${Y(v)}" y2="${Y(v)}" class="grid"/>`).join('')}<g class="train">${line('train')}</g><g class="held">${line('held', true)}</g>`;
  $('chart').setAttribute('aria-label', `Training score ${kept.at(-1).train}, held-out score ${kept.at(-1).held}`);
}
function report({ values, train, held, ledger }) {
  $('train').textContent = train.score.toFixed(1); $('held').textContent = held.score.toFixed(1);
  $('council').innerHTML = Object.keys(train.facets).map((k) => `<li><span>${k[0].toUpperCase() + k.slice(1)}</span><meter min="0" max="100" value="${train.facets[k]}"></meter><b>${Math.round(train.facets[k])}</b></li>`).join('');
  $('log').innerHTML = ledger.slice(-9).reverse().map((e) => `<li class="${e.decision === 'kept' ? 'kept' : ''}"><b>${e.round}. ${e.group}</b> ${e.decision}${e.reason ? `: ${e.reason}` : ''}${e.decision === 'kept' ? `, now ${e.train} and ${e.held} held-out` : ''}</li>`).join('');
  $('settings').innerHTML = Object.entries(values).map(([k, v]) => `<tr><th>${k.replace(/[A-Z]/g, (c) => ` ${c.toLowerCase()}`)}</th><td>${start[k].toFixed(3).replace(/\.?0+$/, '')}</td><td>${v.toFixed(3)}</td></tr>`).join('');
  drawChart(ledger);
}
function label() { $('go').textContent = running ? (paused ? 'Continue' : 'Pause') : 'Start learning'; }

export async function learn({ seed = 1, watch = true } = {}) {
  const id = ++run, n = name; running = true; paused = false; label();
  best = start; if (watch) { await show($('before'), start); await show($('after'), start); }
  const t = performance.now();
  const out = await improve({ params: PARAMS, group: GROUPS, seed, memory, passes: 4, enough: unseen[n].median, evaluate: (v, split) => judged(n, v, split), onRound: async (state) => {
    if (id !== run) return false;
    const last = state.ledger.at(-1); best = state.values;
    if (watch) { if (last.decision !== 'rolled back') await show($('after'), best); report(state); await pause(); }
    while (paused && id === run) await new Promise((r) => (wake = r));
    return id === run;
  } });
  if (id !== run) return null;
  running = false; label();
  const kept = out.ledger.filter((e) => e.decision === 'kept').length;
  $('status').textContent = `Done in ${Math.round((performance.now() - t) / 1000)} seconds: ${kept} changes kept, ${out.ledger.length - 1 - kept} rolled back.`;
  return { ...out, ledgerIntact: await verifyLedger(out.ledger) };
}
async function pick(n) {
  run++; running = false; wake?.(); name = n; view = 0; best = start; label();
  for (const b of $('scenes').children) b.setAttribute('aria-pressed', b.dataset.n === n);
  $('status').textContent = 'Loading the scene…'; const s = await load(n);
  $('views').innerHTML = s.cameras.map((c, i) => `<button data-i="${i}" aria-pressed="${i === 0}">${c.held ? 'Held-out' : 'Training'} ${c.held ? i - 2 : i + 1}</button>`).join('');
  await show($('before'), start); await show($('after'), start);
  report({ values: start, train: await judged(n, start, 'train'), held: await judged(n, start, 'held'), ledger: [{ round: 0, group: 'first draft', decision: 'start', train: (await judged(n, start, 'train')).score, held: (await judged(n, start, 'held')).score }] });
  const r = unseen[n]; $('status').textContent = 'Ready.'; $('real').textContent = `${Math.round(r.lowest)} to ${Math.round(r.highest)}`;
}
$('scenes').innerHTML = Object.entries(SCENES).map(([k, v]) => `<button data-n="${k}" aria-pressed="false">${v}</button>`).join('');
$('scenes').onclick = (e) => e.target.dataset.n && pick(e.target.dataset.n);
$('views').onclick = async (e) => { if (!e.target.dataset.i) return; view = +e.target.dataset.i; for (const b of $('views').children) b.setAttribute('aria-pressed', b === e.target); await show($('before'), start); await show($('after'), best); };
$('go').onclick = () => { if (!running) { $('status').textContent = 'Learning…'; learn({ seed: (Math.random() * 1e9) | 0 }); } else { paused = !paused; wake?.(); label(); } };
$('split').oninput = (e) => $('compare').style.setProperty('--cut', `${e.target.value}%`);

const auto = new URLSearchParams(location.search).get('record'); // for example ?record=courtyard-1
if (auto) {
  const results = {};
  const grab = async (v) => { const c = document.createElement('canvas'); [c.width, c.height] = BIG; await show(c, v); return c.toDataURL('image/jpeg', 0.9); };
  for (const [n, seed] of auto.split(',').map((x) => [x.split('-')[0], +x.split('-')[1]])) {
    memory = newMemory(); await pick(n);
    const t = performance.now(), r = await learn({ seed, watch: false });
    const e = { scene: n, seed, seconds: +((performance.now() - t) / 1000).toFixed(1), first: r.first, final: { values: r.values, train: r.train, held: r.held }, ledger: r.ledger, ledgerIntact: r.ledgerIntact };
    if (seed === 1) { const s = await load(n); e.images = []; for (let i = 0; i < s.cameras.length; i++) { view = i; e.images.push([await grab(start), await grab(r.values)]); } }
    results[`${n}-${seed}`] = e;
  }
  await fetch(`/save/run-${auto}.json`, { method: 'POST', body: JSON.stringify(results) }); console.log('DONE');
} else { await pick('courtyard'); $('go').disabled = false; }
