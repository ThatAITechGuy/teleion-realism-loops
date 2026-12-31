import test from 'node:test';
import assert from 'node:assert/strict';
import { improve, newMemory, verifyLedger } from '../loop/loop.js';
import { bandScore, judge, measure } from '../loop/critics.js';

const params = Object.fromEntries(['a', 'b', 'c', 'd'].map((k) => [k, { min: 0, max: 10, start: 1 }]));
const group = { name: 'all', children: [{ name: 'ab', params: ['a', 'b'] }, { name: 'cd', params: ['c', 'd'] }] };
const goal = { a: 7, b: 3, c: 5, d: 8 };
const near = (v, g) => 100 - 3 * Math.sqrt(Object.keys(g).reduce((s, k) => s + (v[k] - g[k]) ** 2, 0));
const result = (score) => ({ score, facets: {}, vetoes: [], audit: 50 });

test('improves training and held-out scores', async () => {
  const r = await improve({ params, group, evaluate: async (v) => result(near(v, goal)), seed: 3 });
  assert.ok(r.train.score > r.first.train.score + 15, `${r.first.train.score} -> ${r.train.score}`);
  assert.ok(r.held.score >= r.first.held.score);
});

test('rolls back changes that only help the training views', async () => {
  const r = await improve({ params, group, evaluate: async (v, split) => result(split === 'train' ? v.a * 5 : 60 - v.a * 5), seed: 1 });
  assert.equal(r.values.a, r.first.values.a);
  assert.ok(r.ledger.some((e) => e.reason === 'held-out views got worse'));
  assert.ok(!r.ledger.some((e) => e.decision === 'kept'));
});

test('a vetoed change never wins', async () => {
  const r = await improve({ params, group, evaluate: async (v) => ({ ...result(v.a * 10), vetoes: v.a > 4 ? ['blown highlights'] : [] }), seed: 2 });
  assert.ok(r.values.a <= 4);
});

test('same seed gives the same run, and the ledger detects edits', async () => {
  const go = () => improve({ params, group, evaluate: async (v) => result(near(v, goal)), seed: 9 });
  const [x, y] = [await go(), await go()];
  assert.deepEqual(x.ledger, y.ledger);
  assert.ok(await verifyLedger(x.ledger));
  const edited = structuredClone(x.ledger);
  edited[2].train += 5;
  assert.equal(await verifyLedger(edited), false);
});

test('memory carries into the next run', async () => {
  const memory = newMemory(), evaluate = async (v) => result(near(v, goal));
  await improve({ params, group, evaluate, memory, seed: 4 });
  const before = memory.accepted + memory.rejected, steps = { ...memory.step };
  assert.ok(before > 0 && Object.values(steps).some((s) => s !== 0.2));
  await improve({ params, group, evaluate, memory, seed: 5 });
  assert.ok(memory.accepted + memory.rejected > before);
});

test('critics measure known images', () => {
  const w = 64, h = 36, gray = new Uint8ClampedArray(w * h * 4).fill(128), noise = gray.slice(), red = gray.slice();
  for (let i = 0; i < w * h; i++) {
    noise.set([0, 1, 2].map(() => (i * 7919) % 256), i * 4);
    red.set([255, 0, 0], i * 4);
  }
  const g = measure(gray, w, h), n = measure(noise, w, h), r = measure(red, w, h);
  assert.equal(g.entropy, 0);
  assert.ok(g.flat > 0.95 && n.flat < 0.05 && n.fine > 0.1);
  assert.ok(g.colorHigh < 0.001 && Math.abs(r.colorHigh - 0.2577) < 0.002);
  assert.equal(bandScore(5, [4, 5, 6]), 100);
  assert.ok(bandScore(9, [4, 5, 6]) < 20);
  const bands = Object.fromEntries(Object.keys(g).map((k) => [k, [0, 0.05, 0.1]]));
  assert.ok(judge([r], bands).vetoes.includes('neon color'));
});

test('stops at enough instead of chasing the score', async () => {
  const r = await improve({ params, group, evaluate: async (v) => result(near(v, goal)), seed: 3, enough: 80 });
  assert.ok(r.train.score >= 80 && r.train.score < 97);
  assert.equal(r.ledger.at(-1).decision, 'kept');
});

test('hints speed up the search, and a wrong hint cannot trap it', async () => {
  const run = (hint) => improve({ params, group, evaluate: async (v) => result(near(v, goal)), seed: 6, rounds: 2, passes: 1, hint });
  const toward = (sign) => (v) => Object.fromEntries(Object.keys(goal).map((k) => [k, sign * 0.5 * (goal[k] - v[k])]));
  const [plain, good, bad] = [await run(null), await run(toward(1)), await run(toward(-1))];
  assert.ok(good.train.score > plain.train.score, `${plain.train.score} vs ${good.train.score}`);
  assert.ok(bad.train.score > bad.first.train.score);
});

test('settings that wrap can cross from the end back to the start', async () => {
  const angle = { turn: { min: 0, max: 360, start: 350, wraps: true } }, off = (v) => Math.min(Math.abs(v.turn - 20), 360 - Math.abs(v.turn - 20));
  const r = await improve({ params: angle, group: { name: 'turn', params: ['turn'] }, evaluate: async (v) => result(100 - off(v)), seed: 2, rounds: 6 });
  assert.ok(off(r.values) < 5, `${r.values.turn}`);
});
