// A learning loop for renders: propose, render, judge, keep or roll back, remember, repeat.
//
// Recursive:  a group of settings is refined through its subgroups first, then as a whole.
// Recurrent:  step sizes and directions learned in one round carry into the next round,
//             the next group and, if you pass the memory on, the next scene.
// Guarded:    a change must help the training views and must not hurt the held-out views.

export function randomFrom(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const clamp01 = (x) => Math.min(1, Math.max(0, x));
const round = (x) => (typeof x === 'number' ? Math.round(x * 100) / 100 : x);

export const newMemory = () => ({ step: {}, drift: {}, accepted: 0, rejected: 0 });

async function sha256(text) {
  const d = await globalThis.crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/** Returns true if no ledger entry was changed, removed or reordered. */
export async function verifyLedger(ledger) {
  let prev = '';
  for (const { hash, ...entry } of ledger) {
    if (entry.prev !== prev || (await sha256(JSON.stringify(entry))) !== hash) return false;
    prev = hash;
  }
  return true;
}

/**
 * @param params   { name: { min, max, start, wraps? } }, where wraps marks a full circle such as a compass angle
 * @param group    { name, params?: [names], children?: [groups] }
 * @param evaluate async (values, 'train' | 'held') => { score, facets, vetoes, audit }
 * @param hint     optional (values, trainResult) => { name: change }, in the setting's own units. Turns critique into direction,
 *                 for example "too hazy, so lower haze". Some candidates always ignore it, so a wrong hint can't trap the search.
 * @param enough   stop once training and held-out scores both reach this, so the loop doesn't chase a score past what real photos get
 * @param onRound  async (state) => void, called after every decision. Return false to stop.
 */
export async function improve({ params, group, evaluate, onRound = () => {}, memory = newMemory(), seed = 1, rounds = 3, candidates = 8, passes = 2, minGain = 0.05, maxHeldDrop = 0.15, maxGap = 12, enough = Infinity, hint = null }) {
  const names = Object.keys(params), random = randomFrom(seed);
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const real = (u) => Object.fromEntries(names.map((k) => [k, params[k].min + u[k] * (params[k].max - params[k].min)]));
  let best = Object.fromEntries(names.map((k) => [k, (params[k].start - params[k].min) / (params[k].max - params[k].min)]));
  for (const k of names) { memory.step[k] ??= 0.2; memory.drift[k] ??= 0; }

  let train = await evaluate(real(best), 'train'), held = await evaluate(real(best), 'held');
  const first = { values: real(best), train, held }, ledger = [];
  let stopped = false;

  const write = async (entry) => {
    const e = { round: ledger.length, ...entry, train: round(train.score), held: round(held.score), audit: round(held.audit), prev: ledger.at(-1)?.hash ?? '' };
    ledger.push({ ...e, hash: await sha256(JSON.stringify(e)) });
    if (Math.min(train.score, held.score) >= enough) stopped = true;
    if ((await onRound({ values: real(best), train, held, ledger, memory })) === false) stopped = true;
  };
  await write({ group: 'first draft', decision: 'start' });

  const leaves = (g) => [...(g.params ?? []), ...(g.children ?? []).flatMap(leaves)];

  async function search(name, keys, scale) {
    for (let r = 0; r < rounds && !stopped; r++) {
      const pool = [], advice = hint?.(real(best), train) ?? {};
      for (let c = 0; c < candidates; c++) {
        const mirror = c % 2 ? pool[c - 1].move : null, move = {}, u = { ...best };
        for (const k of keys) {
          move[k] = mirror ? -mirror[k] : normal() * memory.step[k] * scale;
          const push = ((advice[k] ?? 0) / (params[k].max - params[k].min)) * [0.9, 0.9, 0.5, 0.5, 0.25, 0.25, 0, 0][c % 8];
          const next = best[k] + push + memory.drift[k] * scale + move[k];
          u[k] = params[k].wraps ? next - Math.floor(next) : clamp01(next);
        }
        const result = await evaluate(real(u), 'train');
        pool.push({ move, u, result });
      }
      pool.sort((a, b) => b.result.score - a.result.score);
      const top = pool.find((p) => !p.result.vetoes.length) ?? pool[0];
      let reason = '', newHeld = null;
      if (top.result.vetoes.length) reason = `veto: ${top.result.vetoes[0]}`;
      else if (top.result.score < train.score + minGain) reason = 'no gain on training views';
      else {
        newHeld = await evaluate(real(top.u), 'held');
        if (newHeld.vetoes.length && !held.vetoes.length) reason = `veto on held-out view: ${newHeld.vetoes[0]}`;
        else if (newHeld.score < held.score - maxHeldDrop) reason = 'held-out views got worse';
        else if (top.result.score - newHeld.score > Math.max(maxGap, train.score - held.score)) reason = 'overfitting the training views';
      }
      const tried = { proposedTrain: round(top.result.score), proposedHeld: round(newHeld?.score ?? null) };
      if (reason) {
        memory.rejected++;
        for (const k of keys) { memory.step[k] = Math.max(0.01, memory.step[k] * 0.7); memory.drift[k] = 0; }
      } else {
        memory.accepted++;
        for (const k of keys) {
          let d = top.u[k] - best[k];
          if (params[k].wraps) d -= Math.round(d);
          memory.drift[k] = 0.5 * memory.drift[k] + 0.3 * d;
          memory.step[k] = Math.min(0.35, 0.7 * memory.step[k] + 0.6 * Math.abs(d));
          memory.step[k] = Math.max(0.01, memory.step[k]);
        }
        best = top.u; train = top.result; held = newHeld;
      }
      await write({ group: name, decision: reason ? 'rolled back' : 'kept', reason, ...tried });
    }
  }

  async function refine(g, scale) {
    for (const child of g.children ?? []) if (!stopped) await refine(child, scale);
    const keys = leaves(g);
    if (!stopped && (g.params || (g.children ?? []).length > 1)) await search(g.name, keys, g.children ? scale * 0.5 : scale);
  }
  for (let p = 0; p < passes && !stopped; p++) {
    // Reopen the search at each pass, or a few bad rounds would leave every step too small to escape.
    if (p) for (const k of names) memory.step[k] = Math.max(memory.step[k], 0.12);
    await refine(group, 1 / (p + 1) ** 0.5);
  }

  return { first, values: real(best), train, held, ledger, memory };
}
