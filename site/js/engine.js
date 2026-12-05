// Rightbin decision engine. Pure functions, no DOM: the browser app and the Node evaluation
// (eval/run_eval.mjs) import this same file, so the reported numbers come from the shipped code.

export function dot(a, b, off = 0) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[off + i];
  return s;
}

export function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((x, y) => x + y, 0);
  return e.map((v) => v / s);
}

// head = {ids, dim, W: Float32Array(K*dim), b: Float32Array(K), scale}
// memory = [{item, emb: Float32Array}] user corrections kept on this device (Tip-Adapter style cache)
export function itemProbs(emb, head, memory = [], opts = {}) {
  const K = head.ids.length, D = head.dim;
  const z = new Array(K);
  for (let k = 0; k < K; k++) z[k] = head.scale * dot(emb, head.W, k * D) + head.b[k];
  if (memory.length) {
    const beta = opts.memBeta ?? 6, gamma = opts.memGamma ?? 12;
    const idx = Object.fromEntries(head.ids.map((id, i) => [id, i]));
    for (const m of memory) {
      const sim = dot(emb, m.emb);
      const k = idx[m.item];
      if (k !== undefined) z[k] += beta * Math.exp(-gamma * (1 - sim));
    }
  }
  return softmax(z);
}

// Resolve the bin for an item (and, for conditional items, an answer) in a city pack.
export function ruleFor(pack, itemId, cond) {
  const r = pack.rules[itemId];
  if (!r) return null;
  if (!r.cond) return r;
  const branch = cond === true ? r.yes : cond === false ? r.no : null;
  return branch ? { ...r, ...branch, condValue: cond } : { ...r, bin: null };
}

// A "state" is an item plus, for conditional items, the answer to its condition question.
export function buildStates(items, pack, pItem) {
  const states = [];
  items.forEach((it, k) => {
    const r = pack.rules[it.id];
    if (!r) return;
    if (r.cond) {
      for (const v of [true, false]) {
        states.push({ item: it.id, k, hazard: !!it.hazard, cond: r.cond, condValue: v, bin: (v ? r.yes : r.no).bin, p: pItem[k] * 0.5, q: { ...it.q, [r.cond]: v ? 1 : 0 } });
      }
    } else {
      states.push({ item: it.id, k, hazard: !!it.hazard, bin: r.bin, p: pItem[k], q: it.q || {} });
    }
  });
  return states;
}

export function binDist(states) {
  const d = {};
  let tot = 0;
  for (const s of states) { d[s.bin] = (d[s.bin] || 0) + s.p; tot += s.p; }
  for (const b in d) d[b] /= tot || 1;
  return d;
}

function best(d) {
  let bb = null, bp = -1;
  for (const b in d) if (d[b] > bp) { bp = d[b]; bb = b; }
  return [bb, bp];
}

// Answer options of a question: binary questions answer 1 / 0, categorical ones list their option ids.
export function optionsOf(question) {
  return question && question.options ? question.options.map((o) => o.id) : [1, 0];
}

// People sometimes answer wrongly. ANSWER_ERR is the assumed chance of a wrong answer, so one wrong answer
// lowers an item's probability instead of ruling it out (chosen on training photos, see eval/select_policy.mjs).
export const ANSWER_ERR = 0.05;

// Likelihood of answer a for state s: 1-err for the item's own answer, err spread over the others; uniform when
// the item does not define the attribute.
function lik(s, q, a, nOpts, err) {
  const v = s.q[q];
  return v === undefined ? 1 / nOpts : v === a ? 1 - err : err / (nOpts - 1);
}

// A question marked "exact" (the battery/plug safety question) is taken at its word: answering yes sends the item
// to the safe stream even if the photo disagreed.
const errFor = (questions, q, err) => (questions[q] && questions[q].exact ? 0 : err);

export function update(states, q, answer, questions = {}, err = ANSWER_ERR) {
  const n = optionsOf(questions[q]).length, e = errFor(questions, q, err);
  return states.map((st) => ({ ...st, p: st.p * lik(st, q, answer, n, e) }));
}

// Pick the question whose answer is expected to make us most sure about the bin.
// questions = {id: {text, options?}}
export function chooseQuestion(states, questions, asked = [], err = ANSWER_ERR) {
  const [, cur] = best(binDist(states));
  const tot = states.reduce((a, s) => a + s.p, 0) || 1;
  let bestQ = null, bestV = cur;
  for (const q of Object.keys(questions)) {
    if (asked.includes(q)) continue;
    const opts = optionsOf(questions[q]);
    let v = 0, informative = 0;
    for (const a of opts) {
      const pa = states.reduce((acc, s) => acc + s.p * lik(s, q, a, opts.length, errFor(questions, q, err)), 0) / tot;
      if (pa < 1e-4) continue;
      if (pa < 1 - 1e-3) informative++;
      v += pa * best(binDist(update(states, q, a, questions, err)))[1];
    }
    if (informative < 2) continue;
    if (v > bestV + 1e-9) { bestV = v; bestQ = q; }
  }
  return { q: bestQ, gain: bestV - cur, expected: bestV };
}

// One decision step. Returns {done:true, bin, conf, ...} or {done:false, question}.
export function decide(states, pack, questions, asked, opts = {}) {
  const tau = opts.tau ?? 0.8, maxQ = opts.maxQ ?? 3, minGain = opts.minGain ?? 0.03;
  const d = binDist(states);
  const [bin, conf] = best(d);
  // Safety first: a battery that might be in the photo is worth one extra question.
  const hq = opts.hazardQuestion, hmin = opts.hazardMin ?? 0.05;
  if (hq && !asked.includes(hq)) {
    const tot = states.reduce((a, s) => a + s.p, 0) || 1;
    const hz = states.reduce((a, s) => a + (s.hazard ? s.p : 0), 0) / tot;
    if (hz >= hmin && hz < 0.999) return { done: false, question: hq, gain: 0, conf, dist: d, reason: "hazard", hazard: hz };
  }
  // If the single most likely item's bin hinges on a fact the camera cannot see (grease), ask that directly.
  if (opts.condFirst && asked.length < maxQ) {
    const agg = {};
    for (const s of states) agg[s.item] = (agg[s.item] || 0) + s.p;
    const tot = Object.values(agg).reduce((a, b) => a + b, 0) || 1;
    const [topItem, topP] = Object.entries(agg).sort((a, b) => b[1] - a[1])[0];
    const c = states.find((s) => s.item === topItem && s.cond);
    if (c && !asked.includes(c.cond) && topP / tot >= (opts.condFirstMin ?? 0.3)) {
      const bins = new Set(states.filter((s) => s.item === topItem).map((s) => s.bin));
      if (bins.size > 1) return { done: false, question: c.cond, gain: 0, conf, dist: d, reason: "condition" };
    }
  }
  if (conf >= tau) return { done: true, bin, conf, dist: d, reason: "confident" };
  if (asked.length < maxQ) {
    const c = chooseQuestion(states, questions, asked, opts.err ?? ANSWER_ERR);
    if (c.q && c.gain >= minGain) return { done: false, question: c.q, gain: c.gain, conf, dist: d };
  }
  return { done: true, bin: pack.fallback.bin, conf, dist: d, reason: "fallback", guess: bin };
}

// Most likely item among states that agree with the chosen bin (for display).
export function topItems(states, n = 3) {
  const agg = {};
  for (const s of states) agg[s.item] = (agg[s.item] || 0) + s.p;
  const tot = Object.values(agg).reduce((a, b) => a + b, 0) || 1;
  return Object.entries(agg).sort((a, b) => b[1] - a[1]).slice(0, n).map(([item, p]) => ({ item, p: p / tot }));
}
