// Simulated user + scoring, shared by eval/run_eval.mjs (test set) and eval/select_policy.mjs (training photos).
import { buildStates, decide, update, binDist, optionsOf, ANSWER_ERR } from '../site/js/engine.js';

export function lcg(seed = 12345) {
  let s = seed;
  return () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
}

export function truthFor(pack, itemId, condValue) {
  const r = pack.rules[itemId];
  return r.cond ? (condValue ? r.yes : r.no).bin : r.bin;
}

// One item: start from the item probabilities, let the engine ask, answer as the simulated user.
// user = { noise: share of wrong answers, unsure: answer "not sure" to everything, rand }
export function simulate(p, items, pack, questions, truthItem, condValue, policy, user) {
  let states = buildStates(items.items, pack, p);
  const it = items.items.find((x) => x.id === truthItem);
  const r = pack.rules[truthItem];
  const truthQ = { ...it.q, ...(r.cond ? { [r.cond]: condValue ? 1 : 0 } : {}) };
  const asked = [];
  if (policy.argmax) {
    const d = binDist(states);
    return { bin: Object.entries(d).sort((a, b) => b[1] - a[1])[0][0], asked: 0, fallback: false };
  }
  for (;;) {
    const dec = decide(states, pack, questions, asked, policy);
    if (dec.done) return { bin: dec.bin, asked: asked.length, fallback: dec.reason === 'fallback' };
    asked.push(dec.question);
    const v = truthQ[dec.question];
    if (v === undefined || user.unsure) continue; // user taps "not sure"
    let ans = v;
    if (user.noise && user.rand() < user.noise) {
      const o = optionsOf(questions[dec.question]).filter((x) => x !== v);
      ans = o[Math.floor(user.rand() * o.length)];
    }
    states = update(states, dec.question, ans, questions, policy.err ?? ANSWER_ERR);
  }
}

// Score a whole set. probsOf(i) returns item probabilities for crop i; meta[i].item is the true item.
export function scoreSet(probsOf, meta, items, pack, policy, { noise = 0, unsure = false, seed = 12345 } = {}) {
  const contamBins = new Set(pack.bins.filter((b) => b.contaminant_if_wrong).map((b) => b.id));
  const rand = lcg(seed);
  const user = { noise, unsure, rand };
  let n = 0, ok = 0, contam = 0, lost = 0, q = 0, fb = 0, recyclableTruth = 0;
  meta.forEach((m, i) => {
    if (!pack.rules[m.item]) return;
    const condValue = rand() < 0.5;
    const truth = truthFor(pack, m.item, condValue);
    const res = simulate(probsOf(i), items, pack, items.questions, m.item, condValue, policy, user);
    n++; q += res.asked; fb += res.fallback ? 1 : 0;
    if (res.bin === truth) ok++;
    else if (contamBins.has(res.bin)) contam++;
    if (contamBins.has(truth)) { recyclableTruth++; if (res.bin !== truth) lost++; }
  });
  return { n, accuracy: ok / n, contamination: contam / n, missed_recyclables: lost / Math.max(recyclableTruth, 1), questions_per_item: q / n, fallback_rate: fb / n };
}
