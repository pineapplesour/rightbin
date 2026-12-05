// Evaluate the shipped decision engine (site/js/engine.js) on held-out TACO litter crops.
// usage: node eval/run_eval.mjs EVAL_DATA_DIR [OUT.json]
// A simulated user answers the app's questions truthfully from the item's attributes
// ("not sure" when the item does not define that attribute). Optional --noise=0.1 flips answers.
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { itemProbs, buildStates, decide, update, binDist, optionsOf } from '../site/js/engine.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const site = path.join(here, '..', 'site');
const [dataDir, outPath] = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const siteOut = process.argv.includes('--site');
const noise = Number((process.argv.find((a) => a.startsWith('--noise=')) || '--noise=0').split('=')[1]);
const unsure = process.argv.includes('--unsure'); // user who answers "not sure" to every question
const J = (p) => JSON.parse(fs.readFileSync(p, 'utf8'));
const f32 = (b64) => { const b = Buffer.from(b64, 'base64'); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
const loadHead = (p) => { const h = J(p); return { ...h, W: f32(h.W), b: f32(h.b) }; };

const items = J(path.join(site, 'data', 'items.json'));
const heads = { zeroshot: loadHead(path.join(site, 'data', 'head_zeroshot.json')), trained: loadHead(path.join(site, 'data', 'head.json')) };
const packs = { sf: J(path.join(site, 'packs', 'sf.json')), seoul: J(path.join(site, 'packs', 'seoul.json')) };
const test = J(path.join(dataDir, 'taco_test.json'));
const E = f32(test.emb), D = test.dim;
const questions = items.questions;

let seed = 12345;
const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);

function truthFor(pack, itemId, condValue) {
  const r = pack.rules[itemId];
  return r.cond ? (condValue ? r.yes : r.no).bin : r.bin;
}

function runOne(emb, head, pack, truthItem, condValue, policy) {
  const p = itemProbs(emb, head);
  let states = buildStates(items.items, pack, p);
  const it = items.items.find((x) => x.id === truthItem);
  const r = pack.rules[truthItem];
  const truthQ = { ...it.q, ...(r.cond ? { [r.cond]: condValue ? 1 : 0 } : {}) };
  const asked = [];
  if (policy.argmax) {
    const d = binDist(states); const bin = Object.entries(d).sort((a, b) => b[1] - a[1])[0][0];
    return { bin, asked: 0, fallback: false };
  }
  for (;;) {
    const dec = decide(states, pack, questions, asked, policy);
    if (dec.done) return { bin: dec.bin, asked: asked.length, fallback: dec.reason === 'fallback' };
    asked.push(dec.question);
    const v = truthQ[dec.question];
    if (v === undefined || unsure) continue; // user taps "not sure"
    let ans = v;
    if (noise && rand() < noise) { const o = optionsOf(questions[dec.question]).filter((x) => x !== v); ans = o[Math.floor(rand() * o.length)]; }
    states = update(states, dec.question, ans, questions);
  }
}

function evaluate(headName, packId, policy) {
  const head = heads[headName], pack = packs[packId];
  const contamBins = new Set(pack.bins.filter((b) => b.contaminant_if_wrong).map((b) => b.id));
  let n = 0, ok = 0, contam = 0, lost = 0, q = 0, fb = 0, recyclableTruth = 0;
  seed = 12345;
  test.meta.forEach((m, i) => {
    if (!pack.rules[m.item]) return;
    const condValue = rand() < 0.5;
    const truth = truthFor(pack, m.item, condValue);
    const res = runOne(E.subarray(i * D, (i + 1) * D), head, pack, m.item, condValue, policy);
    n++; q += res.asked; fb += res.fallback ? 1 : 0;
    if (res.bin === truth) ok++;
    else if (contamBins.has(res.bin)) contam++;
    if (contamBins.has(truth)) { recyclableTruth++; if (res.bin !== truth) lost++; }
  });
  return { head: headName, pack: packId, policy: policy.name, n, accuracy: ok / n, contamination: contam / n, missed_recyclables: lost / Math.max(recyclableTruth, 1), questions_per_item: q / n, fallback_rate: fb / n };
}

const HZ = items.hazard_question;
const policies = [
  { name: 'argmax (no questions)', argmax: true },
  { name: 'fallback only (tau=0.8, 0 q)', tau: 0.8, maxQ: 0 },
  { name: 'ask (tau=0.7, <=3 q)', tau: 0.7, maxQ: 3, hazardQuestion: HZ },
  { name: 'ask (tau=0.8, <=3 q)', tau: 0.8, maxQ: 3, hazardQuestion: HZ },
  { name: 'ask (tau=0.9, <=3 q)', tau: 0.9, maxQ: 3, hazardQuestion: HZ },
  { name: 'ask+cond (tau=0.8, <=3 q)', tau: 0.8, maxQ: 3, hazardQuestion: HZ, condFirst: true },
];
const rows = [];
for (const h of Object.keys(heads)) for (const p of Object.keys(packs)) for (const pol of policies) rows.push(evaluate(h, p, pol));
const pct = (x) => (100 * x).toFixed(1) + '%';
console.log(`noise=${noise} unsure=${unsure}  n_test=${test.meta.length}`);
console.log('head      pack   policy                     acc     contam  missed  q/item  fallback');
for (const r of rows) console.log(`${r.head.padEnd(9)} ${r.pack.padEnd(6)} ${r.policy.padEnd(26)} ${pct(r.accuracy).padStart(6)}  ${pct(r.contamination).padStart(6)}  ${pct(r.missed_recyclables).padStart(6)}  ${r.questions_per_item.toFixed(2).padStart(5)}  ${pct(r.fallback_rate).padStart(6)}`);
if (outPath) fs.writeFileSync(outPath, JSON.stringify({ noise, unsure, n_test: test.meta.length, rows }, null, 1));

// ---- material-level robustness check on two other photo domains (TrashNet: single items on a white table,
// RealWaste: items on a landfill sorting line). Neither was used for training.
const MAT = {
  trashnet: { cardboard: 'paper', glass: 'glass', metal: 'metal', paper: 'paper', plastic: 'plastic' },
  realwaste: { Cardboard: 'paper', 'Food Organics': 'food', Glass: 'glass', Metal: 'metal', Paper: 'paper', Plastic: 'plastic', 'Textile Trash': 'other', Vegetation: 'food' },
};
const matOf = Object.fromEntries(items.items.map((it) => [it.id, it.q.material]));
const material = {};
for (const ds of ['trashnet', 'realwaste']) {
  const f = path.join(dataDir, ds + '.json');
  if (!fs.existsSync(f)) continue;
  const d = J(f), X = f32(d.emb);
  material[ds] = {};
  for (const h of Object.keys(heads)) {
    let n = 0, ok = 0;
    d.meta.forEach((m, i) => {
      const want = MAT[ds][m.cls];
      if (!want) return;
      const p = itemProbs(X.subarray(i * D, (i + 1) * D), heads[h]);
      const agg = {};
      items.items.forEach((it, k) => (agg[it.q.material] = (agg[it.q.material] || 0) + p[k]));
      const got = Object.entries(agg).sort((a, b) => b[1] - a[1])[0][0];
      n++; if (got === want) ok++;
    });
    material[ds][h] = { n, accuracy: ok / n };
  }
  console.log(ds, 'material accuracy', JSON.stringify(material[ds]));
}
void matOf;

if (siteOut) {
  const tr = J(path.join(dataDir, 'train_report.json'));
  const find = (h, p, pol) => rows.find((r) => r.head === h && r.pack === p && r.policy === pol);
  const A = 'argmax (no questions)', F = 'fallback only (tau=0.8, 0 q)', Q = 'ask+cond (tau=0.8, <=3 q)';
  const lab = (r, l) => ({ ...r, label: l });
  const tables = ['sf', 'seoul'].map((pk) => ({
    title: packs[pk].name,
    rows: [lab(find('zeroshot', pk, A), 'Zero-shot CLIP, top guess'), lab(find('trained', pk, A), 'Shipped head, top guess (no questions)'), lab(find('trained', pk, F), 'Shipped head + when-in-doubt fallback, no questions'), lab(find('trained', pk, Q), 'Rightbin (fine-tuned + questions)')],
  }));
  const s0 = find('trained', 'seoul', A), s1 = find('trained', 'seoul', Q), f0 = find('trained', 'sf', A), f1 = find('trained', 'sf', Q);
  const out = {
    n_test: test.meta.length, n_test_images: tr.n_test_images, n_train: tr.n_train,
    headline: [
      { n: `${pct(f0.contamination)} → ${pct(f1.contamination)}`, l: 'San Francisco: items sent to the wrong recycling/compost stream, top guess vs Rightbin' },
      { n: `${pct(s0.contamination)} → ${pct(s1.contamination)}`, l: 'Seoul (13 bins): same measure' },
      { n: `${s1.questions_per_item.toFixed(1)} / ${f1.questions_per_item.toFixed(1)}`, l: 'Questions per item on average (Seoul / San Francisco)' },
    ],
    tables,
    material, noise: noise,
    note: `Item recognition on the same crops: ${pct(tr.test_item_top1_zeroshot)} top-1 zero-shot, ${pct(tr.test_item_top1_ensemble)} with the shipped head (fine-tuned, blended with zero-shot; 55 items). Litter photos are harder than a hand-held item: crushed, dirty and on the ground. Reproduce with ml/ and eval/run_eval.mjs.`,
    limits: [
      'The question answers come from a simulated user who answers from the item\'s attributes, which is optimistic. With 10% or 20% wrong answers contamination rises to 6-10%; with a user who never answers it stays low (the fallback refuses to guess) but most recyclables are lost. See eval/results.md.',
      'Contamination is measured as a share of items, not of weight.',
      'TACO crops are litter on the ground, not items held up to a phone. We have not yet run a study with people at real bins.',
      'The "when in doubt" fallback keeps recycling clean but sends some recyclables to landfill. The 80% threshold sets that trade-off and can be changed.',
      'Some rules are our reading of a general rule because the source does not name the item. They are marked "our reading" with the reason.',
      'The first visit downloads the 89 MB model; after that it is cached and works offline.',
      'Korean rules come from the national guideline; individual Seoul districts can add their own details (for example collection days).',
    ],
  };
  fs.writeFileSync(path.join(site, 'data', 'eval.json'), JSON.stringify(out, null, 1));
  console.log('wrote site/data/eval.json');
}
