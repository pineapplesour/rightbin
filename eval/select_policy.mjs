// Choose the decision policy on TRAINING photos only (out-of-fold predictions of the shipped head), never on the test set.
// usage: node eval/select_policy.mjs EVAL_DATA_DIR [OUT.json]
// Grid: confidence threshold tau x assumed answer-error rate err x condition-first on/off.
// Objective (higher is better), averaged over both cities and over users with 0%, 10% and 20% wrong answers:
//   right-bin rate - 2 x contamination rate   (an item put into the recycling/compost stream by mistake costs twice
//   as much as an item that misses it, because it can spoil a whole load)
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { scoreSet } from './sim.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const site = path.join(here, '..', 'site');
const [dataDir, outPath] = process.argv.slice(2);
const J = (p) => JSON.parse(fs.readFileSync(p, 'utf8'));
const items = J(path.join(site, 'data', 'items.json'));
const packs = { sf: J(path.join(site, 'packs', 'sf.json')), seoul: J(path.join(site, 'packs', 'seoul.json')) };
const oof = J(path.join(dataDir, 'taco_train_oof.json'));
const buf = Buffer.from(oof.logits, 'base64');
const Z = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4), K = oof.k;
const probsOf = (i) => {
  const z = Z.subarray(i * K, (i + 1) * K); const m = Math.max(...z);
  const e = Array.from(z, (v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
};

const HZ = items.hazard_question;
const rows = [];
for (const tau of [0.7, 0.75, 0.8, 0.85, 0.9]) for (const err of [0, 0.02, 0.05, 0.1, 0.2]) for (const condFirst of [false, true]) {
  const policy = { tau, err, condFirst, maxQ: 3, hazardQuestion: HZ };
  let obj = 0, k = 0; const detail = {};
  for (const [pid, pack] of Object.entries(packs)) for (const noise of [0, 0.1, 0.2]) {
    const r = scoreSet(probsOf, oof.meta, items, pack, policy, { noise });
    obj += r.accuracy - 2 * r.contamination; k++;
    detail[`${pid}_noise${noise}`] = { acc: +r.accuracy.toFixed(4), contam: +r.contamination.toFixed(4), q: +r.questions_per_item.toFixed(2) };
  }
  rows.push({ tau, err, condFirst, objective: obj / k, detail });
}
rows.sort((a, b) => b.objective - a.objective);
console.log(`n_train=${oof.meta.length}  top policies (objective = right bin - 2 x contamination, mean over 2 cities x 3 users)`);
for (const r of rows.slice(0, 10)) console.log(`tau=${r.tau} err=${r.err} condFirst=${r.condFirst}  objective=${r.objective.toFixed(4)}  sf0=${JSON.stringify(r.detail.sf_noise0)} seoul0.2=${JSON.stringify(r.detail['seoul_noise0.2'])}`);
if (outPath) fs.writeFileSync(outPath, JSON.stringify({ n_train: oof.meta.length, objective: 'accuracy - 2*contamination, mean over sf/seoul x noise 0/0.1/0.2', chosen: rows[0], rows }, null, 1));
