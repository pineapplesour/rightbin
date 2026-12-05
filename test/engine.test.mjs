// node --test test/engine.test.mjs   (also the pack validator: every site/packs/*.json is checked)
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import { buildStates, binDist, decide, update, chooseQuestion, ruleFor } from '../site/js/engine.js';

const J = (p) => JSON.parse(fs.readFileSync(new URL(p, import.meta.url), 'utf8'));
const items = J('../site/data/items.json');
const packs = Object.fromEntries(fs.readdirSync(new URL('../site/packs/', import.meta.url)).filter((f) => f.endsWith('.json')).map((f) => [f.replace('.json', ''), J('../site/packs/' + f)]));
const Q = items.questions;
const onehot = (id) => items.items.map((it) => (it.id === id ? 1 : 0));
const mix = (pairs) => { const p = items.items.map(() => 0); for (const [id, w] of pairs) p[items.items.findIndex((it) => it.id === id)] = w; return p; };

for (const [pid, pack] of Object.entries(packs)) {
  test(`${pid}: every item has a rule pointing at a real bin with a real source`, () => {
    const bins = new Set(pack.bins.map((b) => b.id));
    assert.ok(bins.has(pack.fallback.bin));
    for (const it of items.items) {
      const r = pack.rules[it.id];
      assert.ok(r, `missing rule for ${it.id}`);
      assert.ok(pack.sources[r.src], `unknown source for ${it.id}`);
      for (const b of r.cond ? [r.yes.bin, r.no.bin] : [r.bin]) assert.ok(bins.has(b), `${it.id} -> unknown bin ${b}`);
      if (r.cond) assert.ok(Q[r.cond], `${it.id} condition question missing`);
      if (r.conf === 'inferred') assert.ok(r.why, `${it.id} inferred without a reason`);
    }
  });
}

test('items: question attributes use valid answers', () => {
  for (const it of items.items) for (const [q, v] of Object.entries(it.q)) {
    assert.ok(Q[q], `${it.id}: unknown question ${q}`);
    if (Q[q].options) assert.ok(Q[q].options.some((o) => o.id === v), `${it.id}: bad option ${v}`);
    else assert.ok(v === 0 || v === 1, `${it.id}: ${q} must be 0/1`);
  }
});

test('certain item answers directly', () => {
  const st = buildStates(items.items, packs.sf, onehot('drink_can'));
  const d = decide(st, packs.sf, Q, [], { tau: 0.8 });
  assert.equal(d.done, true); assert.equal(d.bin, 'recycle');
});

test('pizza box in SF asks about grease, then follows the answer', () => {
  let st = buildStates(items.items, packs.sf, onehot('pizza_box'));
  const d = decide(st, packs.sf, Q, [], { tau: 0.8 });
  assert.equal(d.done, false); assert.equal(d.question, 'food');
  st = update(st, 'food', 1, Q);
  assert.equal(decide(st, packs.sf, Q, ['food']).bin, 'compost');
});

test('same eggshells, different cities', () => {
  for (const [pid, want] of [['sf', 'compost'], ['seoul', 'general']]) {
    const st = buildStates(items.items, packs[pid], onehot('eggshell'));
    assert.equal(decide(st, packs[pid], Q, []).bin, want);
  }
});

test('material question separates a can from a bottle', () => {
  const st = buildStates(items.items, packs.seoul, mix([['drink_can', 0.5], ['pet_bottle_clear', 0.5]]));
  const c = chooseQuestion(st, Q, []);
  assert.ok(c.q); assert.ok(c.expected > 0.9); // < 1 because a person can answer wrongly (ANSWER_ERR)
});

test('battery possibility triggers the safety question first', () => {
  const st = buildStates(items.items, packs.sf, mix([['aerosol_can', 0.9], ['battery', 0.1]]));
  const d = decide(st, packs.sf, Q, [], { tau: 0.8, hazardQuestion: 'power' });
  assert.equal(d.done, false); assert.equal(d.question, 'power'); assert.equal(d.reason, 'hazard');
  const yes = update(st, 'power', 1, Q);
  assert.equal(decide(yes, packs.sf, Q, ['power'], { hazardQuestion: 'power' }).bin, 'dropoff');
});

test('one wrong answer lowers the right item instead of ruling it out', () => {
  let st = buildStates(items.items, packs.sf, onehot('pet_bottle_clear'));
  st = update(st, 'material', 'paper', Q); // wrong answer
  const d = binDist(st);
  assert.ok(d.recycle > 0.99, 'the only candidate item keeps its bin');
  let st2 = buildStates(items.items, packs.sf, mix([['pet_bottle_clear', 0.6], ['paper_cup', 0.4]]));
  st2 = update(st2, 'material', 'paper', Q);
  assert.ok(st2.find((s) => s.item === 'pet_bottle_clear').p > 0, 'bottle still possible after a wrong answer');
});

test('unsure after max questions falls back to the city default', () => {
  const st = buildStates(items.items, packs.seoul, items.items.map(() => 1 / items.items.length));
  const d = decide(st, packs.seoul, Q, ['material', 'film', 'food'], { tau: 0.8, maxQ: 3 });
  assert.equal(d.done, true); assert.equal(d.reason, 'fallback'); assert.equal(d.bin, 'general');
});

test('ruleFor resolves conditional branches', () => {
  assert.equal(ruleFor(packs.seoul, 'pizza_box', true).bin, 'general');
  assert.equal(ruleFor(packs.seoul, 'pizza_box', false).bin, 'paper');
  assert.equal(ruleFor(packs.seoul, 'pizza_box').bin, null);
  const d = binDist(buildStates(items.items, packs.seoul, onehot('pizza_box')));
  assert.equal(d.general, 0.5);
});
