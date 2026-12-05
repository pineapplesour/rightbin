import { itemProbs, buildStates, decide, update, binDist, topItems, ruleFor, optionsOf } from './engine.js';
import { loadModel, embedImage } from './model.js';

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const pct = (x, d = 0) => (100 * x).toFixed(d) + '%';
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set: (k, v) => localStorage.setItem(k, JSON.stringify(v)),
};
const f32 = (b64) => { const s = atob(b64); const u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); };
const b64 = (fa) => { const u = new Uint8Array(fa.buffer, fa.byteOffset, fa.byteLength); let s = ''; for (let i = 0; i < u.length; i++) s += String.fromCharCode(u[i]); return btoa(s); };

const S = {
  items: null, byId: {}, questions: {}, packs: {}, pack: null, head: null, evalData: null, samples: [],
  memory: [], session: null, audit: null, audits: [], modelReady: false,
};

function toast(msg) {
  const t = $('#toast'); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.h); toast.h = setTimeout(() => (t.hidden = true), 2600);
}

async function j(url) { const r = await fetch(url); if (!r.ok) throw new Error(url); return r.json(); }

async function boot() {
  const [items, sf, seoul, head, evalData, samples] = await Promise.all([
    j('data/items.json'), j('packs/sf.json'), j('packs/seoul.json'), j('data/head.json'), j('data/eval.json').catch(() => null), j('samples/samples.json').catch(() => []),
  ]);
  S.items = items; S.questions = items.questions;
  items.items.forEach((it) => (S.byId[it.id] = it));
  S.packs = { sf, seoul, ...store.get('rb_custom_packs', {}) };
  for (const id of Object.keys(S.packs)) if (!$(`#city option[value="${id}"]`)) $('#city').insertAdjacentHTML('beforeend', `<option value="${esc(id)}">${esc(S.packs[id].name)}</option>`);
  S.head = { ...head, W: f32(head.W), b: f32(head.b) };
  S.evalData = evalData; S.samples = samples;
  S.memory = store.get('rb_memory', []).map((m) => ({ item: m.item, emb: f32(m.emb) }));
  S.audit = store.get('rb_audit_current', null);
  S.audits = store.get('rb_audits', []);
  const params = new URLSearchParams(location.search);
  setCity(params.get('city') || store.get('rb_city', 'sf'));
  bindUI();
  renderSamples();
  route();
  window.addEventListener('hashchange', route);
  if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
  warmModel();
}

function warmModel() {
  const st = $('#model-status');
  st.innerHTML = `Loading the on-device model (89 MB, once)... <div class="progress"><i id="mp"></i></div>`;
  loadModel((f) => { const b = $('#mp'); if (b) b.style.width = pct(f); })
    .then(() => { S.modelReady = true; st.innerHTML = `<span class="chip ok">Model ready</span> runs in your browser, offline after this visit`; })
    .catch((e) => { st.textContent = 'Could not load the model: ' + e.message; });
}

function setCity(id) {
  if (!S.packs[id]) id = 'sf';
  S.pack = S.packs[id];
  $('#city').value = id;
  store.set('rb_city', id);
  $('#hero-city').textContent = S.pack.name.replace(/ \(.*\)/, '');
  if (S.session) runDecision();
  renderRules(); renderAudit();
}

function route() {
  const tab = (location.hash || '#scan').slice(1).split('?')[0] || 'scan';
  document.querySelectorAll('.tab').forEach((t) => (t.hidden = t.id !== 'tab-' + tab));
  if (!document.getElementById('tab-' + tab)) { $('#tab-scan').hidden = false; }
  document.querySelectorAll('.tabs a').forEach((a) => a.setAttribute('aria-selected', String(a.dataset.tab === tab)));
  if (tab === 'about') renderAbout();
  if (tab === 'audit') renderAudit();
  if (tab === 'scan') renderAuditBanner();
}

// ---------- input: camera, upload, samples ----------
let stream = null;
function bindUI() {
  $('#city').addEventListener('change', (e) => { setCity(e.target.value); toast(`Rules switched to ${S.pack.name}`); });
  $('#btn-camera').addEventListener('click', openCamera);
  $('#btn-shoot').addEventListener('click', shoot);
  $('#file').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) fromFile(f); e.target.value = ''; });
  $('#rules-q').addEventListener('input', renderRules);
  $('#btn-pack-dl').addEventListener('click', () => download(`${S.pack.id}.json`, JSON.stringify(S.pack, null, 1), 'application/json'));
  $('#pack-file').addEventListener('change', loadPackFile);
  $('#sheet-close').addEventListener('click', closeSheet);
  $('#sheet').addEventListener('click', (e) => { if (e.target.id === 'sheet') closeSheet(); });
  $('#sheet-q').addEventListener('input', () => renderSheet());
}

async function openCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 1280 } }, audio: false });
    const v = $('#video'); v.srcObject = stream; v.hidden = false; v.play().catch(() => {});
    $('#still').hidden = true; $('#viewer-empty').hidden = true;
    $('#btn-camera').hidden = true; $('#btn-shoot').hidden = false;
  } catch (e) { toast('Camera not available. Upload a photo or try a sample.'); }
}

async function shoot() {
  const v = $('#video');
  if (!v.videoWidth) { toast('Camera is starting, try again in a second.'); return; }
  await classify(v, v.videoWidth, v.videoHeight, 'camera');
}

function fromFile(file) {
  const url = URL.createObjectURL(file);
  showStill(url, 'upload');
}

function showStill(url, via, label) {
  const img = $('#still');
  img.onload = () => classify(img, img.naturalWidth, img.naturalHeight, via, label);
  img.src = url; img.hidden = false;
  $('#video').hidden = true; $('#viewer-empty').hidden = true;
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; $('#btn-camera').hidden = false; $('#btn-shoot').hidden = true; }
}

function renderSamples() {
  $('#samples').innerHTML = S.samples.map((s, i) => `<button data-i="${i}" title="${esc(s.label)}"><img src="samples/${esc(s.file)}" alt="${esc(s.label)}" loading="lazy"></button>`).join('');
  $('#samples').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    const s = S.samples[+b.dataset.i];
    showStill('samples/' + s.file, 'sample', s.label);
  }));
}

// ---------- decision ----------
async function classify(src, w, h, via, label) {
  $('#placeholder').hidden = true;
  const ans = $('#answer'); ans.hidden = false;
  ans.innerHTML = `<p><span class="spinner"></span>${S.modelReady ? 'Looking at it...' : 'Loading the model the first time, then looking...'}</p>`;
  try {
    const r = await embedImage(src, w, h);
    S.session = { emb: r.emb, ms: r.ms, answers: {}, order: [], forced: null, via, label };
    runDecision();
    if (innerWidth < 860) $('#result').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (e) {
    ans.innerHTML = `<p>Something went wrong: ${esc(e.message)}</p>`;
  }
}

function currentStates() {
  const s = S.session;
  let p = itemProbs(s.emb, S.head, S.memory);
  if (s.forced) p = S.head.ids.map((id) => (id === s.forced ? 1 : 0));
  // the head and items.json list items in the same order
  let states = buildStates(S.items.items, S.pack, p);
  const asked = [];
  for (const q of s.order) {
    asked.push(q);
    if (s.answers[q] !== null && s.answers[q] !== undefined) states = update(states, q, s.answers[q], S.questions);
  }
  return { states, asked, p };
}

function runDecision() {
  const { states, asked, p } = currentStates();
  const dec = decide(states, S.pack, S.questions, asked, { tau: 0.8, maxQ: 3, hazardQuestion: S.items.hazard_question } /* chosen on training photos: eval/select_policy.mjs */);
  if (!dec.done) return renderQuestion(dec, states);
  renderAnswer(dec, states, p);
}

function answer(q, a) {
  S.session.order.push(q);
  S.session.answers[q] = a;
  runDecision();
}

function binOf(id) { return S.pack.bins.find((b) => b.id === id) || { id, label: id, color: '#333' }; }

function renderQuestion(dec, states) {
  const q = S.questions[dec.question];
  const opts = optionsOf(q);
  const labels = q.options ? q.options.map((o) => [o.id, o.text]) : [[1, 'Yes'], [0, 'No']];
  const n = S.session.order.length + 1;
  const tops = topItems(states, 3).map((t) => `${esc(S.byId[t.item].name)} ${pct(t.p)}`).join(' · ');
  $('#answer').innerHTML = `
    <div class="qcard">
      <span class="chip blue">Question ${n} · the photo alone is ${pct(dec.conf)} sure</span>
      <h2 style="margin-top:10px">${esc(q.text)}</h2>
      ${S.pack.lang === 'ko' ? `<div class="ko">${esc(q.ko)}</div>` : ''}
      <div class="opts">
        ${labels.map(([v, t]) => `<button class="btn secondary" data-v="${esc(v)}">${esc(t)}</button>`).join('')}
        <button class="btn ghost full" data-v="__skip">Not sure</button>
      </div>
      <p class="src" style="margin-top:12px">${dec.reason === 'hazard' ? `Safety check: there is a ${pct(dec.hazard)} chance this is a battery or electronics, which start fires in collection trucks.` : dec.reason === 'condition' ? `It looks like a ${esc(S.byId[topItems(states, 1)[0].item].name.toLowerCase())}, and in ${esc(S.pack.name.replace(/ \(.*\)/, ''))} its bin depends on this.` : `Why this question: the answer is expected to raise confidence in the right bin from ${pct(dec.conf)} to ${pct(dec.conf + dec.gain)}.`} Current best guesses: ${tops}.</p>
    </div>`;
  $('#answer').querySelectorAll('.opts button').forEach((b) => b.addEventListener('click', () => {
    const v = b.dataset.v;
    answer(dec.question, v === '__skip' ? null : (q.options ? v : Number(v)));
  }));
  void opts;
}

function renderAnswer(dec, states, p) {
  const bin = binOf(dec.bin);
  const fallback = dec.reason === 'fallback';
  const tops = topItems(states, 3);
  const best = S.session.forced || tops[0].item;
  const it = S.byId[best];
  const condQ = S.pack.rules[best]?.cond;
  const condAns = S.session.answers[condQ];
  let rule = ruleFor(S.pack, best, condAns === 1 ? true : condAns === 0 ? false : undefined);
  let otherBranch = null;
  if (rule && rule.cond && rule.bin === null) {
    // condition not asked: show the branch that matches the decided bin, and mention the other one
    const r = S.pack.rules[best];
    const [mine, other] = r.yes.bin === dec.bin ? [r.yes, r.no] : [r.no, r.yes];
    rule = { ...r, ...mine };
    if (other.bin !== mine.bin) otherBranch = { bin: other.bin, prep: other.prep, yes: r.yes === other };
  }
  const ruleMatches = rule && rule.bin === dec.bin;
  const src = S.pack.sources[rule?.src];
  const dist = Object.entries(dec.dist).sort((a, b) => b[1] - a[1]).slice(0, 5);
  const steps = S.session.order.map((q) => {
    const a = S.session.answers[q];
    const qq = S.questions[q];
    const at = a === null ? 'Not sure' : qq.options ? qq.options.find((o) => o.id === a).text : a ? 'Yes' : 'No';
    return `<li>${esc(qq.text)} <b>${esc(at)}</b></li>`;
  }).join('');
  const auditOn = !!S.audit;
  $('#answer').innerHTML = `
    <div class="binhero" style="background:${bin.color}">
      <div class="k">${fallback ? 'Not sure, so to keep recycling clean' : 'Put it in the'}</div>
      <div class="v">${esc(bin.label)}${bin.ko ? ` <span style="opacity:.8">${esc(bin.ko)}</span>` : ''}</div>
      <div class="s">${[bin.sub, S.pack.name].filter(Boolean).map(esc).join(' · ')}</div>
    </div>
    ${fallback ? `
      <p class="item-line">Rightbin is only ${pct(dec.conf)} sure about the bin.</p>
      <p class="muted">${esc(S.pack.fallback.text)} Best guess was ${esc(binOf(dec.guess).label)} (${esc(it.name)}). If you know what it is, tell us below.</p>`
    : `
      <p class="item-line">${esc(it.name)}${S.pack.lang === 'ko' ? ` <span class="muted">${esc(it.ko)}</span>` : ''}</p>
      <p class="muted">${S.session.forced ? 'You told us what it is.' : `${pct(dec.conf)} sure about the bin` + (S.session.order.length ? ` after ${S.session.order.length} question${S.session.order.length > 1 ? 's' : ''}` : ' from the photo alone')}.</p>
      ${ruleMatches ? `<div class="prep">${esc(rule.prep)}${rule.prep_ko ? `<div class="ko">${esc(rule.prep_ko)}</div>` : ''}</div>
      ${otherBranch ? `<p class="muted">But if ${esc(otherBranch.yes ? S.questions[condQ].if : S.questions[condQ].ifnot)}: <b>${esc(binOf(otherBranch.bin).label)}</b>. ${esc(otherBranch.prep)}</p>` : ''}
      <p class="src">Source: ${src ? `<a href="${esc(src.url)}" target="_blank" rel="noopener">${esc(src.title)}</a>` : '-'}${rule.page ? ` (${esc(rule.page)})` : ''} ${rule.conf === 'inferred' ? `<span class="chip warn" title="${esc(rule.why)}">our reading</span>` : '<span class="chip ok">named in source</span>'}</p>` : ''}`}
    <div class="actions">
      <button class="btn secondary small" id="btn-wrong">${fallback ? 'I know what it is' : 'Wrong item? Correct it'}</button>
      ${auditOn ? `<button class="btn primary small" id="btn-log">Log to audit: found in ${esc(binOf(S.audit.bin).label)}</button>` : ''}
      <button class="btn ghost small" id="btn-other-city">See it in ${esc(otherCity().name.replace(/ \(.*\)/, ''))}</button>
    </div>
    <details class="why"><summary>How it decided</summary>
      <p class="src" style="margin-top:8px">Bin probability</p>
      ${dist.map(([b, v]) => `<div class="bar"><span>${esc(binOf(b).label)}</span><span class="t"><i style="width:${pct(v)};background:${binOf(b).color}"></i></span><span class="n">${pct(v)}</span></div>`).join('')}
      <p class="src" style="margin-top:8px">Most likely items</p>
      ${tops.map((t) => `<div class="bar"><span>${esc(S.byId[t.item].name)}</span><span class="t"><i style="width:${pct(t.p)};background:var(--g500)"></i></span><span class="n">${pct(t.p)}</span></div>`).join('')}
      ${steps ? `<p class="src" style="margin-top:8px">Your answers</p><ul class="steps">${steps}</ul>` : ''}
      <p class="src">Model time ${S.session.ms.toFixed(0)} ms on this device · ${S.memory.length} saved correction${S.memory.length === 1 ? '' : 's'} on this device${S.session.label ? ` · sample: ${esc(S.session.label)}` : ''}</p>
    </details>`;
  $('#btn-wrong').addEventListener('click', () => openSheet((id) => correct(id)));
  $('#btn-other-city').addEventListener('click', () => { setCity(otherCity().id); toast(`Same photo, ${S.pack.name} rules`); });
  if (auditOn) $('#btn-log').addEventListener('click', () => {
    // an audit needs the true item: if the app was unsure, the auditor names it
    if (fallback) return openSheet((id) => { closeSheet(); logItem(id, 'scan+hand'); }, 'What is it? (for the audit log)');
    logAudit({ item: best, bin: dec.bin, via: 'scan' });
  });
  void p;
}

function otherCity() { const ids = Object.keys(S.packs); return S.packs[ids[(ids.indexOf(S.pack.id) + 1) % ids.length]]; }

function correct(id) {
  S.memory.push({ item: id, emb: S.session.emb });
  store.set('rb_memory', S.memory.slice(-200).map((m) => ({ item: m.item, emb: b64(m.emb) })));
  S.session.forced = id;
  // keep only the answer to this item's own condition question, if any
  const cond = S.pack.rules[id]?.cond;
  S.session.order = S.session.order.filter((q) => q === cond);
  closeSheet();
  runDecision();
  toast('Saved on this device. Similar photos will lean towards this item.');
}

// ---------- item picker sheet ----------
let sheetCb = null;
function openSheet(cb, title = 'What is it?') { sheetCb = cb; $('#sheet-title').textContent = title; $('#sheet-q').value = ''; renderSheet(); $('#sheet').hidden = false; $('#sheet-q').focus(); }
function closeSheet() { $('#sheet').hidden = true; }
function renderSheet() {
  const q = $('#sheet-q').value.toLowerCase();
  const list = S.items.items.filter((it) => !q || (it.name + ' ' + it.ko + ' ' + it.prompts.join(' ')).toLowerCase().includes(q));
  $('#sheet-list').innerHTML = list.map((it) => {
    const r = S.pack.rules[it.id];
    const b = r && !r.cond ? binOf(r.bin) : null;
    return `<button data-id="${it.id}"><span>${esc(it.name)} <span class="muted">${S.pack.lang === 'ko' ? esc(it.ko) : ''}</span></span><span class="chip" style="${b ? `background:${b.color};color:#fff` : ''}">${b ? esc(b.label) : 'depends'}</span></button>`;
  }).join('');
  $('#sheet-list').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => sheetCb && sheetCb(b.dataset.id)));
}

// ---------- audit ----------
function saveAudit() { store.set('rb_audit_current', S.audit); store.set('rb_audits', S.audits); }

function logAudit({ item, bin, via, unsure }) {
  const contaminant = bin !== S.audit.bin;
  S.audit.entries.push({ item, bin, contaminant, via, unsure: !!unsure, t: new Date().toISOString() });
  saveAudit();
  toast(contaminant ? `Logged: ${S.byId[item].name} is a contaminant here (belongs in ${binOf(bin).label})` : `Logged: ${S.byId[item].name} is in the right bin`);
  renderAuditBanner();
}

function logItem(id, via) {
  const r = S.pack.rules[id];
  if (r.cond) {
    const yes = confirm(`${S.questions[r.cond].text}\n\nOK = yes, Cancel = no`);
    logAudit({ item: id, bin: (yes ? r.yes : r.no).bin, via });
  } else logAudit({ item: id, bin: r.bin, via });
}

function auditStats(a) {
  const n = a.entries.length, c = a.entries.filter((e) => e.contaminant).length;
  const by = {}, binOfItem = {};
  a.entries.filter((e) => e.contaminant).forEach((e) => { by[e.item] = (by[e.item] || 0) + 1; binOfItem[e.item] = e.bin; });
  // optional weights (grams): contamination by weight over the items that were weighed, comparable to industry audits
  const w = a.entries.filter((e) => e.g > 0), wt = w.reduce((s, e) => s + e.g, 0), wc = w.filter((e) => e.contaminant).reduce((s, e) => s + e.g, 0);
  return { n, c, rate: n ? c / n : 0, top: Object.entries(by).sort((x, y) => y[1] - x[1]), binOfItem, wn: w.length, wt, wrate: wt ? wc / wt : null };
}

function renderAuditBanner() {
  const el = $('#audit-banner');
  if (!S.audit) { el.hidden = true; return; }
  const st = auditStats(S.audit);
  el.hidden = false;
  el.innerHTML = `<span>Auditing <b>${esc(S.audit.name)}</b> (${esc(binOf(S.audit.bin).label)}): ${st.n} items, ${pct(st.rate)} contamination</span><a class="btn small secondary" href="#audit">Open audit</a>`;
}

function renderAudit() {
  if (!S.pack) return;
  renderAuditBanner();
  const cur = $('#audit-current');
  if (!S.audit) {
    const bins = S.pack.bins.filter((b) => b.contaminant_if_wrong);
    cur.innerHTML = `
      <h2>Start an audit</h2>
      <p class="muted">Pick one bin, take out a sample (for example 50 items), and check each one here. Repeat after you change signage or training, and compare.</p>
      <div class="field"><label for="a-name">Where</label><input id="a-name" class="input" placeholder="e.g. Dorm B, 3rd floor kitchen"></div>
      <div class="field"><label for="a-bin">Which bin are you checking?</label><select id="a-bin">${bins.map((b) => `<option value="${b.id}">${esc(b.label)}${b.ko ? ' · ' + esc(b.ko) : ''}</option>`).join('')}</select></div>
      <button class="btn primary" id="a-start" style="width:100%">Start audit</button>`;
    $('#a-start').addEventListener('click', () => {
      S.audit = { id: Date.now().toString(36), name: $('#a-name').value.trim() || 'Untitled bin', pack: S.pack.id, bin: $('#a-bin').value, started: new Date().toISOString(), entries: [] };
      saveAudit(); renderAudit(); toast('Audit started. Check items on the scan screen or add them by hand.');
    });
  } else {
    const a = S.audit;
    if (a.pack !== S.pack.id) setCity(a.pack);
    const st = auditStats(a);
    cur.innerHTML = `
      <div class="row between"><h2>${esc(a.name)}</h2><span class="chip" style="background:${binOf(a.bin).color};color:#fff">${esc(binOf(a.bin).label)}</span></div>
      <div class="kpi"><div><div class="n">${st.n}</div><div class="l">items checked</div></div><div><div class="n">${st.c}</div><div class="l">in the wrong bin</div></div><div><div class="n">${pct(st.rate)}</div><div class="l">contamination</div></div></div>
      <p class="note">${st.wrate !== null ? `By weight: <b>${pct(st.wrate)}</b> contamination over ${Math.round(st.wt)} g weighed (${st.wn} of ${st.n} items).` : 'Optional: type weights in grams in the log to also get contamination by weight, the unit most hauler audits use.'}</p>
      <div class="row gap wrap-row"><a class="btn primary small" href="#scan">Check next item with camera</a><button class="btn secondary small" id="a-add">Add by hand</button><button class="btn ghost small" id="a-finish">Finish audit</button></div>
      <h3 class="mini">Top contaminants</h3>
      <div class="list">${st.top.length ? st.top.slice(0, 5).map(([id, k]) => { const b = binOf(st.binOfItem[id]); return `<div class="li"><div class="dot" style="background:${b.color}">${k}</div><div class="t"><b>${esc(S.byId[id].name)}</b><span>belongs in ${esc(b.label)}</span></div></div>`; }).join('') : '<p class="muted">None yet.</p>'}</div>
      <h3 class="mini">Log</h3>
      <div class="list">${a.entries.slice().reverse().slice(0, 30).map((e, i) => `<div class="li"><div class="dot" style="background:${e.contaminant ? 'var(--red)' : 'var(--green)'}">${e.contaminant ? '✕' : '✓'}</div><div class="t"><b>${esc(S.byId[e.item].name)}</b><span>${e.contaminant ? 'belongs in ' + esc(binOf(e.bin).label) : 'right bin'} · ${e.via}${e.unsure ? ' · app was unsure' : ''}</span></div><label class="wt"><input type="number" min="0" step="1" inputmode="decimal" placeholder="" value="${e.g > 0 ? e.g : ''}" data-wt="${a.entries.length - 1 - i}" aria-label="Weight in grams"><span>g</span></label><button class="icon-btn" data-del="${a.entries.length - 1 - i}" aria-label="Remove">✕</button></div>`).join('')}</div>`;
    $('#a-add').addEventListener('click', () => openSheet((id) => { closeSheet(); logItem(id, 'hand'); renderAudit(); }, 'Add an item you found'));
    $('#a-finish').addEventListener('click', () => {
      if (!a.entries.length) { S.audit = null; saveAudit(); renderAudit(); return; }
      a.finished = new Date().toISOString(); S.audits.push(a); S.audit = null; saveAudit(); renderAudit(); toast('Audit saved');
    });
    cur.querySelectorAll('[data-wt]').forEach((inp) => inp.addEventListener('change', () => { const v = parseFloat(inp.value); a.entries[+inp.dataset.wt].g = v > 0 ? v : undefined; saveAudit(); renderAudit(); }));
    cur.querySelectorAll('[data-del]').forEach((b) => b.addEventListener('click', () => { a.entries.splice(+b.dataset.del, 1); saveAudit(); renderAudit(); }));
  }
  renderHistory();
}

function renderHistory() {
  const h = $('#audit-history');
  const list = S.audits.filter((a) => a.pack === S.pack.id);
  if (!list.length) { h.innerHTML = `<h2>Results over time</h2><p class="muted">Finished audits for ${esc(S.pack.name)} appear here, with the change in contamination between audits of the same bin.</p>`; return; }
  const rows = list.map((a, i) => {
    const st = auditStats(a);
    const prev = list.slice(0, i).reverse().find((x) => x.name === a.name && x.bin === a.bin);
    const d = prev ? st.rate - auditStats(prev).rate : null;
    return `<tr><td>${esc(a.started.slice(0, 10))}</td><td>${esc(a.name)}<br><span class="muted">${esc(binOf(a.bin).label)}</span></td><td>${st.n}</td><td><b>${pct(st.rate)}</b>${st.wrate !== null ? `<br><span class="muted">${pct(st.wrate)} by wt</span>` : ''}</td><td>${d === null ? '-' : `<span class="${d <= 0 ? 'delta-good' : 'delta-bad'}">${d <= 0 ? '' : '+'}${(100 * d).toFixed(0)} pts</span>`}</td><td><button class="btn ghost small" data-sign="${S.audits.indexOf(a)}">Make sign</button></td></tr>`;
  }).join('');
  h.innerHTML = `<div class="row between"><h2>Results over time</h2><button class="btn secondary small" id="a-csv">Export CSV</button></div>
    <table class="hist"><thead><tr><th>Date</th><th>Bin</th><th>Items</th><th>Contam.</th><th>Change</th><th></th></tr></thead><tbody>${rows}</tbody></table>
    <p class="note">Contamination = share of checked items that belong in a different bin, under the selected city's rules. "By wt" uses the items you weighed.</p>`;
  $('#a-csv').addEventListener('click', exportCsv);
  h.querySelectorAll('[data-sign]').forEach((b) => b.addEventListener('click', () => makeSign(S.audits[+b.dataset.sign])));
}

function exportCsv() {
  const lines = [['audit_id', 'place', 'city', 'audited_bin', 'started', 'item', 'item_name', 'belongs_in', 'contaminant', 'weight_g', 'via', 'app_unsure', 'logged_at']];
  for (const a of S.audits) for (const e of a.entries) lines.push([a.id, a.name, a.pack, a.bin, a.started, e.item, S.byId[e.item].name, e.bin, e.contaminant, e.g > 0 ? e.g : '', e.via, e.unsure, e.t]);
  download('rightbin-audits.csv', lines.map((r) => r.map((x) => `"${String(x).replace(/"/g, '""')}"`).join(',')).join('\n'), 'text/csv');
}

function makeSign(a) {
  const pack = S.packs[a.pack], st = auditStats(a), b = pack.bins.find((x) => x.id === a.bin);
  const top = st.top.slice(0, 3).map(([id]) => {
    const it = S.byId[id], r = pack.rules[id], bin = st.binOfItem[id];
    const rb = r.cond ? (r.yes.bin === bin ? r.yes : r.no) : r;
    return { it, r: rb, tb: pack.bins.find((x) => x.id === bin) };
  });
  const html = `<div class="sign"><span class="sign-b" style="background:${b.color}">${esc(b.label)}${b.ko ? ' · ' + esc(b.ko) : ''}</span><h1>Please keep these out</h1><p class="sign-t">The most common wrong items found in this bin (${st.n} items checked, ${pct(st.rate)} in the wrong bin).</p>
    ${top.map(({ it, r, tb }) => `<div class="sign-r"><div class="sign-x">✕</div><div><div class="sign-n">${esc(it.name)}${pack.lang === 'ko' ? ' · ' + esc(it.ko) : ''}</div><div class="sign-t">goes in <span class="sign-go" style="background:${tb.color}">${esc(tb.label)}${tb.ko ? ' · ' + esc(tb.ko) : ''}</span> ${esc(r.prep)}</div></div></div>`).join('')}
    <small>Made with Rightbin from an audit on ${esc(a.started.slice(0, 10))}. Rules: ${esc(pack.hauler)}.</small></div>`;
  let v = document.getElementById('signview');
  if (!v) { v = document.createElement('div'); v.id = 'signview'; document.body.appendChild(v); }
  v.innerHTML = `<div class="signbar"><button class="btn primary small" id="sign-print">Print</button><button class="btn ghost small" id="sign-close">Close</button></div>${html}`;
  v.hidden = false;
  $('#sign-print').addEventListener('click', () => print());
  $('#sign-close').addEventListener('click', () => (v.hidden = true));
}

// ---------- rules ----------
function renderRules() {
  if (!S.pack) return;
  const p = S.pack;
  $('#rules-title').textContent = `${p.name} rules`;
  const n = Object.keys(p.rules).length, inf = Object.values(p.rules).filter((r) => r.conf === 'inferred').length, cond = Object.values(p.rules).filter((r) => r.cond).length;
  $('#rules-lead').textContent = `${n} items mapped to ${p.bins.length} bins. ${n - inf} rules are named in the cited source, ${inf} are our reading of a general rule, and ${cond} depend on a question the camera cannot answer. Checked ${p.checked}.`;
  $('#bins-legend').innerHTML = p.bins.map((b) => `<span style="background:${b.color}">${esc(b.label)}${b.ko ? ' · ' + esc(b.ko) : ''}</span>`).join('');
  const q = ($('#rules-q').value || '').toLowerCase();
  const rows = S.items.items.filter((it) => !q || (it.name + ' ' + it.ko + ' ' + it.prompts.join(' ')).toLowerCase().includes(q)).map((it) => {
    const r = p.rules[it.id];
    if (!r) return '';
    const variants = r.cond ? [[`If ${S.questions[r.cond].if || S.questions[r.cond].text}`, r.yes], [`If ${S.questions[r.cond].ifnot || 'not'}`, r.no]] : [[null, r]];
    return variants.map(([lab, v]) => { const b = binOf(v.bin); return `<div class="li"><div class="dot" style="background:${b.color}"></div><div class="t"><b>${esc(it.name)}${p.lang === 'ko' ? ` <span class="muted">${esc(it.ko)}</span>` : ''}</b><span>${lab ? esc(lab) + ': ' : ''}${esc(b.label)}. ${esc(v.prep)}</span></div>${r.conf === 'inferred' ? `<span class="chip warn" title="${esc(r.why)}">our reading</span>` : ''}</div>`; }).join('');
  }).join('');
  $('#rules-list').innerHTML = rows || '<p class="muted">No match.</p>';
  $('#rules-sources').innerHTML = 'Sources: ' + Object.values(p.sources).map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title)}</a>`).join(' · ');
}

async function loadPackFile(e) {
  const f = e.target.files[0]; e.target.value = '';
  if (!f) return;
  try {
    const p = JSON.parse(await f.text());
    const missing = S.items.items.filter((it) => !p.rules?.[it.id]).map((it) => it.id);
    const bad = Object.entries(p.rules || {}).filter(([, r]) => { const bins = r.cond ? [r.yes?.bin, r.no?.bin] : [r.bin]; return bins.some((b) => !p.bins?.find((x) => x.id === b)); }).map(([k]) => k);
    if (!p.id || !p.bins || !p.fallback || bad.length) throw new Error(bad.length ? `rules point to unknown bins: ${bad.join(', ')}` : 'needs id, bins, fallback and rules');
    p.id = 'custom-' + p.id.replace(/^custom-/, '');
    const custom = store.get('rb_custom_packs', {}); custom[p.id] = p; store.set('rb_custom_packs', custom);
    S.packs[p.id] = p;
    if (!$(`#city option[value="${p.id}"]`)) $('#city').insertAdjacentHTML('beforeend', `<option value="${esc(p.id)}">${esc(p.name)}</option>`);
    setCity(p.id);
    $('#pack-load-msg').textContent = `Loaded "${p.name}". ${missing.length ? `${missing.length} items have no rule yet and will not be suggested: ${missing.slice(0, 8).join(', ')}${missing.length > 8 ? '...' : ''}` : 'All 55 items are covered.'}`;
  } catch (err) { $('#pack-load-msg').textContent = 'Could not load: ' + err.message; }
}

// ---------- about ----------
function renderAbout() {
  const e = S.evalData;
  const el = $('#about-numbers');
  if (!e) { el.innerHTML = '<p>Evaluation results not bundled.</p>'; return; }
  const row = (r) => `<tr><td>${esc(r.label)}</td><td>${pct(r.accuracy, 1)}</td><td>${pct(r.contamination, 1)}</td><td>${pct(r.missed_recyclables, 1)}</td><td>${r.questions_per_item.toFixed(2)}</td></tr>`;
  el.innerHTML = `<h2>Measured on photos it never saw</h2>
    <p class="muted">${e.n_test} held-out crops of real litter from ${e.n_test_images} TACO photos (split by photo, never used for training or tuning). A simulated user answers the app's questions truthfully. "Contaminating" = sent to a recycling or compost stream it does not belong in.</p>
    <div class="numbers">${e.headline.map((h) => `<div><div class="n">${esc(h.n)}</div><div class="l">${esc(h.l)}</div></div>`).join('')}</div>
    ${e.tables.map((t) => `<h3 class="mini">${esc(t.title)}</h3><table class="mtable"><thead><tr><th>Method</th><th>Right bin</th><th>Contaminating</th><th>Recyclables missed</th><th>Questions / item</th></tr></thead><tbody>${t.rows.map(row).join('')}</tbody></table>`).join('')}
    <p class="note">${esc(e.note)}</p>`;
  $('#limits').innerHTML = e.limits.map((l) => `<li>${esc(l)}</li>`).join('');
}

function download(name, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

boot().catch((e) => { document.body.insertAdjacentHTML('afterbegin', `<p style="padding:20px">Failed to start: ${esc(e.message)}</p>`); });
