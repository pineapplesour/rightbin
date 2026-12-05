// On-device CLIP image encoder (int8 ONNX, ~89 MB, downloaded once and kept in Cache Storage).
// Nothing about the photo ever leaves the device: preprocessing, the model and the decision all run here.
import * as ort from '../vendor/ort/ort.wasm.min.mjs';

const MEAN = [0.48145466, 0.4578275, 0.40821073];
const STD = [0.26862954, 0.26130258, 0.27577711];
const CACHE = 'rightbin-model-v1';
let session = null;

ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

async function fetchCached(url, onBytes) {
  const cache = 'caches' in self ? await caches.open(CACHE) : null;
  const hit = cache && (await cache.match(url));
  if (hit) { const b = await hit.arrayBuffer(); onBytes(b.byteLength); return b; }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); n += value.length; onBytes(value.length);
  }
  const buf = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  if (cache) await cache.put(url, new Response(buf.slice().buffer));
  return buf.buffer;
}

export async function loadModel(onProgress = () => {}) {
  if (session) return session;
  const base = new URL('../model/', import.meta.url);
  const man = await (await fetch(new URL('manifest.json', base))).json();
  let got = 0;
  const tick = (b) => { got += b; onProgress(Math.min(1, got / man.bytes)); };
  let bytes;
  try {
    const parts = [];
    for (const p of man.parts) parts.push(new Uint8Array(await fetchCached(new URL(p, base).href, tick)));
    bytes = new Uint8Array(man.bytes);
    let o = 0;
    for (const p of parts) { bytes.set(p, o); o += p.length; }
  } catch (e) {
    console.warn('local model parts unavailable, using Hugging Face copy', e);
    got = 0;
    bytes = new Uint8Array(await fetchCached(man.fallback, tick));
  }
  session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  return session;
}

// Exact area-average weights: output pixel i averages input span [i*r, (i+1)*r). Same as ml/common.py.
function areaWeights(nIn, nOut = 224) {
  const r = nIn / nOut, rows = [];
  for (let i = 0; i < nOut; i++) {
    const a = i * r, b = (i + 1) * r, w = [];
    for (let j = Math.floor(a); j < Math.min(Math.ceil(b), nIn); j++) w.push([j, (Math.min(b, j + 1) - Math.max(a, j)) / r]);
    rows.push(w);
  }
  return rows;
}

// Centre square crop, area-average to 224x224, CLIP normalisation, NCHW float32.
export function toTensor(source, sw, sh) {
  const s = Math.min(sw, sh);
  const n = s > 1344 ? 896 : Math.round(s);
  const c = document.createElement('canvas');
  c.width = c.height = n;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = 'high';
  g.drawImage(source, Math.floor((sw - s) / 2), Math.floor((sh - s) / 2), s, s, 0, 0, n, n);
  const px = g.getImageData(0, 0, n, n).data;
  const W = areaWeights(n);
  // horizontal pass: n rows x 224 cols x 3
  const tmp = new Float64Array(n * 224 * 3);
  for (let y = 0; y < n; y++) for (let x = 0; x < 224; x++) {
    let r = 0, gg = 0, b = 0;
    for (const [j, w] of W[x]) { const o = (y * n + j) * 4; r += w * px[o]; gg += w * px[o + 1]; b += w * px[o + 2]; }
    const t = (y * 224 + x) * 3; tmp[t] = r; tmp[t + 1] = gg; tmp[t + 2] = b;
  }
  const out = new Float32Array(3 * 224 * 224);
  for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) {
    let r = 0, gg = 0, b = 0;
    for (const [j, w] of W[y]) { const t = (j * 224 + x) * 3; r += w * tmp[t]; gg += w * tmp[t + 1]; b += w * tmp[t + 2]; }
    const i = y * 224 + x;
    out[i] = (r / 255 - MEAN[0]) / STD[0];
    out[50176 + i] = (gg / 255 - MEAN[1]) / STD[1];
    out[100352 + i] = (b / 255 - MEAN[2]) / STD[2];
  }
  const thumb = document.createElement('canvas');
  thumb.width = thumb.height = 224;
  thumb.getContext('2d').drawImage(c, 0, 0, 224, 224);
  return { tensor: new ort.Tensor('float32', out, [1, 3, 224, 224]), thumb };
}

export async function embedImage(source, sw, sh) {
  const sess = await loadModel();
  const { tensor, thumb } = toTensor(source, sw, sh);
  const t0 = performance.now();
  const out = await sess.run({ pixel_values: tensor });
  const v = out.image_embeds.data;
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n);
  const emb = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) emb[i] = v[i] / n;
  return { emb, ms: performance.now() - t0, thumb };
}
