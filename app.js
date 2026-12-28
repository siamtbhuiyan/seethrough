{
const $ = id => document.getElementById(id), S = 224;   // overlay size
let T = TYPES.chest, N = T.n, NAMES = T.names;            // active type, canvas size, labels

// Colour mode
{
  const sun = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.4 1.4M17.6 17.6 19 19M5 19l1.4-1.4M17.6 6.4 19 5"/></svg>', moon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z"/></svg>';
  const r = document.documentElement, set = m => { r.dataset.mode = m; $('theme').innerHTML = m === 'dark' ? sun : moon; $('theme').setAttribute('aria-label', m === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'); };
  set(r.dataset.mode);
  $('theme').onclick = () => { const m = r.dataset.mode === 'dark' ? 'light' : 'dark'; set(m); try { localStorage.setItem('mode', m); } catch {} };
}

// Model. Runs in a worker, or on the main thread if workers are unavailable.
const Model = (() => {
  let w, id = 0, start = null;
  const wait = new Map(), base = new URL('./', location.href).href;
  const script = s => new Promise((ok, no) => { const e = document.createElement('script'); e.src = s; e.onload = ok; e.onerror = () => no(Error('Could not load ' + s)); document.head.append(e); });
  const ask = (op, a) => new Promise((ok, no) => { wait.set(++id, [ok, no]); w.postMessage({ id, op, a }); });
  const init = () => start ??= (async () => {
    try {
      w = new Worker('engine.js');
      const dead = new Promise((_, no) => w.onerror = e => no(Error(e.message || 'worker')));
      w.onmessage = e => { const d = e.data; if (d.progress != null) return progress(d.key, d.progress); const x = wait.get(d.id); wait.delete(d.id); d.error ? x[1](Error(d.error)) : x[0](d.res); };
      await Promise.race([ask('init', { base }), dead]);
    } catch { w && w.terminate(); w = null; wait.clear(); await script('lib/ort.wasm.min.js'); await script('engine.js'); }
  })().catch(e => { start = null; throw e; });
  return {
    async load(m) { await init(); return w ? ask('load', { base, m }) : Engine.load(base, m, p => progress(m.key, p)); },
    run: (px, want) => w ? ask('run', { key: T.key, px, want }) : Engine.run(T.key, px, want),
    free: key => w ? ask('free', { key }) : Engine.free(key)
  };
})();

// State
const heads = {};                 // final layer weights per type
let head, orig, cur, meta = {}, sel = 10, mode = 'image', brush = null, ready = false, all = false, order = [], undo = [], marks = true;
let R0, R1;            // output for the original and edited image: {score, feat}
let acts = null, depth = 0, chan = -1, box = null, version = 0;
const cv = $('cv'), cx = cv.getContext('2d'), fmt = v => v.toFixed(T.grade ? 1 : 2);

// Image helpers. An image is an array of N x N channels (1 for X-rays, 3 for colour).
const copy = im => im.map(p => p.slice());
function input(im) { const s = T.size, m = s * s, out = new Float32Array(m * im.length); im.forEach((p, c) => out.set(area(p, N, s), c * m)); return out; }
function area(src, n, m) {           // area resize to m x m
  const out = new Float32Array(m * m), k = n / m, tmp = new Float32Array(m * n);
  const wts = [];
  for (let i = 0; i < m; i++) { const a = i * k, b = a + k, l = []; for (let j = Math.floor(a); j < Math.min(n, Math.ceil(b)); j++) l.push([j, Math.min(b, j + 1) - Math.max(a, j)]); wts.push(l); }
  for (let y = 0; y < n; y++) for (let i = 0; i < m; i++) { let s = 0; for (const [j, w] of wts[i]) s += src[y * n + j] * w; tmp[y * m + i] = s / k; }
  for (let i = 0; i < m; i++) for (let x = 0; x < m; x++) { let s = 0; for (const [j, w] of wts[i]) s += tmp[j * m + x] * w; out[i * m + x] = s / k; }
  return out;
}
function blurred(src, n, r) {        // approximate Gaussian blur
  let a = Float32Array.from(src), b = new Float32Array(n * n);
  for (let p = 0; p < 3; p++) for (const [dx, dy] of [[1, n], [n, 1]]) {
    for (let l = 0; l < n; l++) { const o = l * dy; let s = 0; for (let i = -r; i <= r; i++) s += a[o + Math.min(n - 1, Math.max(0, i)) * dx];
      for (let i = 0; i < n; i++) { b[o + i * dx] = s / (2 * r + 1); s += a[o + Math.min(n - 1, i + r + 1) * dx] - a[o + Math.max(0, i - r) * dx]; } }
    [a, b] = [b, a];
  }
  return a;
}
function fill(src, mask, n) {        // pyramid inpainting
  const lv = [{ n, v: Float32Array.from(src, (x, i) => mask[i] ? 0 : x), w: Float32Array.from(mask, x => x ? 0 : 1) }];
  while (lv.at(-1).n > 3) {
    const p = lv.at(-1), m = Math.ceil(p.n / 2), v = new Float32Array(m * m), w = new Float32Array(m * m);
    for (let y = 0; y < p.n; y++) for (let x = 0; x < p.n; x++) { const j = (y >> 1) * m + (x >> 1), i = y * p.n + x; v[j] += p.v[i] * p.w[i]; w[j] += p.w[i]; }
    for (let i = 0; i < v.length; i++) if (w[i]) { v[i] /= w[i]; w[i] = 1; }
    lv.push({ n: m, v, w });
  }
  for (let l = lv.length - 2; l >= 0; l--) {
    const p = lv[l], c = lv[l + 1];
    for (let y = 0; y < p.n; y++) for (let x = 0; x < p.n; x++) { const i = y * p.n + x; if (!p.w[i]) p.v[i] = bil(c.v, c.n, (x + .5) / 2 - .5, (y + .5) / 2 - .5); }
    for (let it = 0; it < 6; it++) for (let y = 1; y < p.n - 1; y++) for (let x = 1; x < p.n - 1; x++) { const i = y * p.n + x; if (!p.w[i]) p.v[i] = (p.v[i - 1] + p.v[i + 1] + p.v[i - p.n] + p.v[i + p.n]) / 4; }
  }
  return lv[0].v;
}
function bil(a, n, x, y) { x = Math.min(n - 1, Math.max(0, x)); y = Math.min(n - 1, Math.max(0, y)); const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, i1 = Math.min(n - 1, i + 1), j1 = Math.min(n - 1, j + 1); return (a[j * n + i] * (1 - u) + a[j * n + i1] * u) * (1 - v) + (a[j1 * n + i] * (1 - u) + a[j1 * n + i1] * u) * v; }
function smooth(a, n, m) {           // cubic B-spline upsampling
  const out = new Float32Array(m * m), B = t => { t = Math.abs(t); return t < 1 ? 2 / 3 - t * t + t ** 3 / 2 : t < 2 ? (2 - t) ** 3 / 6 : 0; };
  const W = []; for (let i = 0; i < m; i++) { const p = (i + .5) * n / m - .5, f = Math.floor(p), l = []; for (let k = f - 1; k <= f + 2; k++) l.push([Math.min(n - 1, Math.max(0, k)), B(p - k)]); W.push(l); }
  const t = new Float32Array(n * m);
  for (let y = 0; y < n; y++) for (let x = 0; x < m; x++) { let s = 0; for (const [k, w] of W[x]) s += a[y * n + k] * w; t[y * m + x] = s; }
  for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) { let s = 0; for (const [k, w] of W[y]) s += t[k * m + x] * w; out[y * m + x] = s; }
  return out;
}
const RAMP = [[0, 0, 4], [66, 10, 104], [147, 38, 103], [221, 81, 58], [252, 165, 10], [252, 255, 164]];
function ramp(v) { v = Math.min(1, Math.max(0, v)) * 5; const i = Math.min(4, Math.floor(v)), t = v - i; return RAMP[i].map((a, k) => a + (RAMP[i + 1][k] - a) * t); }
function paint(im) { const d = cx.createImageData(N, N), [r, g, b] = im.length === 3 ? im : [im[0], im[0], im[0]]; for (let i = 0, j = 0; i < r.length; i++, j += 4) { d.data[j] = r[i]; d.data[j + 1] = g[i]; d.data[j + 2] = b[i]; d.data[j + 3] = 255; } cx.putImageData(d, 0, 0); }
function overlay(map, m, colour) { const c = document.createElement('canvas'); c.width = c.height = m; const x = c.getContext('2d'), d = x.createImageData(m, m); for (let i = 0; i < map.length; i++) { const [r, g, b, a] = colour(map[i]); d.data.set([r, g, b, a * 255], i * 4); } x.putImageData(d, 0, 0); return c; }

// Class activation map. Returns one value per grid cell.
function cam(R, f) {
  const G = T.grid, cells = G * G, K = T.k, z = R.feat, out = new Float32Array(cells);
  if (!T.norm) { for (let k = 0; k < K; k++) { const w = head[f * K + k] / cells; for (let c = 0; c < cells; c++) out[c] += w * z[k * cells + c]; } return out; }
  // Layer norm before the final layer: keep its scale fixed and use the logit difference.
  const mean = new Float32Array(K), mu = new Float32Array(cells); let m = 0, v = 0;
  for (let k = 0; k < K; k++) for (let c = 0; c < cells; c++) { const x = z[k * cells + c]; mean[k] += x / cells; mu[c] += x / K; }
  for (const x of mean) m += x / K; for (const x of mean) v += (x - m) ** 2 / K; const sd = Math.sqrt(v + 1e-6);
  for (let k = 0; k < K; k++) { const w = (head[f * K + k] - head[(1 - f) * K + k]) / sd / cells; for (let c = 0; c < cells; c++) out[c] += w * (z[k * cells + c] - mu[c]); }
  return out;
}
function heat(R, f) { const h = smooth(cam(R, f).map(v => Math.max(0, v)), T.grid, S); if (meta.inside) for (let i = 0; i < h.length; i++) h[i] *= meta.inside[i]; return h; }
function heatScale(f) { let m = T.floor; for (const R of [R0, R1]) for (const v of heat(R, f)) m = Math.max(m, v); return m; }
// Share of the heat inside area a, and whether the peak is within near.
function inside(h, a, near) { let s = 0, t = 0, n = 0, best = -1, at = 0; for (let i = 0; i < h.length; i++) { t += h[i]; s += h[i] * a[i]; n += a[i]; if (h[i] > best) { best = h[i]; at = i; } } return { share: t ? s / t : 0, size: n / h.length, peak: best, hit: near[at] > 0 }; }
const boxArea = b => { const a = new Float32Array(S * S); for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const u = (x + .5) / S, w = (y + .5) / S; if (u >= b[0] && u <= b[0] + b[2] && w >= b[1] && w <= b[1] + b[3]) a[y * S + x] = 1; } return a; };
function widen(a, r) { let b = a; for (const [dx, dy] of [[1, S], [S, 1]]) { const o = new Float32Array(S * S); for (let l = 0; l < S; l++) for (let i = 0; i < S; i++) { let m = 0; for (let k = Math.max(0, i - r); k <= Math.min(S - 1, i + r); k++) m = Math.max(m, b[l * dy + k * dx]); o[l * dy + i * dx] = m; } b = o; } return b; }

// Drawing
let comparing = false;
function draw(c = cx, clean) {
  if (!cur) return;
  const img = comparing ? orig : cur, R = comparing ? R0 : R1;
  paint(img);
  if (mode === 'heat' && R) { const m = heatScale(sel); cx.drawImage(overlay(heat(R, sel), S, v => { v = Math.max(0, v / m); return [...ramp(.25 + v * .75), Math.min(.78, v * 1.25)]; }), 0, 0, N, N); }
  if (mode === 'layers' && acts) { const a = acts[depth], m = a.n, data = chan < 0 ? a.mean : a.maps[a.top[chan]]; cx.imageSmoothingEnabled = false; cx.drawImage(tile(data, m), 0, 0, N, N); cx.imageSmoothingEnabled = true; }
  if (stroke && brush === 'erase') { cx.fillStyle = 'rgba(191,163,255,.55)'; cx.beginPath(); for (const p of stroke) { cx.moveTo(p.x + p.r, p.y); cx.arc(p.x, p.y, p.r, 0, 7); } cx.fill(); }
  if (marks && mode !== 'layers' && meta.line && meta.f === sel) cx.drawImage(meta.line, 0, 0);
  const b = box || marks && mode !== 'layers' && meta.f === sel && meta.box;
  if (b) { const k = N / 1024; cx.lineWidth = 9 * k; cx.strokeStyle = 'rgba(0,0,0,.55)'; cx.strokeRect(b[0] * N, b[1] * N, b[2] * N, b[3] * N); cx.lineWidth = 4.5 * k; cx.strokeStyle = '#ffd84d'; cx.strokeRect(b[0] * N, b[1] * N, b[2] * N, b[3] * N); }
}
function tile(data, m) { let lo = Infinity, hi = -Infinity; for (const v of data) { if (v < lo) lo = v; if (v > hi) hi = v; } return overlay(data, m, v => [...ramp((v - lo) / (hi - lo || 1)), 1]); }

// Scores
function delta(i) { return R1.score[i] - R0.score[i]; }
const sign = d => (d > 0 ? '+' : '−') + fmt(Math.abs(d));
const small = () => T.grade ? .05 : .005;
function rows() {
  $('more').hidden = NAMES.length < 6;
  if (T.grade) {
    const s = Math.min(4, Math.max(0, R1.score[0])), o = Math.min(4, Math.max(0, R0.score[0])), at = Math.round(s);
    $('rows').innerHTML = `<div class="scale"><span class="tk"><i style="width:${s * 25}%"></i>${Math.abs(delta(0)) >= .05 ? `<u style="left:${o * 25}%"></u>` : ''}</span><ol>${T.grade.map((g, i) => `<li${i === at ? ' class="on"' : ''}><b>${i}</b><span>${g}</span></li>`).join('')}</ol></div>`;
    return;
  }
  const list = all || NAMES.length < 6 ? order : order.slice(0, 5); if (!list.includes(sel)) list.push(sel);
  $('rows').innerHTML = list.map(i => { const d = delta(i), big = Math.abs(d) >= .005; return `<button type="button" data-i="${i}" aria-pressed="${i === sel}"><span>${NAMES[i]}</span><span class="tk"><i style="width:${R1.score[i] * 100}%"></i><s></s>${big ? `<u style="left:${R0.score[i] * 100}%"></u>` : ''}</span><b>${fmt(R1.score[i])}</b><em class="${d > 0 ? 'u' : 'd'}">${big ? sign(d) : ''}</em></button>`; }).join('');
  $('more').textContent = all ? 'Show fewer findings' : 'Show all 18 findings';
}
function side() {
  if (!R1) return;
  const s = R1.score[sel], d = delta(sel), ed = undo.length > 0, big = Math.abs(d) >= small();
  $('nn').textContent = NAMES[sel]; $('nv').textContent = fmt(T.grade ? Math.min(4, Math.max(0, s)) : s);
  $('nd').textContent = big ? `${sign(d)} from ${fmt(R0.score[sel])}` : ed ? 'No change' : ''; $('nd').className = !big ? '' : d > 0 ? 'u' : 'd';
  $('nt').textContent = T.say(s, sel);
  rows(); explain();
}
function explain() {
  const e = $('ex'), p = []; let t = '';
  if (mode === 'heat' || mode === 'image' && box) {
    const own = !!box, a = own ? boxArea(box) : meta.f === sel ? meta.area : null, who = own ? 'your box' : T.area;
    if (a) {
      const q = inside(heat(R1, sel), a, own || meta.box ? a : meta.near), size = Math.round(q.size * 100);
      t = 'Heat map overlap';
      if (q.peak < T.floor) p.push('Very little activation for this score.');
      else { p.push(`${Math.round(q.share * 100)}% of the heat is inside ${who}, which covers ${size < 1 ? 'less than 1' : size}% of the image.`); p.push(own || meta.box ? `The peak is ${q.hit ? 'inside' : 'outside'} the box.` : `The peak is ${q.hit ? 'on or next to' : 'away from'} the outline.`); }
    } else if (meta.area) { t = 'Heat map overlap'; p.push(`The ${meta.box ? 'box' : 'outline'} marks ${NAMES[meta.f].toLowerCase()}. Select it to compare, or draw your own box.`); }
    if (T.eye && mode === 'heat') p.push('Heat outside the eye is hidden.');
  }
  e.hidden = !t; e.innerHTML = ''; if (t) { const h = document.createElement('b'); h.textContent = t; e.append(h); for (const x of p) { const q = document.createElement('p'); q.textContent = x; e.append(q); } }
}
$('rows').onclick = e => { const b = e.target.closest('button'); if (!b) return; sel = +b.dataset.i; side(); draw(); $('rows').querySelector('[aria-pressed=true]').focus(); };
$('more').onclick = () => { all = !all; rows(); };

// Inference
let busy = false, again = false;
async function measure() {
  if (!ready || !cur) return;
  if (busy) { again = true; return; }
  busy = true;
  try {
    do {
      again = false;
      const v = version, r = await Model.run(input(cur), ['score', 'feat']);
      if (v === version && R0) { R1 = { score: r.score.data, feat: r.feat.data }; side(); draw(); }
    } while (again);
  }
  catch (err) { say('Model error: ' + err.message); }
  busy = false; if (idle) { const f = idle; idle = null; f(); }
}
let idle = null;
const settled = () => busy ? new Promise(r => idle = r) : Promise.resolve();
function edited() { acts = null; $('undo').disabled = $('reset').disabled = !undo.length; $('cmp').hidden = !undo.length; }
async function open(img, m) {
  version++; const v = version; stroke = null; orig = img; cur = copy(img); meta = m; undo = []; box = null; R0 = R1 = null; acts = null; chan = -1; if (m.f != null) sel = m.f; edited(); paint(cur);
  $('erase').disabled = true;
  $('try').hidden = !m.tip; $('try').innerHTML = '<b>Try this:</b> '; $('try').append(m.tip || '');
  if (!ready) return;
  const r = await Model.run(input(img), ['score', 'feat']); if (v !== version) return;
  R0 = { score: r.score.data, feat: r.feat.data }; R1 = { score: R0.score.slice(), feat: R0.feat };
  order = [...NAMES.keys()].sort((a, b) => R0.score[b] - R0.score[a]);
  $('erase').disabled = !m.mask; side(); draw(); after();
}
function after() { if (mode === 'layers') layers(); }

// Layer activations
async function layers() {
  if (!cur || !ready) return;
  if (!acts) {
    cap('Reading the activations'); const v = version, u = undo.length; await settled(); const r = await Model.run(input(cur), T.outs); if (v !== version || u !== undo.length) return;
    acts = T.outs.map(k => { const { data, dims } = r[k], C = dims[1], n = dims[2], m = n * n, mean = new Float32Array(m), maps = {}, st = [];
      for (let c = 0; c < C; c++) { let s = 0, q = 0; for (let i = 0; i < m; i++) { const x = data[c * m + i]; mean[i] += Math.abs(x) / C; s += x; q += x * x; } st.push([q / m - (s / m) ** 2, c]); }
      const top = st.sort((a, b) => b[0] - a[0]).slice(0, 12).map(x => x[1]); for (const c of top) maps[c] = data.slice(c * m, c * m + m); return { n, mean, maps, top }; });
    hint();
  }
  const a = acts[depth]; $('ln').textContent = T.layers[depth][0]; $('lt').textContent = T.layers[depth][1] + (chan < 0 ? ' The large image is the mean of all maps. The 12 with the highest variance are below.' : '');
  $('maps').innerHTML = ''; a.top.forEach((c, i) => { const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-pressed', i === chan); b.setAttribute('aria-label', `Map ${c}`); b.append(tile(a.maps[c], a.n)); b.onclick = () => { chan = chan === i ? -1 : i; layers(); }; $('maps').append(b); });
  draw();
}
$('depth').oninput = e => { depth = +e.target.value; chan = -1; layers(); };

// Views and brushes
const seg = (id, fn) => $(id).onclick = e => { const b = e.target.closest('button'); if (b) fn(b.dataset.v); };
const press = (id, v) => $(id).querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === v));
function setMode(v) { mode = v; press('modes', v); $('layer').hidden = v !== 'layers'; $('tools').hidden = v === 'layers'; if (v === 'layers') setBrush(null); hint(); explain(); draw(); after(); }
function setBrush(v) { brush = v; press('brush', v); $('stage').classList.toggle('paint', !!v && v !== 'box'); $('stage').classList.toggle('boxing', v === 'box'); $('ring').hidden = true; $('sizel').hidden = !v || v === 'box'; hint(); }
seg('modes', setMode); seg('brush', v => setBrush(brush === v ? null : v));
const say = t => { $('hint').textContent = t; }, cap = t => { $('cap').textContent = t; };
const CAPS = {
  image: '',
  heat: 'Class activation map from the last layer. Brighter areas add more to the score.',
  layers: 'Activations at each stage of the network.'
};
const HINTS = { erase: 'Paint to remove something. The gap is filled from the surrounding area.', blur: 'Paint to blur fine detail.', cover: 'Paint a flat colour over an area.', restore: 'Paint to bring back the original.', box: 'Draw a box to see how much of the heat map falls inside it.' };
function hint() { cap(CAPS[mode]); say(HINTS[brush] || 'Select a brush to edit by hand.'); }
// Preview the brush size on the image.
let hide = 0;
$('size').oninput = () => { const g = $('ring'), r = cv.getBoundingClientRect(), y = (Math.max(r.top, 0) + Math.min(r.bottom, innerHeight)) / 2 - r.top, d = +$('size').value * 2 / 768 * r.width; g.style.cssText = `left:50%;top:${y}px;width:${d}px;height:${d}px`; g.hidden = false; clearTimeout(hide); hide = setTimeout(() => g.hidden = true, 900); };
let stroke = null, soft = null, flat = [128], from = null, last = 0;
const pos = e => { const r = cv.getBoundingClientRect(); return { x: (e.clientX - r.left) / r.width * N, y: (e.clientY - r.top) / r.height * N, r: +$('size').value * N / 768 }; };
function dab(p) {
  const { x, y, r } = p; for (let j = Math.max(0, Math.floor(y - r)); j <= Math.min(N - 1, y + r); j++) for (let i = Math.max(0, Math.floor(x - r)); i <= Math.min(N - 1, x + r); i++) { if ((i - x) ** 2 + (j - y) ** 2 > r * r) continue; const k = j * N + i; for (let c = 0; c < cur.length; c++) cur[c][k] = brush === 'blur' ? soft[c][k] : brush === 'cover' ? flat[c] : orig[c][k]; }
}
function line(a, b) { const d = Math.hypot(b.x - a.x, b.y - a.y), n = Math.max(1, Math.ceil(d / (b.r / 3))); for (let i = 1; i <= n; i++) { const p = { x: a.x + (b.x - a.x) * i / n, y: a.y + (b.y - a.y) * i / n, r: b.r }; stroke.push(p); if (brush !== 'erase') dab(p); } }
function push() { undo.push({ img: copy(cur), box }); if (undo.length > 20) undo.shift(); }
cv.addEventListener('pointerdown', e => {
  if (!brush || !R1 || e.button) return; e.preventDefault(); cv.setPointerCapture(e.pointerId); const p = pos(e);
  if (brush === 'box') { from = p; return; }
  push(); if (brush === 'blur') soft = cur.map(p => blurred(p, N, Math.round(N * 19 / 1024))); if (brush === 'cover') flat = orig.map(p => Math.round(p.reduce((a, b) => a + b) / p.length));
  stroke = [p]; if (brush !== 'erase') dab(p); edited(); draw();
});
cv.addEventListener('pointermove', e => {
  clearTimeout(hide);
  const p = pos(e); if (brush && brush !== 'box') { const k = cv.clientWidth / N, g = $('ring'); g.hidden = e.pointerType !== 'mouse' && !stroke; g.style.cssText = `left:${p.x * k}px;top:${p.y * k}px;width:${p.r * 2 * k}px;height:${p.r * 2 * k}px`; }
  if (from) { const c = v => Math.min(N, Math.max(0, v)), x0 = Math.min(c(from.x), c(p.x)), y0 = Math.min(c(from.y), c(p.y)); box = [x0 / N, y0 / N, Math.abs(c(p.x) - c(from.x)) / N, Math.abs(c(p.y) - c(from.y)) / N]; draw(); return; }
  if (!stroke) return; line(stroke.at(-1), p); draw(); if (brush !== 'erase' && performance.now() - last > 140) { last = performance.now(); measure(); }
});
const end = () => {
  if (from) { from = null; if (box && box[2] * box[3] < .0005) box = null; explain(); draw(); return; }
  if (!stroke) return;
  if (brush === 'erase') { const m = new Uint8Array(N * N), s = stroke; for (const { x, y, r } of s) for (let j = Math.max(0, Math.floor(y - r)); j <= Math.min(N - 1, y + r); j++) for (let i = Math.max(0, Math.floor(x - r)); i <= Math.min(N - 1, x + r); i++) if ((i - x) ** 2 + (j - y) ** 2 <= r * r) m[j * N + i] = 1; remove(m); }
  stroke = null; draw(); measure().then(after);
};
cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end); cv.addEventListener('pointerleave', () => { if (!stroke) $('ring').hidden = true; });
function remove(m) { const g = new Float32Array(N * N); for (let i = 0; i < m.length; i++) if (m[i]) g[i] = (Math.random() - .5) * 5; cur = cur.map(p => { const v = fill(p, m, N), o = p.slice(); for (let i = 0; i < m.length; i++) if (m[i]) o[i] = v[i] + g[i]; return o; }); }
$('erase').onclick = () => { if (!R1 || !meta.mask || stroke) return; push(); remove(meta.mask); edited(); draw(); measure().then(after); };
$('marks').onclick = () => { marks = !marks; $('marks').setAttribute('aria-pressed', marks); draw(); };
function back() { if (!undo.length || stroke) return; const u = undo.pop(); cur = u.img; edited(); draw(); measure().then(after); }
$('undo').onclick = back; addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key === 'z' && !e.shiftKey) { e.preventDefault(); back(); } });
$('reset').onclick = () => { undo = []; box = null; cur = copy(orig); edited(); draw(); measure().then(after); };
$('invert').onclick = () => { if (!R1) return; push(); cur = cur.map(p => p.map(v => 255 - v)); edited(); draw(); measure().then(after); };
{ const c = $('cmp'), on = v => { comparing = v; c.textContent = v ? 'Original' : 'Hold to see original'; draw(); }; c.onpointerdown = e => { c.setPointerCapture(e.pointerId); on(true); }; c.onpointerup = c.onpointercancel = () => on(false); c.onkeydown = e => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { e.preventDefault(); on(true); } }; c.onkeyup = c.onblur = () => on(false); c.oncontextmenu = e => e.preventDefault(); }

// Loading images and switching type
const picture = src => new Promise((ok, no) => { const i = new Image; i.onload = () => ok(i); i.onerror = () => no(Error('Image could not be loaded')); i.src = src; });
function pixels(i) { const c = document.createElement('canvas'); c.width = c.height = N; const x = c.getContext('2d', { willReadFrequently: true }); x.imageSmoothingQuality = 'high'; x.imageSmoothingEnabled = i.width !== N; x.drawImage(i, 0, 0, N, N); return x.getImageData(0, 0, N, N).data; }
function planes(d) {
  const g = () => new Uint8ClampedArray(N * N);
  if (T.mean.length === 1) { const p = g(); for (let i = 0; i < p.length; i++) p[i] = .299 * d[i * 4] + .587 * d[i * 4 + 1] + .114 * d[i * 4 + 2]; return [p]; }
  const p = [g(), g(), g()]; for (let i = 0; i < N * N; i++) for (let c = 0; c < 3; c++) p[c][i] = d[i * 4 + c]; return p;
}
// Marked area: full-size mask, outline to draw, and overlay-size copy.
function marked(s, d) {
  const m = { f: s.f, tip: s.tip, name: s.name, mask: new Uint8Array(N * N) };
  if (s.box) { const [x, y, w, h] = s.box.map(v => v * N); m.box = s.box; m.area = m.near = boxArea(s.box); for (let j = Math.floor(y); j < y + h; j++) m.mask.fill(1, j * N + Math.floor(x), j * N + Math.ceil(x + w)); return m; }
  for (let i = 0; i < N * N; i++) m.mask[i] = d[i * 4] > 127 ? 1 : 0;
  m.area = area(m.mask, N, S); m.near = widen(m.area.map(v => v > .2 ? 1 : 0), Math.ceil(S / T.grid / 2));
  const c = document.createElement('canvas'); c.width = c.height = N; const x = c.getContext('2d'), q = x.createImageData(N, N), at = (i, j) => i >= 0 && j >= 0 && i < N && j < N && m.mask[j * N + i], W = T.eye ? 2 : 3;
  const edge = (i, j, w) => !(at(i - w, j) && at(i + w, j) && at(i, j - w) && at(i, j + w) && at(i - w + 1, j - w + 1) && at(i + w - 1, j + w - 1) && at(i + w - 1, j - w + 1) && at(i - w + 1, j + w - 1));
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) if (m.mask[j * N + i]) { if (edge(i, j, W)) q.data.set(T.line, (j * N + i) * 4); else if (edge(i, j, W + 1)) q.data.set([0, 0, 0, 130], (j * N + i) * 4); }
  x.putImageData(q, 0, 0); m.line = c; return m;
}
let picked = 0;
async function sample(s) {
  const t = ++picked, type = T; $('strip').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.k === s.id));
  const [i, k] = await Promise.all([picture(`samples/${T.key}/${s.id}.webp`), s.box ? null : picture(`samples/${T.key}/${s.id}-o.png`)]);
  if (t !== picked || type !== T) return;
  const im = planes(pixels(i)), m = marked(s, k && pixels(k));
  if (T.eye) { const lit = new Uint8Array(N * N); for (let q = 0; q < lit.length; q++) lit[q] = Math.max(im[0][q], im[1][q], im[2][q]) > 25; m.inside = widen(area(lit, N, S).map(v => v < .98 ? 1 : 0), 2).map(v => 1 - v); }
  await open(im, m);
}
$('strip').onclick = e => { const b = e.target.closest('button'); if (b) sample(T.samples.find(s => s.id === b.dataset.k)).catch(e => say(e.message)); };
const light = matchMedia('(pointer:coarse)').matches;   // keep one model in memory on phones
const loads = {}, done = {};   // per type: loading promise, share downloaded
function progress(key, p) {
  done[key] = p; const b = $('types').querySelector(`[data-v=${key}]`);
  b.classList.toggle('busy', p < 1); b.style.setProperty('--p', p * 100 + '%');
  if (key === T.key) showProgress();
}
function showProgress() {
  const p = done[T.key] || 0, mb = T.bytes / 1e6;
  $('loadt').textContent = p < 1 ? 'Loading model' : 'Preparing model'; $('loadb').style.width = p * 100 + '%'; $('loads').textContent = `${Math.round(p * mb)} of ${Math.round(mb)} MB`;
}
// Starts a download once. It keeps running if the user switches to another type.
function load(key) {
  const { mean, std, size, files, bytes } = TYPES[key];
  return loads[key] ??= Promise.all([
    fetch(`model/${key}/head.bin`).then(r => { if (!r.ok) throw Error('Model file not found'); return r.arrayBuffer(); }).then(b => { heads[key] = new Float32Array(b); }),
    Model.load({ key, mean, std, size, files, bytes })
  ]).then(() => { if (light && key !== T.key) release(key); }, e => { delete loads[key]; done[key] = 0; $('types').querySelector(`[data-v=${key}]`).classList.remove('busy'); throw e; });
}
function release(key) { delete loads[key]; Model.free(key).catch(() => {}); }
$('again').onclick = () => setType(T.key);
async function setType(key) {
  if (T.key === key && head) return;
  T = TYPES[key]; N = T.n; NAMES = T.names; sel = T.samples[0].f; order = [...NAMES.keys()]; all = false; ready = false; head = null; marks = T.marks; depth = 0; version++; picked++; R0 = R1 = cur = null; undo = []; box = null; stroke = from = null; edited();
  cv.width = cv.height = N; cv.setAttribute('aria-label', T.alt); press('types', key); document.querySelector('.app').classList.toggle('few', NAMES.length < 6); $('marks').setAttribute('aria-pressed', marks); $('marks').textContent = T.box ? 'Show box' : 'Show outline'; $('erase').textContent = T.erase; $('erase').disabled = true; $('nl').textContent = T.lab; $('key').textContent = T.cut; $('invert').hidden = !!T.colour;
  $('nn').textContent = NAMES[sel]; $('nv').textContent = '–'; $('nd').textContent = ''; $('nt').textContent = ''; $('rows').innerHTML = ''; $('ex').hidden = true; $('more').hidden = true; $('maps').innerHTML = ''; $('ln').textContent = ''; $('lt').textContent = ''; $('depth').value = 0; $('depth').max = T.layers.length - 1;
  document.querySelectorAll('[data-for]').forEach(e => e.hidden = e.dataset.for !== key);
  $('strip').innerHTML = T.samples.map(s => `<button type="button" data-k="${s.id}" aria-pressed="false"><img src="samples/${key}/${s.id}-t.jpg" alt=""><span>${s.title}<small>${s.note}</small></span></button>`).join(''); $('strip').scrollLeft = 0;
  hint(); $('try').hidden = true; $('main').classList.add('loading'); $('loadn').textContent = T.title; $('again').hidden = true; showProgress();
  try { history.replaceState(null, '', '#' + key); } catch {}
  const type = T, first = sample(T.samples[0]); first.catch(() => {});
  if (light) for (const k in loads) if (k !== key && done[k] === 1) loads[k].then(() => { if (k !== T.key && loads[k]) release(k); }, () => {});
  try {
    await load(key); if (type !== T) return;
    await first; if (type !== T) return;
    head = heads[key]; ready = true; if (cur) await open(orig, meta); if (type !== T) return;
    $('main').classList.remove('loading'); if (matchMedia('(pointer:fine)').matches && !brush && mode !== 'layers') setBrush('erase'); hint();
  } catch (e) { if (type !== T) return; $('loadt').textContent = 'Model failed to load'; $('loads').textContent = location.protocol === 'file:' ? 'Open this page through a web server.' : 'Check your connection and try again.'; $('again').hidden = false; }
}

// Save
$('save').onclick = () => {
  if (!R1) return; const c = document.createElement('canvas'), W = 1600, P = 40, I = (W - P * 3) / 2; c.width = W; c.height = 150 + I + 110; const x = c.getContext('2d'), F = s => x.font = `${s} "Plus Jakarta Sans",system-ui,sans-serif`;
  x.fillStyle = '#fff'; x.fillRect(0, 0, W, c.height); x.fillStyle = '#17131f'; F('700 44px'); x.fillText(T.title + ': ' + NAMES[sel].toLowerCase(), P, 74);
  const m = mode; if (m === 'layers') mode = 'image'; F('600 28px'); x.fillText(`Original: ${fmt(R0.score[sel])}`, P, 128); x.fillText(`${undo.length ? 'Edited' : 'Same image'}: ${fmt(R1.score[sel])}`, P * 2 + I, 128);
  comparing = true; const om = mode; draw(); x.drawImage(cv, P, 150, I, I); comparing = false; mode = om; draw(); x.drawImage(cv, P * 2 + I, 150, I, I); mode = m; draw();
  x.fillStyle = '#554e66'; F('500 22px'); x.fillText(`${meta.name}. ${T.credit}${om === 'heat' ? ' Brighter areas add more to the score.' : ''}`, P, 150 + I + 46); x.fillText('SeeThrough. For research and teaching, not for diagnosis.', P, 150 + I + 80);
  const u = c.toDataURL('image/png'); $('outi').src = u; $('outd').href = u; $('out').showModal();
};
$('outc').onclick = () => $('out').close();

// Start
$('types').innerHTML = Object.values(TYPES).map(t => `<button type="button" data-v="${t.key}" aria-pressed="false">${t.title}</button>`).join('');
seg('types', setType);
const wanted = () => TYPES[location.hash.slice(1)] ? location.hash.slice(1) : 'chest';
addEventListener('hashchange', () => setType(wanted()));
setType(wanted());
self.ST = { Model, input, open, heat, inside, setType, sample, marked, planes, pixels, get T() { return T; }, get meta() { return meta; }, get ready() { return ready; }, get s() { return { R0, R1, sel, mode, cur, orig, acts, box, undo }; }, set sel(v) { sel = v; side(); draw(); }, setBrush, setMode };
}
