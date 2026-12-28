// Model inference with ONNX Runtime Web. Runs as a Web Worker or on the main thread.
(() => {
  const inWorker = typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope;
  const sessions = {}, STORE = 'seethrough-1';   // change STORE when a model file changes
  let last = Promise.resolve();   // the runtime does one thing at a time
  const turn = f => { const p = last.then(f); last = p.catch(() => {}); return p; };
  const openStore = async () => { try { return await caches.open(STORE); } catch { return null; } };
  function setup(base) {
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    ort.env.wasm.wasmPaths = base + 'lib/';
    ort.env.logLevel = 'error';
  }
  // m: { key, files, bytes, size, mean, std }. Files are joined in order.
  async function load(base, m, progress) {
    if (sessions[m.key]) return;
    setup(base);
    const buf = new Uint8Array(m.bytes), store = await openStore();
    let got = 0;
    const add = b => { if (got + b.length > m.bytes) throw Error('Unexpected model size'); buf.set(b, got); got += b.length; progress(got / m.bytes); };
    for (const f of m.files) {
      const url = base + 'model/' + m.key + '/' + f, start = got, saved = await store?.match(url).catch(() => null);
      if (saved) { add(new Uint8Array(await saved.arrayBuffer())); continue; }
      const r = await fetch(url);
      if (!r.ok) throw Error('Model file could not be loaded (' + r.status + ')');
      const rd = r.body.getReader();
      for (;;) { const { done, value } = await rd.read(); if (done) break; add(value); }
      if (store) await store.put(url, new Response(buf.slice(start, got))).catch(() => {});
    }
    if (got !== m.bytes) { if (store) await caches.delete(STORE).catch(() => {}); throw Error('Incomplete model download'); }
    sessions[m.key] = { m, s: await turn(() => ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' })) };
  }
  async function free(key) { const x = sessions[key]; delete sessions[key]; if (x) await turn(() => x.s.release()); }
  // px: values 0-255, channel first. want: output names.
  async function run(key, px, want) {
    const { m, s } = sessions[key], C = m.mean.length, n = m.size * m.size, x = new Float32Array(px.length);
    for (let c = 0; c < C; c++) for (let i = c * n; i < (c + 1) * n; i++) x[i] = (px[i] - m.mean[c]) / m.std[c];
    const out = await turn(() => s.run({ x: new ort.Tensor('float32', x, [1, C, m.size, m.size]) }, want)), res = {};
    for (const k of want) res[k] = { data: Float32Array.from(out[k].data), dims: out[k].dims };
    return res;
  }
  self.Engine = { load, run, free };
  if (inWorker) {
    self.onmessage = async e => {
      const { id, op, a } = e.data;
      try {
        let res;
        if (op === 'init') importScripts(a.base + 'lib/ort.wasm.min.js');
        else if (op === 'load') await load(a.base, a.m, p => self.postMessage({ progress: p, key: a.m.key }));
        else if (op === 'free') await free(a.key);
        else res = await run(a.key, a.px, a.want);
        self.postMessage({ id, ok: true, res }, res ? Object.values(res).map(v => v.data.buffer) : []);
      } catch (err) { self.postMessage({ id, error: String(err && err.message || err) }); }
    };
  }
})();
