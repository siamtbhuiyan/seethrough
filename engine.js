// Model inference with ONNX Runtime Web. Runs as a Web Worker or on the main thread.
(() => {
  const inWorker = typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope;
  const sessions = {};
  function setup(base) {
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    ort.env.wasm.wasmPaths = base + 'lib/';
    ort.env.logLevel = 'error';
  }
  // m: { key, files, bytes, size, mean, std }. Files are joined in order.
  async function load(base, m, progress) {
    if (sessions[m.key]) return;
    setup(base);
    const buf = new Uint8Array(m.bytes);
    let got = 0;
    for (const f of m.files) {
      const r = await fetch(base + 'model/' + m.key + '/' + f);
      if (!r.ok) throw Error('Model file could not be loaded (' + r.status + ')');
      const rd = r.body.getReader();
      for (;;) {
        const { done, value } = await rd.read();
        if (done) break;
        if (got + value.length > m.bytes) throw Error('Unexpected model size');
        buf.set(value, got); got += value.length; progress(got / m.bytes);
      }
    }
    if (got !== m.bytes) throw Error('Incomplete model download');
    sessions[m.key] = { m, s: await ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }) };
  }
  async function free(key) { const x = sessions[key]; delete sessions[key]; if (x) await x.s.release(); }
  // px: values 0-255, channel first. want: output names.
  async function run(key, px, want) {
    const { m, s } = sessions[key], C = m.mean.length, n = m.size * m.size, x = new Float32Array(px.length);
    for (let c = 0; c < C; c++) for (let i = c * n; i < (c + 1) * n; i++) x[i] = (px[i] - m.mean[c]) / m.std[c];
    const out = await s.run({ x: new ort.Tensor('float32', x, [1, C, m.size, m.size]) }, want), res = {};
    for (const k of want) res[k] = { data: Float32Array.from(out[k].data), dims: out[k].dims };
    return res;
  }
  self.Engine = { load, run, free };
  if (inWorker) {
    let lib = false;
    self.onmessage = async e => {
      const { id, op, a } = e.data;
      try {
        let res;
        if (op === 'load') {
          if (!lib) { importScripts(a.base + 'lib/ort.wasm.min.js'); lib = true; }
          await load(a.base, a.m, p => self.postMessage({ progress: p, key: a.m.key }));
        } else if (op === 'free') await free(a.key);
        else res = await run(a.key, a.px, a.want);
        self.postMessage({ id, ok: true, res }, res ? Object.values(res).map(v => v.data.buffer) : []);
      } catch (err) { self.postMessage({ id, error: String(err && err.message || err) }); }
    };
  }
})();
