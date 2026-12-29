/* CellSentry engine: the same equations and trained model as src/, in plain JavaScript. */
var Engine = (() => {
  const CELLS = 16, DT = 10, AH = 280, HEAT_CAP = 5400, HA = 1.5, NEIGHBOUR = 0.5, VENT = 130, RUNAWAY = 200;
  const SMOOTH = 6, BACK = 60;
  const clip = (x, a, b) => Math.min(Math.max(x, a), b);
  const ocv = s => { s = clip(s, 0, 1); return 3.27 + 0.06 * s - 0.6 * Math.exp(-35 * s) + 0.25 * Math.exp(-35 * (1 - s)); };
  const median = a => { const b = [...a].sort((x, y) => x - y), n = b.length; return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2; };
  function random(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  const normal = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

  /* kinds: 0 healthy, 1 aged cell, 2 cooling failure, 3 sensor drift, 4 gas nuisance, 5 internal short */
  function makeModule(p, rng) {
    const s = { p, k: 0, soc: [...p.soc0], temp: Array(CELLS).fill(p.ambient), gas: 0, isolated: false, hist: [], risks: [], run: 0, vented: -1, alarm: -1, bms: -1, bmsRun: 0 };
    s.res = p.r.map((r, i) => p.kind === 1 && i === p.cell ? r * p.aged : r);
    s.noise = rng ? sd => normal(rng) * sd : () => 0;
    return s;
  }
  function current(p, t) {
    if (t < p.rest) return 0;
    const k = Math.floor((t - p.rest) / p.block) % 4;
    return (k === 0 ? 1 : k === 2 ? -1 : 0) * p.rate * AH;
  }
  function step(s) {
    const p = s.p, t = s.k * DT, since = t - p.onset, i = s.isolated ? 0 : current(p, t), T = s.temp;
    const m = { V: [], T: [], R: [], trueT: [...T], i }, next = [];
    const ha = (p.kind === 2 && since > 0 ? HA * p.cooling : HA) * (s.isolated ? 3 : 1); // emergency cooling at 3x is an assumption
    const hot = Math.max(...T);
    for (let c = 0; c < CELLS; c++) {
      const r = s.res[c] * Math.exp(-0.012 * (clip(T[c], 10, 80) - 25));
      const risc = p.kind === 5 && c === p.cell && since > 0 ? Math.max(2 * Math.exp(-since / p.tau), p.floor) : 1e9;
      const open = s.soc[c] > 0 ? ocv(s.soc[c]) : 0, leak = open / risc, v = open - (i + leak) * r;
      const exo = T[c] > 90 && T[c] < 700 ? Math.min(5000 * Math.exp(Math.min((T[c] - RUNAWAY) / 12, 5)), 60000) : 0;
      const L = c ? T[c - 1] : T[c], Rr = c < CELLS - 1 ? T[c + 1] : T[c];
      const heat = i * i * r + open * leak + exo - ha * (T[c] - p.ambient) + NEIGHBOUR * (L + Rr - 2 * T[c]);
      const drift = p.kind === 3 && c === p.cell && since > 0 ? p.drift * Math.min(since / 7200, 1) : 0;
      m.V.push(v + s.noise(0.001)); m.T.push(T[c] + drift + s.noise(0.3)); m.R.push(r * 1e3 * (1 + s.noise(0.03)));
      next.push(Math.min(T[c] + heat * DT / HEAT_CAP, 800));
      s.soc[c] = clip(s.soc[c] - (i + leak) * DT / 3600 / AH, 0, 1);
    }
    s.gas = s.gas * (1 - DT / 1200) + 0.004 * clip(hot - 70, 0, 60) * DT + (hot > VENT ? 40 : 0);
    const nuis = p.kind === 4 && since > 0 ? p.nuisance * Math.exp(-since / 1500) : 0;
    m.gas = s.gas + nuis + s.noise(1.5);
    s.temp = next; s.k++;
    return m;
  }
  /* Adds one reading and returns the eight features for each cell. */
  function features(s, m) {
    const mv = median(m.V), mt = median(m.T), mr = median(m.R);
    s.hist.push({ v: m.V.map(x => (x - mv) * 1000), t: m.T.map(x => x - mt), r: m.R.map(x => (x / mr - 1) * 100), g: m.gas, h: mt });
    const n = s.hist.length, win = s.hist.slice(Math.max(0, n - SMOOTH)), avg = f => win.reduce((a, x) => a + f(x), 0) / win.length;
    const now = { v: [], t: [], r: [], g: avg(x => x.g), h: avg(x => x.h) - s.p.ambient };
    for (let c = 0; c < CELLS; c++) for (const q of ['v', 't', 'r']) now[q].push(avg(x => x[q][c]));
    s.hist[n - 1].s = now;
    const old = s.hist[Math.max(0, n - 1 - BACK)].s;
    return Array.from({ length: CELLS }, (_, c) => [now.v[c], now.v[c] - old.v[c], now.t[c], now.t[c] - old.t[c], now.r[c], now.g, now.g - old.g, now.h]);
  }
  const layer = (x, l, f) => l.b.map((b, j) => f(x.reduce((a, xi, i) => a + xi * l.w[i][j], b)));
  const net = (x, ls, out) => ls.reduce((a, l, i) => layer(a, l, i < ls.length - 1 ? Math.tanh : out), x);
  function risk(M, x) {
    const z = x.map((v, i) => { const q = (v - M.mean[i]) / M.std[i]; return Math.sign(q) * Math.log1p(Math.abs(q)); });
    const back = net(z, M.ae, v => v), err = back.reduce((a, v, i) => a + (v - z[i]) ** 2, 0) / z.length;
    return net([...z, Math.log1p(err * 10)], M.fusion, v => 1 / (1 + Math.exp(-v)))[0];
  }
  /* Which signals raise the risk most: put each back to normal and see how far the risk falls. */
  function reasons(M, x) {
    const logit = r => Math.log(clip(r, 1e-9, 1 - 1e-9) / (1 - clip(r, 1e-9, 1 - 1e-9))), base = logit(risk(M, x));
    return x.map((_, i) => ({ i, push: base - logit(risk(M, x.map((v, j) => j === i ? M.mean[j] : v))) })).sort((a, b) => b.push - a.push);
  }
  /* One full tick: physics, features, AI risk, and the conventional BMS rule. */
  function tick(s, M) {
    const m = step(s), x = features(s, m), r = x.map(f => risk(M, f)), k = s.k - 1, top = Math.max(...r);
    const ready = k >= BACK;
    s.run = ready && top > M.limit ? s.run + 1 : 0;
    if (s.alarm < 0 && s.run >= M.persist) s.alarm = k;
    s.risks.push(m.T); const n = s.risks.length;
    const mean = (e, c) => { let a = 0; for (let j = 0; j < 6; j++) a += s.risks[Math.max(0, e - j)][c]; return a / 6; };
    let bad = false;
    for (let c = 0; c < CELLS; c++) { const a = mean(n - 1, c); if (a > 60 || a - mean(Math.max(0, n - 13), c) > 2 || m.V[c] < 2.5 || m.V[c] > 3.65) bad = true; }
    s.bmsRun = ready && bad ? s.bmsRun + 1 : 0;
    if (s.bms < 0 && s.bmsRun >= M.persist) s.bms = k;
    if (s.vented < 0 && Math.max(...m.trueT) >= VENT) s.vented = k;
    return { m, x, r, cell: r.indexOf(top), top, k };
  }
  /* Fast path: 1,500 V short circuit in the rack, no AI involved. */
  function clearFault(solid) {
    let i = 280, t = 0, trip = -1, peak = i; const wave = [], dt = 1e-7;
    while (t < 0.1) {
      if (trip < 0 && i >= 840) trip = t;
      const off = trip >= 0 && t >= trip + (solid ? 5e-6 : 20e-3);
      i += (1500 - (off ? 2400 : 0) - i * 0.12) / 15e-6 * dt; t += dt; peak = Math.max(peak, i); wave.push([t, Math.max(i, 0)]);
      if (off && i <= 0) break;
    }
    return { time: t, peak, wave };
  }
  return { CELLS, DT, VENT, BACK, random, normal, makeModule, step, features, risk, reasons, tick, clearFault };
})();
if (typeof module !== 'undefined') module.exports = Engine;
