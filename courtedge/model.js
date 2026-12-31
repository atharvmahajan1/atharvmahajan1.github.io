// The two trained models, re-implemented in plain JavaScript so the page needs no server.

// Next-shot model: embeddings -> one LSTM layer -> two-layer head -> softmax (see shot_model.py).
class ShotNet {
  constructor(m) {
    const raw = Uint8Array.from(atob(m.b64), c => c.charCodeAt(0));
    const all = new Float32Array(raw.buffer);
    this.w = {};
    for (const [name, [off, shape]] of Object.entries(m.layout)) {
      const size = shape.reduce((a, b) => a * b, 1);
      this.w[name] = { d: all.subarray(off, off + size), rows: shape[0], cols: shape[1] || 1 };
    }
  }
  row(name, i) { const { d, cols } = this.w[name]; return d.subarray(i * cols, i * cols + cols); }
  linear(weight, bias, x) {
    const { d, rows, cols } = this.w[weight], b = this.w[bias].d, y = new Float64Array(rows);
    for (let r = 0; r < rows; r++) { let s = b[r]; for (let c = 0; c < cols; c++) s += d[r * cols + c] * x[c]; y[r] = s; }
    return y;
  }
  // seq: [[kindId, direction, depth], ...]; ctx: [serverId, returnerId, surface, women, secondServe]
  predict(seq, [srv, ret, surf, women, second]) {
    const H = this.w['lstm.weight_ih_l0'].rows / 4, sig = v => 1 / (1 + Math.exp(-v));
    let h = new Float64Array(H), c = new Float64Array(H), hitter, other;
    seq.forEach(([kind, dir, depth], t) => {
      const returnerNext = t % 2 === 0;
      hitter = this.row('player.weight', returnerNext ? ret : srv);
      other = this.row('player.weight', returnerNext ? srv : ret);
      const x = [...this.row('kind.weight', kind), ...this.row('dir.weight', dir), ...this.row('depth.weight', depth),
                 ...hitter, ...other, ...this.row('surf.weight', surf), +returnerNext, women, second];
      const a = this.linear('lstm.weight_ih_l0', 'lstm.bias_ih_l0', x), b = this.linear('lstm.weight_hh_l0', 'lstm.bias_hh_l0', h);
      const nh = new Float64Array(H), nc = new Float64Array(H), g = k => a[k] + b[k];
      for (let i = 0; i < H; i++) { // gate order in PyTorch: input, forget, cell, output
        nc[i] = sig(g(H + i)) * c[i] + sig(g(i)) * Math.tanh(g(2 * H + i));
        nh[i] = sig(g(3 * H + i)) * Math.tanh(nc[i]);
      }
      h = nh; c = nc;
    });
    const hidden = this.linear('head.1.weight', 'head.1.bias', [...h, ...hitter, ...other]).map(v => Math.max(v, 0));
    const z = this.linear('head.3.weight', 'head.3.bias', hidden), top = Math.max(...z), e = [...z].map(v => Math.exp(v - top));
    const sum = e.reduce((p, q) => p + q, 0);
    return e.map(v => v / sum);
  }
}

// [wins for player i, wins for player j]
function H2H(D, i, j) { const r = D.h2h[i < j ? `${i}|${j}` : `${j}|${i}`] || [0, 0]; return i < j ? r : [r[1], r[0]]; }

// Pre-match model: logistic regression, averaged over both player orders. c = push toward A (+) or B (-).
function winProb(m, A, B, surf, best5, h2h) {
  const sr = p => p.srv + p.ret;
  const v = { best5, women: +(A.t === 'W'), t_elo: A.elo - B.elo, t_selo: A.selo[surf] - B.selo[surf], t_exp: Math.log1p(A.n) - Math.log1p(B.n),
    t_sr: sr(A) - sr(B), t_form: A.form - B.form, t_h2h: Math.max(-5, Math.min(5, h2h[0] - h2h[1])), t_rank: Math.log(A.rp) - Math.log(B.rp), t_age: A.age - B.age };
  const run = sign => 1 / (1 + Math.exp(-m.feats.reduce((s, f, i) => s + m.coef[i] * ((i < 2 ? v[f] : sign * v[f]) - m.mean[i]) / m.scale[i], m.b)));
  const c = {}; m.feats.forEach((f, i) => { if (i > 1) c[f] = m.coef[i] * v[f] / m.scale[i]; });
  return { p: (run(1) + 1 - run(-1)) / 2, c };
}
if (typeof module !== 'undefined') module.exports = { ShotNet, winProb, H2H };
