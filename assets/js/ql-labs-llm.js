/* ==========================================================================
   Quantization — labs, Part IV (large language models)
   ========================================================================== */
(function () {
  'use strict';
  var QC = window.QC, QL = window.QL, K = QL.K;
  function frame(W, H, m) { m = m || {}; return { l: m.l == null ? 46 : m.l, r: m.r == null ? 14 : m.r, t: m.t == null ? 14 : m.t, b: m.b == null ? 30 : m.b }; }
  var db = function (p, e) { return 10 * Math.log10(p / Math.max(e, 1e-30)); };

  // -------------------------------------------------------------- gptq
  QL.lab('gptq', {
    title: 'GPTQ, one column at a time',
    wide: true,
    seed: true,
    controls: [
      { k: 'bits', t: 'range', l: 'bits', min: 2, max: 4, v: 3 },
      { k: 'g', t: 'seg', l: 'group size', o: [['0', 'per row'], ['16', '16'], ['8', '8']], v: '0' },
      { k: 'act', t: 'check', l: 'act-order (largest Hessian diagonal first)', v: false },
      { k: 'damp', t: 'seg', l: 'damp_percent', o: [['0.001', '0.1%'], ['0.01', '1%'], ['0.1', '10%']], v: '0.01' },
      { k: 'B', t: 'seg', l: 'lazy-batch block B', o: [['4', '4'], ['8', '8'], ['32', '32']], v: '8' },
      { k: 'step', t: 'range', l: 'columns quantized', min: 0, max: 32, v: 12 },
      { k: 'view', t: 'seg', l: 'colour shows', o: [['delta', 'updates W − W₀'], ['w', 'weights']], v: 'delta' }
    ],
    tries: [{ t: 'Step through: error from each column flows to the right', s: { step: 6, view: 'delta' } }, { t: 'All 32 columns at 2 bits: GPTQ vs RTN', s: { step: 32, bits: 2 } }, { t: 'Act-order: outlier input channels go first', s: { act: true, step: 8 } }, { t: 'Almost no damping: the update gets noisy', s: { damp: '0.001', step: 32 } }],
    render: function (s, ctx) {
      var rows = 8, cols = 32, N = 160, L = ctx.memo('L' + s.seed, function () { return QC.makeLayer(rows, cols, N, s.seed * 7 + 2, { corr: 0.75, outliers: 3, outMag: 5 }); });
      var key = [s.seed, s.bits, s.g, s.act, s.damp, s.B].join('|');
      var G = ctx.memo('g' + key, function () { return QC.gptq(L.W, L.X, rows, cols, N, { bits: s.bits, g: +s.g, actOrder: s.act, damp: +s.damp, blockSize: +s.B, trace: true }); });
      var R = ctx.memo('r' + s.seed + s.bits + s.g, function () { return QC.rtn(L.W, rows, cols, s.bits, +s.g || 0); });
      var P = QC.outPow(L.W, L.X, rows, cols, N), eR = QC.outErr(L.W, R, L.X, rows, cols, N), eG = QC.outErr(L.W, G.W, L.X, rows, cols, N);
      var k = Math.max(0, Math.min(cols, s.step)), snap = k ? G.trace[k - 1] : null, perm = G.perm;
      // current matrix in ORIGINAL column order: quantized columns from Q, the rest from the updated W
      var cur = new Float64Array(rows * cols), done = {}, i, j;
      for (j = 0; j < k; j++) done[perm[j]] = true;
      for (i = 0; i < rows; i++) for (j = 0; j < cols; j++) { var pj = perm.indexOf(j); cur[i * cols + j] = !snap ? L.W[i * cols + j] : (done[j] ? snap.Q[i * cols + pj] : snap.W[i * cols + pj]); }
      var M = s.view === 'delta' ? cur.map(function (v, q) { return v - L.W[q]; }) : cur;
      var W = ctx.W(360, 1100), cw = (W - 70) / cols, ch = cw * 0.9, H = rows * ch + 72, svg = K.heat(M, rows, cols, { x: 50, y: 30, cw: cw, ch: ch, vmax: s.view === 'delta' ? 0.04 : QC.absmax(L.W) });
      for (j = 0; j < cols; j++) { if (done[j]) svg += K.rect(50 + j * cw, 22, cw - 1, 5, 'fac'); if (k < cols && perm[k] === j) svg += K.rect(50 + j * cw, 30, cw, rows * ch, 'fn0 si', ' stroke-width="2"'); }
      svg += K.text(50, 14, 'input channels (columns) → · bar = quantized · outline = next column', 'k-lab') + K.text(50, rows * ch + 46, s.view === 'delta' ? 'red/blue: how much GPTQ has already moved each not-yet-quantized weight to absorb earlier rounding error' : 'current weights: quantized columns (left of the frontier in processing order) and updated ones', 'k-lab');
      for (j = 0; j < cols; j++) { var sc = L.chScale[j]; svg += K.rect(50 + j * cw + cw * 0.2, rows * ch + 56, cw * 0.6, Math.min(12, 3 * Math.log(1 + sc)), 'f4', K.op(0.7)); }
      svg += K.text(46, rows * ch + 66, 'input scale', 'k-lab', 'end');
      // error curve: output error of the hybrid matrix after each step
      var H2 = 170, m2 = frame(W, H2, { l: 54 }), errs = G.trace.map(function (t2) { var hy = new Float64Array(rows * cols), dn = {}; for (var c = 0; c < t2.done; c++) dn[perm[c]] = 1; for (var a = 0; a < rows; a++) for (var b = 0; b < cols; b++) { var pb = perm.indexOf(b); hy[a * cols + b] = dn[b] ? t2.Q[a * cols + pb] : L.W[a * cols + b]; } return QC.outErr(L.W, hy, L.X, rows, cols, N); });
      var rtnCurve = []; for (j = 1; j <= cols; j++) { var hy2 = Float64Array.from(L.W); for (var c2 = 0; c2 < j; c2++) for (var a2 = 0; a2 < rows; a2++) hy2[a2 * cols + perm[c2]] = R[a2 * cols + perm[c2]]; rtnCurve.push(QC.outErr(L.W, hy2, L.X, rows, cols, N)); }
      var mx2 = Math.max(Math.max.apply(null, errs), Math.max.apply(null, rtnCurve)), x2 = K.lin(0, cols, m2.l, W - m2.r), y2 = K.lin(0, mx2 * 1.1, H2 - m2.b, m2.t);
      var s2 = K.axes({ x: x2, y: y2, w: W, h: H2, m: m2, xl: 'columns quantized (processing order)', yl: '‖WX − ŴX‖² / N', yf: function (v) { return v.toExponential(0); } });
      s2 += K.path(rtnCurve.map(function (v, q) { return [x2(q + 1), y2(v)]; }), 'ln s5 dash') + K.path(errs.map(function (v, q) { return [x2(q + 1), y2(v)]; }), 'ln sa') + K.line(x2(k), m2.t, x2(k), H2 - m2.b, 'ln si3 thin dot');
      s2 += K.legend([{ t: 'RTN, same columns', c: 's5', dash: 1 }, { t: 'GPTQ (the rest compensated)', c: 'sa' }], m2.l + 8, m2.t + 10);
      return { html: K.svg(W, H, svg) + K.svg(W, H2, s2), read: [['RTN output SQNR', K.f(db(P, eR), 2) + ' dB'], ['GPTQ output SQNR', K.f(db(P, eG), 2) + ' dB', eG < eR ? 'good' : 'bad'], ['gain', K.f(db(eR, eG), 2) + ' dB', 'acc'], ['weight SQNR, RTN vs GPTQ', K.f(QC.sqnrDb(L.W, R), 1) + ' vs ' + K.f(QC.sqnrDb(L.W, G.W), 1) + ' dB']], note: 'GPTQ quantizes column q, measures its error, and subtracts error × H⁻¹[q, q+1:] / H⁻¹[q, q] from every column not yet quantized — the closed-form OBS update. Notice the last readout: GPTQ’s <b>weights</b> are often <em>further</em> from W than RTN’s, while its <b>outputs</b> are closer. It optimizes what the layer computes, not what it stores (Chapter 24).' };
    }
  });

  // --------------------------------------------------------------- awq
  QL.lab('awq', {
    title: 'AWQ: scale the salient channels, then search the exponent',
    seed: true,
    controls: [
      { k: 'bits', t: 'seg', l: 'bits', o: [['3', 'INT3'], ['4', 'INT4']], v: '3' },
      { k: 'g', t: 'seg', l: 'group size', o: [['0', 'per row'], ['32', '32']], v: '32' },
      { k: 'out', t: 'range', l: 'salient-channel activation magnitude', min: 1, max: 20, v: 8 },
      { k: 'keep', t: 'check', l: 'compare: keep top 1% channels in FP16', v: true }
    ],
    tries: [{ t: 'INT3: α ≈ 0.5 beats both 0 (plain RTN) and 1', s: { bits: '3' } }, { t: 'No salient channels: the search has nothing to find', s: { out: 1 } }],
    render: function (s, ctx) {
      var rows = 32, cols = 128, N = 128, bits = +s.bits, g = +s.g;
      var L = ctx.memo('a' + s.seed + s.out, function () { return QC.makeLayer(rows, cols, N, s.seed * 5 + 9, { corr: 0.3, outliers: 3, outMag: s.out, laplaceW: true }); });
      var A = ctx.memo('aw' + s.seed + s.out + bits + g, function () { return QC.awqSearch(L.W, L.X, rows, cols, N, bits, g, 20); });
      var P = QC.outPow(L.W, L.X, rows, cols, N), e0 = A.curve[0].err;
      var W = ctx.W(340, 900), H = 220, m = frame(W, H, { l: 50 }), x = K.lin(0, 1, m.l, W - m.r), ys = A.curve.map(function (c) { return db(P, c.err); }), y = K.lin(Math.min.apply(null, ys) - 0.5, Math.max.apply(null, ys) + 0.8, H - m.b, m.t);
      var svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xl: 'α in s = mean|X|^α', yl: 'output SQNR (dB)' }) + K.path(A.curve.map(function (c) { return [x(c.a), y(db(P, c.err))]; }), 'ln sa') + K.circle(x(A.best.a), y(db(P, A.best.err)), 5, 'fac') + K.text(x(A.best.a) + 7, y(db(P, A.best.err)) - 6, 'best α = ' + A.best.a.toFixed(2), 'k-txt');
      var read = [['RTN (α = 0)', K.f(db(P, e0), 2) + ' dB'], ['AWQ best', K.f(db(P, A.best.err), 2) + ' dB', 'good'], ['gain', K.f(db(e0, A.best.err), 2) + ' dB', 'acc']];
      if (s.keep) {
        var idx = Array.prototype.map.call(A.sx, function (v, k) { return k; }).sort(function (a, b) { return A.sx[b] - A.sx[a]; }).slice(0, Math.max(1, Math.round(cols * 0.01)));
        var Rq = QC.rtn(L.W, rows, cols, bits, g); for (var i = 0; i < rows; i++) idx.forEach(function (j) { Rq[i * cols + j] = L.W[i * cols + j]; });
        var ek = QC.outErr(L.W, Rq, L.X, rows, cols, N); read.push(['RTN + top-1% channels in FP16', K.f(db(P, ek), 2) + ' dB']);
        svg += K.line(m.l, y(db(P, ek)), W - m.r, y(db(P, ek)), 'ln s2 dash') + K.text(W - m.r - 4, y(db(P, ek)) - 4, 'mixed-precision oracle (1% FP16)', 'k-lab', 'end');
      }
      var H2 = 90, bw = (W - 20) / cols, s2 = K.text(10, 12, 'per-input-channel activation magnitude mean|X_j| (salient channels tall) and the chosen scale s_j', 'k-lab'), mxs = Math.max.apply(null, A.sx);
      for (var j = 0; j < cols; j++) { var h = 34 * A.sx[j] / mxs; s2 += K.rect(10 + j * bw, 54 - h, Math.max(0.8, bw - 0.6), h, 'f4', K.op(0.8)); var hs = 26 * Math.min(1, A.best.s[j] / Math.max.apply(null, A.best.s)); s2 += K.rect(10 + j * bw, 60, Math.max(0.8, bw - 0.6), hs, 'f1', K.op(0.7)); }
      return { html: K.svg(W, H, svg) + K.svg(W, H2, s2), read: read, note: 'Multiplying input channel j of W by s_j and dividing the activation by s_j changes nothing in float, but the quantizer now gives the salient channel’s weights s_j times finer relative resolution. AWQ grid-searches α on calibration data — no backward pass, no Hessian — and lands close to the “keep the top 1% in FP16” oracle without a mixed-precision kernel (Chapter 25).' };
    }
  });

  // ------------------------------------------------------------ smooth
  QL.lab('smooth', {
    title: 'SmoothQuant: migrating difficulty from activations to weights',
    seed: true,
    controls: [
      { k: 'alpha', t: 'range', l: 'migration strength α', min: 0, max: 1, step: 0.05, v: 0.5 },
      { k: 'mag', t: 'range', l: 'activation outlier magnitude', min: 2, max: 100, v: 40 },
      { k: 'wb', t: 'seg', l: 'weight bits', o: [['8', 'INT8'], ['4', 'INT4']], v: '8' },
      { k: 'ab', t: 'seg', l: 'activation bits', o: [['8', 'INT8'], ['4', 'INT4']], v: '8' }
    ],
    tries: [{ t: 'α = 0 is plain W8A8: activations clipped by outliers', s: { alpha: 0 } }, { t: 'α = 0.5: both sides comparable', s: { alpha: 0.5 } }, { t: 'α = 1: all difficulty pushed into weights', s: { alpha: 1 } }, { t: 'With INT4 weights, the best α drops', s: { wb: '4', alpha: 0.3 } }],
    render: function (s, ctx) {
      var C = 64, N = 256, R = 48, r = QC.rng(s.seed), X = new Float64Array(C * N), Wm = new Float64Array(R * C), i, j, n, outc = [3, 17, 41];
      for (j = 0; j < C; j++) { var big = outc.indexOf(j) >= 0 ? s.mag : Math.exp(0.3 * QC.randn(r)); for (n = 0; n < N; n++) X[j * N + n] = QC.randn(r) * big; }
      for (i = 0; i < Wm.length; i++) Wm[i] = QC.randn(r) * 0.05;
      var Y = QC.matmul(Wm, X, R, C, N);
      function sq(alpha) {
        var sc = QC.smoothScales(Wm, X, R, C, N, alpha), Xs = new Float64Array(X.length), Ws = new Float64Array(Wm.length);
        for (j = 0; j < C; j++) for (n = 0; n < N; n++) Xs[j * N + n] = X[j * N + n] / sc[j];
        for (i = 0; i < R; i++) for (j = 0; j < C; j++) Ws[i * C + j] = Wm[i * C + j] * sc[j];
        var a = QC.absmax(Xs), Xh = QC.qSymArr(Xs, a, +s.ab), Wh = QC.quantMatrix(Ws, R, C, +s.wb, 'channel').W;
        return { sq: QC.sqnrDb(Y, QC.matmul(Wh, Xh, R, C, N)), Xs: Xs, Ws: Ws };
      }
      var cur = sq(s.alpha), curve = []; for (var a = 0; a <= 1.0001; a += 0.05) curve.push([a, sq(a).sq]);
      var colmax = function (M, isX) { var o = []; for (j = 0; j < C; j++) { var mm = 0; if (isX) { for (n = 0; n < N; n++) mm = Math.max(mm, Math.abs(M[j * N + n])); } else { for (i = 0; i < R; i++) mm = Math.max(mm, Math.abs(M[i * C + j])); } o.push(mm); } return o; };
      var xm = colmax(cur.Xs, true), wm = colmax(cur.Ws, false), W = ctx.W(340, 900), H = 170, half = (W - 12) / 2, mk = function (vals, cls, t) { var mx = Math.max.apply(null, vals), bw = (half - 20) / C, s2 = K.text(10, 12, t, 'k-tit'); vals.forEach(function (v, k) { var h = 130 * v / mx; s2 += K.rect(10 + k * bw, 150 - h, Math.max(0.8, bw - 0.8), h, cls, K.op(0.8)); }); return s2 + K.text(half - 10, 12, 'max/median ' + K.f(mx / QC.quantile(vals, 0.5), 1) + '×', 'k-lab', 'end'); };
      var H2 = 180, m2 = frame(W, H2, { l: 46 }), ys = curve.map(function (c) { return c[1]; }), x2 = K.lin(0, 1, m2.l, W - m2.r), y2 = K.lin(Math.min.apply(null, ys) - 1, Math.max.apply(null, ys) + 1, H2 - m2.b, m2.t);
      var s3 = K.axes({ x: x2, y: y2, w: W, h: H2, m: m2, xl: 'α', yl: 'W' + s.wb + 'A' + s.ab + ' output SQNR' }) + K.path(curve.map(function (c) { return [x2(c[0]), y2(c[1])]; }), 'ln sa') + K.circle(x2(s.alpha), y2(cur.sq), 5, 'fac');
      var best = curve.reduce(function (p, q) { return q[1] > p[1] ? q : p; });
      return { html: '<div class="two">' + K.svg(half, H, mk(xm, 'f3', 'per-channel max |X/s|')) + K.svg(half, H, mk(wm, 'f1', 'per-channel max |s·W|')) + '</div>' + K.svg(W, H2, s3), read: [['SQNR at α = ' + s.alpha.toFixed(2), K.f(cur.sq, 2) + ' dB', 'acc'], ['α = 0 (no smoothing)', K.f(curve[0][1], 2) + ' dB'], ['best α here', best[0].toFixed(2) + ' → ' + K.f(best[1], 2) + ' dB', 'good']], note: 'Y = (X·diag(s)⁻¹)(diag(s)·W) is exact in float. s_j = max|X_j|^α / max|W_j|^(1−α) flattens activation channels at the cost of roughening weight channels; α sets the split. Because diag(s)⁻¹ folds into the preceding LayerNorm’s γ, the migration is <b>free at run time</b> (Chapter 26).' };
    }
  });

  // ------------------------------------------------------------ rotate
  QL.lab('rotate', {
    title: 'Rotation spreads an outlier across every channel',
    wide: true,
    seed: true,
    controls: [
      { k: 'theta', t: 'range', l: '2-D rotation angle', min: 0, max: 90, v: 45, f: function (v) { return v + '°'; } },
      { k: 'nout', t: 'range', l: 'outlier channels (of 256)', min: 0, max: 16, v: 4 },
      { k: 'mag', t: 'range', l: 'outlier magnitude', min: 2, max: 100, v: 50 },
      { k: 'rot', t: 'check', l: 'apply randomized Hadamard (256-D)', v: true },
      { k: 'fmt', t: 'seg', l: 'format', o: [['int4t', 'INT4 per-token'], ['int4g', 'INT4 g32'], ['nvfp4', 'NVFP4'], ['mxfp4', 'MXFP4']], v: 'int4t' }
    ],
    tries: [{ t: '45° turns one big axis into two medium ones', s: { theta: 45 } }, { t: 'Hadamard + INT4: outliers gone, kurtosis ≈ 3', s: { rot: true, fmt: 'int4t' } }, { t: 'NVFP4 without rotation: small blocks already contain the damage', s: { rot: false, fmt: 'nvfp4' } }],
    render: function (s, ctx) {
      var r = QC.rng(s.seed), W = ctx.W(360, 1100), half = Math.min(320, (W - 20) / 3), th = s.theta * Math.PI / 180, pts = [], i;
      for (i = 0; i < 500; i++) { var a = QC.randn(r) * 4, b = QC.randn(r) * 0.6; pts.push([a * Math.cos(th) - b * Math.sin(th), a * Math.sin(th) + b * Math.cos(th)]); }
      var mx = [0, 0]; pts.forEach(function (p) { mx[0] = Math.max(mx[0], Math.abs(p[0])); mx[1] = Math.max(mx[1], Math.abs(p[1])); });
      var S = half, sc = K.lin(-13, 13, 10, S - 10), s1 = K.rect(sc(-mx[0]), sc(-mx[1]), sc(mx[0]) - sc(-mx[0]), sc(mx[1]) - sc(-mx[1]), 'fn0 sa', ' stroke-dasharray="3 2"');
      pts.forEach(function (p) { s1 += K.circle(sc(p[0]), sc(p[1]), 1.3, 'f1', K.op(0.5)); });
      s1 += K.line(sc(-13), sc(0), sc(13), sc(0), 'k-ax') + K.line(sc(0), sc(-13), sc(0), sc(13), 'k-ax') + K.text(12, 14, '2-D: the box is the per-axis range', 'k-lab') + K.text(12, S - 6, 'x-range ' + K.f(mx[0], 1) + ' · y-range ' + K.f(mx[1], 1), 'k-lab');
      var n = 256, v = new Float64Array(n), outc = []; while (outc.length < s.nout) { var c = Math.floor(r() * n); if (outc.indexOf(c) < 0) outc.push(c); }
      for (i = 0; i < n; i++) v[i] = QC.randn(r) * (outc.indexOf(i) >= 0 ? s.mag : 1);
      var sg = QC.randomSigns(n, s.seed + 1), vr = s.rot ? QC.fwht(Array.prototype.map.call(v, function (x, k) { return x * sg[k]; })) : v;
      var mk = function (vec, t) { var m2 = QC.absmax(vec), bw = (W - S - 30) / n, sv = K.text(0, 12, t, 'k-tit'); for (var k = 0; k < n; k++) { var h = 50 * Math.abs(vec[k]) / m2; sv += K.rect(k * bw, (vec[k] >= 0 ? 66 - h : 66), Math.max(0.6, bw - 0.3), h, vec[k] >= 0 ? 'f3' : 'f1', K.op(0.8)); } return sv; };
      function q(vec) { if (s.fmt === 'int4t') return QC.qSymArr(vec, QC.absmax(vec), 4); if (s.fmt === 'int4g') return QC.quantMatrix(vec, 1, n, 4, 'group', 32).W; return QC.quantMatrix(vec, 1, n, 4, s.fmt === 'nvfp4' ? 'nvfp4' : 'mx', 16).W; }
      var qa = q(v), qb = q(vr), wb = W - S - 30;
      var html = '<div style="display:grid;grid-template-columns:' + S + 'px 1fr;gap:16px;align-items:start">' + K.svg(S, S, s1) + '<div>' + K.svg(wb, 140, mk(v, 'original activation (256 channels): max/rms ' + K.f(QC.absmax(v) / Math.sqrt(QC.mse(v, new Float64Array(n))), 1))) + K.svg(wb, 140, mk(vr, s.rot ? 'after H·diag(±1): max/rms ' + K.f(QC.absmax(vr) / Math.sqrt(QC.mse(vr, new Float64Array(n))), 1) : '(rotation off)')) + '</div></div>';
      return { html: html, read: [['kurtosis before', K.f(QC.kurtosis(v), 1), QC.kurtosis(v) > 10 ? 'bad' : ''], ['kurtosis after', K.f(QC.kurtosis(vr), 1), 'good'], ['4-bit SQNR before', K.f(QC.sqnrDb(v, qa), 1) + ' dB'], ['4-bit SQNR after', K.f(QC.sqnrDb(vr, qb), 1) + ' dB', 'acc']], note: 'An orthogonal Q leaves y = Wx unchanged when you compute (WQᵀ)(Qx). A Hadamard matrix has every entry ±1/√n, so each rotated coordinate is a signed average of all original ones: a single outlier of size m becomes n values of size m/√n. Kurtosis drops toward the Gaussian 3 and per-token INT4 suddenly works (QuaRot; Chapter 27).' };
    }
  });

  // --------------------------------------------------------------- fp4
  QL.lab('fp4', {
    title: 'Block formats head to head: INT4, MXFP4, NVFP4',
    seed: true,
    controls: [
      { k: 'dist', t: 'select', l: 'data', o: [['gauss', 'Gaussian'], ['laplace', 'Laplace'], ['outlier', 'with outliers'], ['heavy', 'Student-t']], v: 'laplace' },
      { k: 'ts', t: 'check', l: 'NVFP4: use the per-tensor FP32 scale', v: true },
      { k: 'n', t: 'select', l: 'tensor length', o: [['1024', '1024'], ['4096', '4096']], v: '4096' }
    ],
    tries: [{ t: 'Outliers: smaller blocks contain them', s: { dist: 'outlier' } }, { t: 'Why NVFP4 has a tensor scale: E4M3 alone underflows tiny blocks', s: { ts: false } }],
    render: function (s, ctx) {
      var n = +s.n, xs = ctx.memo('f' + s.dist + s.seed + n, function () { var a = QC.sample(s.dist, n, s.seed); for (var i = 0; i < a.length; i++) a[i] *= 0.004; return a; });
      var amax = QC.absmax(xs), tscale = s.ts ? amax / (6 * 448) : 1;
      var fm = [['INT4 per-tensor', QC.qSymArr(xs, amax, 4), 4 + 32 / n], ['INT4 g128 (FP16 scale)', QC.quantMatrix(xs, 1, n, 4, 'group', 128, { fp16Scale: true }).W, 4.125], ['INT4 g32 (FP16 scale)', QC.quantMatrix(xs, 1, n, 4, 'group', 32, { fp16Scale: true }).W, 4.5], ['MXFP4 (E8M0 per 32)', QC.quantMatrix(xs, 1, n, 4, 'mx').W, 4.25], ['NVFP4 (E4M3 per 16' + (s.ts ? ' + FP32' : '') + ')', QC.quantMatrix(xs, 1, n, 4, 'nvfp4', 16, { tensorScale: tscale }).W, 4.5 + (s.ts ? 32 / n : 0)]];
      var clipMX = 0; for (var b = 0; b < n; b += 32) { var am = QC.absmax(xs.subarray(b, b + 32)), sc = Math.pow(2, Math.floor(Math.log2(am)) - 2); for (var j = b; j < b + 32; j++) if (Math.abs(xs[j]) / sc > 6) clipMX++; }
      var W = ctx.W(340, 900), H = 40 + fm.length * 34, res = fm.map(function (f) { return [f[0], QC.sqnrDb(xs, f[1]), f[2]]; }), x = K.lin(0, Math.max.apply(null, res.map(function (q) { return q[1]; })) + 4, 210, W - 70), svg = '';
      res.forEach(function (q, k) { var yy = 16 + k * 34; svg += K.text(10, yy + 15, q[0], 'k-txt') + K.rect(210, yy + 2, x(Math.max(0, q[1])) - 210, 20, ['f5', 'f4', 'f4', 'f2', 'f1'][k], K.op(0.8)) + K.text(x(Math.max(0, q[1])) + 6, yy + 16, K.f(q[1], 1) + ' dB · ' + K.f(q[2], 3) + ' b/w', 'k-lab'); });
      return { html: K.svg(W, H, svg), read: [['MXFP4 values clipped by its power-of-two scale', clipMX + ' (' + K.f(clipMX / n * 100, 2) + '%)', clipMX ? 'bad' : ''], ['NVFP4 − MXFP4', K.f(res[4][1] - res[3][1], 2) + ' dB', 'acc']], note: 'MXFP4 rounds each block scale <b>down</b> to a power of two (shared exponent = ⌊log₂ amax⌋ − 2), so the block max lands anywhere in [4, 8) — and E2M1 tops out at 6: values above 6·scale clip. NVFP4 spends 8 bits on an E4M3 scale per 16 values, which lands the max close to 6 and halves the block; the per-tensor FP32 scale keeps those E4M3 scales inside their range (Chapter 29).' };
    }
  });

  // ---------------------------------------------------------- fp8scale
  QL.lab('fp8scale', {
    title: 'FP8 training: delayed scaling and its amax history',
    seed: true,
    controls: [
      { k: 'hist', t: 'select', l: 'amax history length', o: [['1', '1'], ['16', '16'], ['128', '128'], ['1024', '1024']], v: '16' },
      { k: 'margin', t: 'range', l: 'margin (powers of two)', min: 0, max: 3, v: 0 },
      { k: 'spike', t: 'range', l: 'spike probability', min: 0, max: 0.05, step: 0.001, v: 0.01 },
      { k: 'growth', t: 'range', l: 'drift per 100 steps', min: 0, max: 2, step: 0.05, v: 0.4 },
      { k: 'fmt', t: 'seg', l: 'format', o: [['e4m3', 'E4M3 (448)'], ['e5m2', 'E5M2 (57344)']], v: 'e4m3' }
    ],
    tries: [{ t: 'History of 1: every spike overflows the next step’s… no — the current step', s: { hist: '1', spike: 0.02 } }, { t: 'Long history: safe from spikes but wastes range after one', s: { hist: '1024', spike: 0.02 } }, { t: 'Margin 2: fewer overflows, coarser everything', s: { margin: 2 } }],
    render: function (s, ctx) {
      var T = 600, r = QC.rng(s.seed), amax = [], i, Hn = +s.hist, fmax = s.fmt === 'e4m3' ? 448 : 57344, minN = s.fmt === 'e4m3' ? Math.pow(2, -6) : Math.pow(2, -14);
      var lvl = 1; for (i = 0; i < T; i++) { lvl *= Math.pow(2, s.growth / 100) * Math.exp(0.05 * QC.randn(r)); amax.push(lvl * (r() < s.spike ? 6 + 10 * r() : 1)); }
      var scale = [], over = 0, under = 0, util = 0;
      for (i = 0; i < T; i++) {
        var h = 0; for (var k = Math.max(0, i - Hn); k < i; k++) h = Math.max(h, amax[k]); if (i === 0) h = amax[0];
        var sc = fmax / (h * Math.pow(2, s.margin)); scale.push(sc);
        var top = amax[i] * sc; if (top > fmax) over++; util += Math.log2(Math.min(fmax, top) / fmax);
        if (amax[i] * sc * 1e-3 < minN) under++;
      }
      var W = ctx.W(340, 900), H = 230, m = frame(W, H, { l: 50 }), x = K.lin(0, T, m.l, W - m.r), rep = scale.map(function (v) { return fmax / v; }), all = amax.concat(rep), y = K.log(Math.min.apply(null, all) * 0.7, Math.max.apply(null, all) * 1.4, H - m.b, m.t);
      var svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xl: 'training step', yl: 'value (log)', yf: function (v) { return K.f(v, 1); } });
      svg += K.path(rep.map(function (v, k) { return [x(k), y(v)]; }), 'ln s2') + K.path(amax.map(function (v, k) { return [x(k), y(v)]; }), 'ln s1 thin');
      amax.forEach(function (v, k) { if (v * scale[k] > fmax) svg += K.circle(x(k), y(v), 3, 'fb'); });
      svg += K.legend([{ t: 'tensor amax this step', c: 's1' }, { t: 'largest value FP8 can hold (from history)', c: 's2' }, { t: 'overflow → saturates', c: 'fb', box: 1 }], m.l + 8, m.t + 10);
      return { html: K.svg(W, H, svg), read: [['overflow steps', over + ' / ' + T, over ? 'bad' : 'good'], ['mean headroom wasted', K.f(-util / T, 2) + ' octaves'], ['format max', String(fmax)]], note: 'Delayed scaling (Transformer Engine) computes this step’s scale from the max of the last N steps’ amax, so the scale is known before the matmul runs. A spike larger than anything in the history <b>saturates</b>; a long history keeps one old spike’s range for N steps and wastes resolution. Per-tensor “current” scaling and per-block MXFP8 scaling remove the lag at the cost of an extra reduction (Chapter 29).' };
    }
  });

  // ----------------------------------------------------------- ternary
  QL.lab('ternary', {
    title: 'Ternary weights: absmean, thresholds and sparsity',
    seed: true,
    controls: [
      { k: 'dist', t: 'select', l: 'weights', o: [['gauss', 'Gaussian'], ['laplace', 'Laplace'], ['heavy', 'Student-t']], v: 'laplace' },
      { k: 'how', t: 'seg', l: 'method', o: [['absmean', 'BitNet b1.58 absmean'], ['twn', 'TWN threshold']], v: 'absmean' },
      { k: 'thr', t: 'range', l: 'TWN threshold ÷ mean|W|', min: 0.2, max: 1.5, step: 0.05, v: 0.7, show: function (s) { return s.how === 'twn'; } }
    ],
    tries: [{ t: 'Absmean: threshold at γ/2, scale γ', s: { how: 'absmean' } }, { t: 'TWN at 0.7·mean|W| with a least-squares scale', s: { how: 'twn', thr: 0.7 } }],
    render: function (s, ctx) {
      var Wv = ctx.memo('t' + s.dist + s.seed, function () { return QC.sample(s.dist, 20000, s.seed); }), T = QC.ternarize(Wv, s.how, s.thr), i2 = QC.qSymArr(Wv, QC.calibrate(Wv, 'mse', 2), 2);
      var mx = QC.percentileAbs(Wv, 99.9), W = ctx.W(340, 900), H = 200, m = frame(W, H, { l: 20, b: 26 }), x = K.lin(-mx, mx, m.l, W - m.r), hb = K.bins(Wv, 120, -mx, mx), hm = Math.max.apply(null, hb), svg = '';
      var thr = s.how === 'twn' ? s.thr * T.gamma : 0.5 * T.gamma;
      svg += K.rect(x(-thr), m.t, x(thr) - x(-thr), H - m.b - m.t, 'k-sunk');
      for (var i = 0; i < 120; i++) svg += K.rect(x(-mx + i * 2 * mx / 120), H - m.b - (H - m.b - m.t - 16) * hb[i] / hm, (W - m.l - m.r) / 120 - 0.3, (H - m.b - m.t - 16) * hb[i] / hm, 'k-ink4', K.op(0.6));
      [-T.alpha, 0, T.alpha].forEach(function (v) { svg += K.line(x(v), m.t, x(v), H - m.b, 'ln sa bold'); });
      svg += K.axes({ x: x, y: K.lin(0, 1, H - m.b, m.t), w: W, h: H, m: m, yt: [] }) + K.text(x(0), m.t + 10, 'zeroed: |w| < ' + K.f(thr, 3), 'k-lab', 'middle');
      return { html: K.svg(W, H, svg), read: [['zeros (sparsity)', K.f(T.zeroFrac * 100, 1) + '%', 'acc'], ['scale', K.f(T.alpha, 4)], ['ternary SQNR', K.f(T.sqnr, 2) + ' dB'], ['INT2 (MSE clip) SQNR', K.f(QC.sqnrDb(Wv, i2), 2) + ' dB'], ['information', 'log₂3 = 1.585 bits']], note: 'Post-training, ternarizing a trained network’s weights loses ~6–10 dB and destroys it — which is why BitNet b1.58 <b>trains</b> with ternary weights from the start, applying absmean quantization in every forward pass with an STE. Its multiplications become additions and subtractions, and one-third or more of the weights are exact zeros (Chapter 30).' };
    }
  });

  // ----------------------------------------------------------- kvquant
  QL.lab('kvquant', {
    title: 'KV-cache quantization: keys per-channel, values per-token',
    seed: true,
    controls: [
      { k: 'bits', t: 'seg', l: 'bits', o: [['2', 'INT2'], ['4', 'INT4'], ['8', 'INT8']], v: '2' },
      { k: 'kmode', t: 'seg', l: 'key scales', o: [['token', 'per-token'], ['channel', 'per-channel']], v: 'channel' },
      { k: 'vmode', t: 'seg', l: 'value scales', o: [['token', 'per-token'], ['channel', 'per-channel']], v: 'token' },
      { k: 'res', t: 'range', l: 'recent tokens kept in FP16', min: 0, max: 128, step: 8, v: 32 },
      { k: 'kout', t: 'range', l: 'key outlier-channel magnitude', min: 1, max: 20, v: 8 }
    ],
    tries: [{ t: 'KIVI’s choice: K per-channel, V per-token, at 2 bits', s: { bits: '2', kmode: 'channel', vmode: 'token' } }, { t: 'Swap them: K per-token suffers from channel outliers', s: { bits: '2', kmode: 'token', vmode: 'channel' } }, { t: 'No residual window at 2 bits', s: { res: 0 } }],
    render: function (s, ctx) {
      var T = 512, d = 64, r = QC.rng(s.seed), Kx = new Float64Array(T * d), Vx = new Float64Array(T * d), i, j, bits = +s.bits, oc = [5, 23, 40];
      for (i = 0; i < T; i++) for (j = 0; j < d; j++) { Kx[i * d + j] = QC.randn(r) * (oc.indexOf(j) >= 0 ? s.kout : 1) + (oc.indexOf(j) >= 0 ? s.kout * 0.5 : 0); Vx[i * d + j] = QC.randn(r) * Math.exp(0.4 * QC.randn(r)); }
      function quant(M, mode) {
        var o = new Float64Array(M.length), q = T - s.res;
        if (mode === 'token') for (i = 0; i < q; i++) { var row = M.subarray(i * d, (i + 1) * d), lo = Math.min.apply(null, row), hi = Math.max.apply(null, row), p = QC.qparams(lo, hi, bits, {}); for (j = 0; j < d; j++) o[i * d + j] = QC.dequant(QC.quant(M[i * d + j], p), p); }
        else for (j = 0; j < d; j++) for (var g0 = 0; g0 < q; g0 += 32) { var lo2 = Infinity, hi2 = -Infinity, k; for (k = g0; k < Math.min(q, g0 + 32); k++) { lo2 = Math.min(lo2, M[k * d + j]); hi2 = Math.max(hi2, M[k * d + j]); } var p2 = QC.qparams(lo2, hi2, bits, {}); for (k = g0; k < Math.min(q, g0 + 32); k++) o[k * d + j] = QC.dequant(QC.quant(M[k * d + j], p2), p2); }
        for (i = q; i < T; i++) for (j = 0; j < d; j++) o[i * d + j] = M[i * d + j];
        return o;
      }
      var Kq = quant(Kx, s.kmode), Vq = quant(Vx, s.vmode), errS = 0, sigS = 0, out = 0, oerr = 0;
      for (var t = 0; t < 24; t++) {
        var qv = new Float64Array(d); for (j = 0; j < d; j++) qv[j] = QC.randn(r);
        var sc = new Float64Array(T), scq = new Float64Array(T); for (i = 0; i < T; i++) { var a = 0, b = 0; for (j = 0; j < d; j++) { a += qv[j] * Kx[i * d + j]; b += qv[j] * Kq[i * d + j]; } sc[i] = a / 8; scq[i] = b / 8; errS += (a - b) * (a - b) / 64; sigS += a * a / 64; }
        var p = QC.softmax(sc), pq = QC.softmax(scq); for (j = 0; j < d; j++) { var o1 = 0, o2 = 0; for (i = 0; i < T; i++) { o1 += p[i] * Vx[i * d + j]; o2 += pq[i] * Vq[i * d + j]; } out += o1 * o1; oerr += (o1 - o2) * (o1 - o2); }
      }
      var W = ctx.W(340, 900), half = (W - 12) / 2, rows = 48, mk = function (M, t) { var sub = new Float64Array(rows * d); for (i = 0; i < rows; i++) for (j = 0; j < d; j++) sub[i * d + j] = Math.abs(M[i * 8 * d + j]); return K.text(0, 11, t, 'k-tit') + K.heat(sub, rows, d, { x: 0, y: 16, cw: half / d, ch: 2.6, seq: '--c3' }); };
      var bitsTot = bits + 32 / 32;
      return { html: '<div class="two">' + K.svg(half, rows * 2.6 + 20, mk(Kx, 'keys |K|: tokens ↓ channels → (outlier channels)')) + K.svg(half, rows * 2.6 + 20, mk(Vx, 'values |V|: no channel structure')) + '</div>', read: [['score SQNR (q·K)', K.f(db(sigS, errS), 1) + ' dB'], ['attention-output SQNR', K.f(db(out, oerr), 1) + ' dB', db(out, oerr) > 20 ? 'good' : 'bad'], ['KV bits/element (+FP16 scale & zero per 32)', K.f(bitsTot, 2)], ['vs FP16', K.f(16 / bitsTot, 1) + '× smaller']], note: 'Keys carry outliers in fixed <b>channels</b> (a by-product of RoPE and of the projection weights), so a per-channel scale — grouped along tokens — isolates them. Values have no channel structure but matter per token, because the attention output is a per-token weighted sum. KIVI and KVQuant both land on per-channel K, per-token V, plus a small window of recent tokens kept in full precision (Chapter 31).' };
    }
  });

  // ------------------------------------------------------------- qlora
  QL.lab('qlora', {
    title: 'The merge trap: re-quantizing a merged LoRA adapter',
    seed: true,
    controls: [
      { k: 'mag', t: 'range', l: 'adapter magnitude ÷ NF4 step', min: 0.05, max: 3, step: 0.05, v: 0.4 },
      { k: 'rank', t: 'select', l: 'LoRA rank r', o: [['4', '4'], ['16', '16'], ['64', '64']], v: '16' },
      { k: 'fmt', t: 'seg', l: 're-quantize to', o: [['nf4', 'NF4'], ['int4', 'INT4 g64'], ['int8', 'INT8']], v: 'nf4' }
    ],
    tries: [{ t: 'Small adapter: most of it rounds away when merged into NF4', s: { mag: 0.3, fmt: 'nf4' } }, { t: 'Merge into INT8 instead: the adapter survives', s: { mag: 0.3, fmt: 'int8' } }],
    render: function (s, ctx) {
      var R = 64, C = 256, r = QC.rng(s.seed), W0 = new Float64Array(R * C), i, j, k, rank = +s.rank;
      for (i = 0; i < W0.length; i++) W0[i] = QC.randn(r) * 0.02;
      function nf4(M) { var o = new Float64Array(M.length); for (var b = 0; b < M.length; b += 64) { var am = QC.absmax(M.subarray(b, b + 64)) || 1; for (var t = b; t < b + 64; t++) o[t] = QC.nearest(M[t] / am, QC.NF4) * am; } return o; }
      function rq(M) { return s.fmt === 'nf4' ? nf4(M) : s.fmt === 'int4' ? QC.quantMatrix(M, R, C, 4, 'group', 64).W : QC.quantMatrix(M, R, C, 8, 'channel').W; }
      var Q0 = nf4(W0), stepEst = 0.02 * 3 * 0.15, A = new Float64Array(rank * C), B = new Float64Array(R * rank);
      for (i = 0; i < A.length; i++) A[i] = QC.randn(r); for (i = 0; i < B.length; i++) B[i] = QC.randn(r);
      var D = QC.matmul(B, A, R, rank, C), dn = Math.sqrt(QC.mse(D, new Float64Array(D.length))), sc = s.mag * stepEst / dn; for (i = 0; i < D.length; i++) D[i] *= sc;
      var M = new Float64Array(D.length); for (i = 0; i < M.length; i++) M[i] = Q0[i] + D[i];
      var Mq = rq(M), lost = 0, dpow = 0, changed = 0; for (i = 0; i < M.length; i++) { lost += (Mq[i] - M[i]) * (Mq[i] - M[i]); dpow += D[i] * D[i]; if (Math.abs(Mq[i] - Q0[i]) > 1e-12) changed++; }
      var kept = 0; for (i = 0; i < M.length; i++) kept += (Mq[i] - Q0[i]) * D[i]; kept /= dpow;
      var W = ctx.W(340, 900), H = 120, x = K.lin(0, 1.2, 200, W - 60), rowsV = [['adapter kept, separate (serve Q(W₀) + BA)', 1, 'f2'], ['adapter kept, merged in BF16', 1, 'f2'], ['adapter kept, merged and re-quantized', Math.max(0, kept), 'f5']], svg = '';
      rowsV.forEach(function (q, k2) { var yy = 10 + k2 * 34; svg += K.text(10, yy + 15, q[0], 'k-txt') + K.rect(x(0), yy + 2, x(Math.min(1.2, q[1])) - x(0), 20, q[2], K.op(0.8)) + K.text(x(Math.min(1.2, q[1])) + 6, yy + 16, K.f(q[1] * 100, 0) + '%', 'k-lab'); });
      void j; void k;
      return { html: K.svg(W, H, svg), read: [['adapter projection kept', K.f(kept * 100, 1) + '%', kept < 0.6 ? 'bad' : 'good'], ['weights whose code changed', K.f(changed / M.length * 100, 1) + '%'], ['re-quantization error ÷ adapter', K.f(Math.sqrt(lost / dpow), 2)]], note: 'QLoRA trains a BF16 adapter on top of a frozen NF4 base. If you merge BA into the dequantized base and quantize again, every weight whose update is smaller than about half an NF4 step snaps back to its old code — the fine-tune silently disappears. Serve the adapter separately, merge into a higher-precision format, or train with QA-LoRA so the merge stays on the grid (Chapter 32).' };
    }
  });

  // ------------------------------------------------------------ moecal
  QL.lab('moecal', {
    title: 'MoE calibration: rare experts see almost no tokens',
    seed: true,
    controls: [
      { k: 'E', t: 'select', l: 'experts', o: [['8', '8'], ['64', '64'], ['128', '128'], ['256', '256']], v: '128' },
      { k: 'topk', t: 'select', l: 'top-k', o: [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8']], v: '8' },
      { k: 'ltok', t: 'range', l: 'calibration tokens (log₂)', min: 12, max: 22, v: 18, f: function (v) { return Math.pow(2, v).toLocaleString(); } },
      { k: 'skew', t: 'range', l: 'routing skew (Zipf exponent)', min: 0, max: 1.5, step: 0.05, v: 0.8 },
      { k: 'd', t: 'select', l: 'expert input dim (Hessian rank needs ≥ d tokens)', o: [['2048', '2048'], ['4096', '4096'], ['7168', '7168']], v: '2048' }
    ],
    tries: [{ t: '128 experts, 256K tokens, skewed routing: the tail is starved', s: { E: '128', ltok: 18, skew: 1 } }, { t: 'Balanced routing helps a lot', s: { skew: 0 } }],
    render: function (s, ctx) {
      var E = +s.E, k = +s.topk, Ntok = Math.pow(2, s.ltok), d = +s.d, w = [], i, sum = 0;
      for (i = 0; i < E; i++) { w.push(1 / Math.pow(i + 1, s.skew)); sum += w[i]; }
      var cnt = w.map(function (v) { return Ntok * k * v / sum; }), starved = cnt.filter(function (c) { return c < d; }).length;
      var W = ctx.W(340, 900), H = 220, m = frame(W, H, { l: 54 }), x = K.lin(0, E, m.l, W - m.r), y = K.log(Math.max(1, Math.min.apply(null, cnt) * 0.5), Math.max.apply(null, cnt) * 2, H - m.b, m.t), bw = (W - m.l - m.r) / E, svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xt: [], xl: 'expert (sorted by routing frequency)', yl: 'calibration tokens', yf: function (v) { return v >= 1e3 ? K.f(v / 1e3, 0) + 'k' : K.f(v, 0); } });
      cnt.forEach(function (c, q) { svg += K.rect(x(q) + 0.3, y(c), Math.max(0.6, bw - 0.6), H - m.b - y(c), c < d ? 'f5' : 'f2', K.op(0.8)); });
      svg += K.line(m.l, y(d), W - m.r, y(d), 'ln si dash') + K.text(W - m.r - 4, y(d) - 4, 'd = ' + d + ' (full-rank H needs ≥ d tokens)', 'k-lab', 'end');
      return { html: K.svg(W, H, svg), read: [['tokens routed (× top-k)', (Ntok * k).toLocaleString()], ['rarest expert', K.f(Math.min.apply(null, cnt), 0) + ' tokens'], ['experts with rank-deficient H', starved + ' of ' + E, starved ? 'bad' : 'good']], note: 'A GPTQ-style Hessian H = 2XXᵀ for an expert is rank-deficient until that expert has seen at least d calibration tokens; dampening then does most of the work and the update degenerates toward RTN. With fine-grained MoEs (128–256 experts, top-8) and skewed routing, the tail experts need far more calibration data than a dense model — or routing-aware sampling (Chapter 33).' };
    }
  });

  // ---------------------------------------------------------- convgemm
  QL.lab('convgemm', {
    title: 'A convolution is a GEMM: where GPTQ’s groups land',
    seed: true,
    controls: [
      { k: 'cin', t: 'select', l: 'input channels C_in', o: [['16', '16'], ['64', '64'], ['256', '256']], v: '64' },
      { k: 'k', t: 'seg', l: 'kernel k×k', o: [['1', '1×1'], ['3', '3×3'], ['7', '7×7']], v: '3' },
      { k: 'dw', t: 'check', l: 'depthwise (one channel per filter)', v: false },
      { k: 'g', t: 'select', l: 'group size g', o: [['32', '32'], ['64', '64'], ['128', '128']], v: '128' },
      { k: 'hw', t: 'select', l: 'output feature map', o: [['14', '14×14'], ['56', '56×56']], v: '14' }
    ],
    tries: [{ t: '3×3 conv, 64 channels: K = 576, 4.5 groups of 128 per row', s: { cin: '64', k: '3', g: '128' } }, { t: 'Depthwise 3×3: K = 9 — grouping is meaningless', s: { dw: true, k: '3' } }],
    render: function (s, ctx) {
      var cin = s.dw ? 1 : +s.cin, k = +s.k, Kd = cin * k * k, g = +s.g, ngr = Math.ceil(Kd / g), pos = (+s.hw) * (+s.hw), W = ctx.W(340, 900), H = 150, svg = '';
      var x0 = 20, wd = W - 40, cw = wd / Kd, cols = ['f1', 'f2', 'f3', 'f4', 'f6'];
      for (var q = 0; q < ngr; q++) { var a = q * g, b = Math.min(Kd, (q + 1) * g); svg += K.rect(x0 + a * cw, 40, (b - a) * cw - 1, 40, cols[q % 5], K.op(0.55)); if ((b - a) * cw > 46) svg += K.text(x0 + (a + b) / 2 * cw, 64, 'group ' + q, 'k-lab', 'middle'); }
      if (!s.dw) for (var c = 0; c <= cin; c += Math.max(1, cin / 8)) svg += K.line(x0 + c * k * k * cw, 84, x0 + c * k * k * cw, 92, 'k-ax');
      svg += K.text(x0, 28, 'one output channel’s weights, unfolded: W[o, :] has K = C_in·k·k = ' + Kd + ' entries (ticks: channel boundaries)', 'k-lab') + K.text(x0, 112, 'im2col turns each of the ' + pos + ' output positions per image into one column of X: Hessian samples per image = ' + pos, 'k-lab');
      return { html: K.svg(W, H, svg), read: [['GEMM input dim K', String(Kd)], ['groups per output channel', K.f(Kd / g, 2), Kd < g ? 'bad' : ''], ['Hessian H size', Kd + ' × ' + Kd], ['calibration columns per image', String(pos), 'good']], note: s.dw ? 'A depthwise filter has only k² = ' + Kd + ' weights: per-group scales collapse to per-channel, and a ' + Kd + '×' + Kd + ' Hessian gives GPTQ almost nothing to redistribute error across. This is the case where LLM methods do not transfer (Chapter 34).' : 'Unfold a conv with im2col and its weight becomes a C_out × (C_in·k²) matrix — exactly the shape GPTQ and AWQ operate on, grouped along the input dimension. Every spatial position is a calibration sample, so one image gives hundreds of Hessian columns (Chapter 34).' };
    }
  });
})();
