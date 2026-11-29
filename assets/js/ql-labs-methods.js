/* ==========================================================================
   Quantization — labs, Parts II–III (methods, CNNs and vision)
   ========================================================================== */
(function () {
  'use strict';
  var QC = window.QC, QL = window.QL, K = QL.K;
  function frame(W, H, m) { m = m || {}; return { l: m.l == null ? 46 : m.l, r: m.r == null ? 14 : m.r, t: m.t == null ? 14 : m.t, b: m.b == null ? 30 : m.b }; }
  function bars(vals, x0, y0, w, h, cls, ymin, ymax, logy) {
    var n = vals.length, bw = w / n, s = '', y = logy ? K.log(ymin, ymax, y0 + h, y0) : K.lin(ymin, ymax, y0 + h, y0);
    for (var i = 0; i < n; i++) { var v = Math.max(ymin, Math.min(ymax, vals[i])); s += K.rect(x0 + i * bw + 0.5, y(v), Math.max(0.5, bw - 1), y0 + h - y(v), typeof cls === 'function' ? cls(i) : cls, K.op(0.8)); }
    return { s: s, y: y };
  }

  // ------------------------------------------------------------- axes
  var AXES = [['data', 'Data needed', ['none', 'calib', 'recon', 'train']], ['time', 'When', ['ptq', 'qaft', 'qat', 'native']], ['act', 'Activations', ['none', 'dynamic', 'static']], ['grid', 'Grid', ['uniform', 'float', 'nonuniform', 'codebook']], ['bits', 'Bit allocation', ['fixed', 'searched']], ['xform', 'Transform first', ['none', 'equalize', 'rotate', 'learned']]];
  QL.lab('axes', {
    title: 'The method space: six axes, every method a point',
    wide: true,
    controls: [{ k: 'hl', t: 'select', l: 'highlight a method', o: [['', '— all —']], v: '' }, { k: 'fam', t: 'seg', l: 'colour by', o: [['class', 'class'], ['target', 'what it quantizes']], v: 'class' }],
    init: function (s, ctx) {
      fetch((window.QL.base || '') + '/assets/data/methods.json').then(function (r) { return r.json(); }).then(function (j) {
        ctx.methods = j.methods || []; var sel = ctx.el.querySelector('.ctl[data-k="hl"] select');
        ctx.methods.forEach(function (m) { var o = document.createElement('option'); o.value = m.id; o.textContent = m.name + ' (' + m.year + ')'; sel.appendChild(o); });
        ctx.render();
      }).catch(function () { ctx.methods = []; ctx.render(); });
    },
    render: function (s, ctx) {
      var M = ctx.methods; if (!M) return { html: '<p class="lab-note">Loading the method index…</p>' };
      var W = ctx.W(380, 1100), H = 330, m = { l: 20, r: 20, t: 34, b: 20 }, nA = AXES.length, xs = function (i) { return m.l + 70 + i * (W - m.l - m.r - 140) / (nA - 1); }, svg = '';
      AXES.forEach(function (a, i) { var X = xs(i); svg += K.line(X, m.t, X, H - m.b, 'k-ax') + K.text(X, m.t - 18, a[1], 'k-tit', 'middle'); a[2].forEach(function (v, k) { var Y = m.t + 10 + k * (H - m.t - m.b - 20) / (a[2].length - 1); svg += K.text(X + (i === nA - 1 ? 6 : -6), Y + 3, v, 'k-lab', i === nA - 1 ? 'start' : 'end'); }); });
      var cls = { ptq: 's1', recon: 's2', qat: 's3', transform: 's6', format: 's4', codebook: 's5' }, tcls = { W: 's1', WA: 's3', KV: 's2', WAKV: 's5', G: 's6' };
      M.forEach(function (meth) {
        var pts = []; AXES.forEach(function (a, i) { var v = meth.axes && meth.axes[a[0]], k = a[2].indexOf(v); if (k < 0) k = 0; pts.push([xs(i), m.t + 10 + k * (H - m.t - m.b - 20) / (a[2].length - 1) + ((meth.id.length * 7) % 9 - 4)]); });
        var hl = s.hl === meth.id, c = s.fam === 'class' ? (cls[meth.family] || 'si3') : (tcls[meth.target] || 'si3');
        svg += K.path(pts, 'ln ' + c + (hl ? ' bold' : ' thin'), ' stroke-opacity="' + (s.hl ? (hl ? 1 : 0.1) : 0.45) + '"');
        if (hl) svg += K.text(pts[0][0] - 8, pts[0][1] + 3, meth.name, 'k-tit', 'end');
      });
      var h = M.filter(function (x) { return x.id === s.hl; })[0];
      return { html: K.svg(W, H, svg), read: h ? [['method', h.name], ['class', h.class], ['quantizes', h.target], ['bits', String(h.bits)], ['chapter', h.ch.split('_')[0]]] : [['methods plotted', String(M.length)]], note: h ? K.esc(h.what || '') : 'Each line is one method from <a href="appendix_c_method_index.html">Appendix C</a>. Methods that look unrelated in the PTQ/QAT picture often share most coordinates — GPTQ and AdaRound differ mainly in the <em>Grid</em> and cost, not the axes. Pick one to highlight.' };
    }
  });

  // ---------------------------------------------------------- dynamic
  QL.lab('dynamic', {
    title: 'Static vs dynamic activation scales, token by token',
    seed: true,
    controls: [
      { k: 'spread', t: 'range', l: 'token-to-token magnitude spread', min: 0, max: 2, step: 0.05, v: 0.9 },
      { k: 'bits', t: 'seg', l: 'activation bits', o: [['4', 'INT4'], ['8', 'INT8']], v: '8' },
      { k: 'cal', t: 'seg', l: 'static calibration', o: [['max', 'max'], ['p999', 'p99.9']], v: 'max' },
      { k: 'shift', t: 'range', l: 'deployment shift (× calibration magnitude)', min: 0.25, max: 4, step: 0.05, v: 1 },
      { k: 'N', t: 'range', l: 'output features N (for cost)', min: 64, max: 16384, step: 64, v: 4096 }
    ],
    tries: [{ t: 'Wide token spread at INT8: the quietest tokens lose almost everything under one static scale', s: { spread: 1.4, bits: '8' } }, { t: 'Inputs 3× larger than calibration: static clips, dynamic adapts', s: { shift: 3 } }, { t: 'Inputs 4× smaller: static wastes bits', s: { shift: 0.25 } }],
    render: function (s, ctx) {
      var T = 64, C = 256, bits = +s.bits, r = QC.rng(s.seed), sc = [], X = [], i, j;
      for (i = 0; i < T; i++) sc.push(Math.exp(s.spread * QC.randn(r)));
      for (i = 0; i < T; i++) { var row = new Float64Array(C); for (j = 0; j < C; j++) row[j] = QC.randn(r) * sc[i]; X.push(row); }
      var calib = []; for (i = 0; i < T; i++) for (j = 0; j < C; j++) calib.push(X[i][j]);
      var cS = s.cal === 'max' ? QC.absmax(calib) : QC.percentileAbs(calib, 99.9), st = [], dy = [];
      for (i = 0; i < T; i++) { var xr = X[i].map(function (v) { return v * s.shift; }); st.push(QC.sqnrDb(xr, QC.qSymArr(xr, cS, bits))); dy.push(QC.sqnrDb(xr, QC.qSymArr(xr, QC.absmax(xr), bits))); }
      var W = ctx.W(340, 900), H = 240, m = frame(W, H, { l: 44 }), lo = Math.min(Math.min.apply(null, st), Math.min.apply(null, dy)) - 2, hi = Math.max(Math.max.apply(null, dy), Math.max.apply(null, st)) + 2;
      var x = K.lin(0, T, m.l, W - m.r), y = K.lin(lo, hi, H - m.b, m.t), svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xl: 'token (sorted by magnitude)', yl: 'SQNR (dB)', xt: [] });
      var ord = sc.map(function (v, k) { return k; }).sort(function (a, b) { return sc[a] - sc[b]; }), bw = (W - m.l - m.r) / T;
      ord.forEach(function (k, p) { svg += K.rect(x(p) + 1, y(Math.max(lo, dy[k])), bw / 2 - 1, H - m.b - y(Math.max(lo, dy[k])), 'f2', K.op(0.8)) + K.rect(x(p) + bw / 2, y(Math.max(lo, st[k])), bw / 2 - 1, H - m.b - y(Math.max(lo, st[k])), 'f5', K.op(0.8)); });
      svg += K.legend([{ t: 'dynamic per-token', c: 'f2', box: 1 }, { t: 'static per-tensor', c: 'f5', box: 1 }], m.l + 8, m.t + 10);
      var mean = function (a) { return a.reduce(function (p, q) { return p + q; }, 0) / a.length; };
      return { html: K.svg(W, H, svg), read: [['mean SQNR, dynamic', K.f(mean(dy), 1) + ' dB', 'good'], ['mean SQNR, static', K.f(mean(st), 1) + ' dB'], ['worst token, static', K.f(Math.min.apply(null, st), 1) + ' dB', 'bad'], ['dynamic cost: extra ops per token', C + ' (max) + ' + C + ' (scale)'], ['…as a fraction of the matmul', K.f(2 * C / (2 * C * s.N) * 100, 4) + '%']], note: 'A dynamic per-token scale is one max-reduction over the hidden size per token: against a C×N matmul it is ≈ 1/N of the work, which is why every LLM W8A8 and FP8 recipe can afford it. On a latency-critical CNN with small channel counts and fused integer kernels, that reduction breaks the fusion — static scales win there (Chapter 9).' };
    }
  });

  // --------------------------------------------------------------- cle
  QL.lab('cle', {
    title: 'Cross-layer equalization: rebalancing two layers through a ReLU',
    seed: true,
    controls: [
      { k: 'spread', t: 'range', l: 'per-channel range spread in layer 1', min: 0, max: 2.5, step: 0.05, v: 1.6 },
      { k: 'bits', t: 'range', l: 'bits (per-tensor weights)', min: 3, max: 8, v: 6 },
      { k: 'apply', t: 'check', l: 'apply equalization', v: true }
    ],
    tries: [{ t: 'Depthwise-like spread: layer-1 ranges span 100×', s: { spread: 2.2, apply: false } }, { t: 'Equalize: both layers’ ranges meet in the middle', s: { spread: 2.2, apply: true } }],
    render: function (s, ctx) {
      var c = 32, inD = 16, outD = 24, N = 512, r = QC.rng(s.seed), W1 = new Float64Array(c * inD), W2 = new Float64Array(outD * c), X = new Float64Array(inD * N), i, j, n;
      for (i = 0; i < c; i++) { var g = Math.exp(s.spread * QC.randn(r)); for (j = 0; j < inD; j++) W1[i * inD + j] = QC.randn(r) * 0.2 * g; }
      for (i = 0; i < outD; i++) for (j = 0; j < c; j++) W2[i * c + j] = QC.randn(r) * 0.2 * Math.exp(0.3 * QC.randn(r));
      for (i = 0; i < X.length; i++) X[i] = QC.randn(r);
      var cl = QC.cleScales(W1, W2, c, inD, outD), A1 = Float64Array.from(W1), A2 = Float64Array.from(W2);
      if (s.apply) { for (i = 0; i < c; i++) for (j = 0; j < inD; j++) A1[i * inD + j] /= cl.s[i]; for (i = 0; i < outD; i++) for (j = 0; j < c; j++) A2[i * c + j] *= cl.s[j]; }
      function net(Wa, Wb) { var H1 = QC.matmul(Wa, X, c, inD, N); for (var k = 0; k < H1.length; k++) H1[k] = Math.max(0, H1[k]); return QC.matmul(Wb, H1, outD, c, N); }
      var Y = net(W1, W2), q1 = QC.qSymArr(A1, QC.absmax(A1), s.bits), q2 = QC.qSymArr(A2, QC.absmax(A2), s.bits), Yq = net(q1, q2);
      var r1 = [], r2 = []; for (i = 0; i < c; i++) { var a = 0, b = 0; for (j = 0; j < inD; j++) a = Math.max(a, Math.abs(A1[i * inD + j])); for (j = 0; j < outD; j++) b = Math.max(b, Math.abs(A2[j * c + i])); r1.push(a); r2.push(b); }
      var W = ctx.W(340, 900), H = 220, half = (W - 16) / 2, all = r1.concat(r2), lo = Math.min.apply(null, all) * 0.8, hi = Math.max.apply(null, all) * 1.2;
      var p1 = bars(r1, 40, 24, half - 50, H - 50, 'f1', lo, hi, true), p2 = bars(r2, 40, 24, half - 50, H - 50, 'f3', lo, hi, true);
      var ax = function (yy) { return K.ticks(0, 1, 1).length && K.logTicks(lo, hi).map(function (v) { return K.text(36, yy(v) + 3, v >= 1 ? K.f(v, 0) : v.toExponential(0), 'k-lab', 'end'); }).join(''); };
      var sv1 = K.text(40, 14, 'layer 1: range of each output channel', 'k-tit') + p1.s + ax(p1.y), sv2 = K.text(40, 14, 'layer 2: range of each input channel', 'k-tit') + p2.s + ax(p2.y);
      var cov = function (a) { return Math.max.apply(null, a) / Math.min.apply(null, a); };
      return { html: '<div class="two">' + K.svg(half, H, sv1) + K.svg(half, H, sv2) + '</div>', read: [['layer-1 range ratio max/min', K.f(cov(r1), 1) + '×', cov(r1) > 20 ? 'bad' : ''], ['layer-2 range ratio', K.f(cov(r2), 1) + '×'], ['layer-1 SQNR (per-tensor)', K.f(QC.sqnrDb(A1, q1), 1) + ' dB'], ['output SQNR', K.f(QC.sqnrDb(Y, Yq), 1) + ' dB', 'acc']], note: 'ReLU is positively homogeneous: relu(x/s) = relu(x)/s for s > 0. So dividing channel i of layer 1 by s_i and multiplying input i of layer 2 by s_i changes nothing in float. Choosing s_i = √(r1_i / r2_i) makes both ranges √(r1_i · r2_i) — no data, no training, and per-tensor scales suddenly work (Nagel et al., 2019).' };
    }
  });

  // ---------------------------------------------------------- adaround
  QL.lab('adaround', {
    title: 'AdaRound: learning which way to round',
    seed: true,
    controls: [
      { k: 'bits', t: 'range', l: 'weight bits', min: 2, max: 4, v: 3 },
      { k: 'lam', t: 'select', l: 'rounding regularizer λ', o: [['0.001', '0.001'], ['0.01', '0.01'], ['0.1', '0.1']], v: '0.01' },
      { k: 'iters', t: 'select', l: 'iterations', o: [['300', '300'], ['600', '600'], ['1200', '1200']], v: '600' },
      { k: 'go', t: 'button', l: 'optimize', o: [['run', '▶ run'], ['stop', '■ stop']] }
    ],
    tries: [{ t: '2 bits: learned rounding recovers several dB over nearest', s: { bits: 2 } }, { t: 'λ too small: h(V) never commits to 0/1 and the hard result drifts', s: { lam: '0.001' } }],
    act: function (a, s, ctx) {
      if (a === 'stop') { ctx.stop(); return; }
      var L = ctx.layer = QC.makeLayer(16, 32, 192, s.seed * 3 + 1, { corr: 0.7, outliers: 2 }), run = QC.adaround(L.W, L.X, 16, 32, 192, s.bits, { lambda: +s.lam, iters: +s.iters, lr: 0.05 });
      ctx.hist = []; ctx.loop(function () { var st = run.step(6); ctx.hist.push(st); ctx.last = st; ctx.render(); return st.t < st.iters; });
    },
    reset: function (s, ctx) { ctx.hist = null; ctx.last = null; },
    render: function (s, ctx) {
      var W = ctx.W(340, 900), H = 230, m = frame(W, H, { l: 50 });
      if (!ctx.hist || !ctx.hist.length) return { html: K.svg(W, 70, K.text(W / 2, 38, 'Press ▶ run: 16×32 layer, 192 calibration inputs, Adam on V, β annealed 20 → 2', 'k-txt', 'middle')) };
      var hs = ctx.hist, last = ctx.last, p = last.power, x = K.lin(0, last.iters, m.l, W - m.r), all = []; hs.forEach(function (h) { all.push(h.soft, h.hard, h.nearest); });
      var db = function (e) { return 10 * Math.log10(p / e); }, ys = all.map(db), y = K.lin(Math.min.apply(null, ys) - 1, Math.max.apply(null, ys) + 1, H - m.b, m.t);
      var svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xl: 'iteration', yl: 'output SQNR (dB)' });
      svg += K.path(hs.map(function (h) { return [x(h.t), y(db(h.nearest))]; }), 'ln si3 dash') + K.path(hs.map(function (h) { return [x(h.t), y(db(h.soft))]; }), 'ln s1 thin') + K.path(hs.map(function (h) { return [x(h.t), y(db(h.hard))]; }), 'ln sa');
      svg += K.legend([{ t: 'round-to-nearest', c: 'si3', dash: 1 }, { t: 'soft h(V)', c: 's1' }, { t: 'hard (deployed)', c: 'sa' }], m.l + 8, m.t + 10);
      var hb = K.bins(last.h, 20, 0, 1.0001), hm = Math.max.apply(null, hb), H2 = 110, s2 = K.text(10, 12, 'distribution of h(V): rounding variables commit to 0 (down) or 1 (up)', 'k-tit');
      for (var i = 0; i < 20; i++) s2 += K.rect(12 + i * (W - 24) / 20, 96 - 76 * hb[i] / hm, (W - 24) / 20 - 2, 76 * hb[i] / hm, 'f6', K.op(0.75));
      return { html: K.svg(W, H, svg) + K.svg(W, H2, s2), read: [['nearest', K.f(db(last.nearest), 2) + ' dB'], ['AdaRound (hard)', K.f(db(last.hard), 2) + ' dB', last.hard < last.nearest ? 'good' : 'bad'], ['weights rounded the “wrong” way', last.flips + ' of 512'], ['iteration', last.t + ' / ' + last.iters]], note: 'Each weight may only go to the grid point below or above it — the scale never changes. AdaRound learns those 512 binary decisions to minimize ‖WX − ŴX‖², not ‖W − Ŵ‖². Only a minority of weights — about 5–10% on layers like this one — end up rounded away from their nearest grid point, yet the layer output gets <b>better</b> while the weights themselves get slightly worse (Chapter 11).' };
    }
  });

  // --------------------------------------------------------------- ste
  QL.lab('ste', {
    title: 'The straight-through estimator, and why weights oscillate',
    controls: [
      { k: 'pos', t: 'range', l: 'target w* position between two levels', min: 0.05, max: 0.95, step: 0.01, v: 0.45 },
      { k: 'lr', t: 'range', l: 'learning rate (× step s)', min: 0.01, max: 1, step: 0.01, v: 0.2 },
      { k: 'mom', t: 'range', l: 'momentum', min: 0, max: 0.95, step: 0.05, v: 0.9 },
      { k: 'fix', t: 'seg', l: 'remedy', o: [['none', 'none'], ['freeze', 'freeze oscillating weight'], ['dampen', 'dampening loss']], v: 'none' }
    ],
    tries: [{ t: 'Target just below a decision boundary: the latent weight never settles', s: { pos: 0.48, fix: 'none' } }, { t: 'Freeze after repeated flips (Nagel et al. 2022)', s: { pos: 0.48, fix: 'freeze' } }],
    render: function (s, ctx) {
      var sstep = 1, wstar = 2 + s.pos, w = 2.1, v = 0, tr = [], flips = 0, prev = null, flipsRecent = 0, frozen = false, T = 120;
      for (var t = 0; t < T; t++) {
        var q = Math.round(w / sstep) * sstep, g = 2 * (q - wstar);
        if (s.fix === 'dampen') g += 0.6 * 2 * (w - q);
        if (!frozen) { v = s.mom * v + g; w -= s.lr * v; }
        var qn = Math.round(w / sstep) * sstep; if (prev !== null && qn !== prev) { flips++; flipsRecent++; } prev = qn;
        if (t % 20 === 19) { if (s.fix === 'freeze' && flipsRecent >= 4) frozen = true; flipsRecent = 0; }
        tr.push([w, qn]);
      }
      var W = ctx.W(340, 900), H = 230, m = frame(W, H, { l: 40 }), x = K.lin(0, T, m.l, W - m.r), y = K.lin(1.4, 3.6, H - m.b, m.t), svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xl: 'training step', yl: 'value (units of s)' });
      svg += K.line(m.l, y(2.5), W - m.r, y(2.5), 'ln sb thin dot') + K.text(W - m.r - 2, y(2.5) - 4, 'decision boundary', 'k-lab', 'end') + K.line(m.l, y(wstar), W - m.r, y(wstar), 'ln si3 thin dash') + K.text(m.l + 4, y(wstar) - 4, 'w* (real target)', 'k-lab');
      svg += K.path(tr.map(function (p, i) { return [x(i), y(p[0])]; }), 'ln s1') + K.step(tr.map(function (p, i) { return [x(i), y(p[1])]; }), 'ln sa bold');
      svg += K.legend([{ t: 'latent weight w (FP32)', c: 's1' }, { t: 'quantized ŵ', c: 'sa' }], m.l + 8, H - m.b - 8);
      // forward/backward panel
      var H2 = 140, half = (W - 12) / 2, xf = K.lin(-3, 3, 30, half - 8), yf = K.lin(-3, 3, H2 - 18, 10), sf = K.text(32, 12, 'forward: ŵ = round(w)', 'k-tit'), sb = K.text(32, 12, 'backward: ∂ŵ/∂w as used', 'k-tit'), st = [];
      for (var k = 0; k <= 300; k++) { var xv = -3 + 6 * k / 300; st.push([xf(xv), yf(Math.max(-2, Math.min(2, Math.round(xv))))]); }
      sf += K.path(st, 'ln sa') + K.line(xf(-3), yf(-3), xf(3), yf(3), 'ln si3 thin dash');
      sb += K.path([[xf(-3), yf(0)], [xf(-2.5), yf(0)], [xf(-2.5), yf(1)], [xf(2.5), yf(1)], [xf(2.5), yf(0)], [xf(3), yf(0)]], 'ln s2 bold') + K.text(half / 2, H2 - 4, 'STE: 1 inside the clip range, 0 outside (true derivative: 0 almost everywhere)', 'k-lab', 'middle');
      return { html: K.svg(W, H, svg) + '<div class="two">' + K.svg(half, H2, sf) + K.svg(half, H2, sb) + '</div>', read: [['quantized-weight flips', String(flips), flips > 10 ? 'bad' : 'good'], ['final |ŵ − w*|', K.f(Math.abs(tr[T - 1][1] - wstar), 2) + ' s'], ['best achievable', K.f(Math.min(Math.abs(2 - wstar), Math.abs(3 - wstar)), 2) + ' s']], note: 'The STE pretends round() is the identity on the backward pass, so the gradient keeps pushing the latent weight toward w* — but w* is not on the grid. When w* sits near a decision boundary, w crosses it, the quantized value jumps, the gradient flips sign, and the weight <b>oscillates</b> for the rest of training. This is the main failure mode of low-bit QAT (Chapter 12).' };
    }
  });

  // --------------------------------------------------------------- lsq
  QL.lab('lsq', {
    title: 'LSQ: learning the step size by gradient descent',
    seed: true,
    controls: [
      { k: 'dist', t: 'select', l: 'data', o: [['gauss', 'Gaussian'], ['laplace', 'Laplace'], ['heavy', 'Student-t']], v: 'laplace' },
      { k: 'bits', t: 'range', l: 'bits', min: 2, max: 8, v: 3 },
      { k: 'init', t: 'range', l: 'initial step ÷ optimal', min: 0.2, max: 4, step: 0.05, v: 2.5 },
      { k: 'lr', t: 'range', l: 'learning rate', min: 0.001, max: 0.2, step: 0.001, v: 0.04 },
      { k: 'gs', t: 'check', l: 'LSQ gradient scale 1/√(N·Q_P)', v: true }
    ],
    tries: [{ t: 'Without the gradient scale, the step barely moves (or explodes)', s: { gs: false, lr: 0.04 } }, { t: 'Start far too small: LSQ grows it back', s: { init: 0.25 } }],
    render: function (s, ctx) {
      var xs = ctx.memo('l' + s.dist + s.seed, function () { return QC.sample(s.dist, 4096, s.seed); }), Qp = Math.pow(2, s.bits - 1) - 1;
      var copt = ctx.memo('o' + s.dist + s.seed + s.bits, function () { return QC.calibrate(xs, 'mse', s.bits); }), sopt = copt / Qp;
      var tr = QC.lsqRun(xs, s.bits, sopt * s.init, s.lr, 160, s.gs);
      var W = ctx.W(340, 900), H = 240, m = frame(W, H, { l: 52 }), grid = []; for (var k = 1; k <= 120; k++) { var sv = sopt * 4.2 * k / 120; grid.push([sv, QC.lsqGrad(xs, sv, Qp + 1, Qp).loss]); }
      var x = K.lin(0, sopt * 4.2, m.l, W - m.r), ly = grid.map(function (g) { return g[1]; }), y = K.log(Math.min.apply(null, ly) * 0.8, Math.max.apply(null, ly) * 1.2, H - m.b, m.t);
      var svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xl: 'step size s', yl: 'MSE (log)', yf: function (v) { return v.toExponential(0); } }) + K.path(grid.map(function (g) { return [x(g[0]), y(g[1])]; }), 'ln si3');
      svg += K.line(x(sopt), m.t, x(sopt), H - m.b, 'ln s2 dash') + K.text(x(sopt) + 4, m.t + 10, 'MSE-optimal', 'k-lab');
      tr.forEach(function (p, i) { if (p.s <= sopt * 4.2) svg += K.circle(x(p.s), y(Math.max(p.loss, Math.min.apply(null, ly) * 0.8)), i === tr.length - 1 ? 4.5 : 2, i === tr.length - 1 ? 'fac' : 'f1', K.op(0.35 + 0.65 * i / tr.length)); });
      var fin = tr[tr.length - 1];
      return { html: K.svg(W, H, svg), read: [['final s ÷ optimal', K.f(fin.s / sopt, 3), Math.abs(fin.s / sopt - 1) < 0.15 ? 'good' : 'bad'], ['final MSE', K.f(fin.loss, 5)], ['optimal MSE', K.f(QC.lsqGrad(xs, sopt, Qp + 1, Qp).loss, 5)]], note: 'LSQ (Esser et al., 2020) differentiates x̂ = s·round(clip(x/s)) with respect to s using the STE: the gradient is round(x/s) − x/s inside the range and ±Q at the clip points — so values near a transition push hardest. Without the 1/√(N·Q_P) scale, the step’s gradient is out of proportion to the weights’ and training is unstable.' };
    }
  });

  // ---------------------------------------------------------------- kd
  QL.lab('kd', {
    title: 'Distilling a quantized student from its full-precision self',
    seed: true,
    controls: [
      { k: 'bits', t: 'range', l: 'student precision (bits)', min: 2, max: 8, v: 4 },
      { k: 'T', t: 'range', l: 'temperature T', min: 0.5, max: 8, step: 0.1, v: 2 },
      { k: 'V', t: 'select', l: 'classes / vocabulary slice', o: [['10', '10'], ['32', '32'], ['100', '100']], v: '32' }
    ],
    tries: [{ t: 'T = 1: almost all teacher mass on one class', s: { T: 1 } }, { t: 'T = 4: the ranking of wrong answers becomes visible', s: { T: 4 } }, { t: '2-bit student: top-1 flips appear', s: { bits: 2, T: 2 } }],
    render: function (s, ctx) {
      var V = +s.V, r = QC.rng(s.seed), z = new Float64Array(V), zq = new Float64Array(V), i, sigma = 3 * Math.pow(2, -s.bits) * 4;
      for (i = 0; i < V; i++) z[i] = QC.randn(r) * 2.2; z[0] += 5; z[1] += 3.5; z[2] += 3;
      for (i = 0; i < V; i++) zq[i] = z[i] + sigma * QC.randn(r);
      var p = QC.softmax(z, s.T), q = QC.softmax(zq, s.T), p1 = QC.softmax(z, 1), q1 = QC.softmax(zq, 1);
      var agree = 0, NN = 400, rr = QC.rng(s.seed + 7), kls = 0;
      for (var n = 0; n < NN; n++) { var a = new Float64Array(V), b = new Float64Array(V); for (i = 0; i < V; i++) { a[i] = QC.randn(rr) * 2.2 + (i === 0 ? 3 : 0); b[i] = a[i] + sigma * QC.randn(rr); } if (QC.argmax(a) === QC.argmax(b)) agree++; kls += QC.kl(QC.softmax(a), QC.softmax(b)); }
      var W = ctx.W(340, 900), H = 220, m = frame(W, H, { l: 36 }), bw = (W - m.l - m.r) / V, y = K.lin(0, Math.max(Math.max.apply(null, p), Math.max.apply(null, q)) * 1.1, H - m.b, m.t), svg = K.axes({ x: K.lin(0, V, m.l, W - m.r), y: y, w: W, h: H, m: m, xt: [], xl: 'class (teacher order: 0 = top)', yf: function (v) { return K.f(v, 2); } });
      for (i = 0; i < V; i++) { svg += K.rect(m.l + i * bw + 1, y(p[i]), bw / 2 - 1, H - m.b - y(p[i]), 'f1', K.op(0.8)) + K.rect(m.l + i * bw + bw / 2, y(q[i]), bw / 2 - 1, H - m.b - y(q[i]), 'f3', K.op(0.8)); }
      svg += K.legend([{ t: 'teacher (BF16)', c: 'f1', box: 1 }, { t: 'student (' + s.bits + '-bit)', c: 'f3', box: 1 }], m.l + 8, m.t + 10);
      var dark = 1 - Math.max.apply(null, p);
      return { html: K.svg(W, H, svg), read: [['KL(teacher‖student) at T', K.f(QC.kl(p, q), 4)], ['reverse KL(student‖teacher)', K.f(QC.kl(q, p), 4)], ['mass off the top class at T', K.f(dark * 100, 1) + '%', 'acc'], ['top-1 agreement (400 inputs)', K.f(agree / NN * 100, 1) + '%', agree / NN < 0.95 ? 'bad' : 'good'], ['mean KL at T = 1', K.f(kls / NN, 4)]], note: 'Quantization-aware distillation trains the quantized student to match the full-precision teacher’s whole distribution, not just its top answer. Raising T spreads the teacher’s probability mass over the wrong-but-plausible classes — the “dark knowledge” a hard label throws away — so every training example carries far more signal (Chapter 13).' };
    }
  });

  // ------------------------------------------------------------- mixed
  QL.lab('mixed', {
    title: 'Mixed precision: spend bits where the sensitivity is',
    seed: true,
    controls: [
      { k: 'budget', t: 'range', l: 'average bit budget', min: 2.5, max: 8, step: 0.05, v: 4 },
      { k: 'skew', t: 'range', l: 'sensitivity skew across layers', min: 0, max: 3, step: 0.1, v: 1.5 },
      { k: 'opts', t: 'seg', l: 'allowed bit-widths', o: [['248', '2/4/8'], ['2348', '2/3/4/8'], ['234568', '2–8']], v: '2348' }
    ],
    tries: [{ t: 'Uniform 4-bit vs mixed at the same size', s: { budget: 4 } }, { t: 'Tight budget: only the insensitive middle layers go to 2 bits', s: { budget: 3 } }],
    render: function (s, ctx) {
      var L = 24, r = QC.rng(s.seed), layers = [], i, opts = s.opts.split('').map(Number);
      for (i = 0; i < L; i++) { var edge = Math.exp(-i / 2) + Math.exp(-(L - 1 - i) / 2.5), kind = i % 2 ? 'ffn' : 'attn'; layers.push({ n: kind === 'ffn' ? 3 : 1, S: Math.exp(s.skew * (QC.randn(r) * 0.5 + 2 * edge)) * (kind === 'attn' ? 1.3 : 1), kind: kind }); }
      var tot = layers.reduce(function (a, l) { return a + l.n; }, 0), err = function (l, b) { return l.S * l.n * Math.pow(4, -b); };
      function solve(lam) { var bits = layers.map(function (l) { var best = opts[0], bv = Infinity; opts.forEach(function (b) { var v = err(l, b) + lam * l.n * b; if (v < bv) { bv = v; best = b; } }); return best; }); var avg = bits.reduce(function (a, b, k) { return a + b * layers[k].n; }, 0) / tot, e = bits.reduce(function (a, b, k) { return a + err(layers[k], b); }, 0); return { bits: bits, avg: avg, e: e }; }
      var front = [], sol = null; for (var lg = -8; lg <= 3; lg += 0.05) { var so = solve(Math.pow(10, lg)); front.push(so); if (so.avg <= s.budget + 1e-9 && (!sol || so.e < sol.e)) sol = so; }
      if (!sol) sol = solve(1e6);
      var uni = opts.filter(function (b) { return b <= s.budget; }).pop() || opts[0], uerr = layers.reduce(function (a, l) { return a + err(l, uni); }, 0);
      var W = ctx.W(340, 900), H = 190, m = frame(W, H, { l: 36 }), bw = (W - m.l - m.r) / L, y = K.lin(0, 8, H - m.b, m.t), svg = K.axes({ x: K.lin(0, L, m.l, W - m.r), y: y, w: W, h: H, m: m, xt: [], yt: [2, 4, 6, 8], xl: 'layer (attn / ffn alternating; bar width ∝ parameters)', yl: 'bits' });
      sol.bits.forEach(function (b, k) { svg += K.rect(m.l + k * bw + 1, y(b), bw - 2, H - m.b - y(b), layers[k].kind === 'ffn' ? 'f1' : 'f6', K.op(0.3 + 0.7 * Math.min(1, layers[k].S / 20))); });
      svg += K.line(m.l, y(s.budget), W - m.r, y(s.budget), 'ln sa dash');
      var H2 = 200, m2 = frame(W, H2, { l: 50 }), ex = front.map(function (f) { return f.e; }), x2 = K.lin(opts[0], opts[opts.length - 1], m2.l, W - m2.r), y2 = K.log(Math.min.apply(null, ex) * 0.8, Math.max.apply(null, ex) * 1.2, H2 - m2.b, m2.t);
      var s2 = K.axes({ x: x2, y: y2, w: W, h: H2, m: m2, xl: 'average bits per weight', yl: 'Σ sensitivity × noise', yf: function (v) { return v.toExponential(0); } });
      s2 += K.path(front.slice().sort(function (a, b) { return a.avg - b.avg; }).map(function (f) { return [x2(f.avg), y2(f.e)]; }), 'ln s2') + opts.map(function (b) { var e = layers.reduce(function (a, l) { return a + err(l, b); }, 0); return K.circle(x2(b), y2(e), 3.5, 'f5'); }).join('') + K.circle(x2(sol.avg), y2(sol.e), 5, 'fac');
      s2 += K.legend([{ t: 'mixed-precision frontier', c: 's2' }, { t: 'uniform bit-widths', c: 'f5', box: 1 }], m2.l + 8, m2.t + 10);
      return { html: K.svg(W, H, svg) + K.svg(W, H2, s2), read: [['mixed: avg bits', K.f(sol.avg, 3)], ['mixed: error', K.f(sol.e, 4), 'good'], ['uniform ' + uni + '-bit: error', K.f(uerr, 4)], ['improvement', K.f(uerr / sol.e, 2) + '×', 'acc']], note: 'Each layer’s error is modelled as sensitivity × parameters × 4^(−b), the uniform-noise model weighted by a Hessian-trace-like sensitivity (HAWQ). Minimizing total error under a size budget is a knapsack; the Lagrangian relaxation used here traces the convex frontier exactly. Shipped systems do the same thing coarsely: GGUF’s Q4_K_M gives attn_v and ffn_down more bits in the first, last and every third layer (Chapter 36).' };
    }
  });

  // ---------------------------------------------------------- outliers
  QL.lab('outliers', {
    title: 'Outlier channels: why one number ruins the scale for everyone',
    wide: true,
    seed: true,
    controls: [
      { k: 'nout', t: 'range', l: 'outlier channels', min: 0, max: 8, v: 3 },
      { k: 'mag', t: 'range', l: 'outlier magnitude (× typical)', min: 1, max: 100, v: 40 },
      { k: 'sink', t: 'check', l: 'massive activation on token 0 (attention sink)', v: true },
      { k: 'scheme', t: 'seg', l: 'activation scale', o: [['tensor', 'per-tensor'], ['token', 'per-token'], ['channel', 'per-channel'], ['group', 'per-group g=32']], v: 'tensor' },
      { k: 'bits', t: 'seg', l: 'bits', o: [['4', 'INT4'], ['8', 'INT8']], v: '8' }
    ],
    tries: [{ t: 'Per-tensor INT8 with 40× outliers: most values use ~6 codes', s: { scheme: 'tensor', bits: '8', mag: 40 } }, { t: 'Per-token does not help: every token contains the outlier channel', s: { scheme: 'token' } }, { t: 'Per-channel fixes it — but no INT GEMM can use per-channel activation scales', s: { scheme: 'channel' } }],
    render: function (s, ctx) {
      var T = 32, C = 96, r = QC.rng(s.seed), X = new Float64Array(T * C), outc = [], i, j, bits = +s.bits;
      while (outc.length < s.nout) { var c = Math.floor(r() * C); if (outc.indexOf(c) < 0) outc.push(c); }
      for (i = 0; i < T; i++) for (j = 0; j < C; j++) { var v = QC.randn(r) * (outc.indexOf(j) >= 0 ? s.mag * (0.8 + 0.4 * r()) : 1); if (s.sink && i === 0 && j < 2) v = (j ? -1 : 1) * s.mag * 6; X[i * C + j] = v; }
      var Xh = new Float64Array(X.length), sid = new Int32Array(X.length), qm = Math.pow(2, bits - 1) - 1, codes = [];
      function slice(idx, id) { var a = 0; idx.forEach(function (k) { a = Math.max(a, Math.abs(X[k])); }); var sc = a / qm || 1; idx.forEach(function (k) { var q = Math.max(-qm, Math.min(qm, QC.rhe(X[k] / sc))); Xh[k] = q * sc; sid[k] = id; codes[k] = q; }); }
      var id = 0;
      if (s.scheme === 'tensor') { var all = []; for (i = 0; i < X.length; i++) all.push(i); slice(all, 0); }
      else if (s.scheme === 'token') for (i = 0; i < T; i++) { var row = []; for (j = 0; j < C; j++) row.push(i * C + j); slice(row, id++); }
      else if (s.scheme === 'channel') for (j = 0; j < C; j++) { var col = []; for (i = 0; i < T; i++) col.push(i * C + j); slice(col, id++); }
      else for (i = 0; i < T; i++) for (j = 0; j < C; j += 32) { var g = []; for (var t = j; t < j + 32; t++) g.push(i * C + t); slice(g, id++); }
      var W = ctx.W(360, 1100), cw = (W - 60) / C, ch = Math.max(4, cw * 1.1), H = T * ch + 36, A = new Float64Array(X.length); for (i = 0; i < A.length; i++) A[i] = Math.log10(1 + Math.abs(X[i]));
      var svg = K.heat(A, T, C, { x: 40, y: 20, cw: cw, ch: ch, seq: '--c3', vmax: Math.log10(1 + s.mag * 6) }) + K.text(40, 13, '|X| (log colour): tokens ↓ × channels →', 'k-lab');
      outc.forEach(function (c2) { svg += K.text(40 + (c2 + 0.5) * cw, H - 4, '▲', 'k-lab', 'middle'); });
      var normal = []; for (i = 0; i < T; i++) for (j = 0; j < C; j++) if (outc.indexOf(j) < 0 && !(s.sink && i === 0 && j < 2)) normal.push(codes[i * C + j]);
      var uniq = {}; normal.forEach(function (q) { uniq[q] = 1; }); var zero = normal.filter(function (q) { return q === 0; }).length;
      var Xn = [], Xnh = []; for (i = 0; i < T; i++) for (j = 0; j < C; j++) if (outc.indexOf(j) < 0) { Xn.push(X[i * C + j]); Xnh.push(Xh[i * C + j]); }
      return { html: K.svg(W, H, svg), read: [['SQNR, whole tensor', K.f(QC.sqnrDb(X, Xh), 1) + ' dB'], ['SQNR, ordinary channels', K.f(QC.sqnrDb(Xn, Xnh), 1) + ' dB', QC.sqnrDb(Xn, Xnh) < 20 ? 'bad' : 'good'], ['distinct codes used by ordinary values', Object.keys(uniq).length + ' of ' + (2 * qm + 1), Object.keys(uniq).length < 16 ? 'bad' : ''], ['ordinary values rounded to 0', K.f(zero / normal.length * 100, 1) + '%']], note: 'Outlier channels are <b>the same channels in every token</b>. A per-token scale cannot help — each token’s max is the outlier. Per-channel scales would, but an INT GEMM needs one activation scale per row of X (per token) so it can factor out of the dot product; a scale per channel lands inside the sum. That single fact is why LLM W8A8 needed SmoothQuant, LLM.int8() and rotations (Chapter 15).' };
    }
  });

  // -------------------------------------------------------------- fixes
  QL.lab('fixes', {
    title: 'Four ways to fight outliers: clip, isolate, equalize, rotate',
    seed: true,
    controls: [
      { k: 'nout', t: 'range', l: 'outlier channels', min: 1, max: 12, v: 4 },
      { k: 'mag', t: 'range', l: 'outlier magnitude', min: 5, max: 100, v: 40 },
      { k: 'ab', t: 'seg', l: 'activation bits', o: [['4', '4'], ['8', '8']], v: '8' },
      { k: 'wb', t: 'seg', l: 'weight bits', o: [['4', '4'], ['8', '8']], v: '8' },
      { k: 'alpha', t: 'range', l: 'SmoothQuant α', min: 0, max: 1, step: 0.05, v: 0.5 }
    ],
    tries: [{ t: 'W8A8: everything but the baseline works', s: { ab: '8', wb: '8' } }, { t: 'W4A4: only rotation survives', s: { ab: '4', wb: '4' } }, { t: 'SmoothQuant α = 0.9 at W4: the difficulty lands on the weights', s: { ab: '8', wb: '4', alpha: 0.9 } }],
    render: function (s, ctx) {
      var C = 128, N = 256, R = 64, r = QC.rng(s.seed), X = new Float64Array(C * N), Wm = new Float64Array(R * C), i, j, n, ab = +s.ab, wb = +s.wb, outc = [];
      while (outc.length < s.nout) { var c = Math.floor(r() * C); if (outc.indexOf(c) < 0) outc.push(c); }
      for (j = 0; j < C; j++) { var big = outc.indexOf(j) >= 0 ? s.mag : 1; for (n = 0; n < N; n++) X[j * N + n] = QC.randn(r) * big; }
      for (i = 0; i < Wm.length; i++) Wm[i] = QC.randn(r) * 0.05;
      var Y = QC.matmul(Wm, X, R, C, N);
      function run(Wx, Xx, actClip, keep) {
        var a = actClip || QC.absmax(Xx), Xh = new Float64Array(Xx.length);
        for (var k = 0; k < Xx.length; k++) { var ch = Math.floor(k / N); Xh[k] = keep && keep.indexOf(ch) >= 0 ? Xx[k] : QC.qSym(Xx[k], a, ab); }
        var Wh = QC.quantMatrix(Wx, R, C, wb, 'channel').W; return QC.sqnrDb(Y, QC.matmul(Wh, Xh, R, C, N));
      }
      var res = [];
      res.push(['baseline (per-tensor)', run(Wm, X), 'nothing', 'f5']);
      var nonout = []; for (j = 0; j < C; j++) if (outc.indexOf(j) < 0) for (n = 0; n < N; n++) nonout.push(X[j * N + n]);
      res.push(['clip (p99.9)', run(Wm, X, QC.percentileAbs(X, 99.9)), 'outlier information', 'f4']);
      var keep = []; for (j = 0; j < C; j++) { var mx = 0; for (n = 0; n < N; n++) mx = Math.max(mx, Math.abs(X[j * N + n])); if (mx > 6) keep.push(j); }
      res.push(['isolate (LLM.int8, |x| > 6 in FP16)', run(Wm, X, QC.absmax(nonout), keep), keep.length + ' channels on a second, FP16 GEMM', 'f2']);
      var sc = QC.smoothScales(Wm, X, R, C, N, s.alpha), Xs = new Float64Array(X.length), Ws = new Float64Array(Wm.length);
      for (j = 0; j < C; j++) for (n = 0; n < N; n++) Xs[j * N + n] = X[j * N + n] / sc[j];
      for (i = 0; i < R; i++) for (j = 0; j < C; j++) Ws[i * C + j] = Wm[i * C + j] * sc[j];
      res.push(['equalize (SmoothQuant α=' + s.alpha + ')', run(Ws, Xs), 'free if folded into the previous LayerNorm', 'f1']);
      var sg = QC.randomSigns(C, s.seed + 5), Xr = new Float64Array(X.length), Wr = new Float64Array(Wm.length);
      for (n = 0; n < N; n++) { var v = new Float64Array(C); for (j = 0; j < C; j++) v[j] = X[j * N + n] * sg[j]; var hv = QC.fwht(v); for (j = 0; j < C; j++) Xr[j * N + n] = hv[j]; }
      for (i = 0; i < R; i++) { var w = new Float64Array(C); for (j = 0; j < C; j++) w[j] = Wm[i * C + j] * sg[j]; var hw = QC.fwht(w); for (j = 0; j < C; j++) Wr[i * C + j] = hw[j]; }
      res.push(['rotate (randomized Hadamard)', run(Wr, Xr), 'an online Hadamard unless it folds', 'f6']);
      var W = ctx.W(340, 900), H = 40 + res.length * 34, lo = Math.min(0, Math.min.apply(null, res.map(function (q) { return q[1]; }))), hi = Math.max.apply(null, res.map(function (q) { return q[1]; })) + 5, x = K.lin(lo, hi, 250, W - 60), svg = '';
      res.forEach(function (q, k) { var yy = 18 + k * 34; svg += K.text(10, yy + 15, q[0], 'k-txt') + K.rect(x(lo), yy + 2, x(Math.max(lo, q[1])) - x(lo), 20, q[3], K.op(0.8)) + K.text(x(Math.max(lo, q[1])) + 6, yy + 16, K.f(q[1], 1) + ' dB', 'k-lab'); });
      var best = res.reduce(function (a, b) { return b[1] > a[1] ? b : a; });
      return { html: K.svg(W, H, svg) + K.table(['fix', 'output SQNR', 'what it costs'], res.map(function (q) { return [q[0], K.f(q[1], 2) + ' dB', q[2]]; }), function (q) { return q[0] === best[0]; }), read: [['best here', best[0].split(' (')[0], 'good'], ['W' + wb + 'A' + ab + ' baseline', K.f(res[0][1], 1) + ' dB']], note: 'All four leave the float model unchanged (or nearly): clipping throws the outlier away, isolation computes it separately, equalization moves it into the weights, rotation spreads it across all channels. Which survives depends on bits — at W4A4 only rotation keeps both sides quantizable, which is why rotation methods define the W4A4 state of the art (Chapter 27).' };
    }
  });

  // ------------------------------------------------------------ lloyd
  QL.lab('lloyd', {
    title: 'Where should the levels go? Uniform, NF4 and Lloyd–Max',
    seed: true,
    controls: [
      { k: 'dist', t: 'select', l: 'data', o: [['gauss', 'Gaussian'], ['laplace', 'Laplace'], ['heavy', 'Student-t'], ['bimodal', 'bimodal']], v: 'gauss' },
      { k: 'bits', t: 'range', l: 'bits', min: 2, max: 5, v: 4 },
      { k: 'it', t: 'range', l: 'Lloyd iterations', min: 0, max: 40, v: 20 }
    ],
    tries: [{ t: 'Gaussian, 4 bits: NF4 and Lloyd–Max nearly coincide', s: { dist: 'gauss', bits: 4, it: 40 } }, { t: 'Bimodal data: fixed NF4 is the wrong shape; Lloyd adapts', s: { dist: 'bimodal', bits: 3, it: 40 } }, { t: 'Zero iterations: Lloyd starts uniform', s: { it: 0 } }],
    render: function (s, ctx) {
      var xs = ctx.memo('ll' + s.dist + s.seed, function () { return QC.sample(s.dist, 12000, s.seed); }), k = Math.pow(2, s.bits), mx = QC.absmax(xs);
      var uni = []; for (var i = 0; i < k; i++) uni.push(-mx + 2 * mx * i / (k - 1));
      var copt = QC.calibrate(xs, 'mse', s.bits), uniC = []; for (i = 0; i < k; i++) uniC.push(-copt + 2 * copt * i / (k - 1));
      var nf = QC.nfLevels(s.bits).map(function (v) { return v * QC.absmax(xs); }), nfC = QC.nfLevels(s.bits).map(function (v) { return v * copt * 1.15; });
      var lm = QC.lloyd(xs, k, s.it, uniC);
      var rows = [['uniform, min–max', uni, 's3'], ['uniform, MSE clip', uniC, 's4'], ['NF-' + s.bits + ' (Gaussian quantiles)', nfC, 's1'], ['Lloyd–Max (k-means)', lm, 's2']];
      var W = ctx.W(340, 900), H = 120 + rows.length * 26, m = { l: 160, r: 12 }, x = K.lin(-mx, mx, m.l, W - m.r), hb = K.bins(xs, 120, -mx, mx), hm = Math.max.apply(null, hb), svg = '';
      for (i = 0; i < 120; i++) svg += K.rect(x(-mx + i * 2 * mx / 120), 100 - 84 * hb[i] / hm, (W - m.l - m.r) / 120 - 0.3, 84 * hb[i] / hm, 'k-ink4', K.op(0.5));
      var mses = rows.map(function (rw, kk) { var yy = 114 + kk * 26; svg += K.text(m.l - 8, yy + 4, rw[0], 'k-lab', 'end') + K.line(m.l, yy, W - m.r, yy, 'k-gr'); rw[1].forEach(function (v) { if (Math.abs(v) <= mx) svg += K.line(x(v), yy - 8, x(v), yy + 8, 'ln ' + rw[2]); }); return QC.levelsMSE(xs, rw[1]); });
      var p = xs.reduce(function (a, v) { return a + v * v; }, 0) / xs.length;
      return { html: K.svg(W, H, svg), read: rows.map(function (rw, kk) { return [rw[0], K.f(10 * Math.log10(p / mses[kk]), 2) + ' dB', kk === 3 ? 'good' : '']; }), note: 'Lloyd–Max alternates two steps — assign each value to its nearest level, move each level to the mean of its values — and converges to the MSE-optimal non-uniform grid for this data. NF4 is a fixed grid built for Gaussians, so it needs no fitting but cannot adapt. The catch for all non-uniform grids: dequantization becomes a table lookup (Chapter 16).' };
    }
  });

  // --------------------------------------------------------------- vq
  QL.lab('vq', {
    title: 'Vector quantization in two dimensions',
    seed: true,
    controls: [
      { k: 'dist', t: 'seg', l: 'data', o: [['corr', 'correlated'], ['mix', 'clusters'], ['ring', 'ring']], v: 'corr' },
      { k: 'rho', t: 'range', l: 'correlation', min: 0, max: 0.98, step: 0.01, v: 0.85, show: function (s) { return s.dist === 'corr'; } },
      { k: 'bits', t: 'range', l: 'bits per dimension', min: 1, max: 3, v: 2, f: function (v) { return v + ' → ' + Math.pow(2, 2 * v) + ' codewords'; } },
      { k: 'show', t: 'seg', l: 'show cells of', o: [['vq', 'VQ (k-means)'], ['sq', 'scalar grid']], v: 'vq' }
    ],
    tries: [{ t: 'Correlated data: a square grid wastes cells in empty corners', s: { dist: 'corr', rho: 0.9, show: 'sq' } }, { t: 'Same bits as VQ: codewords follow the data', s: { dist: 'corr', rho: 0.9, show: 'vq' } }, { t: 'A ring: VQ puts no codeword in the hole', s: { dist: 'ring', show: 'vq' } }],
    render: function (s, ctx) {
      var r = QC.rng(s.seed), pts = [], n = 1500, i;
      for (i = 0; i < n; i++) { var a = QC.randn(r), b = QC.randn(r), p; if (s.dist === 'corr') p = [a, s.rho * a + Math.sqrt(1 - s.rho * s.rho) * b]; else if (s.dist === 'mix') { var c = Math.floor(r() * 4); p = [[-1.6, -1], [1.4, -1.3], [0.2, 1.6], [-1.5, 1.2]][c].map(function (v, k) { return v + 0.35 * (k ? b : a); }); } else { var t = r() * 2 * Math.PI, rad = 1.6 + 0.15 * a; p = [rad * Math.cos(t), rad * Math.sin(t)]; } pts.push(p); }
      var k = Math.pow(2, 2 * s.bits), km = ctx.memo('vq' + s.dist + s.rho + s.bits + s.seed, function () { return QC.kmeans2d(pts, k, 25, s.seed); }), L = Math.pow(2, s.bits);
      var mx = [0, 0]; pts.forEach(function (p) { mx[0] = Math.max(mx[0], Math.abs(p[0])); mx[1] = Math.max(mx[1], Math.abs(p[1])); });
      var grid = function (v, d) { var st = 2 * mx[d] / L; return Math.max(-mx[d] + st / 2, Math.min(mx[d] - st / 2, (Math.floor((v + mx[d]) / st) + 0.5) * st - mx[d])); };
      var sqE = 0; pts.forEach(function (p) { var dx = p[0] - grid(p[0], 0), dy = p[1] - grid(p[1], 1); sqE += dx * dx + dy * dy; }); sqE /= 2 * n;
      var S = 300, cv = ctx.view.querySelector('canvas'); if (!cv) { ctx.view.innerHTML = '<canvas width="' + S + '" height="' + S + '"></canvas>'; cv = ctx.view.querySelector('canvas'); }
      var g = cv.getContext('2d'), R = 3.2, tox = function (v) { return (v + R) / (2 * R) * S; }, img = g.createImageData(S, S), cols = ['--c1', '--c2', '--c3', '--c4', '--c5', '--c6'].map(function (c2) { return K.rgb(K.css(c2)) || [128, 128, 128]; }), bg = K.rgb(K.css('--surface')) || [255, 255, 255];
      for (var py = 0; py < S; py++) for (var px = 0; px < S; px++) {
        var X = px / S * 2 * R - R, Y = py / S * 2 * R - R, id;
        if (s.show === 'vq') { var bd = Infinity; for (var j = 0; j < k; j++) { var dx = X - km.cent[j][0], dy = Y - km.cent[j][1], dd = dx * dx + dy * dy; if (dd < bd) { bd = dd; id = j; } } }
        else { var gx = Math.floor((Math.max(-mx[0], Math.min(mx[0] - 1e-9, X)) + mx[0]) / (2 * mx[0] / L)), gy = Math.floor((Math.max(-mx[1], Math.min(mx[1] - 1e-9, Y)) + mx[1]) / (2 * mx[1] / L)); id = gx * 7 + gy * 3; }
        var col = cols[id % 6], t = 0.16 + 0.1 * ((id * 5) % 3), o = (py * S + px) * 4;
        img.data[o] = bg[0] + (col[0] - bg[0]) * t; img.data[o + 1] = bg[1] + (col[1] - bg[1]) * t; img.data[o + 2] = bg[2] + (col[2] - bg[2]) * t; img.data[o + 3] = 255;
      }
      g.putImageData(img, 0, 0); g.fillStyle = K.css('--ink-2');
      pts.forEach(function (p) { g.fillRect(tox(p[0]) - 0.6, tox(p[1]) - 0.6, 1.2, 1.2); });
      g.fillStyle = K.css('--ink');
      if (s.show === 'vq') km.cent.forEach(function (c3) { g.beginPath(); g.arc(tox(c3[0]), tox(c3[1]), 3.2, 0, 7); g.fill(); });
      else for (var gx2 = 0; gx2 < L; gx2++) for (var gy2 = 0; gy2 < L; gy2++) { g.beginPath(); g.arc(tox(-mx[0] + (gx2 + 0.5) * 2 * mx[0] / L), tox(-mx[1] + (gy2 + 0.5) * 2 * mx[1] / L), 3.2, 0, 7); g.fill(); }
      cv.style.maxWidth = '420px'; cv.style.margin = '0 auto';
      return { read: [['codewords', String(k) + ' (' + 2 * s.bits + ' bits per pair)'], ['scalar grid MSE / dim', K.f(sqE, 4)], ['VQ MSE / dim', K.f(km.mse, 4), km.mse < sqE ? 'good' : ''], ['VQ gain', K.f(10 * Math.log10(sqE / km.mse), 2) + ' dB', 'acc']], note: 'A scalar quantizer gives each coordinate its own grid, so its cells are always a rectangle lattice — including cells where no data lives. A vector quantizer chooses codewords jointly, so it exploits correlation and shape, and even in 2-D gains a fraction of a dB from better cell shape alone. AQLM, QuIP# and QTIP push this to 8-dimensional lattices and trellises (Chapter 16).' };
    }
  });

  // ------------------------------------------------------------ dwconv
  QL.lab('dwconv', {
    title: 'Depthwise convolutions: per-channel ranges that span 100×',
    seed: true,
    controls: [
      { k: 'spread', t: 'range', l: 'channel range spread (log σ)', min: 0, max: 2.5, step: 0.05, v: 1.5 },
      { k: 'bits', t: 'range', l: 'weight bits', min: 4, max: 8, v: 8 },
      { k: 'scheme', t: 'seg', l: 'weight scale', o: [['tensor', 'per-tensor'], ['channel', 'per-channel']], v: 'tensor' }
    ],
    tries: [{ t: 'MobileNetV2-like spread at INT8 per-tensor: small channels vanish', s: { spread: 1.8, scheme: 'tensor', bits: 8 } }, { t: 'Per-channel: every channel gets its own 8 bits', s: { spread: 1.8, scheme: 'channel' } }],
    render: function (s, ctx) {
      var C = 48, taps = 9, r = QC.rng(s.seed), Wm = new Float64Array(C * taps), i, j;
      for (i = 0; i < C; i++) { var g = Math.exp(s.spread * QC.randn(r)); for (j = 0; j < taps; j++) Wm[i * taps + j] = QC.randn(r) * 0.1 * g; }
      var Wh = QC.quantMatrix(Wm, C, taps, s.bits, s.scheme).W, sq = [], dead = 0;
      for (i = 0; i < C; i++) { var a = Wm.subarray(i * taps, (i + 1) * taps), b = Wh.subarray(i * taps, (i + 1) * taps), v = QC.sqnrDb(a, b); if (b.every(function (x) { return x === 0; })) { dead++; v = 0; } sq.push(Math.max(0, Math.min(60, v))); }
      var ord = sq.map(function (v, k) { return k; }).sort(function (a2, b2) { return QC.absmax(Wm.subarray(a2 * taps, a2 * taps + taps)) - QC.absmax(Wm.subarray(b2 * taps, b2 * taps + taps)); });
      var W = ctx.W(340, 900), H = 220, m = frame(W, H, { l: 40 }), y = K.lin(0, 60, H - m.b, m.t), bw = (W - m.l - m.r) / C, svg = K.axes({ x: K.lin(0, C, m.l, W - m.r), y: y, w: W, h: H, m: m, xt: [], xl: 'channel (sorted by weight range, smallest left)', yl: 'channel SQNR (dB)' });
      ord.forEach(function (k, p) { svg += K.rect(m.l + p * bw + 1, y(sq[k]), bw - 2, H - m.b - y(sq[k]), sq[k] < 10 ? 'f5' : 'f2', K.op(0.8)); });
      var mean = sq.reduce(function (p, q) { return p + q; }, 0) / C;
      return { html: K.svg(W, H, svg), read: [['mean channel SQNR', K.f(mean, 1) + ' dB'], ['channels quantized to all zeros', String(dead), dead ? 'bad' : 'good'], ['largest/smallest range', K.f(QC.absmax(Wm.subarray(ord[C - 1] * taps, ord[C - 1] * taps + taps)) / QC.absmax(Wm.subarray(ord[0] * taps, ord[0] * taps + taps)), 0) + '×']], note: 'A depthwise 3×3 kernel has only 9 weights per channel, and after BatchNorm folding the channels’ scales differ by orders of magnitude. One per-tensor scale is set by the largest channel; the smallest ones round entirely to zero. This is the canonical failure of MobileNetV2 under per-tensor INT8, and why per-channel weights are the CNN default (Chapter 17).' };
    }
  });

  // --------------------------------------------------------------- iou
  QL.lab('iou', {
    title: 'Detection heads: box error is absolute, IoU is relative',
    seed: true,
    controls: [
      { k: 'bits', t: 'range', l: 'box-output bits', min: 4, max: 10, v: 6 },
      { k: 'param', t: 'seg', l: 'box output encodes', o: [['abs', 'pixels in a 640 image'], ['rel', 'anchor-relative offsets']], v: 'abs' }
    ],
    tries: [{ t: 'Absolute pixels at 6 bits: 10-pixel steps erase small objects', s: { bits: 6, param: 'abs' } }, { t: 'Anchor-relative encoding: error scales with the box', s: { bits: 6, param: 'rel' } }],
    render: function (s, ctx) {
      var sizes = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384], r = QC.rng(s.seed), rows = [], Lv = Math.pow(2, s.bits);
      sizes.forEach(function (sz) {
        var iouSum = 0, ok = 0, Nn = 300;
        for (var n = 0; n < Nn; n++) {
          var cx = 50 + r() * 540, cy = 50 + r() * 540, w = sz * (0.8 + 0.4 * r()), h = sz * (0.8 + 0.4 * r()), b = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], q;
          if (s.param === 'abs') { var st = 640 / Lv; q = b.map(function (v) { return Math.round(v / st) * st; }); }
          else { var stp = 2 / Lv, e = function () { return (r() - 0.5) * stp; }, ncx = cx + e() * w, ncy = cy + e() * h, nw = w * Math.exp(e()), nh = h * Math.exp(e()); q = [ncx - nw / 2, ncy - nh / 2, ncx + nw / 2, ncy + nh / 2]; }
          var ix = Math.max(0, Math.min(b[2], q[2]) - Math.max(b[0], q[0])), iy = Math.max(0, Math.min(b[3], q[3]) - Math.max(b[1], q[1])), I = ix * iy, U = (b[2] - b[0]) * (b[3] - b[1]) + Math.max(0, q[2] - q[0]) * Math.max(0, q[3] - q[1]) - I, iou = U > 0 ? I / U : 0;
          iouSum += iou; if (iou >= 0.75) ok++;
        }
        rows.push([sz, iouSum / Nn, ok / Nn]);
      });
      var W = ctx.W(340, 900), H = 240, m = frame(W, H, { l: 46 }), x = K.log(8, 384, m.l, W - m.r, 2), y = K.lin(0, 1, H - m.b, m.t), svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xf: function (v) { return v + 'px'; }, xl: 'object size', yl: 'IoU with the float box' });
      svg += K.path(rows.map(function (q) { return [x(q[0]), y(q[1])]; }), 'ln s1') + K.path(rows.map(function (q) { return [x(q[0]), y(q[2])]; }), 'ln s5 dash') + K.legend([{ t: 'mean IoU', c: 's1' }, { t: 'fraction with IoU ≥ 0.75', c: 's5', dash: 1 }], m.l + 8, H - m.b - 10);
      return { html: K.svg(W, H, svg), read: [['IoU, 16 px objects', K.f(rows[2][1], 3), rows[2][1] < 0.8 ? 'bad' : ''], ['IoU, 256 px objects', K.f(rows[10][1], 3), 'good'], ['AP@0.75 proxy, 16 px', K.f(rows[2][2] * 100, 0) + '%']], note: 'A quantized box coordinate is off by up to half a step. If the head outputs pixels, the step is fixed, so small objects lose IoU and large ones do not — mAP at strict IoU thresholds and on small objects falls first, even when classification accuracy is untouched. Decoding boxes from anchor-relative offsets in float, after the quantized head, keeps the error proportional to the box (Chapter 20).' };
    }
  });

  // ----------------------------------------------------------- softmax
  QL.lab('softmax', {
    title: 'Quantizing attention probabilities: uniform vs log₂',
    seed: true,
    controls: [{ k: 'N', t: 'select', l: 'keys in the row', o: [['64', '64'], ['197', '197 (ViT-B/16)'], ['1024', '1024']], v: '197' }, { k: 'temp', t: 'range', l: 'score sharpness', min: 0.5, max: 6, step: 0.1, v: 3 }, { k: 'bits', t: 'range', l: 'bits', min: 3, max: 8, v: 4 }],
    tries: [{ t: '4-bit uniform: most probabilities round to zero', s: { bits: 4 } }, { t: 'Log₂ quantization keeps the small ones (FQ-ViT)', s: { bits: 4 } }],
    render: function (s, ctx) {
      var N = +s.N, r = QC.rng(s.seed), z = new Float64Array(N), V = new Float64Array(N * 16), i, j;
      for (i = 0; i < N; i++) z[i] = QC.randn(r) * s.temp; z[0] += s.temp * 1.5;
      for (i = 0; i < V.length; i++) V[i] = QC.randn(r);
      var p = QC.softmax(z), Lv = Math.pow(2, s.bits) - 1;
      var pu = Array.prototype.map.call(p, function (v) { return Math.round(v * Lv) / Lv; });
      var pl = Array.prototype.map.call(p, function (v) { var e = Math.round(-Math.log2(Math.max(v, 1e-30))); return e > Lv ? 0 : Math.pow(2, -e); });
      var o = function (pp) { var out = new Float64Array(16); for (j = 0; j < 16; j++) for (i = 0; i < N; i++) out[j] += pp[i] * V[i * 16 + j]; return out; };
      var O = o(p), Ou = o(pu), Ol = o(pl), zu = pu.filter(function (v) { return v === 0; }).length, zl = pl.filter(function (v) { return v === 0; }).length;
      var sorted = Array.prototype.slice.call(p).sort(function (a, b) { return b - a; }), W = ctx.W(340, 900), H = 220, m = frame(W, H, { l: 50 }), x = K.log(1, N, m.l, W - m.r), y = K.log(1e-8, 1, H - m.b, m.t);
      var svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xl: 'key rank', yl: 'probability', yf: function (v) { return '1e' + Math.round(Math.log10(v)); } });
      svg += K.path(sorted.map(function (v, k) { return [x(k + 1), y(Math.max(1e-8, v))]; }), 'ln si3 bold');
      for (var q = 1; q <= Lv; q++) { var lvU = q / Lv; if (lvU > 1e-8) svg += K.line(m.l, y(lvU), m.l + 8, y(lvU), 'ln s3'); var lvL = Math.pow(2, -(q - 1)); if (lvL > 1e-8) svg += K.line(W - m.r - 8, y(lvL), W - m.r, y(lvL), 'ln s1'); }
      svg += K.text(m.l + 12, m.t + 10, 'left ticks: uniform levels · right ticks: log₂ levels', 'k-lab');
      return { html: K.svg(W, H, svg), read: [['probs → 0, uniform', K.f(zu / N * 100, 1) + '%', zu / N > 0.5 ? 'bad' : ''], ['probs → 0, log₂', K.f(zl / N * 100, 1) + '%'], ['output SQNR, uniform', K.f(QC.sqnrDb(O, Ou), 1) + ' dB'], ['output SQNR, log₂', K.f(QC.sqnrDb(O, Ol), 1) + ' dB', 'acc']], note: 'Softmax outputs live in [0, 1] with a few large values and a long tail of tiny ones spanning many decades. A uniform grid spends almost all its levels on the large values; a log₂ grid spends them evenly per decade, and multiplying by 2^(−e) is a shift. FQ-ViT’s Log-Int-Softmax uses exactly this (Chapter 21).' };
    }
  });
})();
