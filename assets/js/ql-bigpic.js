/* ==========================================================================
   Quantization — The Big Picture: the scenes.
   One scene = { id, act, title, scale, ch, draw() } where draw() returns the
   inside of a 640 × 420 SVG. The same scenes drive the scroll-driven page
   (ql-scrolly.js on big_picture.md) and the narrated video (tools/video/,
   rendered frame by frame by tools/render_video.js). Every number on the
   stage is computed here from ql-core.js — the functions the chapters and
   labs use — and the ones the page or the narration quote are collected in
   N and checked in tools/test_labs.js.
   ========================================================================== */
(function (root) {
  'use strict';
  var C = root.QC || (typeof require === 'function' ? require('./ql-core.js') : null);

  // ------------------------------------------------------------ helpers
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function T(x, y, s, c) { return '<text x="' + x + '" y="' + y + '"' + (c ? ' class="' + c + '"' : '') + '>' + esc(s) + '</text>'; }
  function TH(x, y, h, c) { return '<text x="' + x + '" y="' + y + '"' + (c ? ' class="' + c + '"' : '') + '>' + h + '</text>'; }
  function R(x, y, w, h, c, rx) { return '<rect x="' + r1(x) + '" y="' + r1(y) + '" width="' + r1(Math.max(0, w)) + '" height="' + r1(Math.max(0, h)) + '" rx="' + (rx == null ? 5 : rx) + '" class="' + (c || 'bx') + '"/>'; }
  function P(d, c) { return '<path d="' + d + '" class="' + (c || 'ln') + '"/>'; }
  function L(x1, y1, x2, y2, c) { return '<line x1="' + r1(x1) + '" y1="' + r1(y1) + '" x2="' + r1(x2) + '" y2="' + r1(y2) + '" class="' + (c || 'ln') + '"/>'; }
  function Cc(x, y, r, c) { return '<circle cx="' + r1(x) + '" cy="' + r1(y) + '" r="' + r + '" class="' + (c || 'bx') + '"/>'; }
  function G(inner, d, extra) { return '<g class="in' + (extra ? ' ' + extra : '') + '" style="--d:' + (d || 0) + 's">' + inner + '</g>'; }
  function A(x1, y1, x2, y2, c) {
    var a = Math.atan2(y2 - y1, x2 - x1), s = 7, cl = c || 'ln';
    var h = 'M' + r1(x2) + ' ' + r1(y2) + ' L' + r1(x2 - s * Math.cos(a - .45)) + ' ' + r1(y2 - s * Math.sin(a - .45)) + ' L' + r1(x2 - s * Math.cos(a + .45)) + ' ' + r1(y2 - s * Math.sin(a + .45)) + 'Z';
    return L(x1, y1, x2, y2, cl) + '<path d="' + h + '" class="ah' + (cl.indexOf('ac') !== -1 ? ' ah-ac' : '') + '"/>';
  }
  // the token moves from document time 0 (so it is never parked at the origin); its group fades in at `begin`
  function dot(path, dur, begin, r) { return G('<circle cx="0" cy="0" r="' + (r || 4) + '" class="tok"><animateMotion dur="' + dur + 's" begin="0s" repeatCount="indefinite" path="' + path + '"/></circle>', begin || 0); }
  function head(x2, y2, a, c) { var s = 7; return '<path d="M' + r1(x2) + ' ' + r1(y2) + ' L' + r1(x2 - s * Math.cos(a - .45)) + ' ' + r1(y2 - s * Math.sin(a - .45)) + ' L' + r1(x2 - s * Math.cos(a + .45)) + ' ' + r1(y2 - s * Math.sin(a + .45)) + 'Z" class="ah' + (c ? ' ah-ac' : '') + '"/>'; }
  function chip(x, y, s, c) { var w = 14 + s.length * 6.4; return R(x - w / 2, y - 12, w, 18, c || 'bx', 9) + T(x, y + 1, s, 'sm mid'); }
  function r1(v) { return Math.round(v * 10) / 10; }
  function f(v, d) { return (+v.toFixed(d == null ? 2 : d)).toString(); }
  function fx(v, d) { return v.toFixed(d == null ? 2 : d); }
  var comma = function (v) { return Math.round(v).toLocaleString('en-US'); };

  // ------------------------------------------------------------ numbers (quoted by the page and the narration)
  var N = {};
  N.P = 70;                                                   // a 70-billion-parameter model, as in chapters 1 and 22
  N.bitsW4 = C.effBits(C.BPW['INT4 g128 asym, FP16 zero']);   // 4.25
  N.gbBF16 = N.P * 16 / 8;                                    // 140 GB
  N.gbW4 = N.P * N.bitsW4 / 8;                                // 37.2 GB
  N.gpuGB = C.HW.h100.mem;                                    // 80 GB
  N.tokBF16 = C.decodeRate(N.P, 16, 1, 'h100', 'bf16').perSeq; // 23.9 tok/s (roofline bound, batch 1)
  N.tokW4 = C.decodeRate(N.P, N.bitsW4, 1, 'h100', 'bf16').perSeq; // 90.1
  N.x = 0.73;
  N.p4 = C.qparams(-1, 1, 4, { sym: true });                  // s = 1/7, z = 0, codes −8…7
  N.q = C.quant(N.x, N.p4); N.xh = C.dequant(N.q, N.p4); N.err = N.x - N.xh;
  N.p8s = C.qparams(-1, 1, 8, { sym: true }).s;               // 1/127
  N.sq8 = C.sqnrTheory(8); N.sq4 = C.sqnrTheory(4);
  N.clipOpt = C.aciqRatio('gauss', 4);                        // 2.56 σ
  N.gauss = C.sample('gauss', 8192, 3);
  N.gMax = C.absmax(N.gauss);                                 // 4.34 σ
  N.gClip = C.calibrate(N.gauss, 'mse', 4);                   // 2.49 σ
  N.mseMax = C.mseSym(N.gauss, N.gMax, 4); N.mseOpt = C.mseSym(N.gauss, N.gClip, 4);
  N.calibCut = 1 - N.mseOpt / N.mseMax;                       // 0.61
  N.kvTok = C.kvBytesPerToken(C.MODELS['llama31-8b'], 16);    // 131072 B = 128 KiB
  N.kvSeq = N.kvTok * 32768 / Math.pow(2, 30);               // 4 GiB
  N.had = [1.1, -0.7, 0.4, 9.0, -0.9, 0.6, -0.3, 0.8];
  N.hadR = Array.prototype.slice.call(C.fwht(N.had));
  N.hadMax = C.absmax(N.hadR);                                // 3.82
  N.q40 = C.GGUF.Q4_0; N.q4k = C.GGUF.Q4_K;                   // 18 B / 32, 144 B / 256
  N.spd = function (M) { return C.gemmTime(M, 8192, 8192, 16, 2, 989, 3.35, 1).t / C.gemmTime(M, 8192, 8192, 4.25, 2, 989, 3.35, 0.85).t; };
  N.ridge = C.HW.h100.peak.bf16 / C.HW.h100.bw;               // 295 FLOP/byte
  // CNN: depthwise channel ranges spanning 500× (the spread chapter 17 measures after BN folding); values illustrative
  N.dw = []; for (var di = 0; di < 16; di++) N.dw.push(0.008 * Math.pow(500, di / 15));
  N.dwS = Math.max.apply(null, N.dw) / 127;
  N.codes = function (a, s) { return 2 * Math.round(a / s) + 1; };
  // Codebooks: 2 bits per weight for pairs = 16 points, uniform 4×4 grid vs k-means
  (function () {
    var r = C.rng(11), pts = [], i;
    for (i = 0; i < 700; i++) { var u = C.randn(r), v = C.randn(r); pts.push([u, 0.82 * u + 0.45 * v]); }
    var best = Infinity, bs = 1, lv = [-1.5, -0.5, 0.5, 1.5];
    function qg(x, s) { var bq = lv[0] * s, bd = Infinity; for (var k = 0; k < 4; k++) { var d = Math.abs(x - lv[k] * s); if (d < bd) { bd = d; bq = lv[k] * s; } } return bq; }
    for (var sc = 0.2; sc <= 1.6; sc += 0.01) { var e = 0; for (i = 0; i < pts.length; i++) { var a = pts[i][0] - qg(pts[i][0], sc), b = pts[i][1] - qg(pts[i][1], sc); e += a * a + b * b; } e /= 2 * pts.length; if (e < best) { best = e; bs = sc; } }
    var km = C.kmeans2d(pts, 16, 40, 5);
    N.cbPts = pts; N.cbGridS = bs; N.cbGridLv = lv; N.cbGridMse = best; N.cbKm = km; N.cbCut = 1 - km.mse / best;
  })();
  // Six method axes for five methods, from _data/methods.yml (tools/test_labs.js checks they agree)
  N.AXES = [['data', ['none', 'calib', 'recon', 'train']], ['time', ['ptq', 'qaft', 'qat', 'native']], ['act', ['none', 'dynamic', 'static']],
            ['grid', ['uniform', 'float', 'nonuniform', 'codebook']], ['bits', ['fixed', 'searched']], ['xform', ['none', 'equalize', 'rotate', 'learned']]];
  N.METHODS = [
    { id: 'gptq', n: 'GPTQ', c: 1, a: { data: 'recon', time: 'ptq', act: 'none', grid: 'uniform', bits: 'fixed', xform: 'none' } },
    { id: 'smoothquant', n: 'SmoothQuant', c: 2, a: { data: 'calib', time: 'ptq', act: 'static', grid: 'uniform', bits: 'fixed', xform: 'equalize' } },
    { id: 'quarot', n: 'QuaRot', c: 3, a: { data: 'calib', time: 'ptq', act: 'dynamic', grid: 'uniform', bits: 'fixed', xform: 'rotate' } },
    { id: 'lsq', n: 'LSQ', c: 5, a: { data: 'train', time: 'qat', act: 'static', grid: 'uniform', bits: 'fixed', xform: 'none' } },
    { id: 'nvfp4', n: 'NVFP4', c: 6, a: { data: 'calib', time: 'ptq', act: 'dynamic', grid: 'float', bits: 'fixed', xform: 'none' } },
    { id: 'iquants', n: 'GGUF i-quants', c: 4, a: { data: 'calib', time: 'ptq', act: 'none', grid: 'codebook', bits: 'searched', xform: 'none' } }
  ];

  function bf16Bits(x) { var b = new ArrayBuffer(4), fv = new Float32Array(b), u = new Uint32Array(b); fv[0] = x; var v = u[0]; v = (v + 0x7FFF + ((v >>> 16) & 1)) >>> 16; var s = ''; for (var i = 15; i >= 0; i--) s += (v >> i) & 1; return s; }
  function bitStrip(x, y, bits, kinds, cw, lab) {
    var s = '';
    for (var i = 0; i < bits.length; i++) s += R(x + i * cw, y, cw - 2, 24, 'bit-' + kinds[i], 3) + T(x + i * cw + (cw - 2) / 2, y + 16, bits[i], 'code mid');
    if (lab) s += T(x, y - 8, lab, 'sm');
    return s;
  }
  function kinds(sg, e, m) { var k = []; for (var i = 0; i < sg; i++) k.push('s'); for (i = 0; i < e; i++) k.push('e'); for (i = 0; i < m; i++) k.push('m'); return k; }

  // ------------------------------------------------------------ scenes
  var ACTS = ['The idea', 'Foundations', 'Methods', 'Two worlds', 'Shipping it'];
  var S = [];

  // ======================= Act I — the idea
  S.push({ id: 'numbers', act: 0, ch: ['00_grand_overview'], title: 'A model is a very long list of numbers', scale: N.P + ' billion weights', draw: function () {
    var s = '', b = bf16Bits(N.x);
    s += G(R(24, 22, 120, 58, 'k4', 9) + T(84, 46, 'one weight', 'sm mid') + T(84, 68, 'w = ' + N.x, 'lg mid'), 0);
    s += G(A(150, 51, 196, 51) + bitStrip(204, 38, b, kinds(1, 8, 7), 25, 'BF16 · 16 bits: sign · exponent · mantissa'), .3);
    s += G(T(204, 82, 'stored today: 16 switches (bits) per number', 'ui'), .6);
    var code = (N.q & 15).toString(2); while (code.length < 4) code = '0' + code;
    s += G(A(84, 84, 84, 122, 'ac') + bitStrip(40, 126, code, ['v', 'v', 'v', 'v'], 25, '') + T(150, 143, '4 bits: code ' + N.q + ' on a 16-mark ruler (next scene)', 'ui'), 1);
    var x0 = 140, sc = 2.9, y = 200;
    s += G(T(24, y - 8, 'A ' + N.P + '-billion-parameter model, weights only', 'h'), 1.4);
    s += G(T(24, y + 26, 'BF16', 'h') + R(x0, y + 8, N.gbBF16 * sc, 28, 'bad', 6) + T(x0 + N.gbBF16 * sc - 8, y + 27, N.gbBF16 + ' GB', 'h end'), 1.7);
    s += G(T(24, y + 70, '4-bit', 'h') + R(x0, y + 52, N.gbW4 * sc, 28, 'acb', 6) + T(x0 + N.gbW4 * sc + 8, y + 71, f(N.gbW4, 1) + ' GB', 'h') + T(24, y + 86, N.bitsW4 + ' bits/weight', 'sm'), 2.1);
    s += G(L(x0 + N.gpuGB * sc, y - 2, x0 + N.gpuGB * sc, y + 100, 'ac dash') + T(x0 + N.gpuGB * sc, y + 116, 'one ' + C.HW.h100.name + ' holds ' + N.gpuGB + ' GB', 'sm mid acc'), 2.4);
    s += G(T(320, 362, N.P + ' billion × 16 bits = ' + N.gbBF16 + ' GB: too big for one GPU.', 'ui mid'), 2.8);
    s += G(T(320, 388, 'At about four bits per weight the same model is ' + f(N.gbW4, 1) + ' GB, and it fits.', 'h mid acc'), 3.2);
    return s;
  } });

  S.push({ id: 'ruler', act: 0, ch: ['03_the_quantization_formula'], title: 'Quantizing is rounding to a ruler with few marks', scale: '4 bits = 16 marks', draw: function () {
    var s = '', X = function (v) { return 320 + v * 240; }, p = N.p4, k, w = [-0.83, -0.52, -0.31, -0.07, 0.12, 0.29, 0.47, N.x, 0.91];
    s += G(T(40, 36, '8 bits: 256 marks, step 1/127 ≈ ' + f(N.p8s, 4), 'sm') + L(X(-1.143), 56, X(1.143), 56, 'ln2'), 0);
    var t8 = ''; for (k = -127; k <= 127; k++) t8 += 'M' + r1(X(k * N.p8s)) + ' 50 v12'; s += G(P(t8, 'tick8'), 0.1);
    s += G(L(X(-1.2), 236, X(1.2), 236, 'ln') + T(40, 108, '4 bits: 16 marks, step s = 1/7 ≈ ' + f(p.s, 3), 'h'), .4);
    for (k = p.qmin; k <= p.qmax; k++) s += G(L(X(k * p.s), 226, X(k * p.s), 246, k === N.q ? 'ac' : 'ln') + T(X(k * p.s), 266, k, 'sm mid' + (k === N.q ? ' acc' : '')), .5 + (k - p.qmin) * .02);
    s += G(T(40, 290, 'codes −8 … 7', 'sm'), .9);
    w.forEach(function (v, i) {
      var q = C.quant(v, p), xh = C.dequant(q, p), d = 1.2 + i * .22, hot = v === N.x;
      s += G(Cc(X(v), 160, hot ? 6 : 4.5, hot ? 'tok' : 'pt') + A(X(v), 168, X(xh), 222, hot ? 'ac' : 'ln thin') + (hot ? T(X(v), 146, 'w = ' + N.x, 'h mid acc') : ''), d);
    });
    s += G(T(320, 330, 'Each weight moves to its nearest mark. The jump is the quantization error:', 'ui mid'), 3.4);
    s += G(T(320, 352, 'never more than half a step, s/2 ≈ ' + f(p.s / 2, 3) + '.', 'ui mid'), 3.6);
    s += G(T(320, 388, 'The whole field: choose the marks so the network barely notices.', 'h mid acc'), 4);
    return s;
  } });

  S.push({ id: 'formula', act: 0, ch: ['03_the_quantization_formula'], title: 'One formula, two numbers: a scale and a zero-point', scale: 'x_q = round(x / s) + z', draw: function () {
    var s = '', p = N.p4;
    s += G(TH(320, 46, 'x<tspan class="sub" dy="5">q</tspan><tspan dy="-5"> = clamp( round( x / s ) + z ,  q</tspan><tspan class="sub" dy="5">min</tspan><tspan dy="-5"> ,  q</tspan><tspan class="sub" dy="5">max</tspan><tspan dy="-5"> )</tspan>', 'big mid'), 0);
    s += G(TH(320, 86, 'x̂ = s · ( x<tspan class="sub" dy="5">q</tspan><tspan dy="-5"> − z )</tspan>', 'big mid'), .4);
    s += G(T(320, 112, 's = scale, the size of one step  ·  z = zero-point, the code that means 0', 'sm mid'), .7);
    var st = [['x', N.x, 'k4'], ['x / s', f(N.x / p.s, 2), 'bx'], ['round', Math.round(N.x / p.s), 'bx'], ['clamp −8…7', N.q, 'bx'], ['stored', '0101', 'acb'], ['× s', f(N.xh, 3), 'k2']];
    st.forEach(function (o, i) {
      var x = 26 + i * 100, d = 1 + i * .35;
      s += G(R(x, 150, 84, 62, o[2], 9) + T(x + 42, 172, o[0], 'sm mid') + T(x + 42, 198, String(o[1]), 'lg mid'), d);
      if (i) s += G(A(x - 15, 181, x - 2, 181, 'ac'), d - .1);
    });
    s += G(T(68, 236, 'a real number', 'sm mid') + T(368, 236, 'the 4-bit code', 'sm mid acc') + T(568, 236, 'what the model uses', 'sm mid'), 3.2);
    s += G(R(120, 262, 400, 66, 'bx', 10) + T(320, 288, 'error Δ = x − x̂ = ' + N.x + ' − ' + f(N.xh, 3) + ' = ' + f(N.err, 3), 'h mid') + T(320, 312, 'under half a step (s/2 = ' + f(p.s / 2, 3) + '), as rounding promises', 'sm mid'), 3.6);
    s += G(T(320, 364, 'Symmetric (z = 0) for weights; a zero-point for one-sided ranges,', 'ui mid'), 4);
    s += G(T(320, 386, 'e.g. ReLU6 outputs in [0, 6] as UINT8: s = 6/255, z = 0.', 'ui mid'), 4.2);
    return s;
  } });

  S.push({ id: 'errors', act: 0, ch: ['03_the_quantization_formula', '06_calibration'], title: 'Two errors that pull against each other', scale: 'Gaussian tensor · 4 bits', draw: function () {
    var s = '', x0 = 70, x1 = 600, y0 = 330, y1 = 50, lo = Math.log10(1e-3), hi = Math.log10(0.25);
    var X = function (a) { return x0 + (a - 1) / (5 - 1) * (x1 - x0); }, Y = function (v) { return y0 - (Math.log10(Math.max(v, 1e-3)) - lo) / (hi - lo) * (y0 - y1); };
    s += G(L(x0, y0, x1, y0, 'ln') + L(x0, y0, x0, y1, 'ln') + T(335, y0 + 34, 'clipping range c (in standard deviations σ)', 'sm mid') + T(20, 44, 'error (log)', 'sm'), 0);
    for (var a = 1; a <= 5; a++) s += G(T(X(a), y0 + 16, a + 'σ', 'sm mid'), 0);
    var pr = '', pc = '', pt = '', first = true;
    for (var i = 0; i <= 80; i++) {
      var al = 1 + 4 * i / 80, tot = C.aciqGaussMSE(al, 1, 4), rd = al * al / (3 * Math.pow(4, 4)), cl = Math.max(tot - rd, 1e-9);
      pr += (first ? 'M' : 'L') + r1(X(al)) + ' ' + r1(Y(rd)); if (cl >= 1e-3) pc += (first ? 'M' : 'L') + r1(X(al)) + ' ' + r1(Y(cl)); pt += (first ? 'M' : 'L') + r1(X(al)) + ' ' + r1(Y(tot)); first = false;
    }
    s += G(P(pr, 'lc2') + T(X(1.12), 238, 'rounding error', 'h t2') + T(X(1.12), 252, 'grows with c', 'sm'), .5);
    s += G(P(pc, 'lc3') + T(X(2.95), Y(2e-3) + 2, 'clipping error', 'h t3') + T(X(2.95), Y(2e-3) + 16, 'shrinks as c grows', 'sm'), 1.1);
    s += G(P(pt, 'ac bold'), 1.8);
    var yo = Y(C.aciqGaussMSE(N.clipOpt, 1, 4));
    s += G(Cc(X(N.clipOpt), yo, 6, 'tok') + L(X(N.clipOpt), yo + 8, X(N.clipOpt), y0, 'ac dash') + T(X(N.clipOpt), yo - 14, 'best: c ≈ ' + f(N.clipOpt, 2) + 'σ', 'h mid acc'), 2.4);
    var ym = Y(C.aciqGaussMSE(N.gMax, 1, 4));
    s += G(Cc(X(N.gMax), ym, 5, 'pt') + T(X(N.gMax), ym + 24, 'min–max of 8 192 samples', 'sm mid') + T(X(N.gMax), ym + 38, 'c = ' + f(N.gMax, 1) + 'σ', 'sm mid'), 2.8);
    s += G(T(335, 392, 'Wide range: coarse steps. Narrow range: clipped tails. The total is lowest in between.', 'ui mid'), 3.2);
    return s;
  } });

  S.push({ id: 'win', act: 0, ch: ['01_hardware_and_the_qdq_contract', '22_why_llms_differ'], title: 'What it buys: memory, bandwidth, math', scale: N.P + 'B model · ' + C.HW.h100.name, draw: function () {
    var s = '', pan = [
      ['memory', 'weights, GB', [['BF16', N.gbBF16, 'bad'], ['4-bit', N.gbW4, 'acb']], 150, f(N.gbBF16 / N.gbW4, 2) + '× smaller'],
      ['bandwidth', 'decode bound, tokens/s, batch 1', [['BF16', N.tokBF16, 'bx'], ['4-bit', N.tokW4, 'acb']], 100, f(N.tokW4 / N.tokBF16, 2) + '× faster'],
      ['math', 'peak TFLOPS, dense', [['BF16', C.HW.h100.peak.bf16, 'bx'], ['FP8', C.HW.h100.peak.fp8, 'acb']], 2100, '2× the math']];
    pan.forEach(function (p, i) {
      var x = 24 + i * 206, d = i * .8, H = 190, base = 270;
      s += G(R(x, 24, 190, 310, 'bx', 12) + T(x + 95, 52, p[0], 'lg mid') + T(x + 95, 70, p[1], 'sm mid'), d);
      p[2].forEach(function (b, j) {
        var h = b[1] / p[3] * H, bx = x + 38 + j * 66;
        s += G(R(bx, base - h, 48, h, b[2], 5) + T(bx + 24, base - h - 8, b[1] >= 100 ? comma(b[1]) : f(b[1], 1), 'h mid') + T(bx + 24, base + 18, b[0], 'sm mid'), d + .3 + j * .25);
      });
      if (i === 0) s += G(L(x + 26, base - N.gpuGB / p[3] * H, x + 174, base - N.gpuGB / p[3] * H, 'ac dash') + T(x + 176, base - N.gpuGB / p[3] * H - 4, '80', 'sm end acc'), d + .9);
      s += G(T(x + 95, 316, p[4], 'h mid acc'), d + .9);
    });
    s += G(T(320, 366, 'Decode reads every weight once per token, so fewer bytes means more tokens (an upper bound).', 'ui mid'), 2.8);
    s += G(T(320, 392, 'The catch: every win needs the right kernel on the right chip.', 'h mid acc'), 3.2);
    return s;
  } });

  // ======================= Act II — foundations
  S.push({ id: 'hardware', act: 1, ch: ['01_hardware_and_the_qdq_contract', 'appendix_d_hardware_matrix'], title: 'The hardware decides what is fast', scale: 'dense tensor-core peaks', draw: function () {
    var s = '', cols = ['bf16', 'fp8', 'int8', 'int4', 'fp4'], rows = ['a100', 'h100', 'b200'], cw = 88, x0 = 176, y0 = 70;
    s += G(T(30, y0 - 22, 'TFLOPS / TOPS', 'sm'), 0);
    cols.forEach(function (c, j) { s += G(T(x0 + j * cw + cw / 2, y0 - 22, c.toUpperCase(), 'h mid'), .1 + j * .05); });
    rows.forEach(function (r, i) {
      var h = C.HW[r], y = y0 + i * 70, d = .5 + i * .6;
      s += G(T(30, y + 30, h.name, 'h') + T(30, y + 47, h.bw + ' TB/s memory', 'sm'), d);
      cols.forEach(function (c, j) {
        var v = h.peak[c], x = x0 + j * cw;
        s += G(R(x + 4, y, cw - 8, 54, v ? (c === 'bf16' ? 'bx' : 'acb') : 'none', 8) + T(x + cw / 2, y + 33, v ? comma(v) : '—', v ? 'lg mid' : 'lg mid muted'), d + .1 + j * .07);
      });
    });
    s += G(R(x0 + 3 * cw + 2, y0 + 70 - 4, cw - 4, 62, 'hl', 10) + T(x0 + 3 * cw + cw / 2, y0 + 70 + 50, 'dropped', 'sm mid acc'), 2.6);
    s += G(T(320, 330, 'A dash means no native path. The format still saves memory, but the', 'ui mid'), 3);
    s += G(T(320, 352, 'multiply runs in 16 bits after the weights are unpacked.', 'ui mid'), 3.1);
    s += G(T(320, 388, 'So the first question is always: what is on your chip’s menu?', 'h mid acc'), 3.5);
    return s;
  } });

  S.push({ id: 'qdq', act: 1, ch: ['05_graph_representation', '01_hardware_and_the_qdq_contract'], title: 'Q/DQ: a promise written into the graph', scale: 'quantize → dequantize', draw: function () {
    var s = '', box = function (x, y, w, t, sub, c) { return R(x, y, w, 46, c || 'bx', 8) + T(x + w / 2, y + 21, t, 'h mid') + (sub ? T(x + w / 2, y + 37, sub, 'sm mid') : ''); };
    s += G(T(30, 34, 'The same two nodes, three different fates', 'h'), 0);
    // a: simulated
    var y = 54;
    s += G(T(30, y + 28, '1', 'big t4') + box(64, y, 70, 'x', 'FP32') + A(134, y + 23, 152, y + 23) + box(154, y, 54, 'Q', '', 'k4') + A(208, y + 23, 224, y + 23) + box(226, y, 54, 'DQ', '', 'k4') + A(280, y + 23, 298, y + 23) + box(300, y, 110, 'conv', 'FP32 math') + T(430, y + 20, 'simulated: the rounding is', 'ui') + T(430, y + 38, 'real, the speed-up is not', 'ui'), .3);
    // b: folded
    y = 150;
    s += G(T(30, y + 28, '2', 'big acc') + box(64, y, 70, 'x', 'INT8') + A(134, y + 23, 152, y + 23, 'ac') + box(154, y, 256, 'INT8 conv → INT32 sum → requantize', 'one fused kernel', 'acb') + T(430, y + 20, 'folded: DQ → conv → Q becomes', 'ui') + T(430, y + 38, 'one integer kernel, the speed', 'ui acc'), 1.2);
    // c: boundary
    y = 246;
    s += G(T(30, y + 28, '3', 'big t5') + box(64, y, 70, 'INT8', 'region') + A(134, y + 23, 152, y + 23) + box(154, y, 54, 'DQ', 'op', 'k5') + A(208, y + 23, 224, y + 23) + box(226, y, 90, 'softmax', 'FP16') + A(316, y + 23, 332, y + 23) + box(334, y, 54, 'Q', 'op', 'k5') + T(430, y + 20, 'a boundary: real conversions', 'ui') + T(430, y + 38, 'that cost time and memory', 'ui'), 2.1);
    s += dot('M154 173 L410 173', 1.6, 1.4);
    s += G(T(320, 344, 'Export writes Q/DQ around every quantized tensor. The compiler decides', 'ui mid'), 3);
    s += G(T(320, 366, 'which pairs fold away. Proving they did is part of the job.', 'ui mid'), 3.1);
    return s;
  } });

  S.push({ id: 'formats', act: 1, ch: ['02_number_formats'], title: 'The alphabet: number formats', scale: 'same 16 codes, different marks', draw: function () {
    var s = '', F = [['FP32', 1, 8, 23], ['BF16', 1, 8, 7], ['FP16', 1, 5, 10], ['FP8 E4M3', 1, 4, 3, 'max 448'], ['FP8 E5M2', 1, 5, 2, 'max 57 344'], ['INT8', 0, 0, 0, '−128 … 127', 8], ['FP4 E2M1', 1, 2, 1, 'max 6'], ['INT4', 0, 0, 0, '−8 … 7', 4]], cw = 11.5;
    F.forEach(function (r, i) {
      var y = 22 + i * 25, x = 110, n = r[5] || (r[1] + r[2] + r[3]), k = r[5] ? (function () { var a = []; for (var q = 0; q < r[5]; q++) a.push('v'); return a; })() : kinds(r[1], r[2], r[3]), g = '';
      g += T(20, y + 13, r[0], 'h');
      for (var j = 0; j < n; j++) g += R(x + j * cw, y, cw - 1.5, 17, 'bit-' + k[j], 2);
      g += T(x + n * cw + 10, y + 13, n + ' bits' + (r[4] ? ' · ' + r[4] : ''), 'sm');
      s += G(g, i * .18);
    });
    var y0 = 262, X = function (v) { return 110 + v / 6 * 480; }, rows = [
      ['INT4', [0, 1, 2, 3, 4, 5, 6, 7].map(function (q) { return q * 6 / 7; }), 'k1'],
      ['FP4 E2M1', C.formatValues('e2m1').filter(function (v) { return v >= 0; }), 'acb'],
      ['NF4', C.NF4.filter(function (v) { return v >= 0; }).map(function (v) { return v * 6; }), 'k2']];
    s += G(T(20, y0 - 14, 'Where the positive marks fall (each scaled to a maximum of 6):', 'sm'), 1.6);
    rows.forEach(function (r, i) {
      var y = y0 + i * 34, g = T(20, y + 5, r[0], 'h') + L(X(0), y, X(6), y, 'ln2');
      r[1].forEach(function (v) { g += Cc(X(v), y, 5.5, r[2]); });
      s += G(g, 1.9 + i * .4);
    });
    s += G(T(320, 400, 'Floats and NF4 crowd their marks near zero, where most weights live.', 'h mid acc'), 3.3);
    return s;
  } });

  S.push({ id: 'granularity', act: 1, ch: ['04_granularity'], title: 'Granularity: how many numbers share one scale?', scale: 'one colour = one scale', draw: function () {
    var s = '', rows = 6, cols = 16, cs = 10.5, pal = ['k1', 'k2', 'k3', 'k4', 'k5', 'k6'];
    var P3 = [['per-tensor', function () { return 0; }, '1 scale'], ['per-channel', function (i) { return i; }, '1 per row'], ['per-group (g = 4)', function (i, j) { return i * 4 + (j >> 2); }, '1 per 4 along a row']];
    P3.forEach(function (p, k) {
      var x0 = 24 + k * 206, y0 = 50, g = T(x0, 38, p[0], 'h');
      for (var i = 0; i < rows; i++) for (var j = 0; j < cols; j++) { var id = p[1](i, j); g += R(x0 + j * cs, y0 + i * cs, cs - 1, cs - 1, pal[(id + (k === 2 ? i : 0)) % 6], 1.5); }
      g += T(x0, y0 + rows * cs + 18, p[2], 'sm');
      s += G(g, k * .7);
    });
    var T4 = [['INT4, FP16 scale + zero per 128', C.effBits(C.BPW['INT4 g128 asym, FP16 zero']), '4 + 32/128'], ['MXFP4, E8M0 scale per 32', C.effBits(C.BPW.MXFP4), '4 + 8/32'],
              ['NVFP4, E4M3 scale per 16 (+ FP32 per tensor)', 4.5, '4 + 8/16'], ['GGUF Q4_K, 144 bytes per 256', N.q4k.bpw, '144 · 8 / 256']];
    s += G(T(24, 186, 'What the scales cost: effective bits per 4-bit weight (bar: the overhead above 4)', 'h'), 2);
    T4.forEach(function (r, i) {
      var y = 204 + i * 34, w = (r[1] - 4) / 0.6 * 140;
      s += G(T(24, y + 18, r[0], 'ui') + R(316, y + 4, 140, 20, 'bx', 4) + R(316, y + 4, w, 20, 'acb', 4) + T(464, y + 18, f(r[1], 3) + ' bits', 'h') + T(616, y + 18, r[2], 'sm end'), 2.3 + i * .3);
    });
    s += G(T(320, 362, 'More scales follow the data more closely. Each one costs bits,', 'ui mid'), 3.6);
    s += G(T(320, 384, 'and only some layouts have a kernel that can read them.', 'ui mid'), 3.7);
    return s;
  } });

  S.push({ id: 'calibration', act: 1, ch: ['06_calibration'], title: 'Calibration: measure the range before you round', scale: '8 192 samples · 4 bits', draw: function () {
    var s = '', x0 = 40, x1 = 600, lo = -4.6, hi = 4.6, nb = 92, h = C.histogram(N.gauss, nb, lo, hi), hm = Math.max.apply(null, h), X = function (v) { return x0 + (v - lo) / (hi - lo) * (x1 - x0); };
    var bars = ''; for (var i = 0; i < nb; i++) { var bh = h[i] / hm * 150; bars += R(X(lo + i * (hi - lo) / nb), 190 - bh, (x1 - x0) / nb - .6, bh, 'hist', 0); }
    s += G(bars + L(x0, 190, x1, 190, 'ln') + T(x0, 30, 'a typical tensor: most values near zero, a thin tail', 'sm'), 0);
    function grid(c, y, cls, lab, mse, d) {
      var g = T(x0, y - 12, lab, 'h') + L(X(-c), y, X(c), y, 'ln2');
      for (var k = -7; k <= 7; k++) g += Cc(X(k * c / 7), y, 4.5, cls);
      g += L(X(-c), 44, X(-c), 190, cls === 'pt' ? 'ln dash' : 'ac dash') + L(X(c), 44, X(c), 190, cls === 'pt' ? 'ln dash' : 'ac dash') + T(X(c) + 4, 54, cls === 'pt' ? 'min–max' : 'best clip', 'sm' + (cls === 'pt' ? '' : ' acc'));
      g += T(x1, y - 12, 'error ' + mse.toExponential(2), 'sm end');
      return G(g, d);
    }
    s += grid(N.gMax, 240, 'pt', 'min–max: marks out to the largest value, ±' + f(N.gMax, 2) + 'σ', N.mseMax, .8);
    s += grid(N.gClip, 300, 'tok', 'error-minimising clip: ±' + f(N.gClip, 2) + 'σ', N.mseOpt, 1.8);
    s += G(T(320, 350, 'Same 16 marks, ' + Math.round(N.calibCut * 100) + '% less error, by clipping a tail that almost never occurs.', 'h mid acc'), 2.6);
    s += G(T(320, 382, 'Real calibration runs a few hundred samples: min–max, percentile, MSE or KL.', 'ui mid'), 3);
    return s;
  } });

  S.push({ id: 'targets', act: 1, ch: ['07_what_to_quantize', '31_kv_cache_quantization'], title: 'What to quantize, and what each choice buys', scale: 'four kinds of tensor', draw: function () {
    var s = '', R4 = [['Weights', 'memory and bandwidth', 'every serving setup starts here', 'k1'], ['Activations', 'low-precision math', 'needs weights quantized too: W8A8, W4A4', 'k2'],
      ['KV cache', 'context length, more users', '', 'k3'], ['Gradients, optimizer state', 'cheaper training', 'FP8 and FP4 training recipes', 'k6']];
    R4.forEach(function (r, i) {
      var y = 26 + i * 62;
      s += G(R(24, y, 592, 52, r[3], 10) + T(40, y + 22, r[0], 'lg') + T(40, y + 41, r[2], 'sm') + T(600, y + 22, 'buys: ' + r[1], 'h end'), i * .5);
    });
    var kib = N.kvTok / 1024;
    s += G(T(40, 26 + 2 * 62 + 41, 'Llama-3.1-8B at BF16: ' + kib + ' KiB per token → ' + N.kvSeq + ' GiB for one 32k-token sequence', 'sm acc'), 1.5);
    s += G(R(24, 284, 592, 62, 'bx', 10) + T(40, 306, 'Usually kept in high precision', 'h') + T(40, 328, 'norms · softmax · router logits · often the first and last layers', 'ui'), 2.4);
    s += G(T(320, 390, 'Each target saves something different. Pick by your bottleneck.', 'h mid acc'), 3);
    return s;
  } });

  // ======================= Act III — methods
  S.push({ id: 'axes', act: 2, ch: ['08_method_taxonomy', '00_grand_overview', 'appendix_c_method_index'], title: 'Not PTQ versus QAT: six questions', scale: 'every method is a point', draw: function () {
    var s = '', top = '', ax = N.AXES, x0 = 60, dx = 104, yT = 62, yB = 286, labs = ['data needed', 'when', 'activations', 'grid', 'bit budget', 'transform first'];
    ax.forEach(function (a, i) {
      var x = x0 + i * dx, g = L(x, yT, x, yB, 'ln') + T(x, yT - 24, labs[i], 'h mid'), t = '';
      a[1].forEach(function (v, k) { var y = yT + k / (a[1].length - 1) * (yB - yT); g += Cc(x, y, 3, 'pt'); t += T(x + 7, y + 4, v, 'sm halo'); });
      s += G(g, i * .12); top += G(t, i * .12);
    });
    N.METHODS.forEach(function (m, j) {
      var d = '';
      ax.forEach(function (a, i) { var k = a[1].indexOf(m.a[a[0]]), y = yT + k / (a[1].length - 1) * (yB - yT); d += (i ? 'L' : 'M') + (x0 + i * dx) + ' ' + r1(y + (j - 2.5) * 1.6); });
      s += G(P(d, 'lc' + m.c) + R(24 + j * 100, 318, 92, 22, 'k' + m.c, 11) + T(70 + j * 100, 333, m.n, 'sm mid'), 1 + j * .45);
    });
    s += top;
    s += G(T(320, 380, 'PTQ or QAT is one axis of six. Read a new paper as its six answers.', 'h mid acc'), 4);
    return s;
  } });

  S.push({ id: 'ladder', act: 2, ch: ['09_dynamic_vs_static', '10_data_free_quantization', '11_reconstruction_ptq', '12_qat_foundations', '13_quantization_aware_distillation', '14_mixed_precision_search'], title: 'The escalation ladder: climb only as far as you must', scale: 'cost ↑ · bits ↓', draw: function () {
    var s = '', st = [['Round to nearest', 'seconds · no data', 'ch 3', 'bx'], ['Calibrate the range', 'minutes · a few hundred samples', 'ch 6, 9', 'k1'],
      ['Transform first', 'CLE, SmoothQuant, rotations', 'ch 10, 26, 27', 'k2'], ['Reconstruct each layer', 'AdaRound, GPTQ · minutes to hours', 'ch 11, 24', 'k4'],
      ['Train through the rounding', 'QAT, distillation · a training run', 'ch 12, 13', 'k5'], ['Train low-bit from the start', 'BitNet, NVFP4 pretraining', 'ch 29, 30', 'k6']];
    st.forEach(function (o, i) {
      var x = 24 + i * 68, y = 26 + i * 50;
      s += G(R(x, y, 214, 44, o[3], 8) + T(x + 10, y + 19, o[0], 'h') + T(x + 10, y + 36, o[1], 'sm') + T(x + 222, y + 27, o[2], 'sm acc'), i * .55);
    });
    s += G(A(24, 344, 612, 344, 'ac') + T(612, 362, 'each rung: more cost, fewer bits reachable', 'sm end acc'), 3.4);
    s += G(T(34, 392, '8 bits: the first rungs are usually enough · 4 bits: transforms or reconstruction · below 3: training', 'ui'), 3.8);
    return s;
  } });

  S.push({ id: 'outliers', act: 2, ch: ['15_outliers'], title: 'The outlier problem', scale: 'one channel at 60σ', draw: function () {
    var s = '', n = 48, oi = 29, r = C.rng(4), base = 260, Hs = 3.4, bars = '';
    for (var i = 0; i < n; i++) { var v = i === oi ? 60 : 0.35 + Math.abs(C.randn(r)) * 0.9, h = v * Hs; bars += R(36 + i * 12, base - h, 9, h, i === oi ? 'bad' : 'hist', 1.5); }
    s += G(bars + L(30, base, 620, base, 'ln') + T(36, 30, '|activation| per channel, one token', 'sm'), 0);
    s += G(T(36 + oi * 12 + 16, base - 60 * Hs + 12, 'one channel, 60× larger,', 'h t5') + T(36 + oi * 12 + 16, base - 60 * Hs + 28, 'on every token', 'sm'), .8);
    s += G(R(30, base - 2 * Hs - 4, 590, 2 * Hs + 6, 'hl', 3) + T(36, base + 22, 'everything else lives down here', 'sm acc'), 1.6);
    s += G(R(24, 296, 296, 74, 'bx', 10) + T(36, 318, 'INT8, one scale per token', 'h') + T(36, 338, 'ordinary values share ~21 of 255 codes', 'ui') + T(36, 356, '18.7% round to exactly zero', 'ui'), 2.4);
    s += G(R(330, 296, 286, 74, 'bad', 10) + T(344, 318, 'signal-to-noise', 'h') + T(344, 338, '17.3 dB instead of ~42 dB', 'ui') + T(344, 356, 'at INT4: every ordinary value is 0', 'ui'), 3);
    s += G(T(320, 398, 'This is why LLM activations are hard, and why chapter 15 exists.', 'h mid acc'), 3.6);
    return s;
  } });

  S.push({ id: 'fixes', act: 2, ch: ['15_outliers', '23_weight_only_baselines', '26_smoothquant', '27_rotation_methods'], title: 'Four ways to beat an outlier', scale: 'clip · isolate · equalize · rotate', draw: function () {
    var s = '', Q4 = [['1 · clip', 'saturate it: free at run time,|but what it carried is lost', 'k4'], ['2 · isolate', 'keep its channel in FP16|(LLM.int8): a second kernel', 'k5'], ['3 · equalize', 'X·diag(s)⁻¹ · diag(s)·W: move the|difficulty into the weights (SmoothQuant)', 'k2'], ['4 · rotate', 'a Hadamard rotation spreads it|over every channel (QuaRot)', 'acb']];
    Q4.forEach(function (q, i) {
      var x = 24 + (i % 2) * 302, y = 20 + Math.floor(i / 2) * 176, g = R(x, y, 290, 164, q[2], 12) + T(x + 14, y + 24, q[0], 'lg') + T(x + 14, y + 42, q[1].split('|')[0], 'sm') + T(x + 14, y + 55, q[1].split('|')[1], 'sm');
      var bx = x + 20, by = y + 140, v = N.had, k;
      if (i === 0) { for (k = 0; k < 8; k++) { var hv = Math.min(Math.abs(v[k]), 3) * 22; g += R(bx + k * 30, by - hv, 20, hv, k === 3 ? 'bad' : 'hist', 2); } g += L(bx - 6, by - 66, bx + 240, by - 66, 'ac dash') + T(bx - 6, by - 72, 'clip', 'sm acc'); }
      if (i === 1) { for (k = 0; k < 8; k++) { var h1 = Math.abs(v[k]) * (k === 3 ? 8 : 22); g += R(bx + k * 30, by - h1, 20, h1, k === 3 ? 'k5' : 'hist', 2); } g += T(bx + 116, by - 50, 'FP16 path', 'sm t5'); }
      if (i === 2) { var sw = [1, 1, 1, 3, 1, 1, 1, 1]; for (k = 0; k < 8; k++) { var h2 = Math.abs(v[k] / sw[k]) * 22, h3 = sw[k] * 9; g += R(bx + k * 30, by - h2, 12, h2, 'hist', 2) + R(bx + k * 30 + 12, by - h3, 8, h3, 'k1', 2); } g += T(bx + 252, by - 4, 'X  W', 'sm end'); }
      if (i === 3) { for (k = 0; k < 8; k++) { var h4 = Math.abs(v[k]) * 8, h5 = Math.abs(N.hadR[k]) * 8; g += R(bx + k * 15, by - h4, 11, h4, k === 3 ? 'bad' : 'hist', 2) + R(bx + 136 + k * 15, by - h5, 11, h5, 'acb', 2); } g += A(bx + 118, by - 40, bx + 132, by - 40, 'ac') + T(bx + 56, by + 14, 'max ' + f(C.absmax(v), 1), 'sm mid') + T(bx + 196, by + 14, 'max ' + f(N.hadMax, 2), 'sm mid acc'); }
      s += G(g, i * .8);
    });
    s += G(T(320, 384, 'Equalizing and rotating are exact in float: the layer computes the same output.', 'ui mid'), 3.4);
    s += G(T(320, 404, 'Only the quantized version changes, for the better.', 'h mid acc'), 3.6);
    return s;
  } });

  S.push({ id: 'codebooks', act: 2, ch: ['16_nonuniform_and_codebook', '30_extreme_low_bit'], title: 'When the grid itself is wrong: codebooks', scale: '2 bits per weight', draw: function () {
    var s = '', pts = N.cbPts, sc = 46;
    function panel(x0, lab, cent, mse, cls, d) {
      var cx = x0 + 140, cy = 170, g = R(x0, 26, 280, 290, 'bx', 12) + T(x0 + 14, 50, lab, 'h');
      for (var i = 0; i < pts.length; i += 2) { var px = cx + pts[i][0] * sc, py = cy - pts[i][1] * sc; if (px > x0 + 6 && px < x0 + 274 && py > 62 && py < 290) g += Cc(px, py, 1.6, 'pt'); }
      cent.forEach(function (c) { g += Cc(cx + c[0] * sc, cy - c[1] * sc, 5.5, cls); });
      g += T(x0 + 14, 302, 'error ' + mse.toFixed(4), 'sm');
      return G(g, d);
    }
    var grid = []; N.cbGridLv.forEach(function (a) { N.cbGridLv.forEach(function (b) { grid.push([a * N.cbGridS, b * N.cbGridS]); }); });
    s += panel(24, 'even grid: 16 points, correlated pairs', grid, N.cbGridMse, 'k1', 0);
    s += panel(336, 'learned codebook: 16 points', N.cbKm.cent, N.cbKm.mse, 'tok', 1);
    s += G(T(320, 350, 'Same 16 points, ' + Math.round(N.cbCut * 100) + '% less error: put the marks where the weights are.', 'h mid acc'), 2);
    s += G(T(320, 376, 'Below ~3 bits: codebooks (AQLM, QuIP#, QTIP, GGUF i-quants),', 'ui mid'), 2.6);
    s += G(T(320, 398, 'or training with only −1, 0, +1 from the start (BitNet b1.58).', 'ui mid'), 2.8);
    return s;
  } });

  // ======================= Act IV — two worlds
  S.push({ id: 'cnn', act: 3, ch: ['17_cnn_quantization_anatomy', '18_cnn_ptq_practice', '19_cnn_qat_practice', '20_detection_and_dense_prediction', '21_vision_transformers'], title: 'ConvNets on NPUs: the INT8 recipe', scale: 'depthwise ranges span 500×', draw: function () {
    var s = '', base = 200, Y = function (a) { return (Math.log10(a) - Math.log10(0.005)) / (Math.log10(5) - Math.log10(0.005)) * 150; };
    var bars = ''; N.dw.forEach(function (a, i) { var h = Y(a); bars += R(30 + i * 18, base - h, 13, h, i < 4 ? 'bad' : 'hist', 2); });
    s += G(bars + L(26, base, 322, base, 'ln') + T(30, 30, 'weight range per channel, depthwise conv (log scale)', 'sm') + T(30, 220, 'channels → (ranges illustrative)', 'sm'), 0);
    var cMin = N.codes(N.dw[0], N.dwS), cMax = N.codes(N.dw[15], N.dwS);
    s += G(R(24, 240, 300, 60, 'bad', 10) + T(36, 262, 'one scale per tensor', 'h') + T(36, 282, 'small channels: ' + cMin + '–3 codes, or all zero', 'ui'), 1);
    s += G(R(24, 308, 300, 60, 'acb', 10) + T(36, 330, 'one scale per channel', 'h') + T(36, 350, 'every channel uses all 255 codes', 'ui'), 1.6);
    var rec = [['weights', 'INT8, symmetric, per channel'], ['activations', 'INT8, asymmetric, per tensor'], ['calibration', 'a few hundred images'], ['if not enough', 'CLE + bias correction → AdaRound → QAT']];
    s += G(R(344, 26, 272, 342, 'bx', 12) + T(360, 52, 'The recipe (2018, still the default)', 'h'), 2.2);
    rec.forEach(function (r, i) { s += G(T(360, 88 + i * 62, r[0], 'sm acc') + T(360, 108 + i * 62, r[1], i === 3 ? 'ui' : 'h'), 2.5 + i * .3); });
    s += G(T(320, 400, 'Detection heads, segmentation and ViTs each add their own traps (ch 20, 21).', 'ui mid'), 3.8);
    return s;
  } });

  S.push({ id: 'roofline', act: 3, ch: ['22_why_llms_differ', '41_quantized_kernels'], title: 'LLMs: generating text is a memory problem', scale: C.HW.h100.name + ' roofline', draw: function () {
    var s = '', x0 = 70, x1 = 600, y0 = 300, y1 = 40, il = Math.log10(0.25), ih = Math.log10(4096), tl = Math.log10(0.5), th = Math.log10(3000), pk = C.HW.h100.peak.bf16, bw = C.HW.h100.bw;
    var X = function (i) { return x0 + (Math.log10(i) - il) / (ih - il) * (x1 - x0); }, Y = function (t) { return y0 - (Math.log10(t) - tl) / (th - tl) * (y0 - y1); };
    s += G(L(x0, y0, x1, y0, 'ln') + L(x0, y0, x0, y1, 'ln') + T(335, y0 + 34, 'arithmetic intensity: FLOPs per byte moved (log)', 'sm mid') + T(20, 34, 'TFLOPS', 'sm'), 0);
    [1, 10, 100, 1000].forEach(function (i) { s += G(T(X(i), y0 + 16, comma(i), 'sm mid'), 0); });
    [1, 10, 100, 1000].forEach(function (t) { s += G(T(x0 - 8, Y(t) + 4, comma(t), 'sm end'), 0); });
    var d = ''; for (var k = 0; k <= 60; k++) { var I = Math.pow(10, il + (ih - il) * k / 60); d += (k ? 'L' : 'M') + r1(X(I)) + ' ' + r1(Y(Math.min(pk, I * bw))); }
    s += G(P(d, 'ac bold') + T(X(N.ridge), Y(pk) - 10, 'ridge ≈ ' + Math.round(N.ridge) + ' FLOP/byte', 'sm mid acc'), .4);
    var pts = [[1, 'decode, BF16 weights', 'bad'], [16 / N.bitsW4 * 1, 'decode, 4-bit weights', 'tok'], [2048, 'prefill, 2 048 tokens', 'pt']];
    pts.forEach(function (p, i) { s += G(Cc(X(p[0]), Y(Math.min(pk, p[0] * bw)), 7, p[2]) + T(X(p[0]) + (i === 2 ? -12 : 12), Y(Math.min(pk, p[0] * bw)) + (i === 2 ? 24 : 4), p[1], 'h' + (i === 2 ? ' end' : '')), 1.2 + i * .8); });
    s += G(T(335, 360, 'Batch-1 decode does ~1 FLOP per byte of BF16 weights: the GPU waits on memory.', 'ui mid'), 3.2);
    s += G(T(335, 384, N.P + 'B on one ' + C.HW.h100.name + ': ≤ ' + f(N.tokBF16, 1) + ' tokens/s in BF16, ≤ ' + f(N.tokW4, 1) + ' at 4 bits.', 'h mid acc'), 3.6);
    return s;
  } });

  S.push({ id: 'llmkit', act: 3, ch: ['23_weight_only_baselines', '24_gptq', '25_awq', '26_smoothquant', '27_rotation_methods', '28_w4a8_and_fullstack', '29_fp8_and_fp4', '30_extreme_low_bit', '31_kv_cache_quantization', '32_quantized_finetuning', '33_moe_ssm_multimodal'], title: 'The LLM toolkit, by what it attacks', scale: 'chapters 23–33', draw: function () {
    var s = '', cols = [
      ['weights', 'k1', [['baselines: RTN, HQQ, NF4', '23'], ['GPTQ: error compensation', '24'], ['AWQ: activation-aware', '25']]],
      ['activations', 'k2', [['SmoothQuant: equalize', '26'], ['QuaRot: rotate', '27'], ['W4A8: full-stack schemes', '28']]],
      ['the format', 'k6', [['FP8 and FP4: NVFP4, MXFP4', '29'], ['2 bits and below: codebooks, ternary', '30']]],
      ['beyond weights', 'k3', [['KV cache: longer context', '31'], ['fine-tuning: QLoRA', '32'], ['MoE, SSMs: multimodal too', '33']]]];
    cols.forEach(function (c, i) {
      var x = 20 + i * 152;
      s += G(R(x, 24, 144, 30, c[1], 15) + T(x + 72, 44, c[0], 'h mid'), i * .5);
      c[2].forEach(function (m, j) { var y = 70 + j * 78; s += G(R(x, y, 144, 66, 'bx', 9) + T(x + 10, y + 22, 'ch ' + m[1], 'sm acc') + T(x + 10, y + 42, m[0].split(': ')[0], 'h') + T(x + 10, y + 58, m[0].split(': ')[1] || '', 'sm'), i * .5 + .2 + j * .2); });
    });
    s += G(T(320, 330, 'Weight-only 4-bit (GPTQ, AWQ) is the default for serving at small batch;', 'ui mid'), 3);
    s += G(T(320, 352, 'FP8 and NVFP4 quantize the math as well, where the hardware has it.', 'ui mid'), 3.1);
    s += G(T(320, 390, 'Each chapter: the problem, the derivation, the cost, the failure modes.', 'h mid acc'), 3.5);
    return s;
  } });

  S.push({ id: 'lineage', act: 3, ch: ['34_cross_pollination'], title: 'Same ideas, both directions', scale: '1993 → 2024', draw: function () {
    var s = '', rows = [['second-order', 'Optimal Brain Surgeon', '1993 · pruning, small nets', 'OBQ → GPTQ', '2022 · LLM weights'], ['equalize', 'Cross-layer equalization', '2019 · MobileNets', 'SmoothQuant, AWQ', '2022–23 · LLM activations'],
      ['learned rounding', 'AdaRound, BRECQ', '2020–21 · ConvNets', 'block reconstruction', 'reused for LLM PTQ'], ['rotate', 'Hadamard transform', 'classical signal processing', 'QuIP → QuaRot', '2023–24 · the transformer-specific idea']];
    s += G(T(140, 30, 'first shown on ConvNets, or older', 'sm mid t2') + T(470, 30, 'famous on LLMs', 'sm mid acc'), 0);
    rows.forEach(function (r, i) {
      var y = 44 + i * 74;
      s += G(T(24, y + 8, r[0], 'sm acc') + R(24, y + 14, 232, 50, 'k2', 10) + T(38, y + 36, r[1], 'h') + T(38, y + 53, r[2], 'sm'), .3 + i * .6);
      s += G(A(262, y + 39, 346, y + 39, 'ac') + R(352, y + 14, 264, 50, 'acb', 10) + T(366, y + 36, r[3], 'h') + T(366, y + 53, r[4], 'sm'), .6 + i * .6);
    });
    s += G(T(320, 368, 'Most famous LLM methods grew from ConvNet-era ideas; rotation is the exception.', 'h mid acc'), 3.2);
    s += G(T(320, 392, 'Chapter 34 tests which of them transfer back to ConvNets, and why some cannot.', 'ui mid'), 3.5);
    return s;
  } });

  // ======================= Act V — shipping it
  S.push({ id: 'gguf', act: 4, ch: ['35_gguf_part1', '36_gguf_part2', '37_other_formats'], title: 'Files: what the bytes on disk look like', scale: 'GGUF Q4_0 and Q4_K', draw: function () {
    var s = '', bw = 30;
    function strip(t, y, d, lab) {
      var g = T(24, y - 10, lab, 'h'), x = 24, mw = 56, small = t.fields.filter(function (fl) { return fl[1] * 584 / t.bytes < mw; }), sb = small.reduce(function (a, fl) { return a + fl[1]; }, 0), sc = (584 - small.length * mw) / (t.bytes - sb);
      t.fields.forEach(function (fl) { var w = small.indexOf(fl) >= 0 ? mw : fl[1] * sc; g += R(x, y, w - 2, 34, 'role-' + fl[2], 4) + T(x + w / 2, y + 16, fl[0], 'h mid') + T(x + w / 2, y + 29, fl[1] + ' B', 'sm mid'); x += w; });
      return G(g, d);
    }
    s += strip(N.q40, 46, 0, 'Q4_0 · one block = ' + N.q40.n + ' weights');
    s += G(T(24, 102, N.q40.bytes + ' bytes × 8 / ' + N.q40.n + ' weights = ' + f(N.q40.bpw, 2) + ' bits per weight   ·   ' + N.q40.deq, 'ui'), .6);
    var nib = ''; for (var i = 0; i < 16; i++) nib += R(24 + i * 36.5, 124, 17, 18, 'bit-v', 2) + R(24 + i * 36.5 + 17.5, 124, 17, 18, 'bit-e', 2);
    s += G(nib + T(24, 160, 'each byte of qs holds two 4-bit codes: weight j (low nibble) and weight j + 16 (high nibble)', 'sm'), 1.2);
    s += strip(N.q4k, 204, 1.8, 'Q4_K · one super-block = ' + N.q4k.n + ' weights, eight sub-blocks of 32');
    s += G(T(24, 260, N.q4k.bytes + ' bytes × 8 / ' + N.q4k.n + ' = ' + f(N.q4k.bpw, 2) + ' bits per weight: 6-bit scales, themselves scaled by d and dmin', 'ui'), 2.4);
    s += G(T(320, 304, 'The scale sits next to its codes, because the CPU reads memory in order.', 'h mid acc'), 3);
    var fm = ['safetensors + compressed-tensors', 'GPTQ / AWQ packing', 'ONNX Q/DQ', 'TFLite', 'TensorRT engine', 'MLX', 'Core ML'];
    var cx = 24, cy = 350, chips = '';
    fm.forEach(function (m) { var w = 16 + m.length * 6.1; if (cx + w > 616) { cx = 24; cy += 28; } chips += R(cx, cy, w, 22, 'bx', 11) + T(cx + w / 2, cy + 15, m, 'sm mid'); cx += w + 8; });
    s += G(T(24, 340, 'and every other format you will meet (ch 37):', 'sm') + chips, 3.4);
    return s;
  } });

  S.push({ id: 'kernels', act: 4, ch: ['38_pytorch_quantization', '39_deployment_toolchains', '40_llm_serving_stacks', '41_quantized_kernels'], title: 'Kernels: where speed is won or lost', scale: 'W4A16 on ' + C.HW.h100.name, draw: function () {
    var s = '', box = function (x, y, w, t, sub, c) { return R(x, y, w, 50, c, 9) + T(x + w / 2, y + 22, t, 'h mid') + T(x + w / 2, y + 39, sub, 'sm mid'); };
    s += G(box(20, 34, 140, 'memory', '4-bit weights', 'k1') + A(160, 59, 188, 59, 'ac') + box(190, 34, 150, 'registers', 'unpack, × scale', 'k4') + A(340, 59, 368, 59, 'ac') + box(370, 34, 140, 'tensor core', '16-bit multiply', 'k2') + A(510, 59, 538, 59, 'ac') + box(540, 34, 80, 'out', 'BF16', 'bx'), 0);
    s += G(P('M90 84 V98 H580 V84', 'ln2 dash'), .6) + dot('M90 84 L90 98 L580 98 L580 84', 2.4, .8, 3.5);
    var x0 = 70, x1 = 600, yb = 300, yt = 130, ml = 0, mh = Math.log10(4096), X = function (m) { return x0 + Math.log10(m) / mh * (x1 - x0); }, Y = function (v) { return yb - v / 4 * (yb - yt); };
    s += G(L(x0, yb, x1, yb, 'ln') + L(x0, yb, x0, yt, 'ln') + L(x0, Y(1), x1, Y(1), 'ln2 dash') + T(x0 + 8, Y(1) - 6, 'no gain', 'sm') + T(335, yb + 34, 'batch size (tokens per step, log)', 'sm mid') + T(x0, yt - 14, 'speed-up over BF16 weights (roofline model, ch 41)', 'sm'), .8);
    [1, 8, 64, 512, 4096].forEach(function (m) { s += G(T(X(m), yb + 16, comma(m), 'sm mid'), .8); });
    [0, 1, 2, 3, 4].forEach(function (v) { s += G(T(x0 - 8, Y(v) + 4, v + '×', 'sm end'), .8); });
    var d = ''; for (var k = 0; k <= 72; k++) { var m = Math.pow(10, mh * k / 72); d += (k ? 'L' : 'M') + r1(X(m)) + ' ' + r1(Y(N.spd(m))); }
    s += G(P(d, 'ac bold'), 1.4);
    [[1, 'batch 1'], [128, 'batch 128'], [4096, 'batch 4 096']].forEach(function (p, i) { var v = N.spd(p[0]); s += G(Cc(X(p[0]), Y(v), 6, 'tok') + T(X(p[0]) + (i === 2 ? -10 : 12), Y(v) + (i === 0 ? 24 : i === 2 ? -12 : 4), f(v, 2) + '× · ' + p[1], 'h' + (i === 2 ? ' end' : '')), 2 + i * .5); });
    s += G(T(335, 364, 'The win is bandwidth, not math: once the batch is large, unpacking only costs time.', 'ui mid'), 3.4);
    s += G(T(335, 388, 'Toolchains and servers (TensorRT, ONNX Runtime, vLLM, llama.cpp…) pick the kernel.', 'sm mid'), 3.7);
    return s;
  } });

  S.push({ id: 'practice', act: 4, ch: ['42_handson_cnn_ptq', '43_handson_export_and_deploy', '44_handson_qat', '45_handson_llm', '46_handson_gguf', '47_debugging_playbook', '48_evaluating_quantized_models'], title: 'Practice: prove it ran, then measure it honestly', scale: 'one loop for every project', draw: function () {
    var s = '', st = [['1 · target', 'the chip’s menu', 'k1'], ['2 · choose', 'tensors, format', 'k2'], ['3 · fit', 'calibrate first', 'k4'], ['4 · ship', 'prove it ran', 'k5'], ['5 · measure', 'KL vs original', 'acb']];
    var cx = 182, cy = 192, rx = 122, ry = 134, bw = 108, bh = 46, step = 2 * Math.PI / 5;
    var pt = function (t) { return [cx + rx * Math.cos(t), cy + ry * Math.sin(t)]; };
    var out = function (t, c) { var q = pt(t), b = pt(c); return Math.abs(q[0] - b[0]) > bw / 2 + 6 || Math.abs(q[1] - b[1]) > bh / 2 + 6; };
    st.forEach(function (o, i) {
      var a = -Math.PI / 2 + i * step, a2 = a + step, b = pt(a), t0 = a, t1 = a2, k, d = '';
      while (!out(t0, a)) t0 += .01; while (!out(t1, a2)) t1 -= .01;
      for (k = 0; k <= 16; k++) { var q = pt(t0 + (t1 - t0) * k / 16); d += (k ? 'L' : 'M') + r1(q[0]) + ' ' + r1(q[1]); }
      var e = pt(t1), e0 = pt(t1 - .02);
      s += G(P(d, 'ac') + head(e[0], e[1], Math.atan2(e[1] - e0[1], e[0] - e0[0]), 1), i * .5 + .3);
      s += G(R(b[0] - bw / 2, b[1] - bh / 2, bw, bh, o[2], 10) + T(b[0], b[1] - 3, o[0], 'h mid') + T(b[0], b[1] + 13, o[1], 'sm mid'), i * .5);
    });
    var sy = [['accuracy at chance', 'a scale or zero-point bug,: not quantization itself'], ['quantized but not faster', 'no integer kernel ran:: read the profiler'], ['fine in tests, bad in production', 'calibration data that does: not look like real inputs'], ['perplexity flat, answers changed', 'measure KL and flips,: not perplexity alone']];
    s += G(R(362, 30, 254, 330, 'bx', 12) + T(376, 54, 'The debugging playbook (ch 47)', 'h') + T(376, 70, 'symptom → first suspect', 'sm'), 2.6);
    sy.forEach(function (r, i) { var t = r[1].split(': '); s += G(T(376, 104 + i * 64, r[0], 'h t5') + T(376, 122 + i * 64, t[0], 'sm') + T(376, 136 + i * 64, t[1] || '', 'sm'), 2.9 + i * .3); });
    s += G(T(320, 398, 'Hands-on chapters run this loop on a CNN, an exported graph, QAT, an LLM and GGUF.', 'ui mid'), 4.2);
    return s;
  } });

  S.push({ id: 'guide', act: 4, ch: ['00_grand_overview', '49_decision_guide', 'labs'], title: 'How to read this guide', scale: '50 chapters · 6 rungs each', draw: function () {
    var s = '', rg = [['0', 'Story', 'a child could follow it'], ['1', 'Picture', 'diagrams and a lab'], ['2', 'Mechanism', 'real tools, real numbers'], ['3', 'Derivation', 'math, checked by code'], ['4', 'Practice', 'recipes and pitfalls'], ['5', 'Frontier', 'open questions']];
    rg.forEach(function (r, i) {
      var y = 316 - i * 50, x = 24 + i * 14;
      s += G(R(x, y, 250, 42, 'rung' + r[0], 8) + T(x + 14, y + 26, r[0], 'big') + T(x + 44, y + 19, r[1], 'h') + T(x + 44, y + 34, r[2], 'sm'), i * .3);
    });
    s += G(T(24, 384, 'every chapter climbs the same six rungs: choose your depth', 'sm acc'), 1.9);
    var fx2 = [['50', 'chapters, 7 parts'], ['57', 'live labs'], ['65', 'methods indexed'], ['60', 'experiments']];
    fx2.forEach(function (r, i) { var x = 352 + (i % 2) * 134, y = 40 + Math.floor(i / 2) * 82; s += G(R(x, y, 126, 70, 'bx', 10) + T(x + 63, y + 36, r[0], 'xl mid acc') + T(x + 63, y + 57, r[1], 'ui mid'), 2.2 + i * .25); });
    s += G(R(352, 214, 260, 96, 'acb', 12) + T(368, 240, 'Not sure where to start?', 'h') + T(368, 262, 'Chapter 49 turns your hardware,', 'ui') + T(368, 280, 'model and data into a recipe.', 'ui') + T(368, 298, 'Chapter 0 maps the whole field.', 'ui'), 3.4);
    return s;
  } });

  // video-only cards
  S.push({ id: 'intro', act: 0, video: true, ch: [], title: 'Quantization: the big picture', scale: 'the deep guide', draw: function () {
    var s = '', st = [1, 2, 3, 4];
    s += G(st.map(function (k, i) { return R(236 + i * 44, 210 - k * 34, 34, k * 34, 'stair', 4); }).join(''), 0);
    s += G(T(320, 264, 'Quantization', 'hero mid'), .5);
    s += G(T(320, 300, 'how a neural network survives being rounded', 'lg mid'), 1);
    s += G(T(320, 340, 'a narrated tour of the deep guide', 'ui mid acc'), 1.5);
    return s;
  } });
  S.push({ id: 'outro', act: 4, video: true, ch: [], title: 'Start reading', scale: 'divine-benevolence.github.io/quantization', draw: function () {
    var s = '';
    s += G(T(320, 140, 'Start with Chapter 0,', 'big mid'), 0);
    s += G(T(320, 176, 'or the path that matches your work.', 'big mid'), .4);
    var w = [['Edge & NPUs', 'k1'], ['LLMs on GPUs', 'k2'], ['llama.cpp', 'k4'], ['Something broke', 'k5'], ['The math', 'k6']];
    w.forEach(function (o, i) { s += G(R(28 + i * 120, 216, 112, 40, o[1], 20) + T(84 + i * 120, 241, o[0], 'h mid'), .8 + i * .2); });
    s += G(T(320, 320, 'divine-benevolence.github.io/quantization', 'lg mid acc'), 2);
    return s;
  } });

  var byId = {}; S.forEach(function (sc, i) { sc.i = i; byId[sc.id] = sc; });
  var api = { ACTS: ACTS, S: S, N: N, byId: byId, esc: esc };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.QLBP = api;
})(typeof window !== 'undefined' ? window : this);
