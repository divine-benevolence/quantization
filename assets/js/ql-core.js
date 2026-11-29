/* ==========================================================================
   Quantization — computational core
   Pure functions only: no DOM. Every lab draws with these, and
   tools/test_labs.js checks them against the numbers printed in chapters.
   Notation follows the book: x real, x_q code, x̂ dequantized, s scale,
   z zero-point, b bits, g group size, H = 2XXᵀ.
   ========================================================================== */
(function (root) {
  'use strict';
  var Q = {};

  // ============================================================ random ==
  function rng(seed) { var a = (seed >>> 0) || 1; return function () { a = (a + 0x6D2B79F5) >>> 0; var t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function randn(r) { var u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function laplace(r) { var u = r() - 0.5; return -Math.sign(u) * Math.log(1 - 2 * Math.abs(u) + 1e-300); }
  function studentT(r, nu) { var z = randn(r), c = 0; for (var i = 0; i < nu; i++) { var g = randn(r); c += g * g; } return z / Math.sqrt(c / nu); }
  Q.rng = rng; Q.randn = randn;

  /** n samples of a named distribution. opt: {frac, mag, seed}. Unit-ish scale. */
  function sample(kind, n, seed, opt) {
    opt = opt || {}; var r = rng(seed || 1), out = new Float64Array(n), f = opt.frac == null ? 0.002 : opt.frac, mag = opt.mag || 12;
    for (var i = 0; i < n; i++) {
      var x;
      switch (kind) {
        case 'laplace': x = laplace(r) / Math.SQRT2; break;
        case 'uniform': x = (r() * 2 - 1) * Math.sqrt(3); break;
        case 'relu': x = Math.max(0, randn(r)); break;
        case 'gelu': { var g = randn(r) * 1.2; x = 0.5 * g * (1 + Math.tanh(0.7978845608 * (g + 0.044715 * g * g * g))); break; }
        case 'bimodal': x = (r() < 0.5 ? -1.6 : 1.6) + 0.45 * randn(r); break;
        case 'lognormal': x = Math.exp(0.8 * randn(r)) - 1.37; break;
        case 'heavy': x = studentT(r, 3) / Math.sqrt(3); break;
        case 'outlier': x = r() < f ? randn(r) * mag : randn(r); break;
        case 'sine': x = Math.sqrt(2) * Math.sin(2 * Math.PI * r()); break;
        default: x = randn(r);
      }
      out[i] = x;
    }
    return out;
  }
  Q.sample = sample;
  Q.DISTS = [['gauss', 'Gaussian'], ['laplace', 'Laplace (weights)'], ['heavy', 'Student-t ν=3'], ['outlier', 'Gaussian + outliers'], ['relu', 'post-ReLU'], ['gelu', 'post-GELU'], ['bimodal', 'bimodal'], ['lognormal', 'log-normal (skewed)'], ['uniform', 'uniform'], ['sine', 'full-scale sine']];

  // ============================================================= stats ==
  function absmax(xs) { var m = 0; for (var i = 0; i < xs.length; i++) { var a = Math.abs(xs[i]); if (a > m) m = a; } return m; }
  function minmax(xs) { var lo = Infinity, hi = -Infinity; for (var i = 0; i < xs.length; i++) { if (xs[i] < lo) lo = xs[i]; if (xs[i] > hi) hi = xs[i]; } return [lo, hi]; }
  function mean(xs) { var s = 0; for (var i = 0; i < xs.length; i++) s += xs[i]; return s / xs.length; }
  function std(xs) { var m = mean(xs), s = 0; for (var i = 0; i < xs.length; i++) s += (xs[i] - m) * (xs[i] - m); return Math.sqrt(s / xs.length); }
  function kurtosis(xs) { var m = mean(xs), s2 = 0, s4 = 0; for (var i = 0; i < xs.length; i++) { var d = xs[i] - m, d2 = d * d; s2 += d2; s4 += d2 * d2; } s2 /= xs.length; s4 /= xs.length; return s4 / (s2 * s2 || 1e-30); }
  function mse(a, b) { var e = 0; for (var i = 0; i < a.length; i++) { var d = a[i] - b[i]; e += d * d; } return e / a.length; }
  function sqnrDb(x, xh) { var p = 0, e = 0; for (var i = 0; i < x.length; i++) { p += x[i] * x[i]; var d = x[i] - xh[i]; e += d * d; } return 10 * Math.log10(p / Math.max(e, 1e-30)); }
  function cosine(a, b) { var ab = 0, aa = 0, bb = 0; for (var i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; } return ab / Math.sqrt(aa * bb || 1e-30); }
  function percentileAbs(xs, p) { var a = Array.prototype.map.call(xs, Math.abs).sort(function (u, v) { return u - v; }); var k = Math.min(a.length - 1, Math.max(0, Math.ceil(p / 100 * a.length) - 1)); return a[k]; }
  function quantile(xs, p) { var a = Array.prototype.slice.call(xs).sort(function (u, v) { return u - v; }); var k = Math.min(a.length - 1, Math.max(0, Math.round(p * (a.length - 1)))); return a[k]; }
  function histogram(xs, nb, lo, hi) { var h = new Float64Array(nb), w = (hi - lo) / nb || 1; for (var i = 0; i < xs.length; i++) { var k = Math.floor((xs[i] - lo) / w); if (k >= 0 && k < nb) h[k]++; else if (xs[i] === hi) h[nb - 1]++; } return h; }
  Q.absmax = absmax; Q.minmax = minmax; Q.mean = mean; Q.std = std; Q.kurtosis = kurtosis; Q.mse = mse; Q.sqnrDb = sqnrDb; Q.cosine = cosine;
  Q.percentileAbs = percentileAbs; Q.quantile = quantile; Q.histogram = histogram;
  Q.db = function (ratio) { return 10 * Math.log10(ratio); };

  // ========================================================== rounding ==
  /** Round half to even — the default ⌊·⌉ of this book. */
  function rhe(x) { var f = Math.floor(x), d = x - f; if (d > 0.5) return f + 1; if (d < 0.5) return f; return (f % 2 === 0) ? f : f + 1; }
  function roundBy(x, mode, r) {
    switch (mode) {
      case 'away': return x < 0 ? -Math.round(-x) : Math.round(x);
      case 'floor': return Math.floor(x);
      case 'trunc': return x < 0 ? Math.ceil(x) : Math.floor(x);
      case 'stoch': { var f = Math.floor(x); return f + ((r ? r() : Math.random()) < (x - f) ? 1 : 0); }
      default: return rhe(x);
    }
  }
  Q.rhe = rhe; Q.roundBy = roundBy;

  // ===================================================== affine quantizer ==
  /** Code range for b bits. signed: [-2^(b-1), 2^(b-1)-1] (restricted: symmetric ±(2^(b-1)-1)). */
  function codeRange(bits, signed, restricted) {
    if (signed) { var m = Math.pow(2, bits - 1); return restricted ? [-(m - 1), m - 1] : [-m, m - 1]; }
    return [0, Math.pow(2, bits) - 1];
  }
  /** Scale and zero-point from a real range [lo, hi]. opt: {sym, signed, restricted}. */
  function qparams(lo, hi, bits, opt) {
    opt = opt || {}; lo = Math.min(lo, 0); hi = Math.max(hi, 0);
    var signed = opt.signed != null ? opt.signed : !!opt.sym, cr = codeRange(bits, signed, opt.restricted), qmin = cr[0], qmax = cr[1], s, z;
    if (opt.sym) {
      var amax = Math.max(Math.abs(lo), Math.abs(hi)) || 1e-12;
      if (signed) { s = amax / (Math.pow(2, bits - 1) - 1 || 1); z = 0; }
      else { s = (hi || 1e-12) / qmax; z = 0; }
    } else {
      s = (hi - lo) / (qmax - qmin) || 1e-12; z = rhe(qmin - lo / s); z = Math.max(qmin, Math.min(qmax, z));
    }
    return { s: s, z: z, qmin: qmin, qmax: qmax, bits: bits };
  }
  function quant(x, p, mode, r) { var q = roundBy(x / p.s, mode, r) + p.z; return q < p.qmin ? p.qmin : q > p.qmax ? p.qmax : q; }
  function dequant(q, p) { return p.s * (q - p.z); }
  /** Quantize-dequantize an array; returns codes, x̂, and how many values clipped. */
  function fakeQuant(xs, p, mode, seed) {
    var r = mode === 'stoch' ? rng(seed || 7) : null, n = xs.length, codes = new Int32Array(n), xh = new Float64Array(n), clipped = 0;
    for (var i = 0; i < n; i++) {
      var raw = roundBy(xs[i] / p.s, mode, r) + p.z, q = raw < p.qmin ? p.qmin : raw > p.qmax ? p.qmax : raw;
      if (q !== raw) clipped++;
      codes[i] = q; xh[i] = p.s * (q - p.z);
    }
    return { codes: codes, xh: xh, clipped: clipped };
  }
  /** Symmetric signed fake-quant with clip c (restricted range, the weight convention). */
  function qSym(x, c, bits) { var qm = Math.pow(2, bits - 1) - 1, s = c / qm || 1e-12, q = rhe(x / s); if (q > qm) q = qm; if (q < -qm) q = -qm; return q * s; }
  function qSymArr(xs, c, bits) { var o = new Float64Array(xs.length); for (var i = 0; i < xs.length; i++) o[i] = qSym(xs[i], c, bits); return o; }
  function mseSym(xs, c, bits) { var e = 0; for (var i = 0; i < xs.length; i++) { var d = xs[i] - qSym(xs[i], c, bits); e += d * d; } return e / xs.length; }
  /** Split MSE at clip c into the clipped-tail part and the in-range rounding part. */
  function mseSplit(xs, c, bits) {
    var ec = 0, er = 0;
    for (var i = 0; i < xs.length; i++) { var d = xs[i] - qSym(xs[i], c, bits); if (Math.abs(xs[i]) > c) ec += d * d; else er += d * d; }
    return { clip: ec / xs.length, round: er / xs.length, total: (ec + er) / xs.length };
  }
  Q.codeRange = codeRange; Q.qparams = qparams; Q.quant = quant; Q.dequant = dequant; Q.fakeQuant = fakeQuant;
  Q.qSym = qSym; Q.qSymArr = qSymArr; Q.mseSym = mseSym; Q.mseSplit = mseSplit;
  /** Textbook SQNR of a b-bit uniform quantizer driven by a full-scale sine: 6.02 b + 1.76 dB. */
  Q.sqnrTheory = function (bits) { return 6.02 * bits + 1.76; };

  // ======================================================= calibration ==
  function erfc(x) { var z = Math.abs(x), t = 1 / (1 + 0.3275911 * z), y = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z); return x >= 0 ? y : 2 - y; }
  function golden(f, lo, hi, it) { var g = (Math.sqrt(5) - 1) / 2, a = lo, b = hi, c = b - g * (b - a), d = a + g * (b - a); for (var i = 0; i < (it || 90); i++) { if (f(c) < f(d)) b = d; else a = c; c = b - g * (b - a); d = a + g * (b - a); } return (a + b) / 2; }
  /** Expected MSE of a symmetric b-bit clip at α: Laplace(0, β) and Gaussian(0, σ) priors (ACIQ, Banner et al. 2019). */
  function aciqLaplaceMSE(alpha, beta, bits) { return 2 * beta * beta * Math.exp(-alpha / beta) + alpha * alpha / (3 * Math.pow(4, bits)); }
  function aciqGaussMSE(alpha, sigma, bits) {
    var t = (alpha * alpha + sigma * sigma) * erfc(alpha / (sigma * Math.SQRT2)) - alpha * sigma * Math.sqrt(2 / Math.PI) * Math.exp(-alpha * alpha / (2 * sigma * sigma));
    return t + alpha * alpha / (3 * Math.pow(4, bits));
  }
  function aciqRatio(prior, bits) { return prior === 'gauss' ? golden(function (a) { return aciqGaussMSE(a, 1, bits); }, 0.1, 14) : golden(function (a) { return aciqLaplaceMSE(a, 1, bits); }, 0.1, 40); }
  /** TensorRT-style entropy calibration on |x|. Returns {t: threshold, curve: [{t, kl}], P, Q at the optimum}. */
  function klCalibrate(xs, bits, nbins, keepCurve) {
    nbins = nbins || 2048; var nq = Math.pow(2, bits - 1), mx = absmax(xs) || 1, hist = new Float64Array(nbins), w = mx / nbins, i;
    for (i = 0; i < xs.length; i++) { if (xs[i] === 0) continue; var k = Math.min(nbins - 1, Math.floor(Math.abs(xs[i]) / w)); hist[k]++; }
    var best = Infinity, bestI = nbins, curve = [], stride = Math.max(1, Math.floor((nbins - nq) / 400));
    for (var t = nq; t <= nbins; t += (t + stride > nbins && t < nbins ? nbins - t : stride)) {
      var kl = klAt(hist, t, nq);
      if (keepCurve) curve.push({ t: (t + 0.5) * w, kl: kl });
      if (kl < best) { best = kl; bestI = t; }
      if (t === nbins) break;
    }
    return { t: (bestI + 0.5) * w, kl: best, curve: curve, hist: hist, w: w, bin: bestI };
  }
  /** KL(P‖Q) for a candidate threshold at bin t, with nq quantized bins. P folds the clipped tail into its last bin; Q does not. */
  function klAt(hist, t, nq, out) {
    var P = new Float64Array(t), Qd = new Float64Array(t), j, nbins = hist.length;
    for (j = 0; j < t; j++) P[j] = hist[j];
    var tail = 0; for (j = t; j < nbins; j++) tail += hist[j]; P[t - 1] += tail;
    var step = t / nq;
    for (var q = 0; q < nq; q++) {
      var a = Math.floor(q * step), b = q === nq - 1 ? t : Math.floor((q + 1) * step), sum = 0, nz = 0, u;
      for (u = a; u < b; u++) { sum += hist[u]; if (hist[u] > 0) nz++; }
      for (u = a; u < b; u++) Qd[u] = hist[u] > 0 ? sum / nz : 0;
    }
    var sp = 0, sq = 0; for (j = 0; j < t; j++) { sp += P[j]; sq += Qd[j]; }
    var kl = 0; for (j = 0; j < t; j++) if (P[j] > 0) { var pp = P[j] / sp, qq = Qd[j] / sq; kl += pp * Math.log(pp / Math.max(qq, 1e-12)); }
    if (out) { out.P = P; out.Q = Qd; }
    return kl;
  }
  /** Clip threshold for a symmetric quantizer by method name. */
  function calibrate(xs, method, bits, opt) {
    opt = opt || {};
    switch (method) {
      case 'minmax': return absmax(xs);
      case 'pct': return percentileAbs(xs, opt.p || 99.99);
      case 'mse': { var mx = absmax(xs), best = Infinity, bc = mx, NG = opt.grid || 120; for (var i = 1; i <= NG; i++) { var c = mx * Math.pow(i / NG, 1.5), e = mseSym(xs, c, bits); if (e < best) { best = e; bc = c; } } return bc; }
      case 'cos': { var mx2 = absmax(xs), b2 = -Infinity, c2 = mx2, NG2 = opt.grid || 120; for (var k = 1; k <= NG2; k++) { var cc = mx2 * Math.pow(k / NG2, 1.5), v = cosine(xs, qSymArr(xs, cc, bits)); if (v > b2) { b2 = v; c2 = cc; } } return c2; }
      case 'kl': return klCalibrate(xs, bits, opt.nbins || 2048).t;
      case 'aciq': { var mu = mean(xs), b = 0; for (var j = 0; j < xs.length; j++) b += Math.abs(xs[j] - mu); b /= xs.length; return aciqRatio('laplace', bits) * b; }
      case 'aciqg': return aciqRatio('gauss', bits) * std(xs);
      default: return absmax(xs);
    }
  }
  /** Range estimate across batches: 'max' (running max), 'ema' (EMA of per-batch max), 'mean' (mean of per-batch max). */
  function batchRange(batches, how, momentum) {
    var m = momentum == null ? 0.9 : momentum, run = null, acc = 0;
    batches.forEach(function (bt, i) { var a = absmax(bt); if (how === 'max') run = run === null ? a : Math.max(run, a); else if (how === 'ema') run = run === null ? a : m * run + (1 - m) * a; else acc += a; });
    return how === 'mean' ? acc / batches.length : run;
  }
  Q.erfc = erfc; Q.golden = golden; Q.aciqLaplaceMSE = aciqLaplaceMSE; Q.aciqGaussMSE = aciqGaussMSE; Q.aciqRatio = aciqRatio;
  Q.klCalibrate = klCalibrate; Q.klAt = klAt; Q.calibrate = calibrate; Q.batchRange = batchRange;
  Q.CALIBRATORS = [['minmax', 'min–max'], ['pct', 'percentile'], ['mse', 'MSE search'], ['cos', 'cosine search'], ['kl', 'KL / entropy'], ['aciq', 'ACIQ (Laplace)']];

  // ==================================================== number formats ==
  /** A floating-point format spec: e exponent bits, m mantissa bits, bias, and special-value convention.
      conv: 'ieee' (top exponent = Inf/NaN), 'fn' (finite; only S.1111.111 is NaN — E4M3FN), 'fnuz' (finite, −0 is NaN), 'none' (all finite, e.g. FP4/FP6), 'e8m0' (exponent only). */
  var FMT = {
    fp32: { name: 'FP32', kind: 'fp', e: 8, m: 23, conv: 'ieee', use: 'master weights, accumulation' },
    tf32: { name: 'TF32', kind: 'fp', e: 8, m: 10, conv: 'ieee', use: 'Ampere+ tensor-core FP32 matmul' },
    bf16: { name: 'BF16', kind: 'fp', e: 8, m: 7, conv: 'ieee', use: 'training and serving default' },
    fp16: { name: 'FP16', kind: 'fp', e: 5, m: 10, conv: 'ieee', use: 'inference, scales, activations' },
    e4m3: { name: 'FP8 E4M3 (FN)', kind: 'fp', e: 4, m: 3, conv: 'fn', use: 'FP8 weights and activations, NVFP4 scales' },
    e5m2: { name: 'FP8 E5M2', kind: 'fp', e: 5, m: 2, conv: 'ieee', use: 'FP8 gradients' },
    e4m3fnuz: { name: 'FP8 E4M3 FNUZ', kind: 'fp', e: 4, m: 3, conv: 'fnuz', bias: 8, use: 'AMD MI300 FP8' },
    e5m2fnuz: { name: 'FP8 E5M2 FNUZ', kind: 'fp', e: 5, m: 2, conv: 'fnuz', bias: 16, use: 'AMD MI300 FP8' },
    e3m2: { name: 'FP6 E3M2', kind: 'fp', e: 3, m: 2, conv: 'none', use: 'MXFP6' },
    e2m3: { name: 'FP6 E2M3', kind: 'fp', e: 2, m: 3, conv: 'none', use: 'MXFP6' },
    e2m1: { name: 'FP4 E2M1', kind: 'fp', e: 2, m: 1, conv: 'none', use: 'MXFP4, NVFP4 elements' },
    e8m0: { name: 'E8M0 scale', kind: 'fp', e: 8, m: 0, conv: 'e8m0', use: 'MX block scales (powers of two)' },
    ue4m3: { name: 'UE4M3 (unsigned)', kind: 'fp', e: 4, m: 3, conv: 'fn', unsigned: true, use: 'NVFP4 block scale (sign unused)' },
    int8: { name: 'INT8', kind: 'int', b: 8, signed: true, use: 'CNN PTQ, W8A8 LLMs' },
    uint8: { name: 'UINT8', kind: 'int', b: 8, signed: false, use: 'asymmetric activations' },
    int4: { name: 'INT4', kind: 'int', b: 4, signed: true, use: 'W4A16 LLM weights' },
    uint4: { name: 'UINT4', kind: 'int', b: 4, signed: false, use: 'GPTQ/AWQ codes with zero-point' },
    int2: { name: 'INT2', kind: 'int', b: 2, signed: true, use: 'extreme low bit' },
    nf4: { name: 'NF4', kind: 'table', b: 4, use: 'QLoRA base weights' },
    iq4nl: { name: 'IQ4_NL grid', kind: 'table', b: 4, use: 'llama.cpp non-linear 4-bit' },
    ternary: { name: 'Ternary', kind: 'table', b: 1.58, use: 'BitNet b1.58' },
    binary: { name: 'Binary', kind: 'table', b: 1, use: 'BNNs, OneBit signs' },
    log4: { name: 'Log2 4-bit', kind: 'table', b: 4, use: 'shift-only hardware' }
  };
  Q.FMT = FMT;
  var NF4 = [-1, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1];
  var IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
  var FP4V = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  Q.NF4 = NF4; Q.IQ4NL = IQ4NL; Q.FP4V = FP4V;
  function fbias(f) { return f.bias != null ? f.bias : (f.conv === 'e8m0' ? 127 : Math.pow(2, f.e - 1) - 1); }
  /** Decode a bit pattern of a float format. Returns {v, cls, s, E, M}. */
  function decodeFP(bits, f) {
    var e = f.e, m = f.m, bias = fbias(f), signBits = f.unsigned || f.conv === 'e8m0' ? 0 : 1;
    var M = bits & ((1 << m) - 1), E = (bits >> m) & ((1 << e) - 1), s = signBits ? (bits >> (e + m)) & 1 : 0, emax = (1 << e) - 1, sg = s ? -1 : 1;
    if (f.conv === 'e8m0') { if (E === 255) return { v: NaN, cls: 'nan', s: 0, E: E, M: 0 }; return { v: Math.pow(2, E - 127), cls: 'normal', s: 0, E: E, M: 0 }; }
    if (f.conv === 'ieee' && E === emax) return { v: M === 0 ? sg * Infinity : NaN, cls: M === 0 ? 'inf' : 'nan', s: s, E: E, M: M };
    if (f.conv === 'fn' && E === emax && M === (1 << m) - 1) return { v: NaN, cls: 'nan', s: s, E: E, M: M };
    if (f.conv === 'fnuz' && s === 1 && E === 0 && M === 0) return { v: NaN, cls: 'nan', s: s, E: E, M: M };
    if (E === 0) { var v0 = sg * Math.pow(2, 1 - bias) * (M / Math.pow(2, m)); return { v: v0, cls: M === 0 ? 'zero' : 'subnormal', s: s, E: E, M: M }; }
    return { v: sg * Math.pow(2, E - bias) * (1 + M / Math.pow(2, m)), cls: 'normal', s: s, E: E, M: M };
  }
  function fpWidth(f) { return f.e + f.m + (f.unsigned || f.conv === 'e8m0' ? 0 : 1); }
  /** All finite non-negative values of a ≤ 12-bit float format, sorted. */
  var FPV_CACHE = {};
  function fpKey(f) { return [f.e, f.m, f.conv, f.bias, f.unsigned ? 1 : 0].join(':'); }
  function fpValues(f) {
    var key = fpKey(f); if (FPV_CACHE[key]) return FPV_CACHE[key];
    var w = fpWidth(f), out = [], seen = {};
    if (w > 16) return out;
    var signBit = f.unsigned || f.conv === 'e8m0' ? 0 : 1 << (w - 1);
    for (var b = 0; b < (1 << w); b++) { if (signBit && (b & signBit)) continue; var d = decodeFP(b, f); if (isFinite(d.v) && !seen[d.v]) { seen[d.v] = 1; out.push(d.v); } }
    return (FPV_CACHE[key] = out.sort(function (a, c) { return a - c; }));
  }
  /** Analytic statistics of a float format. */
  var FPS_CACHE = {};
  function fpStats(f) { var key = fpKey(f); return FPS_CACHE[key] || (FPS_CACHE[key] = fpStatsRaw(f)); }
  function fpStatsRaw(f) {
    var e = f.e, m = f.m, bias = fbias(f), emax = (1 << e) - 1;
    if (f.conv === 'e8m0') return { maxNormal: Math.pow(2, 127), minNormal: Math.pow(2, -127), minSub: Math.pow(2, -127), eps: 1, finite: 255, decades: 254 * Math.log10(2) };
    var topE = f.conv === 'ieee' ? emax - 1 : emax, topM = f.conv === 'fn' ? (1 << m) - 2 : (1 << m) - 1;
    if (f.conv === 'fnuz' || f.conv === 'none') topM = (1 << m) - 1;
    var maxN = Math.pow(2, topE - bias) * (1 + topM / Math.pow(2, m)), minN = Math.pow(2, 1 - bias), minS = m > 0 ? Math.pow(2, 1 - bias - m) : minN;
    var w = fpWidth(f), finite = w <= 16 ? fpValues(f).length : null;
    return { maxNormal: maxN, minNormal: minN, minSub: minS, eps: Math.pow(2, -m), finite: finite, decades: Math.log10(maxN / minS), bias: bias, width: w };
  }
  /** Nearest representable value (RNE on the value line, saturating to ±max) for a ≤16-bit format. */
  function fpRound(x, f, vals) {
    vals = vals || fpValues(f);
    var a = Math.abs(x), lo = 0, hi = vals.length - 1;
    if (a >= vals[hi]) return Math.sign(x) * vals[hi];
    while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (vals[mid] <= a) lo = mid; else hi = mid; }
    var v = (a - vals[lo] < vals[hi] - a) ? vals[lo] : (a - vals[lo] > vals[hi] - a) ? vals[hi] : (lo % 2 === 0 ? vals[lo] : vals[hi]);
    return (x < 0 && !f.unsigned ? -1 : 1) * v;
  }
  /** Encode x into the bit pattern of a ≤16-bit float format (nearest, saturating). */
  var ENC_CACHE = {};
  function fpEncode(x, f) {
    var w = fpWidth(f), best = 0, bd = Infinity, target = fpRound(x, f);
    if (w > 10) {
      var key = fpKey(f), map = ENC_CACHE[key];
      if (!map) { map = ENC_CACHE[key] = new Map(); for (var bb = 0; bb < (1 << w); bb++) { var dd = decodeFP(bb, f); if (isFinite(dd.v) && !map.has(Object.is(dd.v, -0) ? '-0' : dd.v)) map.set(Object.is(dd.v, -0) ? '-0' : dd.v, bb); } }
      var hit = map.get(Object.is(target, -0) ? '-0' : target); if (hit != null) return hit;
    }
    for (var b = 0; b < (1 << w); b++) { var d = decodeFP(b, f); if (!isFinite(d.v)) continue; var e = Math.abs(d.v - target) + (Object.is(d.v, -0) !== Object.is(target, -0) ? 1e-30 : 0); if (e < bd) { bd = e; best = b; } }
    return best;
  }
  Q.decodeFP = decodeFP; Q.fpWidth = fpWidth; Q.fpValues = fpValues; Q.fpStats = fpStats; Q.fpRound = fpRound; Q.fpEncode = fpEncode; Q.fbias = fbias;
  /** Representable values (both signs) of any named format, normalised so INT grids are in code units and tables in their native units. */
  function formatValues(key) {
    var f = FMT[key], i, v = [];
    if (!f) return v;
    if (f.kind === 'fp') { var pos = fpValues(f); if (f.unsigned || f.conv === 'e8m0') return pos; pos.forEach(function (p) { if (p !== 0) v.push(-p); }); v.reverse(); return v.concat(pos); }
    if (f.kind === 'int') { var cr = codeRange(f.b, f.signed); for (i = cr[0]; i <= cr[1]; i++) v.push(i); return v; }
    switch (key) {
      case 'nf4': return NF4.slice();
      case 'iq4nl': return IQ4NL.slice();
      case 'ternary': return [-1, 0, 1];
      case 'binary': return [-1, 1];
      case 'log4': v = [0]; for (i = 0; i < 7; i++) { v.push(Math.pow(2, -i)); v.push(-Math.pow(2, -i)); } v.push(-2); return v.sort(function (a, c) { return a - c; });
    }
    return v;
  }
  Q.formatValues = formatValues;
  /** Round to the nearest member of a sorted value list. */
  function nearest(x, vals) { var lo = 0, hi = vals.length - 1; if (x <= vals[0]) return vals[0]; if (x >= vals[hi]) return vals[hi]; while (hi - lo > 1) { var m = (lo + hi) >> 1; if (vals[m] <= x) lo = m; else hi = m; } return (x - vals[lo] <= vals[hi] - x) ? vals[lo] : vals[hi]; }
  function nearestIdx(x, vals) { var lo = 0, hi = vals.length - 1; if (x <= vals[0]) return 0; if (x >= vals[hi]) return hi; while (hi - lo > 1) { var m = (lo + hi) >> 1; if (vals[m] <= x) lo = m; else hi = m; } return (x - vals[lo] <= vals[hi] - x) ? lo : hi; }
  Q.nearest = nearest; Q.nearestIdx = nearestIdx;

  // --------------------------------------------------- half precision
  var f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  /** float → IEEE half bits, round-to-nearest-even, with subnormals. */
  function toHalf(x) {
    f32[0] = x; var b = u32[0], s = (b >>> 16) & 0x8000, e = (b >>> 23) & 0xff, m = b & 0x7fffff;
    if (e === 255) return s | 0x7c00 | (m ? 0x200 : 0);
    var E = e - 127 + 15;
    if (E >= 31) return s | 0x7c00;
    if (E <= 0) { if (E < -10) return s; m |= 0x800000; var sh = 14 - E, hm = m >> sh, rem = m & ((1 << sh) - 1), half = 1 << (sh - 1); if (rem > half || (rem === half && (hm & 1))) hm++; return s | hm; }
    var hm2 = m >> 13, r2 = m & 0x1fff; var out = s | (E << 10) | hm2;
    if (r2 > 0x1000 || (r2 === 0x1000 && (hm2 & 1))) out++;
    return out;
  }
  function fromHalf(h) { var s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; if (e === 0) return s * Math.pow(2, -14) * (m / 1024); if (e === 31) return m ? NaN : s * Infinity; return s * Math.pow(2, e - 15) * (1 + m / 1024); }
  Q.toHalf = toHalf; Q.fromHalf = fromHalf;
  Q.roundHalf = function (x) { return fromHalf(toHalf(x)); };
  var E4M3 = FMT.e4m3, E4M3V = null;
  function e4m3Vals() { return E4M3V || (E4M3V = fpValues(E4M3)); }
  Q.toE4M3 = function (x) { return fpRound(x, E4M3, e4m3Vals()); };
  Q.e4m3Bits = function (x) { return fpEncode(x, E4M3); };
  Q.e4m3FromBits = function (b) { return decodeFP(b, E4M3).v; };

  // ======================================================== granularity ==
  /** Fake-quantize a rows×cols matrix (row-major Float64Array) with a granularity scheme.
      scheme: tensor | channel (per row) | group (g along each row) | block (g consecutive elements of linear memory) | mx (g=32, E8M0 scale, FP4) | nvfp4 (g=16, E4M3 scale, FP4) */
  function quantMatrix(W, rows, cols, bits, scheme, g, opt) {
    opt = opt || {}; var n = rows * cols, out = new Float64Array(n), scaleId = new Int32Array(n), nsc = 0, i, j;
    var qm = Math.pow(2, bits - 1) - 1;
    function doSlice(idx) {
      var amax = 0, k; for (k = 0; k < idx.length; k++) amax = Math.max(amax, Math.abs(W[idx[k]]));
      if (scheme === 'mx' || scheme === 'nvfp4') {
        var vmax = 6, sc;
        if (scheme === 'mx') sc = amax > 0 ? Math.pow(2, Math.floor(Math.log2(amax)) - 2) : 1; // OCP MX: shared exp = floor(log2 amax) − emax_elem (2 for E2M1)
        else sc = Math.max(Q.toE4M3(amax / vmax / (opt.tensorScale || 1)) * (opt.tensorScale || 1), 1e-12);
        for (k = 0; k < idx.length; k++) { var v = W[idx[k]] / sc; out[idx[k]] = Math.sign(v) * nearest(Math.min(Math.abs(v), 6), FP4V) * sc; scaleId[idx[k]] = nsc; }
      } else {
        var s = (amax || 1e-12) / qm; if (opt.fp16Scale) s = Q.roundHalf(s);
        for (k = 0; k < idx.length; k++) { var q = rhe(W[idx[k]] / s); q = Math.max(-qm, Math.min(qm, q)); out[idx[k]] = q * s; scaleId[idx[k]] = nsc; }
      }
      nsc++;
    }
    if (scheme === 'tensor') { var all = []; for (i = 0; i < n; i++) all.push(i); doSlice(all); }
    else if (scheme === 'channel') { for (i = 0; i < rows; i++) { var r = []; for (j = 0; j < cols; j++) r.push(i * cols + j); doSlice(r); } }
    else if (scheme === 'group') { for (i = 0; i < rows; i++) for (j = 0; j < cols; j += g) { var gr = []; for (var t = j; t < Math.min(cols, j + g); t++) gr.push(i * cols + t); doSlice(gr); } }
    else if (scheme === 'column') { for (j = 0; j < cols; j++) { var c = []; for (i = 0; i < rows; i++) c.push(i * cols + j); doSlice(c); } }
    else { var gg = scheme === 'mx' ? 32 : scheme === 'nvfp4' ? 16 : g; for (i = 0; i < n; i += gg) { var bl = []; for (j = i; j < Math.min(n, i + gg); j++) bl.push(j); doSlice(bl); } }
    return { W: out, scaleId: scaleId, nScales: nsc };
  }
  Q.quantMatrix = quantMatrix;

  /** Effective bits per weight: payload + per-group metadata + per-superblock metadata + per-tensor metadata. */
  function effBits(c) {
    var b = c.b + ((c.sb || 0) + (c.zb || 0)) / (c.g || Infinity) + ((c.ssb || 0) + (c.szb || 0)) / (c.G || Infinity) + (c.tb || 0) / (c.N || Infinity);
    return b;
  }
  Q.effBits = effBits;
  // Effective-bits presets. GGUF rows equal sizeof(block)·8 / elements, read from ggml-common.h.
  var BPW = {
    'BF16': { b: 16, note: 'no metadata' },
    'FP8 per-tensor': { b: 8, tb: 32, N: 4096 * 4096, note: 'one FP32 scale per tensor' },
    'FP8 per-channel': { b: 8, sb: 32, g: 4096, note: 'FP32 scale per output row (K = 4096)' },
    'INT8 per-channel': { b: 8, sb: 32, g: 4096, note: 'FP32 scale per output row' },
    'INT4 g128 sym (GPTQ)': { b: 4, sb: 16, g: 128, note: 'FP16 scale per 128 inputs' },
    'INT4 g128 asym, FP16 zero': { b: 4, sb: 16, zb: 16, g: 128, note: 'FP16 scale + FP16 zero' },
    'INT4 g128 asym, 4-bit zero': { b: 4, sb: 16, zb: 4, g: 128, note: 'GPTQ/AWQ packed zeros' },
    'INT4 g32 asym, FP16': { b: 4, sb: 16, zb: 16, g: 32, note: 'small groups' },
    'NF4 g64, no DQ': { b: 4, sb: 32, g: 64, note: 'FP32 absmax per 64' },
    'NF4 g64 + double quant': { b: 4, sb: 8, g: 64, ssb: 32, G: 64 * 256, note: 'QLoRA: FP8 absmax, FP32 per 256 absmax' },
    'MXFP8': { b: 8, sb: 8, g: 32, note: 'E8M0 per 32' },
    'MXFP6': { b: 6, sb: 8, g: 32, note: 'E8M0 per 32' },
    'MXFP4': { b: 4, sb: 8, g: 32, note: 'E8M0 per 32' },
    'NVFP4': { b: 4, sb: 8, g: 16, tb: 32, N: 4096 * 4096, note: 'E4M3 per 16 + FP32 per tensor' },
    'Q8_0': { b: 8, sb: 16, g: 32, note: '34 B / 32' },
    'Q6_K': { b: 6, sb: 8, g: 16, ssb: 16, G: 256, note: '210 B / 256' },
    'Q5_K': { b: 5, sb: 6, zb: 6, g: 32, ssb: 16, szb: 16, G: 256, note: '176 B / 256' },
    'Q5_0': { b: 5, sb: 16, g: 32, note: '22 B / 32' },
    'Q5_1': { b: 5, sb: 16, zb: 16, g: 32, note: '24 B / 32' },
    'Q4_K': { b: 4, sb: 6, zb: 6, g: 32, ssb: 16, szb: 16, G: 256, note: '144 B / 256' },
    'Q4_0': { b: 4, sb: 16, g: 32, note: '18 B / 32' },
    'Q4_1': { b: 4, sb: 16, zb: 16, g: 32, note: '20 B / 32' },
    'IQ4_NL': { b: 4, sb: 16, g: 32, note: '18 B / 32, non-linear grid' },
    'IQ4_XS': { b: 4, sb: 6, g: 32, ssb: 16, G: 256, note: '136 B / 256' },
    'Q3_K': { b: 3, sb: 6, g: 16, ssb: 16, G: 256, note: '110 B / 256' },
    'IQ3_XXS': { b: 3.0625, note: '98 B / 256 (lattice codebook)' },
    'Q2_K': { b: 2, sb: 4, zb: 4, g: 16, ssb: 16, szb: 16, G: 256, note: '84 B / 256' },
    'IQ2_XXS': { b: 2.0625, note: '66 B / 256 (E8-lattice codebook)' },
    'TQ2_0': { b: 2, ssb: 16, G: 256, note: '66 B / 256, ternary in 2 bits' },
    'TQ1_0': { b: 1.6, ssb: 16 + 16, G: 256, note: '54 B / 256, 5 trits per byte' },
    'IQ1_S': { b: 1.5625, note: '50 B / 256' },
    'Q1_0': { b: 1, sb: 16, g: 128, note: '18 B / 128' }
  };
  Q.BPW = BPW;

  // ============================================================== GGUF ==
  /** Byte layouts of GGUF block types, in struct field order (ggml-common.h). role: scale|min|scales|quants|high|signs|grid */
  var GGUF = {
    Q4_0: { n: 32, fields: [['d', 2, 'scale', 'ggml_half d — block scale'], ['qs', 16, 'quants', 'uint8 qs[16] — 32 nibbles: low = elements 0–15, high = 16–31']], deq: 'y = d · (q − 8)' },
    Q4_1: { n: 32, fields: [['d', 2, 'scale', 'ggml_half d'], ['m', 2, 'min', 'ggml_half m — block minimum'], ['qs', 16, 'quants', 'uint8 qs[16] — 32 nibbles']], deq: 'y = d · q + m' },
    Q5_0: { n: 32, fields: [['d', 2, 'scale', 'ggml_half d'], ['qh', 4, 'high', 'uint8 qh[4] — the 5th bit of all 32 quants'], ['qs', 16, 'quants', 'uint8 qs[16] — low 4 bits']], deq: 'y = d · (q − 16)' },
    Q5_1: { n: 32, fields: [['d', 2, 'scale', 'ggml_half d'], ['m', 2, 'min', 'ggml_half m'], ['qh', 4, 'high', 'uint8 qh[4] — 5th bits'], ['qs', 16, 'quants', 'uint8 qs[16]']], deq: 'y = d · q + m' },
    Q8_0: { n: 32, fields: [['d', 2, 'scale', 'ggml_half d'], ['qs', 32, 'quants', 'int8 qs[32]']], deq: 'y = d · q' },
    MXFP4: { n: 32, fields: [['e', 1, 'scale', 'uint8 e — E8M0 shared exponent'], ['qs', 16, 'quants', 'uint8 qs[16] — 32 E2M1 codes']], deq: 'y = 2^(e−127) · fp4(q)  (ggml stores doubled E2M1 values and halves the scale)' },
    NVFP4: { n: 64, fields: [['d', 4, 'scale', 'uint8 d[4] — one UE4M3 scale per 16 elements'], ['qs', 32, 'quants', 'uint8 qs[32] — 64 E2M1 codes; byte 8s+j holds elements j and j+8 of sub-block s']], deq: 'y = ue4m3(d[j]) · fp4(q)' },
    IQ4_NL: { n: 32, fields: [['d', 2, 'scale', 'ggml_half d'], ['qs', 16, 'quants', 'uint8 qs[16] — indices into kvalues_iq4nl']], deq: 'y = d · kvalues_iq4nl[q]' },
    Q2_K: { n: 256, fields: [['scales', 16, 'scales', 'uint8 scales[16] — 4-bit scale | 4-bit min per 16'], ['qs', 64, 'quants', 'uint8 qs[64] — 2-bit quants'], ['d', 2, 'scale', 'ggml_half d — scale of scales'], ['dmin', 2, 'min', 'ggml_half dmin — scale of mins']], deq: 'y = d · sc · q − dmin · m' },
    Q3_K: { n: 256, fields: [['hmask', 32, 'high', 'uint8 hmask[32] — high bit'], ['qs', 64, 'quants', 'uint8 qs[64] — low 2 bits'], ['scales', 12, 'scales', 'uint8 scales[12] — sixteen 6-bit scales'], ['d', 2, 'scale', 'ggml_half d']], deq: 'y = d · (sc − 32) · (q − 4·[high bit unset])' },
    Q4_K: { n: 256, fields: [['d', 2, 'scale', 'ggml_half d — scale of scales'], ['dmin', 2, 'min', 'ggml_half dmin — scale of mins'], ['scales', 12, 'scales', 'uint8 scales[12] — eight 6-bit scales + eight 6-bit mins'], ['qs', 128, 'quants', 'uint8 qs[128] — 256 nibbles']], deq: 'y = d · sc_j · q − dmin · m_j' },
    Q5_K: { n: 256, fields: [['d', 2, 'scale', 'ggml_half d'], ['dmin', 2, 'min', 'ggml_half dmin'], ['scales', 12, 'scales', 'uint8 scales[12] — 6-bit scales and mins'], ['qh', 32, 'high', 'uint8 qh[32] — 5th bits'], ['qs', 128, 'quants', 'uint8 qs[128] — low nibbles']], deq: 'y = d · sc_j · q − dmin · m_j' },
    Q6_K: { n: 256, fields: [['ql', 128, 'quants', 'uint8 ql[128] — low 4 bits'], ['qh', 64, 'high', 'uint8 qh[64] — high 2 bits'], ['scales', 16, 'scales', 'int8 scales[16] — one per 16'], ['d', 2, 'scale', 'ggml_half d']], deq: 'y = d · sc_j · (q − 32)' },
    IQ4_XS: { n: 256, fields: [['d', 2, 'scale', 'ggml_half d'], ['scales_h', 2, 'scales', 'uint16 scales_h — high 2 bits of eight 6-bit scales'], ['scales_l', 4, 'scales', 'uint8 scales_l[4] — low 4 bits'], ['qs', 128, 'quants', 'uint8 qs[128] — indices into kvalues_iq4nl']], deq: 'y = d · (sc_j − 32) · kvalues_iq4nl[q]' },
    IQ3_XXS: { n: 256, fields: [['d', 2, 'scale', 'ggml_half d'], ['qs', 96, 'grid', 'uint8 qs[96] — 64 grid indices + packed signs and 4-bit sub-scales']], deq: 'y = d · (0.5 + sc) · 0.5 · grid[q] · sign' },
    IQ2_XXS: { n: 256, fields: [['d', 2, 'scale', 'ggml_half d'], ['qs', 64, 'grid', 'uint16 qs[32] — per 32 weights: 4 E8-lattice indices, 4×7 sign bits, 4-bit scale']], deq: 'y = d · (0.5 + sc) · 0.25 · grid[q] · sign' },
    IQ1_S: { n: 256, fields: [['d', 2, 'scale', 'ggml_half d'], ['qs', 32, 'grid', 'uint8 qs[32] — low 8 bits of grid indices'], ['qh', 16, 'scales', 'uint16 qh[8] — high index bits, 3-bit scale, delta sign']], deq: 'y = d · (2·sc + 1) · (grid[q] ± δ)' },
    TQ2_0: { n: 256, fields: [['qs', 64, 'quants', 'uint8 qs[64] — 2 bits per trit'], ['d', 2, 'scale', 'ggml_half d']], deq: 'y = d · (q − 1)' },
    TQ1_0: { n: 256, fields: [['qs', 48, 'quants', 'uint8 qs[48] — 5 trits per byte (3⁵ = 243 < 256)'], ['qh', 4, 'quants', 'uint8 qh[4] — 4 trits per byte'], ['d', 2, 'scale', 'ggml_half d']], deq: 'y = d · (t − 1)' },
    Q1_0: { n: 128, fields: [['d', 2, 'scale', 'ggml_half d'], ['qs', 16, 'quants', 'uint8 qs[16] — 1 bit per weight']], deq: 'y = d · (2b − 1)' },
    Q2_0: { n: 64, fields: [['d', 2, 'scale', 'ggml_half d'], ['qs', 16, 'quants', 'uint8 qs[16] — 2 bits per weight']], deq: 'y = d · code' }
  };
  Object.keys(GGUF).forEach(function (k) { var t = GGUF[k]; t.bytes = t.fields.reduce(function (s, f) { return s + f[1]; }, 0); t.bpw = t.bytes * 8 / t.n; });
  Q.GGUF = GGUF;

  /** Reference-style quantizers that produce real GGUF block bytes (Uint8Array) and their dequantization. */
  function wHalf(buf, off, x) { var h = toHalf(x); buf[off] = h & 255; buf[off + 1] = h >> 8; }
  function rHalf(buf, off) { return fromHalf(buf[off] | (buf[off + 1] << 8)); }
  function ggufQuantize(type, x) {
    var t = GGUF[type], n = t.n, buf = new Uint8Array(t.bytes), i, j, amax, max, d, id;
    if (type === 'Q4_0') {
      amax = 0; max = 0; for (i = 0; i < 32; i++) if (Math.abs(x[i]) > amax) { amax = Math.abs(x[i]); max = x[i]; }
      d = max / -8; id = d ? 1 / d : 0; wHalf(buf, 0, d);
      for (j = 0; j < 16; j++) { var a = Math.min(15, Math.trunc(x[j] * id + 8.5)), b = Math.min(15, Math.trunc(x[j + 16] * id + 8.5)); buf[2 + j] = a | (b << 4); }
    } else if (type === 'Q4_1' || type === 'Q5_1') {
      var lo = Infinity, hi = -Infinity; for (i = 0; i < 32; i++) { lo = Math.min(lo, x[i]); hi = Math.max(hi, x[i]); }
      var L = type === 'Q4_1' ? 15 : 31; d = (hi - lo) / L; id = d ? 1 / d : 0; wHalf(buf, 0, d); wHalf(buf, 2, lo);
      if (type === 'Q4_1') for (j = 0; j < 16; j++) { buf[4 + j] = Math.min(15, Math.trunc((x[j] - lo) * id + 0.5)) | (Math.min(15, Math.trunc((x[j + 16] - lo) * id + 0.5)) << 4); }
      else { var qh = 0; for (j = 0; j < 16; j++) { var x0 = Math.min(31, Math.trunc((x[j] - lo) * id + 0.5)), x1 = Math.min(31, Math.trunc((x[j + 16] - lo) * id + 0.5)); buf[8 + j] = (x0 & 15) | ((x1 & 15) << 4); qh |= ((x0 & 16) >> 4) << j; qh |= ((x1 & 16) >> 4) << (j + 16); } buf[4] = qh & 255; buf[5] = (qh >>> 8) & 255; buf[6] = (qh >>> 16) & 255; buf[7] = (qh >>> 24) & 255; }
    } else if (type === 'Q5_0') {
      amax = 0; max = 0; for (i = 0; i < 32; i++) if (Math.abs(x[i]) > amax) { amax = Math.abs(x[i]); max = x[i]; }
      d = max / -16; id = d ? 1 / d : 0; wHalf(buf, 0, d); var qh5 = 0;
      for (j = 0; j < 16; j++) { var y0 = Math.min(31, Math.trunc(x[j] * id + 16.5)), y1 = Math.min(31, Math.trunc(x[j + 16] * id + 16.5)); buf[6 + j] = (y0 & 15) | ((y1 & 15) << 4); qh5 |= ((y0 & 16) >> 4) << j; qh5 |= ((y1 & 16) >> 4) << (j + 16); }
      buf[2] = qh5 & 255; buf[3] = (qh5 >>> 8) & 255; buf[4] = (qh5 >>> 16) & 255; buf[5] = (qh5 >>> 24) & 255;
    } else if (type === 'Q8_0') {
      amax = absmax(Array.prototype.slice.call(x, 0, 32)); d = amax / 127; id = d ? 1 / d : 0; wHalf(buf, 0, d);
      for (j = 0; j < 32; j++) { var q8 = Math.round(x[j] * id); buf[2 + j] = q8 & 255; }
    } else if (type === 'IQ4_NL') {
      amax = 0; max = 0; for (i = 0; i < 32; i++) if (Math.abs(x[i]) > amax) { amax = Math.abs(x[i]); max = x[i]; }
      d = max / IQ4NL[0]; id = d ? 1 / d : 0; wHalf(buf, 0, d);
      for (j = 0; j < 16; j++) buf[2 + j] = nearestIdx(x[j] * id, IQ4NL) | (nearestIdx(x[j + 16] * id, IQ4NL) << 4);
    } else if (type === 'MXFP4') {
      amax = absmax(Array.prototype.slice.call(x, 0, 32));
      var ex = amax > 0 ? Math.floor(Math.log2(amax)) - 2 : -127; ex = Math.max(-127, Math.min(127, ex)); buf[0] = ex + 127; var sc = Math.pow(2, ex);
      for (j = 0; j < 16; j++) buf[1 + j] = fp4Code(x[j] / sc) | (fp4Code(x[j + 16] / sc) << 4);
    } else if (type === 'NVFP4') {
      for (var sb = 0; sb < 4; sb++) {
        var am = 0; for (j = 0; j < 16; j++) am = Math.max(am, Math.abs(x[sb * 16 + j]));
        var code = Q.e4m3Bits(am / 6), scl = Q.e4m3FromBits(code) || 1e-30; buf[sb] = code & 0x7f;
        // ggml: byte sb·8 + j holds element j (low nibble) and element j + 8 (high nibble) of sub-block sb
        for (j = 0; j < 8; j++) buf[4 + sb * 8 + j] = fp4Code(x[sb * 16 + j] / scl) | (fp4Code(x[sb * 16 + j + 8] / scl) << 4);
      }
    } else if (type === 'Q8_K' || type === 'Q4_K' || type === 'Q6_K') {
      return type === 'Q6_K' ? quantQ6K(x) : quantQ4K(x);
    } else return null;
    return buf;
  }
  function fp4Code(v) { var a = Math.abs(v), k = nearestIdx(Math.min(a, 6), FP4V); return (v < 0 && k > 0 ? 8 : 0) | k; }
  function fp4Val(c) { return (c & 8 ? -1 : 1) * FP4V[c & 7]; }
  /** Q4_K: 8 sub-blocks of 32, asymmetric 4-bit, 6-bit scales and mins against FP16 d and dmin. */
  function quantQ4K(x) {
    var buf = new Uint8Array(144), sc = [], mn = [], j, l, maxSc = 0, maxMn = 0;
    for (j = 0; j < 8; j++) {
      var lo = Infinity, hi = -Infinity; for (l = 0; l < 32; l++) { var v = x[32 * j + l]; lo = Math.min(lo, v); hi = Math.max(hi, v); }
      lo = Math.min(lo, 0); sc[j] = (hi - lo) / 15; mn[j] = -lo; maxSc = Math.max(maxSc, sc[j]); maxMn = Math.max(maxMn, mn[j]);
    }
    var d = maxSc / 63, dmin = maxMn / 63; wHalf(buf, 0, d); wHalf(buf, 2, dmin); d = rHalf(buf, 0); dmin = rHalf(buf, 2);
    var Ls = [], Lm = [];
    for (j = 0; j < 8; j++) { Ls[j] = d ? Math.min(63, Math.round(sc[j] / d)) : 0; Lm[j] = dmin ? Math.min(63, Math.round(mn[j] / dmin)) : 0; }
    for (j = 0; j < 4; j++) {
      buf[4 + j] = (Ls[j] & 63) | ((Ls[j + 4] >> 4) << 6);
      buf[4 + j + 4] = (Lm[j] & 63) | ((Lm[j + 4] >> 4) << 6);
      buf[4 + j + 8] = (Ls[j + 4] & 15) | ((Lm[j + 4] & 15) << 4);
    }
    var L = new Uint8Array(256);
    for (j = 0; j < 8; j++) { var dd = d * Ls[j], dm = dmin * Lm[j]; for (l = 0; l < 32; l++) { L[32 * j + l] = dd ? Math.max(0, Math.min(15, Math.round((x[32 * j + l] + dm) / dd))) : 0; } }
    for (j = 0; j < 4; j++) for (l = 0; l < 32; l++) buf[16 + 32 * j + l] = L[64 * j + l] | (L[64 * j + l + 32] << 4);
    return buf;
  }
  function scaleMinK4(j, q) { if (j < 4) return [q[j] & 63, q[j + 4] & 63]; return [(q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)]; }
  /** Q6_K: 16 sub-blocks of 16, symmetric 6-bit, int8 scales against FP16 d. */
  function quantQ6K(x) {
    var buf = new Uint8Array(210), sc = [], j, l, maxAbsSc = 0, maxSc = 0;
    for (j = 0; j < 16; j++) { var am = 0, mx = 0; for (l = 0; l < 16; l++) { var v = x[16 * j + l]; if (Math.abs(v) > am) { am = Math.abs(v); mx = v; } } sc[j] = mx / -32; if (Math.abs(sc[j]) > maxAbsSc) { maxAbsSc = Math.abs(sc[j]); maxSc = sc[j]; } }
    var iscale = maxSc ? -128 / maxSc : 0, d = iscale ? 1 / iscale : 0;
    wHalf(buf, 208, d); d = rHalf(buf, 208);
    var L = new Int32Array(256);
    for (j = 0; j < 16; j++) {
      var s8 = Math.max(-128, Math.min(127, Math.round(iscale * sc[j]))); buf[192 + j] = s8 & 255;
      var dd = d * s8; for (l = 0; l < 16; l++) L[16 * j + l] = dd ? Math.max(-32, Math.min(31, Math.round(x[16 * j + l] / dd))) + 32 : 32;
    }
    for (var half = 0; half < 2; half++) {
      var ql = half * 64, qh = 128 + half * 32, base = half * 128;
      for (l = 0; l < 32; l++) {
        var q1 = L[base + l], q2 = L[base + l + 32], q3 = L[base + l + 64], q4 = L[base + l + 96];
        buf[ql + l] = (q1 & 15) | ((q3 & 15) << 4);
        buf[ql + l + 32] = (q2 & 15) | ((q4 & 15) << 4);
        buf[qh + l] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
      }
    }
    return buf;
  }
  /** Dequantize one block exactly as ggml's dequantize_row_* does. Returns {y, q (per-element code), field map}. */
  function ggufDequant(type, buf) {
    var t = GGUF[type], y = new Float64Array(t.n), code = new Int32Array(t.n), j, l, d;
    if (type === 'Q4_0') { d = rHalf(buf, 0); for (j = 0; j < 16; j++) { var a = buf[2 + j] & 15, b = buf[2 + j] >> 4; code[j] = a; code[j + 16] = b; y[j] = (a - 8) * d; y[j + 16] = (b - 8) * d; } }
    else if (type === 'Q4_1') { d = rHalf(buf, 0); var m = rHalf(buf, 2); for (j = 0; j < 16; j++) { var a1 = buf[4 + j] & 15, b1 = buf[4 + j] >> 4; code[j] = a1; code[j + 16] = b1; y[j] = a1 * d + m; y[j + 16] = b1 * d + m; } }
    else if (type === 'Q5_0' || type === 'Q5_1') {
      d = rHalf(buf, 0); var mm = type === 'Q5_1' ? rHalf(buf, 2) : 0, o = type === 'Q5_1' ? 4 : 2, qh = (buf[o] | (buf[o + 1] << 8) | (buf[o + 2] << 16) | (buf[o + 3] << 24)) >>> 0;
      for (j = 0; j < 16; j++) { var xh0 = ((qh >>> j) << 4) & 16, xh1 = ((qh >>> (j + 12))) & 16, c0 = (buf[o + 4 + j] & 15) | xh0, c1 = (buf[o + 4 + j] >> 4) | xh1; code[j] = c0; code[j + 16] = c1; if (type === 'Q5_0') { y[j] = (c0 - 16) * d; y[j + 16] = (c1 - 16) * d; } else { y[j] = c0 * d + mm; y[j + 16] = c1 * d + mm; } }
    }
    else if (type === 'Q8_0') { d = rHalf(buf, 0); for (j = 0; j < 32; j++) { var s = buf[2 + j] > 127 ? buf[2 + j] - 256 : buf[2 + j]; code[j] = s; y[j] = s * d; } }
    else if (type === 'IQ4_NL') { d = rHalf(buf, 0); for (j = 0; j < 16; j++) { var i0 = buf[2 + j] & 15, i1 = buf[2 + j] >> 4; code[j] = i0; code[j + 16] = i1; y[j] = d * IQ4NL[i0]; y[j + 16] = d * IQ4NL[i1]; } }
    else if (type === 'MXFP4') { var sc = Math.pow(2, buf[0] - 127); for (j = 0; j < 16; j++) { var f0 = buf[1 + j] & 15, f1 = buf[1 + j] >> 4; code[j] = f0; code[j + 16] = f1; y[j] = sc * fp4Val(f0); y[j + 16] = sc * fp4Val(f1); } }
    else if (type === 'NVFP4') { for (j = 0; j < 64; j++) { var sb4 = j >> 4, w = j & 15, sv = Q.e4m3FromBits(buf[sb4]), byte = buf[4 + sb4 * 8 + (w & 7)], cc = w < 8 ? byte & 15 : byte >> 4; code[j] = cc; y[j] = sv * fp4Val(cc); } }
    else if (type === 'Q4_K') {
      d = rHalf(buf, 0); var dmin = rHalf(buf, 2), scl = buf.subarray(4, 16), is = 0, qo = 16, yo = 0;
      for (j = 0; j < 4; j++) {
        var sm1 = scaleMinK4(is, scl), sm2 = scaleMinK4(is + 1, scl), d1 = d * sm1[0], m1 = dmin * sm1[1], d2 = d * sm2[0], m2 = dmin * sm2[1];
        for (l = 0; l < 32; l++) { var lo4 = buf[qo + l] & 15; code[yo + l] = lo4; y[yo + l] = d1 * lo4 - m1; }
        for (l = 0; l < 32; l++) { var hi4 = buf[qo + l] >> 4; code[yo + 32 + l] = hi4; y[yo + 32 + l] = d2 * hi4 - m2; }
        qo += 32; is += 2; yo += 64;
      }
    }
    else if (type === 'Q6_K') {
      d = rHalf(buf, 208);
      for (var n = 0; n < 2; n++) {
        var ql = n * 64, qhh = 128 + n * 32, sco = 192 + n * 8, yb = n * 128;
        for (l = 0; l < 32; l++) {
          var is6 = l >> 4, sgn = function (u) { return u > 127 ? u - 256 : u; };
          var q1 = ((buf[ql + l] & 15) | (((buf[qhh + l] >> 0) & 3) << 4)) - 32, q2 = ((buf[ql + l + 32] & 15) | (((buf[qhh + l] >> 2) & 3) << 4)) - 32;
          var q3 = ((buf[ql + l] >> 4) | (((buf[qhh + l] >> 4) & 3) << 4)) - 32, q4 = ((buf[ql + l + 32] >> 4) | (((buf[qhh + l] >> 6) & 3) << 4)) - 32;
          code[yb + l] = q1; code[yb + l + 32] = q2; code[yb + l + 64] = q3; code[yb + l + 96] = q4;
          y[yb + l] = d * sgn(buf[sco + is6]) * q1; y[yb + l + 32] = d * sgn(buf[sco + is6 + 2]) * q2; y[yb + l + 64] = d * sgn(buf[sco + is6 + 4]) * q3; y[yb + l + 96] = d * sgn(buf[sco + is6 + 6]) * q4;
        }
      }
    }
    return { y: y, code: code };
  }
  Q.ggufQuantize = ggufQuantize; Q.ggufDequant = ggufDequant; Q.scaleMinK4 = scaleMinK4; Q.fp4Code = fp4Code; Q.fp4Val = fp4Val;
  Q.GGUF_LIVE = ['Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q8_0', 'IQ4_NL', 'MXFP4', 'NVFP4', 'Q4_K', 'Q6_K'];

  /** llama-quant.cpp's layer-selection rule for "more bits": first 1/8, last 1/8, and every third layer in between. */
  function useMoreBits(i, n) { return i < Math.floor(n / 8) || i >= Math.floor(7 * n / 8) || (i - Math.floor(n / 8)) % 3 === 2; }
  /** Per-tensor type for common K-quant mixes (dense, non-Falcon, no imatrix), following llama_tensor_get_type_impl. */
  function ggufMix(ftype, nLayer, gqa) {
    gqa = gqa || 4;
    var base = { Q2_K: 'Q2_K', Q3_K_S: 'Q3_K', Q3_K_M: 'Q3_K', Q3_K_L: 'Q3_K', Q4_K_S: 'Q4_K', Q4_K_M: 'Q4_K', Q5_K_S: 'Q5_K', Q5_K_M: 'Q5_K', Q6_K: 'Q6_K', Q8_0: 'Q8_0', Q4_0: 'Q4_0' }[ftype];
    var rows = [], cats = ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'];
    for (var i = 0; i < nLayer; i++) {
      var row = {};
      cats.forEach(function (c) {
        var t = base;
        if (c === 'attn_v') {
          if (ftype === 'Q2_K') t = gqa >= 4 ? 'Q4_K' : 'Q3_K';
          else if (ftype === 'Q3_K_M') t = i < 2 ? 'Q5_K' : 'Q4_K';
          else if (ftype === 'Q3_K_L') t = 'Q5_K';
          else if ((ftype === 'Q4_K_M' || ftype === 'Q5_K_M') && useMoreBits(i, nLayer)) t = 'Q6_K';
          else if (ftype === 'Q4_K_S' && i < 4) t = 'Q5_K';
        } else if (c === 'ffn_down') {
          if (ftype === 'Q2_K') t = 'Q3_K';
          else if (ftype === 'Q3_K_M') t = i < nLayer / 16 ? 'Q5_K' : 'Q4_K';
          else if (ftype === 'Q3_K_L') t = 'Q5_K';
          else if (ftype === 'Q4_K_M' && useMoreBits(i, nLayer)) t = 'Q6_K';
          else if (ftype === 'Q5_K_M' && useMoreBits(i, nLayer)) t = 'Q6_K';
          else if (ftype === 'Q4_K_S' && i < nLayer / 8) t = 'Q5_K';
        } else if (c === 'attn_output') {
          if (ftype === 'Q2_K') t = 'Q3_K';
          else if (ftype === 'Q3_K_M') t = 'Q4_K';
          else if (ftype === 'Q3_K_L') t = 'Q5_K';
        }
        row[c] = t;
      });
      rows.push(row);
    }
    var out = ftype === 'Q8_0' ? 'Q8_0' : 'Q6_K';
    return { layers: rows, output: out, token_embd: base, cats: cats };
  }
  Q.useMoreBits = useMoreBits; Q.ggufMix = ggufMix;

  // ============================================== integer-only arithmetic ==
  /** TFLite/gemmlowp: represent a real multiplier 0 < M < 1 as M0·2^(−shift), M0 an int32 in [2^30, 2^31). */
  function quantizeMultiplier(M) {
    if (M === 0) return { M0: 0, shift: 0 };
    var e = Math.floor(Math.log2(M)) + 1, frac = M / Math.pow(2, e), M0 = Math.round(frac * 2147483648);
    if (M0 === 2147483648) { M0 /= 2; e++; }
    return { M0: M0, shift: -e, exp: e, approx: M0 / 2147483648 * Math.pow(2, e) };
  }
  /** SaturatingRoundingDoublingHighMul(a, b) then RoundingDivideByPOT(shift), with BigInt for exactness. */
  function srdhm(a, b) {
    if (a === -2147483648 && b === -2147483648) return 2147483647;
    var ab = BigInt(a) * BigInt(b), nudge = ab >= 0n ? (1n << 30n) : (1n - (1n << 30n)), q = (ab + nudge) / (1n << 31n);
    return Number(q);
  }
  function rdbpot(x, exponent) { if (exponent <= 0) return x; var mask = (1 << exponent) - 1, rem = x & mask, thr = (mask >> 1) + (x < 0 ? 1 : 0); return (x >> exponent) + (rem > thr ? 1 : 0); }
  function requant(acc, qm) { return rdbpot(srdhm(acc, qm.M0), qm.shift); }
  Q.quantizeMultiplier = quantizeMultiplier; Q.srdhm = srdhm; Q.rdbpot = rdbpot; Q.requant = requant;
  /** One quantized linear layer end to end (uint8 asym activations, int8 sym per-tensor weights, int32 bias). */
  function intLinear(x, W, bias, opt) {
    var K = x.length, N = W.length, j, k;
    var xq = qparams(Math.min.apply(null, x), Math.max.apply(null, x), 8, {}), wa = 0;
    W.forEach(function (r) { r.forEach(function (v) { wa = Math.max(wa, Math.abs(v)); }); });
    var ws = wa / 127, yf = [], acc = [], yq = [], yd = [];
    for (j = 0; j < N; j++) { var s = bias[j]; for (k = 0; k < K; k++) s += W[j][k] * x[k]; yf.push(s); }
    var ylo = Math.min(0, Math.min.apply(null, yf)), yhi = Math.max(0, Math.max.apply(null, yf)); if (opt && opt.yRange) { ylo = opt.yRange[0]; yhi = opt.yRange[1]; }
    var yp = qparams(ylo, yhi, 8, {});
    var xc = x.map(function (v) { return quant(v, xq); }), wc = W.map(function (r) { return r.map(function (v) { return Math.max(-127, Math.min(127, rhe(v / ws))); }); });
    var sb = xq.s * ws, bc = bias.map(function (b) { return rhe(b / sb); }), M = sb / yp.s, qm = quantizeMultiplier(M);
    for (j = 0; j < N; j++) {
      var a = bc[j]; for (k = 0; k < K; k++) a += wc[j][k] * (xc[k] - xq.z); acc.push(a);
      var r = requant(a, qm) + yp.z; r = Math.max(0, Math.min(255, r)); yq.push(r); yd.push(dequant(r, yp));
    }
    return { xq: xq, xc: xc, ws: ws, wc: wc, sb: sb, bc: bc, acc: acc, M: M, qm: qm, yp: yp, yq: yq, yd: yd, yf: yf };
  }
  Q.intLinear = intLinear;
  /** Probability that a K-term dot product of b_x-bit × b_w-bit codes overflows an A-bit accumulator. Worst case and Gaussian-code estimate. */
  function accumRisk(K, bx, bw, A, opt) {
    opt = opt || {}; var px = Math.pow(2, bx - 1), pw = Math.pow(2, bw - 1), worst = K * px * pw, lim = Math.pow(2, A - 1) - 1;
    var sx = opt.sx || px / 3, sw = opt.sw || pw / 3, sd = Math.sqrt(K) * sx * sw, p = sd > 0 ? erfc(lim / (sd * Math.SQRT2)) : 0;
    return { worst: worst, lim: lim, safeK: Math.floor(lim / (px * pw)), sigma: sd, pOverflow: Math.min(1, p) };
  }
  Q.accumRisk = accumRisk;

  // =========================================================== hardware ==
  // Dense peak throughput (TFLOPS / TOPS) and HBM bandwidth (TB/s), from vendor datasheets. null = no native path.
  var HW = {
    a100: { name: 'A100 SXM 80GB', bw: 2.039, mem: 80, peak: { fp32: 19.5, tf32: 156, bf16: 312, fp8: null, int8: 624, int4: 1248, fp4: null } },
    h100: { name: 'H100 SXM', bw: 3.35, mem: 80, peak: { fp32: 67, tf32: 495, bf16: 989, fp8: 1979, int8: 1979, int4: null, fp4: null } },
    h200: { name: 'H200 SXM', bw: 4.8, mem: 141, peak: { fp32: 67, tf32: 495, bf16: 989, fp8: 1979, int8: 1979, int4: null, fp4: null } },
    b200: { name: 'B200', bw: 8.0, mem: 180, peak: { fp32: 75, tf32: 1100, bf16: 2250, fp8: 4500, int8: 4500, int4: null, fp4: 9000 } },
    rtx4090: { name: 'RTX 4090', bw: 1.008, mem: 24, peak: { fp32: 82.6, tf32: 82.6, bf16: 165.2, fp8: 330.3, int8: 660.6, int4: 1321.2, fp4: null } },
    l4: { name: 'L4', bw: 0.3, mem: 24, peak: { fp32: 30.3, tf32: 60, bf16: 121, fp8: 242.5, int8: 242.5, int4: null, fp4: null } },
    orin: { name: 'Jetson AGX Orin 64GB', bw: 0.2048, mem: 64, peak: { fp32: 5.3, tf32: null, bf16: 85, fp8: null, int8: 170, int4: null, fp4: null } },
    custom: { name: 'Custom', bw: 1, mem: 32, peak: { fp32: 10, tf32: 20, bf16: 100, fp8: 200, int8: 200, int4: 400, fp4: 400 } }
  };
  Q.HW = HW;
  /** Roofline: attainable throughput (TFLOPS) at arithmetic intensity I (FLOP/byte). */
  Q.roofline = function (I, peak, bw) { return Math.min(peak, I * bw); };
  /** Time for one GEMM of M×K×N with weight bits wb, activation bytes ab, on a (peak TFLOPS, bw TB/s) device. eta: efficiency of the mixed-input path when compute-bound. */
  function gemmTime(M, K, N, wb, ab, peak, bw, eta) {
    var flops = 2 * M * K * N, bytes = K * N * wb / 8 + M * K * ab + M * N * ab, tc = flops / (peak * 1e12 * (eta || 1)), tm = bytes / (bw * 1e12);
    return { t: Math.max(tc, tm), tc: tc, tm: tm, flops: flops, bytes: bytes, I: flops / bytes, bound: tc > tm ? 'compute' : 'memory' };
  }
  Q.gemmTime = gemmTime;
  /** Decode tokens/s for a model of P billion parameters at wb bits/weight, batch B, ignoring KV traffic. */
  Q.decodeRate = function (P, wb, B, hw, prec) { var h = HW[hw], bytes = P * 1e9 * wb / 8, flops = 2 * P * 1e9 * B, pk = (h.peak[prec] || h.peak.bf16) * 1e12; var t = Math.max(bytes / (h.bw * 1e12), flops / pk); return { perSeq: 1 / t, total: B / t, bound: bytes / (h.bw * 1e12) > flops / pk ? 'memory' : 'compute' }; };

  // ============================================================ memory ==
  var MODELS = {
    'llama31-8b': { name: 'Llama-3.1-8B', P: 8.03, V: 128256, L: 32, H: 32, KV: 8, hd: 128, d: 4096 },
    'qwen3-8b': { name: 'Qwen3-8B', P: 8.19, V: 151936, L: 36, H: 32, KV: 8, hd: 128, d: 4096 },
    'qwen3-32b': { name: 'Qwen3-32B', P: 32.8, V: 151936, L: 64, H: 64, KV: 8, hd: 128, d: 5120 },
    'llama31-70b': { name: 'Llama-3.1-70B', P: 70.6, V: 128256, L: 80, H: 64, KV: 8, hd: 128, d: 8192 },
    'llama31-405b': { name: 'Llama-3.1-405B', P: 405.9, V: 128256, L: 126, H: 128, KV: 8, hd: 128, d: 16384 },
    'gptoss-120b': { name: 'gpt-oss-120b (MoE, 5.1B active)', P: 116.8, L: 36, H: 64, KV: 8, hd: 64, d: 2880, active: 5.1 },
    'dsv3': { name: 'DeepSeek-V3 (MoE, MLA, 37B active)', P: 671, L: 61, mla: 576, d: 7168, active: 37 }
  };
  Q.MODELS = MODELS;
  /** Serving formats for dense models: weight bits/param (metadata included), compute path, path efficiency. */
  Q.SERVE_FMT = {
    bf16: { n: 'BF16', wb: 16, m: 'bf16', eta: 1 },
    fp8: { n: 'FP8 W8A8', wb: 8, m: 'fp8', eta: 1 },
    int8: { n: 'INT8 W8A8', wb: 8, m: 'int8', eta: 1 },
    w4a16: { n: 'W4A16 g128', wb: 4.25, m: 'bf16', eta: 0.85 },
    nvfp4: { n: 'NVFP4 W4A4', wb: 4.5, m: 'fp4', eta: 1 }
  };
  /** Capacity and decode throughput of a dense model on n GPUs (tensor parallel, communication ignored).
      Embedding and lm_head stay BF16; KV budget = mem·(util − reserve) − weights; a decode step reads every weight once and B contexts of KV. */
  Q.servePlan = function (mk, hk, fk, kvBits, ctx, nGpu, opt) {
    opt = opt || {}; var m = MODELS[mk], h = HW[hk], f = Q.SERVE_FMT[fk], n = nGpu || 1, util = opt.util || 0.9, reserve = opt.reserve == null ? 0.04 : opt.reserve, cap = opt.maxSeqs || 256;
    var mt = f.m, eta = f.eta, note = '';
    if (!h.peak[mt]) { if (fk === 'fp8' || fk === 'int8') { mt = 'bf16'; eta = 0.85; note = 'no native ' + fk.toUpperCase() + ' math: runs as W8A16'; } else return { fits: false, native: false, note: 'no native kernel on this GPU' }; }
    var Pe = 2 * m.V * m.d / 1e9, w = ((m.P - Pe) * f.wb + Pe * 16) / 8, kvBudget = h.mem * n * (util - reserve) - w;
    if (kvBudget <= 0) return { fits: false, native: true, w: w, kv: kvBudget, note: 'weights do not fit' };
    var kvTok = 2 * m.L * m.KV * m.hd * kvBits / 8, seqs = Math.min(cap, Math.floor(kvBudget * 1e9 / (kvTok * ctx)));
    var bw = h.bw * n * 1e12, pk = h.peak[mt] * n * 1e12 * eta;
    function step(B) { return Math.max(w * 1e9 / bw, 2 * m.P * 1e9 * B / pk) + B * ctx * kvTok / bw; }
    return { fits: true, native: true, w: w, kv: kvBudget, kvTok: kvTok, seqs: seqs, step: step, b1: 1 / step(1), agg: seqs ? seqs / step(seqs) : 0, note: note };
  };
  /** Bytes of KV cache per token. MLA stores one compressed latent (rank 512 + 64 RoPE dims) per layer. */
  Q.kvBytesPerToken = function (m, kvBits) { var b = kvBits / 8; return m.mla ? m.L * m.mla * b : 2 * m.L * m.KV * m.hd * b; };
  /** Serving memory in GB: weights + KV + an activation/workspace allowance. */
  Q.servingMemory = function (m, wBits, kvBits, ctx, batch, overheadFrac) {
    var w = m.P * 1e9 * wBits / 8, kv = Q.kvBytesPerToken(m, kvBits) * ctx * batch, act = (overheadFrac == null ? 0.06 : overheadFrac) * w + batch * Math.min(ctx, 8192) * m.d * 2 * 4;
    return { weights: w / 1e9, kv: kv / 1e9, act: act / 1e9, total: (w + kv + act) / 1e9 };
  };

  // ====================================================== linear algebra ==
  function mat(r, c, fill) { var a = new Float64Array(r * c); if (fill) a.fill(fill); return a; }
  /** C = A(r×k) · B(k×c), row-major. */
  function matmul(A, B, r, k, c) { var C = new Float64Array(r * c); for (var i = 0; i < r; i++) for (var t = 0; t < k; t++) { var a = A[i * k + t]; if (a === 0) continue; for (var j = 0; j < c; j++) C[i * c + j] += a * B[t * c + j]; } return C; }
  function transpose(A, r, c) { var T = new Float64Array(r * c); for (var i = 0; i < r; i++) for (var j = 0; j < c; j++) T[j * r + i] = A[i * c + j]; return T; }
  /** Lower Cholesky of an n×n SPD matrix. */
  function cholesky(A, n) { var L = new Float64Array(n * n); for (var i = 0; i < n; i++) for (var j = 0; j <= i; j++) { var s = A[i * n + j]; for (var k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k]; if (i === j) { if (s <= 0) return null; L[i * n + i] = Math.sqrt(s); } else L[i * n + j] = s / L[j * n + j]; } return L; }
  /** Inverse of an SPD matrix via Cholesky. */
  function spdInverse(A, n) {
    var L = cholesky(A, n); if (!L) return null; var Li = new Float64Array(n * n), i, j, k;
    for (i = 0; i < n; i++) { Li[i * n + i] = 1 / L[i * n + i]; for (j = 0; j < i; j++) { var s = 0; for (k = j; k < i; k++) s -= L[i * n + k] * Li[k * n + j]; Li[i * n + j] = s / L[i * n + i]; } }
    var Ai = new Float64Array(n * n); for (i = 0; i < n; i++) for (j = 0; j <= i; j++) { var t = 0; for (k = i; k < n; k++) t += Li[k * n + i] * Li[k * n + j]; Ai[i * n + j] = t; Ai[j * n + i] = t; }
    return Ai;
  }
  /** Upper Cholesky factor U with A = UᵀU. */
  function choleskyUpper(A, n) { var L = cholesky(A, n); if (!L) return null; return transpose(L, n, n); }
  Q.mat = mat; Q.matmul = matmul; Q.transpose = transpose; Q.cholesky = cholesky; Q.spdInverse = spdInverse; Q.choleskyUpper = choleskyUpper;
  /** Fast Walsh–Hadamard transform, orthonormal (divides by √n). n must be a power of two. */
  function fwht(v) { var a = Float64Array.from(v), n = a.length; for (var h = 1; h < n; h *= 2) for (var i = 0; i < n; i += 2 * h) for (var j = i; j < i + h; j++) { var x = a[j], y = a[j + h]; a[j] = x + y; a[j + h] = x - y; } var s = 1 / Math.sqrt(n); for (var k = 0; k < n; k++) a[k] *= s; return a; }
  Q.fwht = fwht;
  Q.randomSigns = function (n, seed) { var r = rng(seed || 3), s = new Float64Array(n); for (var i = 0; i < n; i++) s[i] = r() < 0.5 ? -1 : 1; return s; };

  // ============================================== a layer to quantize ==
  /** A synthetic linear layer: W (rows×cols), calibration inputs X (cols×N) with correlated channels and a few outlier channels. */
  function makeLayer(rows, cols, N, seed, opt) {
    opt = opt || {}; var r = rng(seed || 11), W = new Float64Array(rows * cols), X = new Float64Array(cols * N), i, j;
    var chScale = new Float64Array(cols), outl = opt.outliers || 0, corr = opt.corr == null ? 0.6 : opt.corr;
    for (j = 0; j < cols; j++) chScale[j] = Math.exp(0.35 * randn(r)) * (j < outl ? (opt.outMag || 8) : 1);
    if (opt.shuffle !== false) for (j = cols - 1; j > 0; j--) { var k = Math.floor(r() * (j + 1)), t = chScale[j]; chScale[j] = chScale[k]; chScale[k] = t; }
    for (i = 0; i < rows; i++) { var rs = Math.exp(0.3 * randn(r)); for (j = 0; j < cols; j++) W[i * cols + j] = (opt.laplaceW ? laplace(r) / Math.SQRT2 : randn(r)) * 0.05 * rs; }
    var f = new Float64Array(N); for (var n = 0; n < N; n++) f[n] = randn(r);
    for (j = 0; j < cols; j++) for (n = 0; n < N; n++) X[j * N + n] = chScale[j] * (corr * f[n] + Math.sqrt(1 - corr * corr) * randn(r));
    return { W: W, X: X, rows: rows, cols: cols, N: N, chScale: chScale };
  }
  Q.makeLayer = makeLayer;
  /** ‖WX − ŴX‖²_F / N */
  function outErr(W, Wh, X, rows, cols, N) { var D = new Float64Array(rows * cols); for (var i = 0; i < D.length; i++) D[i] = W[i] - Wh[i]; var Y = matmul(D, X, rows, cols, N), e = 0; for (var k = 0; k < Y.length; k++) e += Y[k] * Y[k]; return e / N; }
  function outPow(W, X, rows, cols, N) { var Y = matmul(W, X, rows, cols, N), e = 0; for (var k = 0; k < Y.length; k++) e += Y[k] * Y[k]; return e / N; }
  Q.outErr = outErr; Q.outPow = outPow;
  /** Per-row (or per-group) asymmetric min–max grid for a vector; returns {s, z, maxq}. */
  function rowGrid(vals, bits, sym) {
    var lo = Math.min(0, Math.min.apply(null, vals)), hi = Math.max(0, Math.max.apply(null, vals)), maxq = Math.pow(2, bits) - 1;
    if (sym) { var a = Math.max(-lo, hi) || 1e-12; return { s: 2 * a / maxq, z: (maxq + 1) / 2, maxq: maxq }; }
    var s = (hi - lo) / maxq || 1e-12; return { s: s, z: rhe(-lo / s), maxq: maxq };
  }
  function qGrid(x, gr) { var q = rhe(x / gr.s) + gr.z; q = Math.max(0, Math.min(gr.maxq, q)); return gr.s * (q - gr.z); }
  Q.rowGrid = rowGrid; Q.qGrid = qGrid;
  /** Round-to-nearest baseline with per-row (g = 0) or per-group grids. */
  function rtn(W, rows, cols, bits, g, sym) {
    var Wh = new Float64Array(W.length); g = g || cols;
    for (var i = 0; i < rows; i++) for (var j0 = 0; j0 < cols; j0 += g) {
      var vals = []; for (var j = j0; j < Math.min(cols, j0 + g); j++) vals.push(W[i * cols + j]);
      var gr = rowGrid(vals, bits, sym); for (j = j0; j < Math.min(cols, j0 + g); j++) Wh[i * cols + j] = qGrid(W[i * cols + j], gr);
    }
    return Wh;
  }
  Q.rtn = rtn;
  /** GPTQ (Frantar et al. 2022) for one layer, following the reference implementation.
      opt: {bits, g (group size, 0 = per row), damp (fraction of mean diag), actOrder, blockSize, sym, trace}. */
  function gptq(W0, X, rows, cols, N, opt) {
    opt = opt || {}; var bits = opt.bits || 4, g = opt.g || 0, B = opt.blockSize || 8, damp = opt.damp == null ? 0.01 : opt.damp;
    var Xt = transpose(X, cols, N), H = matmul(X, Xt, cols, N, cols), i, j, r;
    for (i = 0; i < H.length; i++) H[i] *= 2 / N;
    var W = Float64Array.from(W0), perm = []; for (j = 0; j < cols; j++) perm.push(j);
    var dead = 0; for (j = 0; j < cols; j++) if (H[j * cols + j] === 0) { H[j * cols + j] = 1; for (r = 0; r < rows; r++) W[r * cols + j] = 0; dead++; }
    if (opt.actOrder) perm.sort(function (a, b) { return H[b * cols + b] - H[a * cols + a]; });
    var Hp = new Float64Array(cols * cols), Wp = new Float64Array(rows * cols);
    for (i = 0; i < cols; i++) for (j = 0; j < cols; j++) Hp[i * cols + j] = H[perm[i] * cols + perm[j]];
    for (r = 0; r < rows; r++) for (j = 0; j < cols; j++) Wp[r * cols + j] = W[r * cols + perm[j]];
    var md = 0; for (j = 0; j < cols; j++) md += Hp[j * cols + j]; md /= cols;
    for (j = 0; j < cols; j++) Hp[j * cols + j] += damp * md;
    var Hinv = choleskyUpper(spdInverse(Hp, cols), cols); if (!Hinv) return null;
    var Q_ = new Float64Array(rows * cols), Losses = new Float64Array(cols), grids = new Array(rows), trace = [];
    // groups are defined on the ORIGINAL column index (static groups), as GPTQModel does with act-order
    var groupOf = function (pj) { return g ? Math.floor(perm[pj] / g) : 0; }, groupGrid = {};
    function gridFor(rw, pj) {
      var key = rw + ':' + groupOf(pj); if (groupGrid[key]) return groupGrid[key];
      var vals = [];
      if (!g) for (var c = 0; c < cols; c++) vals.push(Wp[rw * cols + c]);
      else for (var c2 = 0; c2 < cols; c2++) if (Math.floor(perm[c2] / g) === groupOf(pj)) vals.push(Wp[rw * cols + c2]);
      return (groupGrid[key] = rowGrid(vals, bits, opt.sym));
    }
    for (var i1 = 0; i1 < cols; i1 += B) {
      var i2 = Math.min(i1 + B, cols), cnt = i2 - i1, Err = new Float64Array(rows * cnt);
      for (i = i1; i < i2; i++) {
        var d = Hinv[i * cols + i], lossc = 0;
        for (r = 0; r < rows; r++) {
          var w = Wp[r * cols + i], q = qGrid(w, gridFor(r, i));
          Q_[r * cols + i] = q; lossc += (w - q) * (w - q) / (d * d) / 2;
          var e = (w - q) / d; Err[r * cnt + (i - i1)] = e;
          for (j = i + 1; j < i2; j++) Wp[r * cols + j] -= e * Hinv[i * cols + j];
        }
        Losses[i] = lossc;
        if (opt.trace) trace.push({ col: perm[i], W: Float64Array.from(Wp), Q: Float64Array.from(Q_), done: i + 1 });
      }
      for (r = 0; r < rows; r++) for (j = i2; j < cols; j++) { var s = 0; for (var t = 0; t < cnt; t++) s += Err[r * cnt + t] * Hinv[(i1 + t) * cols + j]; Wp[r * cols + j] -= s; }
    }
    var out = new Float64Array(rows * cols); for (r = 0; r < rows; r++) for (j = 0; j < cols; j++) out[r * cols + perm[j]] = Q_[r * cols + j];
    return { W: out, perm: perm, losses: Losses, dead: dead, trace: trace };
  }
  Q.gptq = gptq;
  /** AWQ scale search (Lin et al. 2024): s = s_X^α, normalised, W·diag(s) quantized, divide back; grid over α ∈ [0,1]. */
  function awqSearch(W, X, rows, cols, N, bits, g, grid) {
    grid = grid || 20; var sx = new Float64Array(cols), j, n, best = { a: 0, err: Infinity }, curve = [];
    for (j = 0; j < cols; j++) { var s = 0; for (n = 0; n < N; n++) s += Math.abs(X[j * N + n]); sx[j] = s / N; }
    for (var k = 0; k <= grid; k++) {
      var a = k / grid, sc = new Float64Array(cols), mx = 0, mn = Infinity;
      for (j = 0; j < cols; j++) { sc[j] = Math.max(Math.pow(sx[j], a), 1e-4); mx = Math.max(mx, sc[j]); mn = Math.min(mn, sc[j]); }
      var nrm = Math.sqrt(mx * mn); for (j = 0; j < cols; j++) sc[j] /= nrm;
      var Ws = new Float64Array(W.length); for (var i = 0; i < rows; i++) for (j = 0; j < cols; j++) Ws[i * cols + j] = W[i * cols + j] * sc[j];
      var Wq = rtn(Ws, rows, cols, bits, g); for (i = 0; i < rows; i++) for (j = 0; j < cols; j++) Wq[i * cols + j] /= sc[j];
      var err = outErr(W, Wq, X, rows, cols, N); curve.push({ a: a, err: err });
      if (err < best.err) best = { a: a, err: err, Wq: Wq, s: sc };
    }
    return { best: best, curve: curve, sx: sx };
  }
  Q.awqSearch = awqSearch;
  /** SmoothQuant migration factors s_j = max|X_j|^α / max|W_:,j|^(1−α) for X (cols×N) feeding W (rows×cols). */
  function smoothScales(W, X, rows, cols, N, alpha) {
    var s = new Float64Array(cols), j;
    for (j = 0; j < cols; j++) { var xm = 0, wm = 0, n, i; for (n = 0; n < N; n++) xm = Math.max(xm, Math.abs(X[j * N + n])); for (i = 0; i < rows; i++) wm = Math.max(wm, Math.abs(W[i * cols + j])); s[j] = Math.max(1e-5, Math.pow(xm, alpha) / Math.max(1e-8, Math.pow(wm, 1 - alpha))); }
    return s;
  }
  Q.smoothScales = smoothScales;
  /** W·A quantization error of Y = W X with per-tensor activation and per-row weight quantization. */
  function waError(W, X, rows, cols, N, wb, ab, actScheme) {
    var Xh = new Float64Array(X.length), j, n;
    if (actScheme === 'token') { for (n = 0; n < N; n++) { var m = 0; for (j = 0; j < cols; j++) m = Math.max(m, Math.abs(X[j * N + n])); for (j = 0; j < cols; j++) Xh[j * N + n] = qSym(X[j * N + n], m, ab); } }
    else { var a = absmax(X); for (j = 0; j < X.length; j++) Xh[j] = qSym(X[j], a, ab); }
    var Wh = quantMatrix(W, rows, cols, wb, 'channel').W, Y = matmul(W, X, rows, cols, N), Yh = matmul(Wh, Xh, rows, cols, N);
    return { sqnr: sqnrDb(Y, Yh), Y: Y, Yh: Yh };
  }
  Q.waError = waError;
  /** Cross-layer equalization for two layers y = W2 · relu(W1 x): s_i = √(r1_i / r2_i). */
  function cleScales(W1, W2, c, inDim, outDim) {
    var s = new Float64Array(c), r1 = new Float64Array(c), r2 = new Float64Array(c), i, j;
    for (i = 0; i < c; i++) { for (j = 0; j < inDim; j++) r1[i] = Math.max(r1[i], Math.abs(W1[i * inDim + j])); for (j = 0; j < outDim; j++) r2[i] = Math.max(r2[i], Math.abs(W2[j * c + i])); s[i] = Math.sqrt(r1[i] / Math.max(r2[i], 1e-12)); }
    return { s: s, r1: r1, r2: r2 };
  }
  Q.cleScales = cleScales;

  // ================================================== learned rounding ==
  /** AdaRound for one layer: learns h(V) ∈ [0,1] per weight with the rectified sigmoid; returns a stepper. */
  function adaround(W, X, rows, cols, N, bits, opt) {
    opt = opt || {}; var zeta = 1.1, gamma = -0.1, lam = opt.lambda == null ? 0.01 : opt.lambda, lr = opt.lr || 0.05, iters = opt.iters || 600;
    var qm = Math.pow(2, bits - 1) - 1, s = new Float64Array(rows), i, j, n = W.length;
    for (i = 0; i < rows; i++) { var a = 0; for (j = 0; j < cols; j++) a = Math.max(a, Math.abs(W[i * cols + j])); s[i] = a / qm || 1e-12; }
    var Wf = new Float64Array(n), V = new Float64Array(n), m1 = new Float64Array(n), m2 = new Float64Array(n);
    for (i = 0; i < rows; i++) for (j = 0; j < cols; j++) { var k = i * cols + j, x = W[k] / s[i]; Wf[k] = Math.floor(x); var rest = x - Wf[k], hh = Math.min(0.99, Math.max(0.01, rest)); V[k] = -Math.log((zeta - gamma) / (hh - gamma) - 1); }
    var Y = matmul(W, X, rows, cols, N), Xt = transpose(X, cols, N), t = 0;
    function h(v) { var sg = 1 / (1 + Math.exp(-v)); return Math.min(1, Math.max(0, sg * (zeta - gamma) + gamma)); }
    function build(hard) { var Wh = new Float64Array(n); for (i = 0; i < rows; i++) for (j = 0; j < cols; j++) { var kk = i * cols + j, hv = hard ? (h(V[kk]) >= 0.5 ? 1 : 0) : h(V[kk]); Wh[kk] = s[i] * Math.max(-qm - 1, Math.min(qm, Wf[kk] + hv)); } return Wh; }
    function nearestW() { var Wh = new Float64Array(n); for (i = 0; i < rows; i++) for (j = 0; j < cols; j++) { var kk = i * cols + j; Wh[kk] = s[i] * Math.max(-qm - 1, Math.min(qm, rhe(W[kk] / s[i]))); } return Wh; }
    function step(nsteps) {
      for (var it = 0; it < nsteps && t < iters; it++, t++) {
        var beta = 20 - (20 - 2) * Math.min(1, t / (iters * 0.8)), warm = t < iters * 0.2;
        var Wh = build(false), D = new Float64Array(n); for (var q = 0; q < n; q++) D[q] = Wh[q] - W[q];
        var R = matmul(D, X, rows, cols, N), G = matmul(R, Xt, rows, N, cols);
        for (i = 0; i < rows; i++) for (j = 0; j < cols; j++) {
          var kk = i * cols + j, sg = 1 / (1 + Math.exp(-V[kk])), hv = sg * (zeta - gamma) + gamma, dh = (hv > 0 && hv < 1) ? sg * (1 - sg) * (zeta - gamma) : 0;
          var grad = 2 * G[kk] / N * s[i] * dh;
          if (!warm) { var hc = Math.min(1, Math.max(0, hv)), u = 2 * hc - 1; grad += lam * (-beta * Math.pow(Math.abs(u), beta - 1) * Math.sign(u) * 2) * dh; }
          m1[kk] = 0.9 * m1[kk] + 0.1 * grad; m2[kk] = 0.999 * m2[kk] + 0.001 * grad * grad;
          V[kk] -= lr * (m1[kk] / (1 - Math.pow(0.9, t + 1))) / (Math.sqrt(m2[kk] / (1 - Math.pow(0.999, t + 1))) + 1e-8);
        }
      }
      var soft = build(false), hard = build(true), hs = new Float64Array(n), flips = 0, nw = nearestW();
      for (var z = 0; z < n; z++) { hs[z] = h(V[z]); if (Math.abs(hard[z] - nw[z]) > 1e-12) flips++; }
      return { t: t, iters: iters, soft: outErr(W, soft, X, rows, cols, N), hard: outErr(W, hard, X, rows, cols, N), nearest: outErr(W, nw, X, rows, cols, N), h: hs, flips: flips, power: outPow(W, X, rows, cols, N) };
    }
    return { step: step };
  }
  Q.adaround = adaround;
  /** LSQ (Esser et al. 2020): gradient of the step s for x̂ = s·round(clamp(x/s, −Qn, Qp)). */
  function lsqGrad(xs, s, Qn, Qp) {
    var gs = 0, l = 0;
    for (var i = 0; i < xs.length; i++) {
      var v = xs[i] / s, c = v <= -Qn ? -Qn : v >= Qp ? Qp : v, q = rhe(c), xh = q * s, d = xh - xs[i];
      l += d * d; var dq = v <= -Qn ? -Qn : v >= Qp ? Qp : (q - v); gs += 2 * d * dq;
    }
    return { loss: l / xs.length, grad: gs / xs.length };
  }
  Q.lsqGrad = lsqGrad;
  /** Run LSQ on a sample: returns the trajectory of s. gradScale: LSQ's 1/√(N·Qp). */
  Q.lsqRun = function (xs, bits, s0, lr, steps, useScale) {
    var Qp = Math.pow(2, bits - 1) - 1, Qn = Qp + 1, s = s0, gsc = useScale ? 1 / Math.sqrt(xs.length * Qp) : 1, tr = [];
    for (var k = 0; k < steps; k++) { var g = lsqGrad(xs, s, Qn, Qp); tr.push({ s: s, loss: g.loss }); s = Math.max(1e-4, s - lr * g.grad * gsc * xs.length / 64); }
    return tr;
  };

  // ======================================================= codebooks ==
  /** Lloyd–Max / 1-D k-means with k levels on samples. Returns levels after `iters` iterations. */
  function lloyd(xs, k, iters, init) {
    var lv = init ? init.slice() : (function () { var a = []; var mx = absmax(xs); for (var i = 0; i < k; i++) a.push(-mx + (2 * mx) * (i + 0.5) / k); return a; })();
    for (var it = 0; it < iters; it++) {
      lv.sort(function (a, b) { return a - b; }); var sum = new Float64Array(k), cnt = new Float64Array(k);
      for (var i = 0; i < xs.length; i++) { var j = nearestIdx(xs[i], lv); sum[j] += xs[i]; cnt[j]++; }
      for (var j2 = 0; j2 < k; j2++) if (cnt[j2] > 0) lv[j2] = sum[j2] / cnt[j2];
    }
    return lv.sort(function (a, b) { return a - b; });
  }
  function levelsMSE(xs, lv) { var s = lv.slice().sort(function (a, b) { return a - b; }), e = 0; for (var i = 0; i < xs.length; i++) { var d = xs[i] - nearest(xs[i], s); e += d * d; } return e / xs.length; }
  Q.lloyd = lloyd; Q.levelsMSE = levelsMSE;
  /** Normal-float levels: quantiles of N(0,1) normalised to [−1, 1], with an exact zero (Dettmers et al. 2023). */
  function nfLevels(bits, offset) {
    offset = offset || 0.9677083; var n = Math.pow(2, bits), pos = n / 2 + 1, neg = n / 2, v = [], i;
    function probit(p) { var a = [-39.6968302866538, 220.946098424521, -275.928510446969, 138.357751867269, -30.6647980661472, 2.50662827745924], b = [-54.4760987982241, 161.585836858041, -155.698979859887, 66.8013118877197, -13.2806815528857], c = [-0.00778489400243029, -0.322396458041136, -2.40075827716184, -2.54973253934373, 4.37466414146497, 2.93816398269878], d = [0.00778469570904146, 0.32246712907004, 2.445134137143, 3.75440866190742], q, r; if (p < 0.02425) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); } if (p > 1 - 0.02425) { q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); } q = p - 0.5; r = q * q; return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
    for (i = 0; i < pos - 1; i++) v.push(probit(0.5 + (offset - 0.5) * (i + 1) / (pos - 1)));
    for (i = 0; i < neg - 1; i++) v.push(-probit(0.5 + (offset - 0.5) * (i + 1) / (neg - 1)));
    v.push(0); var mx = Math.max.apply(null, v.map(Math.abs)); return v.map(function (x) { return x / mx; }).sort(function (a, b) { return a - b; });
  }
  Q.nfLevels = nfLevels;
  /** k-means in 2-D (vector quantization). pts: [[x,y]...]. Returns {cent, assign}. */
  function kmeans2d(pts, k, iters, seed) {
    var r = rng(seed || 5), cent = [], i, it;
    for (i = 0; i < k; i++) { var p = pts[Math.floor(r() * pts.length)]; cent.push([p[0] + 1e-3 * randn(r), p[1] + 1e-3 * randn(r)]); }
    var assign = new Int32Array(pts.length);
    for (it = 0; it < iters; it++) {
      for (i = 0; i < pts.length; i++) { var bd = Infinity, bj = 0; for (var j = 0; j < k; j++) { var dx = pts[i][0] - cent[j][0], dy = pts[i][1] - cent[j][1], dd = dx * dx + dy * dy; if (dd < bd) { bd = dd; bj = j; } } assign[i] = bj; }
      var sx = new Float64Array(k), sy = new Float64Array(k), c = new Float64Array(k);
      for (i = 0; i < pts.length; i++) { sx[assign[i]] += pts[i][0]; sy[assign[i]] += pts[i][1]; c[assign[i]]++; }
      for (var j2 = 0; j2 < k; j2++) if (c[j2]) cent[j2] = [sx[j2] / c[j2], sy[j2] / c[j2]];
    }
    var e = 0; for (i = 0; i < pts.length; i++) { var cc = cent[assign[i]], ex = pts[i][0] - cc[0], ey = pts[i][1] - cc[1]; e += ex * ex + ey * ey; }
    return { cent: cent, assign: assign, mse: e / pts.length / 2 };
  }
  Q.kmeans2d = kmeans2d;

  // ========================================================== ternary ==
  /** BitNet b1.58 absmean ternarization: γ = mean|W|, W̃ = clip(round(W/γ), −1, 1). Returns codes, γ, x̂ = γ·W̃ (or the least-squares rescale). */
  function ternarize(W, how, thrFrac) {
    var n = W.length, g = 0, i; for (i = 0; i < n; i++) g += Math.abs(W[i]); g /= n;
    var codes = new Int8Array(n), thr = how === 'twn' ? (thrFrac || 0.7) * g : 0.5 * g;
    for (i = 0; i < n; i++) codes[i] = Math.abs(W[i]) > thr ? (W[i] > 0 ? 1 : -1) : 0;
    var num = 0, den = 0; for (i = 0; i < n; i++) if (codes[i]) { num += Math.abs(W[i]); den++; }
    var alpha = how === 'twn' ? num / Math.max(1, den) : g, Wh = new Float64Array(n), z = 0;
    for (i = 0; i < n; i++) { Wh[i] = alpha * codes[i]; if (!codes[i]) z++; }
    return { codes: codes, gamma: g, alpha: alpha, Wh: Wh, zeroFrac: z / n, sqnr: sqnrDb(W, Wh) };
  }
  Q.ternarize = ternarize;

  // ================================================== softmax / KL ==
  function softmax(z, T) { T = T || 1; var m = -Infinity, i; for (i = 0; i < z.length; i++) m = Math.max(m, z[i] / T); var e = new Float64Array(z.length), s = 0; for (i = 0; i < z.length; i++) { e[i] = Math.exp(z[i] / T - m); s += e[i]; } for (i = 0; i < z.length; i++) e[i] /= s; return e; }
  function kl(p, q) { var s = 0; for (var i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / Math.max(q[i], 1e-30)); return s; }
  function argmax(a) { var b = 0; for (var i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
  Q.softmax = softmax; Q.kl = kl; Q.argmax = argmax;
  /** Simulated LM evaluation: reference logits per position; the quantized model adds noise σ. Returns PPL ratio, mean KL, flip rate. */
  function evalSim(nPos, V, sigma, seed, sharp) {
    var r = rng(seed || 9), nllP = 0, nllQ = 0, klSum = 0, flips = 0, perPos = [];
    for (var t = 0; t < nPos; t++) {
      var z = new Float64Array(V), zq = new Float64Array(V), i;
      for (i = 0; i < V; i++) { z[i] = randn(r) * (sharp || 2.2); zq[i] = z[i] + sigma * randn(r); }
      var p = softmax(z), q = softmax(zq), u = r(), acc = 0, tok = V - 1;
      for (i = 0; i < V; i++) { acc += p[i]; if (u < acc) { tok = i; break; } }
      nllP -= Math.log(p[tok]); nllQ -= Math.log(Math.max(q[tok], 1e-30)); var k = kl(p, q); klSum += k; if (argmax(p) !== argmax(q)) flips++;
      perPos.push(k);
    }
    return { pplP: Math.exp(nllP / nPos), pplQ: Math.exp(nllQ / nPos), kl: klSum / nPos, flips: flips / nPos, perPos: perPos };
  }
  Q.evalSim = evalSim;

  // ======================================== toolchain schemes (ch39) ==
  /** Each toolchain's enforced (or default) scheme for one conv/linear layer.
      a: [bits, 'sym' | 'usym' (unsigned if the calibrated range is non-negative) | 'asym' | 'po2' | 'fp16' | 'fp8']
      w: [bits, 'channel' | 'tensor' | 'po2' | 'fp16' | 'fp8'] — weights are always symmetric. */
  Q.TOOLCHAINS = [
    { id: 'trt', s: 'TensorRT INT8', n: 'TensorRT INT8 (explicit Q/DQ)', a: [8, 'sym'], w: [8, 'channel'], why: 'signed INT8 only, zero-points must be 0; per-tensor activations, per-channel weights' },
    { id: 'trtfp8', s: 'TensorRT FP8', n: 'TensorRT FP8 (ModelOpt)', a: [8, 'fp8'], w: [8, 'fp8'], why: 'E4M3 with one scale per tensor for activations and weights' },
    { id: 'ort', s: 'ORT defaults', n: 'ONNX Runtime, quantize_static defaults', a: [8, 'asym'], w: [8, 'tensor'], why: 'asymmetric activations; per_channel defaults to False' },
    { id: 'ortpc', s: 'ORT per-channel', n: 'ONNX Runtime, per_channel=True', a: [8, 'asym'], w: [8, 'channel'], why: 'the same, with per-channel weights' },
    { id: 'ortrr', s: 'ORT reduce_range', n: 'ONNX Runtime, reduce_range=True', a: [8, 'asym'], w: [7, 'channel'], why: '7-bit weights, for pre-VNNI x86 saturation' },
    { id: 'ovperf', s: 'OpenVINO perf.', n: 'OpenVINO / NNCF, performance preset', a: [8, 'usym'], w: [8, 'channel'], why: 'symmetric activations — unsigned when calibration sees no negatives' },
    { id: 'ovmix', s: 'OpenVINO mixed', n: 'OpenVINO / NNCF, mixed preset', a: [8, 'asym'], w: [8, 'channel'], why: 'asymmetric activations (the default for transformers)' },
    { id: 'litert', s: 'LiteRT int8', n: 'LiteRT (TFLite) full-integer, Ethos-U', a: [8, 'asym'], w: [8, 'channel'], why: 'int8 asymmetric activations, int8 symmetric per-channel weights' },
    { id: 'litert16', s: 'LiteRT 16x8', n: 'LiteRT 16x8, CMSIS-NN s16', a: [16, 'sym'], w: [8, 'channel'], why: 'int16 symmetric activations, int8 weights' },
    { id: 'qnn8', s: 'QNN A8W8', n: 'Qualcomm QNN / SNPE, A8W8', a: [8, 'asym'], w: [8, 'channel'], why: 'uint8 activations with an offset, int8 per-channel weights' },
    { id: 'qnn16', s: 'QNN A16W8', n: 'Qualcomm QNN / SNPE, A16W8', a: [16, 'asym'], w: [8, 'channel'], why: 'uint16 activations — the HTP’s accuracy mode' },
    { id: 'coreml', s: 'Core ML W8A8', n: 'Core ML W8A8 (Neural Engine)', a: [8, 'sym'], w: [8, 'channel'], why: 'per-tensor symmetric activations (linear_symmetric), per-channel weights' },
    { id: 'coremlw', s: 'Core ML W8 only', n: 'Core ML weight-only INT8', a: [16, 'fp16'], w: [8, 'channel'], why: 'weights decompressed to FP16; activations stay FP16' },
    { id: 'po2', s: 'power-of-two DPU', n: 'Fixed-point DPU (power-of-two scales)', a: [8, 'po2'], w: [8, 'po2'], why: 'per-tensor scales restricted to 2^k so requantization is a shift' },
    { id: 'drpai', s: 'DRP-AI V2L FP16', n: 'DRP-AI on RZ/V2L (FP16)', a: [16, 'fp16'], w: [16, 'fp16'], why: 'no integer quantization: the accelerator computes in FP16' }
  ];
  /** A layer whose inputs follow one of three activation regimes (fixed channel statistics) and whose weights are BN-folded (channel ranges spanning ~100×). */
  function tcLayer(kind, seed) {
    var cin = 64, cout = 32, nt = 1024, rc = rng(17 + { relu: 1, silu: 2, ln: 3 }[kind]), r = rng(seed || 1);
    var sig = new Float64Array(cin), mu = new Float64Array(cin), g = new Float64Array(cin).fill(1), i, j;
    for (j = 0; j < cin; j++) { sig[j] = Math.exp(0.5 * randn(rc)); mu[j] = 0.3 * randn(rc); }
    if (kind === 'ln') { g[3] = 30; g[22] = -30; g[41] = 30; g[57] = 30; }
    function draw(n) {
      var X = new Float64Array(n * cin);
      for (i = 0; i < n; i++) for (j = 0; j < cin; j++) {
        var z = randn(r) * sig[j] + mu[j], v;
        if (kind === 'relu') v = Math.max(0, z);
        else if (kind === 'silu') { var u = 1.5 * z; v = u / (1 + Math.exp(-u)); }
        else v = (z - mu[j]) / sig[j] * g[j] + 0.1 * mu[j];
        X[i * cin + j] = v;
      }
      return X;
    }
    var W = new Float64Array(cout * cin);
    for (i = 0; i < cout; i++) { var cs = 0.05 * Math.exp(0.9 * randn(r)); for (j = 0; j < cin; j++) W[i * cin + j] = randn(r) * cs; }
    var X = draw(nt);
    return { Xc: X, X: X, W: W, cin: cin, cout: cout, nt: nt };   // ranges from the evaluated batch itself: no clipping, only the scheme differs
  }
  /** Activation fake-quant per tensor, min–max calibrated on xc. Returns x̂ plus the code grid used. */
  function tcAct(xc, x, bits, mode) {
    var n = x.length, xh = new Float64Array(n), i;
    if (mode === 'fp16') { for (i = 0; i < n; i++) xh[i] = fromHalf(toHalf(x[i])); return { xh: xh, grid: null }; }
    var mm = minmax(xc), lo = Math.min(mm[0], 0), hi = Math.max(mm[1], 0), amax = Math.max(-lo, hi);
    if (mode === 'fp8') { var vals = e4m3Vals(), sf = amax / 448; for (i = 0; i < n; i++) xh[i] = fpRound(x[i] / sf, E4M3, vals) * sf; return { xh: xh, grid: null, s: sf }; }
    var s, z = 0, qmin, qmax, L = Math.pow(2, bits);
    if (mode === 'asym') { qmin = 0; qmax = L - 1; s = (hi - lo) / qmax || 1e-12; z = rhe(-lo / s); }
    else if (mode === 'usym' && lo >= 0) { qmin = 0; qmax = L - 1; s = hi / qmax || 1e-12; }
    else { qmax = L / 2 - 1; qmin = -L / 2; s = amax / qmax || 1e-12; if (mode === 'po2') s = Math.pow(2, Math.ceil(Math.log2(s))); }
    for (i = 0; i < n; i++) { var q = rhe(x[i] / s) + z; q = q < qmin ? qmin : q > qmax ? qmax : q; xh[i] = s * (q - z); }
    return { xh: xh, grid: { s: s, z: z, qmin: qmin, qmax: qmax, lo: lo, hi: hi } };
  }
  function tcWeight(W, rows, cols, bits, gran) {
    var Wh = new Float64Array(W.length), qm = Math.pow(2, bits - 1) - 1, i, j, vals = e4m3Vals();
    if (gran === 'fp16') { for (i = 0; i < W.length; i++) Wh[i] = fromHalf(toHalf(W[i])); return Wh; }
    var tmax = absmax(W);
    for (i = 0; i < rows; i++) {
      var amax = gran === 'channel' ? absmax(W.subarray(i * cols, (i + 1) * cols)) : tmax, s = amax / (gran === 'fp8' ? 448 : qm) || 1e-12;
      if (gran === 'po2') s = Math.pow(2, Math.ceil(Math.log2(s)));
      for (j = 0; j < cols; j++) { var k = i * cols + j; if (gran === 'fp8') Wh[k] = fpRound(W[k] / s, E4M3, vals) * s; else { var q = rhe(W[k] / s); Wh[k] = s * (q > qm ? qm : q < -qm ? -qm : q); } }
    }
    return Wh;
  }
  /** Median over output channels of the layer-output SQNR, plus activation SQNR and the activation grid. */
  function toolchainEval(kind, id, seed, layer) {
    var L = layer || tcLayer(kind, seed), tc = Q.TOOLCHAINS.filter(function (t) { return t.id === id; })[0];
    var A = tcAct(L.Xc, L.X, tc.a[0], tc.a[1]), Wh = tcWeight(L.W, L.cout, L.cin, tc.w[0], tc.w[1]);
    var Y = matmul(L.X, transpose(L.W, L.cout, L.cin), L.nt, L.cin, L.cout), Yh = matmul(A.xh, transpose(Wh, L.cout, L.cin), L.nt, L.cin, L.cout), per = [];
    for (var c = 0; c < L.cout; c++) { var p = 0, e = 0; for (var t = 0; t < L.nt; t++) { var y = Y[t * L.cout + c], d = y - Yh[t * L.cout + c]; p += y * y; e += d * d; } per.push(10 * Math.log10(p / Math.max(e, 1e-30))); }
    per.sort(function (a, b) { return a - b; });
    var used = null;
    if (A.grid) { var seen = {}; used = 0; for (var i = 0; i < L.X.length; i++) { var q = Math.round(A.xh[i] / A.grid.s) + A.grid.z; if (!seen[q]) { seen[q] = 1; used++; } } }
    return { out: (per[(L.cout >> 1) - 1] + per[L.cout >> 1]) / 2, act: sqnrDb(L.X, A.xh), grid: A.grid, used: used, xh: A.xh, layer: L, tc: tc };
  }
  Q.tcLayer = tcLayer; Q.tcAct = tcAct; Q.tcWeight = tcWeight; Q.toolchainEval = toolchainEval;

  // ===================================================== formatting ==
  Q.fmtCode = function (q, bits, how) {
    bits = bits || 8;
    if (how === 'hex') { var u = q < 0 ? q + Math.pow(2, bits) : q; return '0x' + u.toString(16).toUpperCase().padStart(Math.ceil(bits / 4), '0'); }
    if (how === 'bin') { var u2 = q < 0 ? q + Math.pow(2, bits) : q; return u2.toString(2).padStart(bits, '0'); }
    return String(q);
  };
  Q.fmt = function (x, d) { if (x === null || x === undefined || isNaN(x)) return '–'; if (!isFinite(x)) return x > 0 ? '∞' : '−∞'; var a = Math.abs(x); d = d == null ? 3 : d; if (a !== 0 && (a < 1e-3 || a >= 1e6)) return x.toExponential(Math.max(1, d - 1)).replace('e', 'e'); return (+x.toFixed(d)).toString(); };
  Q.fmtBytes = function (gb) { if (gb >= 1000) return (gb / 1000).toFixed(2) + ' TB'; if (gb >= 1) return gb.toFixed(gb >= 100 ? 0 : 1) + ' GB'; return (gb * 1000).toFixed(0) + ' MB'; };

  if (typeof module !== 'undefined' && module.exports) module.exports = Q;
  else root.QC = Q;
})(typeof window !== 'undefined' ? window : this);
