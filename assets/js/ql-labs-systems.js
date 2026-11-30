/* ==========================================================================
   Quantization — labs, Parts V–VII (formats, kernels, practice)
   ========================================================================== */
(function () {
  'use strict';
  var QC = window.QC, QL = window.QL, K = QL.K;
  function frame(W, H, m) { m = m || {}; return { l: m.l == null ? 46 : m.l, r: m.r == null ? 14 : m.r, t: m.t == null ? 14 : m.t, b: m.b == null ? 30 : m.b }; }

  // --------------------------------------------------------------- gguf
  /** Where element e of a block lives: {byte, nib: 'lo'|'hi'|'all', extra: [{byte, bit}]} */
  function locate(type, e) {
    switch (type) {
      case 'Q4_0': case 'IQ4_NL': return { byte: 2 + (e & 15), nib: e < 16 ? 'lo' : 'hi' };
      case 'Q4_1': return { byte: 4 + (e & 15), nib: e < 16 ? 'lo' : 'hi' };
      case 'Q5_0': return { byte: 6 + (e & 15), nib: e < 16 ? 'lo' : 'hi', extra: [{ byte: 2 + (e >> 3), bit: e & 7 }] };
      case 'Q5_1': return { byte: 8 + (e & 15), nib: e < 16 ? 'lo' : 'hi', extra: [{ byte: 4 + (e >> 3), bit: e & 7 }] };
      case 'Q8_0': return { byte: 2 + e, nib: 'all' };
      case 'MXFP4': return { byte: 1 + (e & 15), nib: e < 16 ? 'lo' : 'hi' };
      case 'NVFP4': { var sb = e >> 4, w = e & 15; return { byte: 4 + sb * 8 + (w & 7), nib: w < 8 ? 'lo' : 'hi', scale: sb }; }
      case 'Q4_K': { var c = e >> 6, w2 = e & 63; return { byte: 16 + 32 * c + (w2 & 31), nib: w2 < 32 ? 'lo' : 'hi', sub: 2 * c + (w2 >= 32 ? 1 : 0) }; }
      case 'Q6_K': { var n = e >> 7, e2 = e & 127, l = e2 & 31, wh = e2 >> 5; return { byte: n * 64 + l + (wh === 1 || wh === 3 ? 32 : 0), nib: wh < 2 ? 'lo' : 'hi', extra: [{ byte: 128 + n * 32 + l, bit: 2 * wh }, { byte: 128 + n * 32 + l, bit: 2 * wh + 1 }], sub: e >> 4 }; }
    }
    return { byte: 0, nib: 'all' };
  }
  QL.lab('gguf', {
    title: 'Inside a GGUF block, byte by byte',
    wide: true,
    seed: true,
    controls: [
      { k: 'type', t: 'select', l: 'block type', o: QC.GGUF_LIVE.map(function (t) { return [t, t + ' — ' + QC.GGUF[t].n + ' weights, ' + QC.GGUF[t].bytes + ' bytes']; }), v: 'Q4_0', on: function (s) { s.el = Math.min(s.el, QC.GGUF[s.type].n - 1); } },
      { k: 'dist', t: 'seg', l: 'weights', o: [['gauss', 'Gaussian'], ['laplace', 'Laplace'], ['outlier', 'one outlier']], v: 'gauss' },
      { k: 'el', t: 'range', l: 'inspect weight #', min: 0, max: 255, v: 5 }
    ],
    presets: [{ n: 'Q4_0 — the original', s: { type: 'Q4_0' } }, { n: 'Q4_K — two-level scales', s: { type: 'Q4_K' } }, { n: 'Q6_K — 6 bits split across two arrays', s: { type: 'Q6_K' } }, { n: 'NVFP4 in GGUF', s: { type: 'NVFP4' } }],
    tries: [{ t: 'Q4_0: element 5 is the low nibble of byte 7; element 21 is its high nibble', s: { type: 'Q4_0', el: 21 } }, { t: 'One outlier in Q4_0: the whole block’s step grows', s: { type: 'Q4_0', dist: 'outlier' } }, { t: 'Same outlier in Q4_K: only its sub-block suffers', s: { type: 'Q4_K', dist: 'outlier' } }, { t: 'Q5_0: the fifth bit lives in a separate 32-bit mask', s: { type: 'Q5_0', el: 9 } }],
    init: function (s, ctx) { ctx.view.addEventListener('click', function (e) { var t = e.target.closest('[data-el]'); if (t) ctx.set({ el: +t.getAttribute('data-el') }); }); },
    render: function (s, ctx) {
      var T = QC.GGUF[s.type], n = T.n, el = Math.min(s.el, n - 1), x = ctx.memo('x' + s.dist + s.seed, function () { var r = QC.rng(s.seed), a = new Float64Array(256); for (var i = 0; i < 256; i++) a[i] = (s.dist === 'laplace' ? -Math.sign(r() - 0.5) * Math.log(1 - 2 * Math.abs(r() - 0.5)) / Math.SQRT2 : QC.randn(r)) * 0.02; if (s.dist === 'outlier') a[37] = 0.3; return a; });
      var xb = x.subarray(0, n), buf = QC.ggufQuantize(s.type, xb), dq = QC.ggufDequant(s.type, buf), loc = locate(s.type, el);
      var role = new Array(T.bytes), fieldOf = new Array(T.bytes), off = 0;
      T.fields.forEach(function (f) { for (var i = 0; i < f[1]; i++) { role[off + i] = f[2]; fieldOf[off + i] = f[0] + (f[1] > 1 ? '[' + (f[0] === 'd' || f[0] === 'dmin' || f[0] === 'm' ? '' : i) + ']' : ''); } off += f[1]; });
      var RC = { scale: 'f4', min: 'f6', scales: 'f5', quants: 'f1', high: 'f2', grid: 'f3' };
      var W = ctx.W(360, 1100), per = 16, cw = Math.min(46, (W - 70) / per), rowsN = Math.ceil(T.bytes / per), H1 = rowsN * 30 + 40, svg = K.text(0, 12, 'struct block_' + s.type.toLowerCase() + ' — ' + T.bytes + ' bytes for ' + n + ' weights = ' + K.f(T.bpw, 4) + ' bits per weight (offsets in hex)', 'k-tit');
      for (var b = 0; b < T.bytes; b++) {
        var X = 56 + (b % per) * cw, Y = 24 + Math.floor(b / per) * 30, hit = b === loc.byte || (loc.extra || []).some(function (q) { return q.byte === b; });
        if (b % per === 0) svg += K.text(48, Y + 18, b.toString(16).padStart(3, '0'), 'k-lab', 'end');
        svg += '<g><title>byte ' + b + ': ' + K.esc(fieldOf[b]) + ' (' + role[b] + ')</title>' + K.rect(X + 1, Y, cw - 2, 26, RC[role[b]], K.op(hit ? 0.95 : 0.25) + ' rx="3"') + K.text(X + cw / 2, Y + 17, buf[b].toString(16).toUpperCase().padStart(2, '0'), hit ? 'k-tit' : 'k-lab', 'middle') + '</g>';
      }
      var leg = T.fields.map(function (f) { return { t: f[0] + ' (' + f[1] + ' B)', c: RC[f[2]], box: 1 }; });
      svg += K.legend(leg, 56, H1 - 4);
      // plot original vs dequantized
      var H2 = 150, m = frame(W, H2, { l: 46, b: 22 }), am = Math.max(QC.absmax(xb), QC.absmax(dq.y)) * 1.1, xs = K.lin(0, n, m.l, W - m.r), ys = K.lin(-am, am, H2 - m.b, m.t), s2 = K.axes({ x: xs, y: ys, w: W, h: H2, m: m, xt: [], yf: function (v) { return K.f(v, 2); } });
      var bw = (W - m.l - m.r) / n;
      for (var i = 0; i < n; i++) { s2 += '<g data-el="' + i + '" class="k-hit">' + K.rect(xs(i), m.t, bw, H2 - m.b - m.t, i === el ? 'fac' : 'k-surf', K.op(i === el ? 0.15 : 0)) + K.circle(xs(i + 0.5), ys(xb[i]), Math.min(3, bw / 2), 'f1', K.op(0.7)) + K.line(xs(i + 0.15), ys(dq.y[i]), xs(i + 0.85), ys(dq.y[i]), 'ln sa') + '</g>'; }
      if (s.type === 'Q4_K' || s.type === 'Q6_K' || s.type === 'NVFP4') { var sub = s.type === 'Q4_K' ? 32 : 16; for (i = sub; i < n; i += sub) s2 += K.line(xs(i), m.t, xs(i), H2 - m.b, 'k-gr'); }
      s2 += K.text(m.l + 4, m.t + 8, 'dots: original FP32 · bars: dequantized · click a weight to find its bits' + (n > 32 ? ' · grid lines: sub-blocks' : ''), 'k-lab');
      var bits = loc.nib === 'all' ? 'all 8 bits' : (loc.nib === 'lo' ? 'low nibble (bits 0–3)' : 'high nibble (bits 4–7)');
      var where = 'byte ' + loc.byte + ' (0x' + loc.byte.toString(16) + '), ' + bits + (loc.extra ? ' + bit' + (loc.extra.length > 1 ? 's ' + loc.extra.map(function (q) { return q.bit; }).join(',') : ' ' + loc.extra[0].bit) + ' of byte ' + loc.extra[0].byte : '');
      return { html: K.svg(W, H1, svg) + K.svg(W, H2, s2), read: [['weight #' + el, K.f(xb[el], 5) + ' → ' + K.f(dq.y[el], 5)], ['code', String(dq.code[el])], ['stored in', where], ['dequant rule', T.deq], ['block SQNR', K.f(QC.sqnrDb(xb, dq.y), 2) + ' dB', 'acc']], note: 'These bytes are produced by a JavaScript port of llama.cpp’s reference quantizers and decoded exactly as <code>dequantize_row_' + s.type.toLowerCase() + '</code> in <code>ggml-quants.c</code> does. Notice the nibble order: element j and element j + n/2 share a byte, so the kernel can unpack 16 weights with one mask and one shift (Chapter 35).' };
    }
  });

  // ------------------------------------------------------------ ggufmix
  var TBPW = { Q2_K: 2.625, Q3_K: 3.4375, Q4_K: 4.5, Q5_K: 5.5, Q6_K: 6.5625, Q8_0: 8.5, Q4_0: 4.5 };
  var TCOL = { Q2_K: '--c5', Q3_K: '--c3', Q4_K: '--c1', Q5_K: '--c6', Q6_K: '--c2', Q8_0: '--c4', Q4_0: '--ink-3' };
  QL.lab('ggufmix', {
    title: 'What _S, _M and _L actually change: per-tensor type maps',
    wide: true,
    controls: [
      { k: 'ft', t: 'select', l: 'llama-quantize type', o: [['Q2_K', 'Q2_K'], ['Q3_K_S', 'Q3_K_S'], ['Q3_K_M', 'Q3_K_M'], ['Q3_K_L', 'Q3_K_L'], ['Q4_K_S', 'Q4_K_S'], ['Q4_K_M', 'Q4_K_M'], ['Q5_K_S', 'Q5_K_S'], ['Q5_K_M', 'Q5_K_M'], ['Q6_K', 'Q6_K'], ['Q8_0', 'Q8_0']], v: 'Q4_K_M' },
      { k: 'L', t: 'select', l: 'layers', o: [['32', '32 (8B)'], ['80', '80 (70B)']], v: '32' },
      { k: 'gqa', t: 'select', l: 'GQA ratio (heads ÷ KV heads)', o: [['1', '1 (MHA)'], ['4', '4'], ['8', '8']], v: '4' }
    ],
    tries: [{ t: 'Q4_K_M: Q6_K on attn_v and ffn_down in 1/8, 7/8 and every third layer', s: { ft: 'Q4_K_M' } }, { t: 'Q4_K_S: only the first few layers get Q5_K', s: { ft: 'Q4_K_S' } }, { t: 'Q3_K_M: the mix carries a lot of 4- and 5-bit tensors', s: { ft: 'Q3_K_M' } }],
    render: function (s, ctx) {
      var L = +s.L, mx = QC.ggufMix(s.ft, L, +s.gqa), cats = mx.cats, d = 4096, kv = d / +s.gqa, ff = 3.5 * d;
      var size = { attn_q: d * d, attn_k: d * kv, attn_v: d * kv, attn_output: d * d, ffn_gate: d * ff, ffn_up: d * ff, ffn_down: d * ff };
      var W = ctx.W(360, 1100), cw = (W - 120) / L, ch = 18, H = cats.length * ch + 60, svg = '', totB = 0, totP = 0, share = {};
      cats.forEach(function (c, ci) {
        svg += K.text(108, 30 + ci * ch + 12, c, 'k-lab', 'end');
        for (var i = 0; i < L; i++) { var t = mx.layers[i][c]; svg += '<rect x="' + K.r2(112 + i * cw) + '" y="' + (30 + ci * ch) + '" width="' + K.r2(Math.max(1, cw - 1)) + '" height="' + (ch - 2) + '" style="fill:color-mix(in oklab, var(' + TCOL[t] + ') 70%, var(--surface))"><title>layer ' + i + ' ' + c + ': ' + t + '</title></rect>'; totB += size[c] * TBPW[t]; totP += size[c]; share[t] = (share[t] || 0) + size[c]; }
      });
      svg += K.text(112, 20, 'layer 0 → ' + (L - 1), 'k-lab');
      var used = Object.keys(share); svg += K.legend(used.map(function (t) { return { t: t, c: 'f' + ({ Q2_K: 5, Q3_K: 3, Q4_K: 1, Q5_K: 6, Q6_K: 2, Q8_0: 4 }[t] || 1), box: 1 }; }), 112, H - 8);
      var avg = totB / totP;
      return { html: K.svg(W, H, svg), read: [['average bits (blocks only)', K.f(avg, 3), 'acc'], ['output.weight', mx.output], ['token_embd', mx.token_embd]].concat(used.map(function (t) { return [t + ' share of block params', K.f(share[t] / totP * 100, 1) + '%']; })), note: 'Reproduced from <code>llama_tensor_get_type_impl</code> in <code>src/llama-quant.cpp</code> for a dense, non-Falcon model without an imatrix. <code>use_more_bits(i, n)</code> is true for the first n/8 layers, the last n/8, and every third layer between — the layers measured to be most sensitive. The suffix is a <b>mix</b>, not a different block format (Chapter 36).' };
    }
  });

  // ------------------------------------------------------------ packing
  QL.lab('packing', {
    title: 'Packing eight INT4 values into one int32',
    controls: [{ k: 'vals', t: 'text', l: 'eight 4-bit codes (0–15)', v: '3, 15, 0, 8, 12, 1, 7, 10' }, { k: 'order', t: 'seg', l: 'pack order', o: [['gptq', 'GPTQ (sequential)'], ['awq', 'AWQ (interleaved)']], v: 'gptq' }],
    tries: [{ t: 'AWQ order [0,2,4,6,1,3,5,7]: unpacking yields pairs ready for FP16 conversion', s: { order: 'awq' } }],
    render: function (s, ctx) {
      var v = String(s.vals).split(/[ ,;]+/).map(function (x) { return Math.max(0, Math.min(15, parseInt(x, 10) || 0)); }).slice(0, 8); while (v.length < 8) v.push(0);
      var ord = s.order === 'awq' ? [0, 2, 4, 6, 1, 3, 5, 7] : [0, 1, 2, 3, 4, 5, 6, 7], word = 0, i;
      for (i = 0; i < 8; i++) word = (word | (v[ord[i]] << (4 * i))) >>> 0;
      var W = ctx.W(340, 860), cw = (W - 40) / 32, svg = K.text(20, 14, 'bit 31 … bit 0 of the packed int32', 'k-lab');
      for (var b = 31; b >= 0; b--) { var X = 20 + (31 - b) * cw, nib = b >> 2, bit = (word >>> b) & 1; svg += K.rect(X + 0.5, 24, cw - 1, 24, ['f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'f1', 'f2'][nib], K.op(bit ? 0.85 : 0.2)) + K.text(X + cw / 2, 40, String(bit), 'k-lab', 'middle'); if (b % 4 === 3) svg += K.text(X + 2 * cw, 64, 'w' + ord[nib] + '=' + v[ord[nib]], 'k-lab', 'middle'); }
      return { html: K.svg(W, 76, svg), read: [['packed (hex)', '0x' + word.toString(16).toUpperCase().padStart(8, '0')], ['packed (unsigned)', String(word)], ['unpack weight w_k', s.order === 'awq' ? '(word >> 4·pos(k)) & 0xF, pos = [0,4,1,5,2,6,3,7][k]' : '(word >> 4k) & 0xF']], note: 'GPTQ packs eight consecutive rows of the input dimension into <code>qweight[K/8, N]</code>; AWQ packs eight output columns into <code>qweight[K, N/8]</code> and interleaves them so that a single shift-and-mask produces values already in the order the fast INT4→FP16 conversion trick expects. Same bits, different layout — loaders must know which (Chapter 37).' };
    }
  });

  // ------------------------------------------------------------ unpack
  QL.lab('unpack', {
    title: 'From nibbles to FP16 in three instructions',
    wide: true,
    controls: [
      { k: 'vals', t: 'text', l: 'eight 4-bit codes, by output column', v: '3, 15, 0, 8, 12, 1, 7, 10' },
      { k: 'order', t: 'seg', l: 'pack order', o: [['awq', 'AWQ (interleaved)'], ['seq', 'sequential']], v: 'awq' },
      { k: 'step', t: 'seg', l: 'shift i (pair i)', o: [['0', '0'], ['1', '1'], ['2', '2'], ['3', '3']], v: '0' },
      { k: 'z', t: 'range', l: 'zero-point z', min: 0, max: 15, v: 8 },
      { k: 's', t: 'range', l: 'scale s', min: 0.001, max: 0.05, step: 0.001, v: 0.012 }
    ],
    tries: [{ t: 'Step through i = 0…3: each shift yields two consecutive columns', s: { order: 'awq', step: '1' } }, { t: 'Sequential packing: the same trick yields columns 1 and 5 — a permute is needed', s: { order: 'seq', step: '1' } }],
    render: function (s, ctx) {
      var v = String(s.vals).split(/[ ,;]+/).map(function (x) { return Math.max(0, Math.min(15, parseInt(x, 10) || 0)); }).slice(0, 8); while (v.length < 8) v.push(0);
      var pos = s.order === 'awq' ? [0, 4, 1, 5, 2, 6, 3, 7] : [0, 1, 2, 3, 4, 5, 6, 7], colAt = [], word = 0, i = +s.step, j;
      for (j = 0; j < 8; j++) { word = (word | (v[j] << (4 * pos[j]))) >>> 0; colAt[pos[j]] = j; }
      var sh = word >>> (4 * i), masked = (sh & 0x000F000F) >>> 0, magic = (masked | 0x64006400) >>> 0, lo = magic & 0xFFFF, hi = magic >>> 16;
      var cLo = colAt[i], cHi = colAt[i + 4], hLo = QC.fromHalf(lo), hHi = QC.fromHalf(hi), z = +s.z, sc = +s.s;
      var W = ctx.W(360, 1000), lm = 150, cw = (W - lm - 10) / 32, rowH = 42, svg = '', COLS = ['f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'fac', 'fi'];
      function row(r, val, label, owner, keep, note) {
        var Y = 16 + r * rowH; svg += K.text(lm - 10, Y + 17, label, 'k-txt', 'end');
        for (var b = 31; b >= 0; b--) {
          var X = lm + (31 - b) * cw, bit = (val >>> b) & 1, nib = b >> 2, own = owner ? owner(b) : null, on = keep ? keep(b) : true;
          svg += K.rect(X + 0.5, Y, cw - 1, 24, own == null ? 'k-ink4' : COLS[own], K.op(on ? (bit ? 0.85 : 0.22) : 0.06)) + K.text(X + cw / 2, Y + 16, String(bit), on ? 'k-lab' : 'k-lab', 'middle', on ? '' : ' fill-opacity="0.35"');
          if (b % 16 === 0 && b) svg += K.line(X, Y - 3, X, Y + 27, 'ln si3');
        }
        if (note) svg += K.text(W - 6, Y - 4, note, 'k-lab', 'end');
      }
      var own0 = function (b) { return colAt[b >> 2]; };
      row(0, word, 'packed int32', own0, null, '0x' + word.toString(16).toUpperCase().padStart(8, '0'));
      row(1, sh, 'word >> ' + (4 * i), function (b) { return b + 4 * i < 32 ? colAt[(b + 4 * i) >> 2] : null; }, null, 'SHF / SHR');
      row(2, masked, '& 0x000F000F', function (b) { return b + 4 * i < 32 ? colAt[(b + 4 * i) >> 2] : null; }, function (b) { return (b < 4) || (b >= 16 && b < 20); }, 'one LOP3 does the AND …');
      row(3, magic, '| 0x64006400', function (b) { return (b < 4) ? cLo : (b >= 16 && b < 20) ? cHi : null; }, null, '… and the OR');
      var Y5 = 16 + 4 * rowH + 4;
      svg += K.text(lm - 10, Y5 + 14, 'as FP16 × 2', 'k-txt', 'end') + K.text(lm + 8 * cw, Y5 + 14, 'high half = ' + K.f(hHi, 0) + ' = 1024 + ' + (hHi - 1024) + '  → column ' + cHi, 'k-tit', 'middle') + K.text(lm + 24 * cw, Y5 + 14, 'low half = ' + K.f(hLo, 0) + ' = 1024 + ' + (hLo - 1024) + '  → column ' + cLo, 'k-tit', 'middle');
      var wHi = (hHi - 1024 - z) * sc, wLo = (hLo - 1024 - z) * sc, Y6 = Y5 + 30;
      svg += K.text(lm - 10, Y6 + 14, 'HFMA2', 'k-txt', 'end') + K.text(lm + 8 * cw, Y6 + 14, K.f(hHi, 0) + '·s − (1024 + z)·s = ' + K.f(wHi, 4), 'k-lab', 'middle') + K.text(lm + 24 * cw, Y6 + 14, K.f(hLo, 0) + '·s − (1024 + z)·s = ' + K.f(wLo, 4), 'k-lab', 'middle');
      var consecutive = cHi === cLo + 1;
      return { html: K.svg(W, Y6 + 26, svg), read: [['pair ' + i + ' columns', '(' + cLo + ', ' + cHi + ')', consecutive ? 'good' : 'bad'], ['dequantized', K.f(wLo, 4) + ', ' + K.f(wHi, 4)], ['instructions per 2 weights', i ? 'shift + LOP3 + HFMA2' : 'LOP3 + HFMA2'], ['naive path', '5 ops per weight']], note: 'OR-ing a 4-bit code into the low mantissa bits of 0x6400 (FP16 1024.0) produces the FP16 number 1024 + q exactly, because FP16 spacing between 1024 and 2048 is 1. A single LOP3 does the AND and the OR on both 16-bit halves at once, and one HFMA2 with the precomputed constant −(1024 + z)·s finishes the dequantization. With AWQ’s interleaved order each shift yields two <b>consecutive</b> columns, the layout an FP16x2 MMA fragment wants; with sequential order the pair is (i, i + 4) and needs a byte permute (Chapter 41).' };
    }
  });

  // --------------------------------------------------------- toolchain
  var TC_KIND ={ relu: 'post-ReLU conv input', silu: 'post-SiLU input', ln: 'LayerNorm output, 4 outlier channels' };
  QL.lab('toolchain', {
    title: 'One layer, fifteen toolchains',
    wide: true,
    seed: true,
    controls: [
      { k: 'tc', t: 'select', l: 'toolchain and mode', o: QC.TOOLCHAINS.map(function (t) { return [t.id, t.n]; }), v: 'trt' },
      { k: 'kind', t: 'seg', l: 'layer input', o: [['relu', 'post-ReLU'], ['silu', 'post-SiLU'], ['ln', 'LayerNorm + outliers']], v: 'relu' }
    ],
    presets: [{ n: 'TensorRT INT8 on a ReLU output', s: { tc: 'trt', kind: 'relu' } }, { n: 'LiteRT full-integer on the same tensor', s: { tc: 'litert', kind: 'relu' } }, { n: 'QNN A16W8 on LayerNorm outliers', s: { tc: 'qnn16', kind: 'ln' } }, { n: 'ONNX Runtime defaults', s: { tc: 'ort', kind: 'silu' } }],
    tries: [{ t: 'Signed symmetric INT8 on a ReLU output: half the codes can never be used', s: { tc: 'trt', kind: 'relu' } }, { t: 'OpenVINO’s performance preset goes unsigned for ReLU…', s: { tc: 'ovperf', kind: 'relu' } }, { t: '…but not for SiLU, whose minimum is −0.28', s: { tc: 'ovperf', kind: 'silu' } }, { t: 'ORT’s per_channel=False default on BN-folded weights', s: { tc: 'ort', kind: 'relu' } }, { t: 'Outlier channels: every 8-bit scheme ties; only 16-bit activations escape', s: { tc: 'qnn16', kind: 'ln' } }],
    init: function (s, ctx) { ctx.view.addEventListener('click', function (e) { var t = e.target.closest('[data-tc]'); if (t) ctx.set({ tc: t.getAttribute('data-tc') }); }); },
    render: function (s, ctx) {
      var all = ctx.memo(s.kind + s.seed, function () { var L = QC.tcLayer(s.kind, s.seed); return QC.TOOLCHAINS.map(function (t) { return QC.toolchainEval(s.kind, t.id, s.seed, L); }); });
      var cur = all.filter(function (e) { return e.tc.id === s.tc; })[0], g = cur.grid, X = cur.layer.X, W = ctx.W(300, 1100), narrow = W < 640, nm = function (tc) { return narrow ? tc.s : tc.n; };
      // Panel 1 — the grid laid over the tensor, on a shared value axis
      var mm = QC.minmax(X), vlo = mm[0], vhi = mm[1], glo = g ? g.s * (g.qmin - g.z) : -QC.absmax(X), ghi = g ? g.s * (g.qmax - g.z) : QC.absmax(X);
      if (cur.tc.a[1] === 'fp16') { glo = vlo; ghi = vhi; }
      var lo = Math.min(vlo, glo), hi = Math.max(vhi, ghi), H1 = 190, m = frame(W, H1, { l: 46, b: 64 }), x = K.lin(lo, hi, m.l, W - m.r);
      var nb = 120, h = QC.histogram(X, nb, lo, hi), hm = Math.log10(1 + Math.max.apply(null, h)), y = K.lin(0, hm, H1 - m.b, m.t + 14), bw = (W - m.l - m.r) / nb;
      var svg = K.text(m.l, 11, narrow ? 'the grid ' + cur.tc.s + ' lays over the tensor' : 'the grid ' + cur.tc.n + ' lays over this tensor (histogram on a log count scale)', 'k-tit');
      svg += K.line(m.l, H1 - m.b, W - m.r, H1 - m.b, 'k-ax');
      for (var i = 0; i < nb; i++) if (h[i]) svg += K.rect(m.l + i * bw + 0.5, y(Math.log10(1 + h[i])), bw - 1, H1 - m.b - y(Math.log10(1 + h[i])), 'f1', K.op(0.7));
      var by = H1 - m.b + 10, bh = 18, usedLo = 0, usedHi = 0;
      if (g && g.qmax - g.qmin <= 255) {
        var seen = {}; for (i = 0; i < X.length; i++) seen[Math.round(cur.xh[i] / g.s) + g.z] = 1;
        for (var q = g.qmin; q <= g.qmax; q++) { var v = g.s * (q - g.z), on = !!seen[q]; if (on) usedHi++; svg += K.line(x(v), by, x(v), by + bh, on ? 'ln sa' : 'ln si3', on ? '' : K.sop(0.45)); }
        svg += K.text(m.l, by + bh + 14, narrow ? 'one tick per code: coloured = used' : 'each tick is one of the ' + (g.qmax - g.qmin + 1) + ' codes: coloured if the tensor uses it, grey if it never can', 'k-lab');
      } else if (g) {
        svg += K.rect(x(glo), by, x(ghi) - x(glo), bh, 'f2', K.op(0.5)) + K.rect(x(vlo), by, x(vhi) - x(vlo), bh, 'f2', K.op(0.5));
        svg += K.text(m.l, by + bh + 14, (g.qmax - g.qmin + 1).toLocaleString('en') + (narrow ? ' codes' : ' codes: too dense to draw — the darker band is the part the tensor occupies'), 'k-lab');
      } else if (cur.tc.a[1] === 'fp8') {
        var vals = QC.formatValues('e4m3'), sf = cur.layer && QC.absmax(X) / 448;
        vals.forEach(function (fv) { var v = fv * sf; if (v >= lo && v <= hi) svg += K.line(x(v), by, x(v), by + bh, 'ln sa', K.sop(0.7)); });
        svg += K.text(m.l, by + bh + 14, narrow ? 'E4M3 levels, one scale' : 'E4M3: the same 3 mantissa bits at every magnitude — levels crowd toward zero, one scale for the tensor', 'k-lab');
      } else {
        svg += K.rect(x(vlo), by, x(vhi) - x(vlo), bh, 'f5', K.op(0.35)) + K.text(m.l, by + bh + 14, 'FP16 activations: no activation quantization at all — 10 mantissa bits', 'k-lab');
      }
      if (g && g.qmin < 0 && vlo >= 0) svg += K.rect(x(glo), m.t + 14, x(0) - x(glo), H1 - m.b - m.t - 14, 'fb', K.op(0.07)) + K.text((x(glo) + x(0)) / 2, m.t + 30, narrow ? 'unused' : 'codes for negative values — this tensor has none', 'k-lab', 'middle');
      else if (g && g.qmin < 0 && vlo > glo * 0.5) svg += K.rect(x(glo), m.t + 14, x(vlo) - x(glo), H1 - m.b - m.t - 14, 'fb', K.op(0.07)) + K.text((x(glo) + x(vlo)) / 2, m.t + 30, 'unused negative codes', 'k-lab', 'middle');
      K.ticks(lo, hi, 6).forEach(function (v) { svg += K.text(x(v), H1 - 4, K.f(v, 2), 'k-lab', 'middle'); });
      // Panel 2 — all toolchains ranked
      var rows = all.slice().sort(function (a, b) { return b.out - a.out; }), lm = narrow ? Math.min(118, W * 0.4) : Math.min(270, W * 0.42), yEnd = 20 + rows.length * 19, H2 = yEnd + 44, x2 = K.lin(0, 92, lm, W - 40), s2 = K.text(narrow ? 4 : lm, 11, narrow ? 'output SQNR (bar), activation SQNR (dot)' : 'median per-channel output SQNR of the layer (bar) and activation SQNR alone (dot) — click a row', 'k-tit');
      (narrow ? [0, 40, 80] : [0, 20, 40, 60, 80]).forEach(function (v) { s2 += K.line(x2(v), 18, x2(v), yEnd, 'k-gr') + K.text(x2(v), yEnd + 13, v + ' dB', 'k-lab', 'middle'); });
      rows.forEach(function (e, k) {
        var Y = 20 + k * 19, sel = e.tc.id === s.tc, fam = e.tc.a[0] === 16 ? 'f5' : e.tc.a[1] === 'fp8' ? 'f6' : 'f1', xo = x2(Math.min(92, e.out)), xa = x2(Math.min(92, e.act));
        s2 += '<g data-tc="' + e.tc.id + '" class="k-hit">' + K.rect(0, Y - 1, W, 18, 'fac', K.op(sel ? 0.12 : 0)) + K.text(lm - 8, Y + 12, nm(e.tc), sel ? 'k-tit' : 'k-txt', 'end') + K.rect(lm, Y + 2, xo - lm, 12, fam, K.op(sel ? 0.95 : 0.55)) + K.circle(xa, Y + 8, 3.5, 'fi') + K.text(Math.max(xo, xa) + 7, Y + 12, K.f(e.out, 1), 'k-lab') + '</g>';
      });
      s2 += K.legend([{ t: narrow ? 'INT8' : '8-bit integer activations', c: 'f1', box: 1 }, { t: 'FP8', c: 'f6', box: 1 }, { t: narrow ? '16-bit' : '16-bit or FP16 activations', c: 'f5', box: 1 }], narrow ? 4 : lm, H2 - 6);
      var best8 = Math.max.apply(null, all.filter(function (e) { return e.tc.a[0] === 8 && e.tc.a[1] !== 'fp8'; }).map(function (e) { return e.out; }));
      var AL = { sym: 'A' + cur.tc.a[0] + ' signed sym', usym: 'A8 sym' + (g && g.qmin === 0 ? ' (unsigned)' : ' (signed)'), asym: 'A' + cur.tc.a[0] + ' asym', po2: 'A8 pow-2', fp16: 'A FP16', fp8: 'A FP8' }[cur.tc.a[1]];
      var WL = { channel: 'W' + cur.tc.w[0] + '/ch', tensor: 'W8/tensor', po2: 'W8 pow-2', fp16: 'W FP16', fp8: 'W FP8' }[cur.tc.w[1]];
      var gridTxt = g ? g.qmin + '…' + g.qmax : cur.tc.a[1] === 'fp8' ? 'E4M3' : 'FP16';
      return { html: K.svg(W, H1, svg) + K.svg(W, H2, s2), read: [[g ? 'activation codes, z = ' + g.z : 'activations', gridTxt], ['codes the tensor uses', cur.used == null ? '—' : cur.used.toLocaleString('en') + ' of ' + (g.qmax - g.qmin + 1).toLocaleString('en'), cur.used != null && cur.used < 0.55 * (g.qmax - g.qmin + 1) && g.qmax - g.qmin < 256 ? 'bad' : ''], ['activation SQNR', K.f(cur.act, 1) + ' dB'], ['layer output SQNR', K.f(cur.out, 1) + ' dB', 'acc'], ['vs best 8-bit integer', (cur.out - best8 >= 0 ? '+' : '') + K.f(cur.out - best8, 1) + ' dB', cur.out - best8 < -2 ? 'bad' : '']], note: '<b>' + K.esc(cur.tc.n) + '</b> — ' + AL + ' · ' + WL + ': ' + K.esc(cur.tc.why) + '. Every toolchain here runs the same layer — ' + TC_KIND[s.kind] + ', BN-folded weights whose channel ranges span about 100× — with min–max ranges taken from the batch itself, so the differences come only from the scheme each toolchain enforces (Chapter 39).' };
    }
  });

  // ---------------------------------------------------------- servefit
  var SF_COL = { bf16: 's5', fp8: 's1', int8: 's4', w4a16: 's2', nvfp4: 's6' }, SF_FILL = { bf16: 'f5', fp8: 'f1', int8: 'f4', w4a16: 'f2', nvfp4: 'f6' };
  QL.lab('servefit', {
    title: 'What fits, and how fast does it serve?',
    wide: true,
    controls: [
      { k: 'model', t: 'select', l: 'model (dense)', o: ['llama31-8b', 'qwen3-8b', 'qwen3-32b', 'llama31-70b', 'llama31-405b'].map(function (k) { return [k, QC.MODELS[k].name]; }), v: 'llama31-70b' },
      { k: 'hw', t: 'select', l: 'GPU', o: ['rtx4090', 'l4', 'a100', 'h100', 'h200', 'b200'].map(function (k) { return [k, QC.HW[k].name + ' (' + QC.HW[k].mem + ' GB)']; }), v: 'h100' },
      { k: 'n', t: 'seg', l: 'GPUs (tensor parallel)', o: [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8']], v: '1' },
      { k: 'kv', t: 'seg', l: 'KV cache', o: [['16', 'BF16'], ['8', 'FP8 / INT8'], ['4', '4-bit']], v: '16' },
      { k: 'ctx', t: 'seg', l: 'tokens per sequence', o: [['1024', '1K'], ['4096', '4K'], ['16384', '16K'], ['65536', '64K']], v: '4096' },
      { k: 'f', t: 'seg', l: 'read out', o: [['bf16', 'BF16'], ['fp8', 'FP8'], ['int8', 'INT8'], ['w4a16', 'W4A16'], ['nvfp4', 'NVFP4']], v: 'w4a16' }
    ],
    presets: [{ n: '70B on one H100', s: { model: 'llama31-70b', hw: 'h100', n: '1' } }, { n: '70B on one B200', s: { model: 'llama31-70b', hw: 'b200', n: '1', f: 'nvfp4' } }, { n: '8B on an RTX 4090', s: { model: 'llama31-8b', hw: 'rtx4090', n: '1' } }, { n: '405B on 8× H100', s: { model: 'llama31-405b', hw: 'h100', n: '8', f: 'fp8' } }],
    tries: [{ t: 'One H100, 70B: only W4A16 leaves room for a KV cache', s: { model: 'llama31-70b', hw: 'h100', n: '1', kv: '16' } }, { t: 'Now make the KV cache FP8: twice the sequences', s: { model: 'llama31-70b', hw: 'h100', n: '1', kv: '8' } }, { t: 'B200: NVFP4 keeps W4A16’s capacity and adds FP4 math', s: { model: 'llama31-70b', hw: 'b200', n: '1', kv: '8', f: 'nvfp4' } }, { t: 'Long context: at 64K tokens the KV cache, not the weights, sets the batch', s: { model: 'llama31-8b', hw: 'h100', ctx: '65536', kv: '16' } }],
    render: function (s, ctx) {
      var keys = ['bf16', 'fp8', 'int8', 'w4a16', 'nvfp4'], n = +s.n, plans = {};
      keys.forEach(function (k) { plans[k] = QC.servePlan(s.model, s.hw, k, +s.kv, +s.ctx, n); });
      var W = ctx.W(340, 1100), H = 290, m = frame(W, H, { l: 56, r: 18, t: 40 }), x = K.log(1, 256, m.l, W - m.r, 2), ymax = 1;
      keys.forEach(function (k) { var p = plans[k]; if (p.fits && p.seqs) ymax = Math.max(ymax, p.agg); });
      var y = K.log(Math.max(1, ymax / 2000), ymax * 1.6, H - m.b, m.t, 10), svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xf: function (v) { return String(v); }, yf: function (v) { return v >= 1000 ? K.f(v / 1000, 1) + 'k' : String(Math.round(v)); }, xl: 'concurrent sequences', yl: 'decode tokens/s, all sequences' });
      var leg = [];
      keys.forEach(function (k) {
        var p = plans[k], nm = QC.SERVE_FMT[k].n;
        if (!p.fits || !p.seqs) { leg.push({ t: nm + (p.native === false ? ': no kernel' : p.fits ? ': no room for KV' : ': does not fit'), c: SF_COL[k], dash: 1 }); return; }
        var pts = []; for (var e = 0; e <= Math.log2(p.seqs) + 1e-9; e += 0.125) { var B = Math.min(p.seqs, Math.pow(2, e)); pts.push([x(B), y(B / p.step(B))]); }
        pts.push([x(p.seqs), y(p.agg)]);
        svg += K.path(pts, 'ln ' + SF_COL[k] + (k === s.f ? ' bold' : '')) + K.circle(x(p.seqs), y(p.agg), k === s.f ? 5 : 3.5, SF_FILL[k]);
        if (k === s.f) svg += K.text(x(p.seqs) + (p.seqs > 128 ? -8 : 8), y(p.agg) + 14, (p.seqs >= 256 ? 'scheduler cap: ' : 'KV full: ') + p.seqs + ' sequences', 'k-lab', p.seqs > 128 ? 'end' : 'start');
        leg.push({ t: nm, c: SF_COL[k] });
      });
      svg += K.legend(leg, m.l, 14);
      // memory bars
      var Hb = keys.length * 22 + 40, usable = QC.HW[s.hw].mem * n, lm = 96, xb = K.lin(0, usable, lm, W - 20), sb = K.text(lm, 12, 'memory of ' + n + ' × ' + QC.HW[s.hw].name + ' (' + usable + ' GB): weights, KV budget, reserve', 'k-tit');
      keys.forEach(function (k, i) {
        var p = plans[k], Y = 22 + i * 22, sel = k === s.f;
        sb += K.text(lm - 8, Y + 12, QC.SERVE_FMT[k].n, sel ? 'k-tit' : 'k-txt', 'end');
        if (p.native === false) { sb += K.text(lm, Y + 12, 'no native kernel on this GPU', 'k-lab'); return; }
        var ww = Math.min(p.w, usable * 1.0);
        sb += K.rect(lm, Y + 2, xb(ww) - lm, 14, 'f2', K.op(sel ? 0.9 : 0.5));
        if (p.fits) sb += K.rect(xb(p.w), Y + 2, xb(p.w + p.kv) - xb(p.w), 14, 'f3', K.op(sel ? 0.55 : 0.3)) + K.rect(xb(p.w + p.kv), Y + 2, xb(usable) - xb(p.w + p.kv), 14, 'k-ink4', K.op(0.15));
        else sb += K.text(xb(ww) - 4, Y + 12, K.f(p.w, 0) + ' GB > ' + K.f(usable * 0.86, 0) + ' GB usable', 'k-lab', 'end');
      });
      sb += K.line(xb(usable * 0.86), 18, xb(usable * 0.86), Hb - 16, 'ln sb dash') + K.legend([{ t: 'weights', c: 'f2', box: 1 }, { t: 'KV budget', c: 'f3', box: 1 }, { t: 'reserve + headroom', c: 'k-ink4', box: 1 }, { t: 'usable limit (86%)', c: 'sb', dash: 1 }], lm, Hb - 4);
      var p = plans[s.f], read;
      if (p.native === false) read = [['format', QC.SERVE_FMT[s.f].n], ['status', 'no native kernel on ' + QC.HW[s.hw].name, 'bad']];
      else if (!p.fits) read = [['weights', K.f(p.w, 1) + ' GB'], ['status', 'does not fit — ' + K.f(-p.kv, 1) + ' GB short', 'bad']];
      else read = [['weights', K.f(p.w, 1) + ' GB'], ['KV budget', K.f(p.kv, 1) + ' GB'], ['KV per sequence', K.f(p.kvTok * s.ctx / 1e9, 2) + ' GB'], ['max sequences', String(p.seqs), p.seqs ? '' : 'bad'], ['tok/s at batch 1', K.f(p.b1, 1)], ['tok/s at max batch', p.seqs ? K.f(p.agg, 0) : '—', 'acc']];
      if (p.note && p.fits) read.push(['note', p.note]);
      return { html: K.svg(W, H, svg) + K.svg(W, Hb, sb), read: read, note: 'A roofline upper bound for decode, not a benchmark: every step reads all weights once plus each sequence’s KV cache, and compute runs at the format’s tensor-core peak (W4A16 at 85% of BF16, the mixed-input penalty). Embeddings and lm_head stay BF16; 90% of memory is usable, minus 4% for activations and CUDA graphs; tensor parallelism is treated as free. Quantization buys batch-1 speed through fewer bytes, and aggregate throughput mostly through room for more sequences (Chapter 40).' };
    }
  });

  // ------------------------------------------------------------ w4a16
  QL.lab('w4a16', {
    title: 'When does W4A16 stop helping? The batch-size crossover',
    controls: [
      { k: 'hw', t: 'select', l: 'hardware', o: ['a100', 'h100', 'h200', 'b200', 'rtx4090', 'l4'].map(function (k) { return [k, QC.HW[k].name]; }), v: 'h100' },
      { k: 'dim', t: 'seg', l: 'layer K = N', o: [['4096', '4096'], ['8192', '8192']], v: '8192' },
      { k: 'eta', t: 'range', l: 'mixed-input kernel efficiency when compute-bound', min: 0.5, max: 1, step: 0.01, v: 0.85 }
    ],
    tries: [{ t: 'H100: W4A16 is ~3.5× at batch 1 and ~1× past the ridge', s: { hw: 'h100' } }, { t: 'A worse dequant kernel (η = 0.6) makes W4A16 slower than BF16 at large batch', s: { eta: 0.6 } }],
    render: function (s, ctx) {
      var h = QC.HW[s.hw], D = +s.dim, schemes = [['W4A16', 4, 2, h.peak.bf16, s.eta, 's2'], ['W8A16', 8, 2, h.peak.bf16, s.eta, 's4'], ['W8A8 (' + (h.peak.fp8 ? 'FP8' : 'INT8') + ')', 8, 1, h.peak.fp8 || h.peak.int8, 1, 's1'], ['W4A4 (' + (h.peak.fp4 ? 'NVFP4' : 'INT4') + ')', 4, 0.5, h.peak.fp4 || h.peak.int4 || null, 1, 's6']];
      var Ms = []; for (var e = 0; e <= 13; e += 0.25) Ms.push(Math.pow(2, e));
      var W = ctx.W(340, 900), H = 260, m = frame(W, H, { l: 46 }), x = K.log(1, 8192, m.l, W - m.r, 2), y = K.log(0.4, 8, H - m.b, m.t, 2), svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xf: function (v) { return String(v); }, yf: function (v) { return v + '×'; }, xl: 'tokens in the batch M', yl: 'speed-up over BF16' });
      svg += K.line(m.l, y(1), W - m.r, y(1), 'ln si3 dash');
      var read = [], leg = [];
      schemes.forEach(function (sc) {
        if (!sc[3]) return;
        var pts = Ms.map(function (M) { var b = QC.gemmTime(M, D, D, 16, 2, h.peak.bf16, h.bw, 1).t, t = QC.gemmTime(M, D, D, sc[1], sc[2], sc[3], h.bw, sc[4]).t; return [M, b / t]; });
        svg += K.path(pts.map(function (p) { return [x(p[0]), y(Math.max(0.4, Math.min(8, p[1])))]; }), 'ln ' + sc[5]); leg.push({ t: sc[0], c: sc[5] });
        var cross = pts.filter(function (p) { return p[1] < 1.1; })[0];
        read.push([sc[0] + ' at M = 1', K.f(pts[0][1], 2) + '×']); read.push([sc[0] + ' falls under 1.1× at', cross ? 'M ≈ ' + Math.round(cross[0]) : 'never (≤ 8192)', cross ? '' : 'good']);
      });
      svg += K.legend(leg, m.l + 8, m.t + 10);
      return { html: K.svg(W, H, svg), read: read.slice(0, 6), note: 'Weight-only formats speed up the <b>memory</b> term: at batch 1 the gain approaches 16/b. As M grows the GEMM becomes compute-bound and still runs on BF16 tensor cores — now with dequantization in the inner loop — so the gain decays to η. Only formats that change the math (W8A8, W4A4) keep a speed-up at large batch (Chapter 41).' };
    }
  });

  // ------------------------------------------------------------ bisect
  QL.lab('bisect', {
    title: 'Bisection debugging: find the layer that breaks the model',
    seed: true,
    controls: [
      { k: 'fault', t: 'seg', l: 'what is wrong', o: [['bug', 'one layer has a bug'], ['sens', 'one layer is sensitive'], ['drift', 'error accumulates']], v: 'bug' },
      { k: 'thr', t: 'range', l: 'acceptable end-to-end SQNR (dB)', min: 10, max: 40, v: 25 },
      { k: 'go', t: 'button', l: 'bisect', o: [['step', 'probe ▸'], ['restart', 'restart']] }
    ],
    tries: [{ t: 'A single broken layer: 5 probes find it among 32', s: { fault: 'bug' } }, { t: 'Gradual drift: bisection points at the layer where the budget runs out', s: { fault: 'drift' } }],
    init: function (s, ctx) { ctx.bs = { lo: 0, hi: 32, probes: [] }; },
    act: function (a, s, ctx) {
      if (a === 'restart') { ctx.bs = { lo: 0, hi: 32, probes: [] }; return; }
      var b = ctx.bs; if (b.hi - b.lo <= 1) return;
      var mid = Math.floor((b.lo + b.hi) / 2), v = ctx.e2e(mid); b.probes.push([mid, v]);
      if (v >= s.thr) b.lo = mid; else b.hi = mid;
    },
    reset: function (s, ctx) { ctx.bs = { lo: 0, hi: 32, probes: [] }; },
    render: function (s, ctx) {
      var L = 32, r = QC.rng(s.seed * 11 + (s.fault === 'bug' ? 1 : s.fault === 'sens' ? 2 : 3)), bad = 5 + Math.floor(r() * 22), per = [];
      for (var i = 0; i < L; i++) per.push(s.fault === 'drift' ? 38 + 4 * r() : 44 + 6 * r());
      if (s.fault === 'bug') per[bad] = 4; if (s.fault === 'sens') per[bad] = 21;
      ctx.e2e = function (k) { var inv = 0; for (var j = 0; j < k; j++) inv += Math.pow(10, -per[j] / 10); return k ? -10 * Math.log10(inv) : 99; };
      if (!ctx.bs || ctx.bs.key !== s.fault + s.seed + s.thr) ctx.bs = { lo: 0, hi: 32, probes: [], key: s.fault + s.seed + s.thr };
      var W = ctx.W(340, 900), H = 230, m = frame(W, H, { l: 44 }), x = K.lin(0, L, m.l, W - m.r), y = K.lin(0, 60, H - m.b, m.t), bw = (W - m.l - m.r) / L, svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xt: [0, 8, 16, 24, 32], xl: 'layers quantized (prefix length)', yl: 'SQNR (dB)' });
      per.forEach(function (v, k) { svg += K.rect(x(k) + 1, y(v), bw - 2, H - m.b - y(v), 'k-ink4', K.op(0.35)); });
      var curve = []; for (i = 1; i <= L; i++) curve.push([x(i), y(Math.min(60, ctx.e2e(i)))]); svg += K.path(curve, 'ln sa');
      svg += K.line(m.l, y(s.thr), W - m.r, y(s.thr), 'ln sb dash') + K.rect(x(ctx.bs.lo), m.t, x(ctx.bs.hi) - x(ctx.bs.lo), H - m.b - m.t, 'fac', K.op(0.08));
      ctx.bs.probes.forEach(function (p, k) { svg += K.circle(x(p[0]), y(Math.min(60, p[1])), 5, p[1] >= s.thr ? 'fg' : 'fb') + K.text(x(p[0]), y(Math.min(60, p[1])) - 8, String(k + 1), 'k-lab', 'middle'); });
      svg += K.legend([{ t: 'per-layer SQNR alone', c: 'k-ink4', box: 1 }, { t: 'end-to-end with prefix quantized', c: 'sa' }], m.l + 8, m.t + 10);
      var done = ctx.bs.hi - ctx.bs.lo <= 1;
      return { html: K.svg(W, H, svg), read: [['probes so far', String(ctx.bs.probes.length)], ['search window', 'layers ' + ctx.bs.lo + '…' + ctx.bs.hi], ['culprit', done ? 'layer ' + ctx.bs.lo + (s.fault !== 'drift' ? (ctx.bs.lo === bad ? ' ✓' : '') : '') : '—', done ? 'good' : '']], note: 'Quantize a prefix of the network, keep the rest in float, and measure the output. If the prefix passes, the problem is later; if it fails, earlier. log₂(32) = 5 probes isolate one layer. With gradual drift there is no single bad layer — bisection then finds where the cumulative error budget runs out, and the fix is mixed precision rather than a bug hunt (Chapter 47).' };
    }
  });

  // ------------------------------------------------------------- klppl
  QL.lab('klppl', {
    title: 'Perplexity hides damage that KL-divergence shows',
    seed: true,
    controls: [{ k: 'sigma', t: 'range', l: 'quantization noise on logits σ', min: 0, max: 2, step: 0.02, v: 0.5 }, { k: 'V', t: 'select', l: 'vocabulary slice', o: [['64', '64'], ['256', '256']], v: '256' }],
    tries: [{ t: 'σ = 0.3: perplexity moves < 2%, top-1 already flips on ~10% of tokens', s: { sigma: 0.3 } }, { t: 'σ = 1: perplexity +20%, KL ×10', s: { sigma: 1 } }],
    render: function (s, ctx) {
      var V = +s.V, pts = ctx.memo('sw' + V + s.seed, function () { var o = []; for (var sg = 0; sg <= 2.0001; sg += 0.1) { var e = QC.evalSim(240, V, sg, s.seed); o.push([sg, (e.pplQ / e.pplP - 1) * 100, e.kl, e.flips * 100]); } return o; });
      var cur = QC.evalSim(240, V, s.sigma, s.seed);
      var W = ctx.W(340, 900), H = 240, m = frame(W, H, { l: 46, r: 50 }), x = K.lin(0, 2, m.l, W - m.r), y = K.lin(0, Math.max.apply(null, pts.map(function (p) { return Math.max(p[1], p[3]); })) * 1.05, H - m.b, m.t), y2 = K.lin(0, Math.max.apply(null, pts.map(function (p) { return p[2]; })) * 1.05, H - m.b, m.t);
      var svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xl: 'noise σ', yl: '% (PPL increase, top-1 flips)' });
      K.ticks(0, y2.d[1], 4).forEach(function (v) { svg += K.text(W - m.r + 4, y2(v) + 3, K.f(v, 2), 'k-lab'); });
      svg += K.path(pts.map(function (p) { return [x(p[0]), y(p[1])]; }), 'ln s5') + K.path(pts.map(function (p) { return [x(p[0]), y(p[3])]; }), 'ln s3 dash') + K.path(pts.map(function (p) { return [x(p[0]), y2(p[2])]; }), 'ln s1 bold') + K.line(x(s.sigma), m.t, x(s.sigma), H - m.b, 'ln si3 thin');
      svg += K.legend([{ t: 'PPL increase %', c: 's5' }, { t: 'top-1 flips %', c: 's3', dash: 1 }, { t: 'mean KL (right axis)', c: 's1' }], m.l + 8, m.t + 10);
      return { html: K.svg(W, H, svg), read: [['PPL change', K.f((cur.pplQ / cur.pplP - 1) * 100, 2) + '%'], ['mean KL(P_fp‖P_q)', K.f(cur.kl, 4), 'acc'], ['top-1 flips', K.f(cur.flips * 100, 1) + '%', cur.flips > 0.05 ? 'bad' : ''], ['positions × vocab', '240 × ' + V]], note: 'Perplexity averages the log-probability of the <em>observed</em> token, so errors that move probability among the tokens that were not observed — or that raise some and lower others — partly cancel. KL to the full-precision model measures the whole distribution at every position and never cancels. That is why llama.cpp’s <code>llama-perplexity --kl-divergence</code> reports KL and top-token agreement (Chapter 48).' };
    }
  });

  // ------------------------------------------------------------ decide
  var REC = {
    llm: {
      hopper: ['FP8 W8A8 (per-channel weights, dynamic per-token activations) via llm-compressor or ModelOpt', 'If memory-bound at small batch: W4A16 GPTQ/AWQ with Marlin kernels on vLLM', 'FP8 KV cache', 'Check KL-divergence and task evals, not just perplexity', ['29_fp8_and_fp4', '24_gptq', '31_kv_cache_quantization', '48_evaluating_quantized_models']],
      blackwell: ['NVFP4 weights and activations (W4A4) via ModelOpt; QAD if accuracy falls short', 'FP8 for sensitive layers (first/last, attention projections if needed)', 'FP8 or NVFP4 KV cache', 'Serve on TensorRT-LLM, vLLM or SGLang with native FP4 GEMMs', ['29_fp8_and_fp4', '13_quantization_aware_distillation', '31_kv_cache_quantization', '40_llm_serving_stacks']],
      ampere: ['W4A16 with GPTQ (act-order, g128) or AWQ, served with Marlin kernels', 'INT8 W8A8 SmoothQuant if throughput at large batch matters', 'INT8 KV cache if context is long', 'Evaluate with KL and downstream tasks', ['24_gptq', '25_awq', '26_smoothquant', '41_quantized_kernels']],
      consumer: ['GGUF Q4_K_M (or Q5_K_M if it fits) with an imatrix on llama.cpp; or EXL3 / AWQ on a GPU server', 'Below 4 bits: IQ3/IQ2 types with an imatrix, or EXL3', 'Quantized KV (q8_0) for long context', 'Measure KL-divergence vs the BF16 model', ['36_gguf_part2', '46_handson_gguf', '30_extreme_low_bit', '48_evaluating_quantized_models']],
      cpu: ['GGUF Q4_K_M / Q4_0 on llama.cpp (Q4_0 has the most repacked CPU kernels)', 'Use an imatrix computed on in-domain text', 'Pick the type from the RAM budget, then check KL', ['35_gguf_part1', '36_gguf_part2', '46_handson_gguf']],
      apple: ['MLX 4-bit (group 64) or GGUF Q4_K_M via llama.cpp Metal', 'Keep embeddings/lm_head at higher precision', ['37_other_formats', '36_gguf_part2']],
      npu: ['W8A16 or W4A16 weight-only per-channel, as the NPU SDK supports (QNN, Core ML)', 'Static per-tensor activation scales where the NPU needs them; keep softmax/LayerNorm in FP16', ['39_deployment_toolchains', '09_dynamic_vs_static']]
    },
    cnn: {
      any: ['INT8 PTQ: per-channel symmetric weights, per-tensor asymmetric activations, entropy or percentile calibration on 500–1000 images', 'If it drops > 1%: CLE + bias correction, then AdaRound/BRECQ', 'Still short: partial FP16 fallback on the sensitive layers, then QAT for a few epochs at 1–10% of the original LR', 'Verify integer kernels actually ran (profiler / verbose build log)', ['18_cnn_ptq_practice', '10_data_free_quantization', '11_reconstruction_ptq', '19_cnn_qat_practice', '43_handson_export_and_deploy']]
    }
  };
  QL.lab('decide', {
    title: 'What should I try first?',
    wide: true,
    controls: [
      { k: 'model', t: 'seg', l: 'model', o: [['llm', 'LLM / MoE'], ['cnn', 'CNN / detector'], ['vit', 'ViT']], v: 'llm' },
      { k: 'hw', t: 'select', l: 'hardware', o: [['blackwell', 'NVIDIA Blackwell (B200, RTX 50)'], ['hopper', 'NVIDIA Hopper / Ada (H100, L40S)'], ['ampere', 'NVIDIA Ampere (A100, RTX 30)'], ['consumer', 'one consumer GPU (24 GB)'], ['cpu', 'CPU / laptop'], ['apple', 'Apple silicon'], ['npu', 'mobile / edge NPU']], v: 'hopper' },
      { k: 'data', t: 'seg', l: 'data you have', o: [['none', 'none'], ['calib', 'unlabeled samples'], ['train', 'training budget']], v: 'calib' }
    ],
    render: function (s, ctx) {
      var rec = s.model === 'llm' ? REC.llm[s.hw] : REC.cnn.any, steps = rec.slice(0, -1), links = rec[rec.length - 1];
      if (s.model === 'vit') { steps = ['INT8 PTQ with per-channel weights; keep LayerNorm and softmax in FP16 or use log₂ softmax quantization', 'Use twin-uniform or per-channel-reparameterized post-LayerNorm activations (PTQ4ViT, RepQ-ViT)', 'For W4: GPTQ-style reconstruction on the linear layers works as for LLMs']; links = ['21_vision_transformers', '34_cross_pollination']; }
      if (s.data === 'none') steps = ['No data: start with data-free methods — RTN or HQQ for weights, CLE + analytical bias correction for CNNs'].concat(steps.filter(function (x) { return !/calibration|imatrix|GPTQ|AWQ|AdaRound/i.test(x); }));
      if (s.data === 'train') steps = steps.concat(['You have a training budget: if PTQ falls short, QAT — or for LLMs, QAD against the BF16 teacher — recovers most of the gap']);
      var html = '<ol class="recipe-steps">' + steps.map(function (x) { return '<li>' + K.esc(x) + '</li>'; }).join('') + '</ol><p class="lab-note">Read next: ' + links.map(function (l) { return '<a href="' + l + '.html">Chapter ' + (+l.split('_')[0]) + '</a>'; }).join(' · ') + '</p>';
      return { html: html, note: 'This is the short form of the flowcharts in Chapter 49. Every step is a starting point to verify, not a guarantee: measure KL (LLMs) or task metrics (vision) at each step.' };
    }
  });
})();
