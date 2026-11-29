/* ==========================================================================
   Quantization — labs, Parts 0–I (orientation and foundations)
   ========================================================================== */
(function () {
  'use strict';
  var QC = window.QC, QL = window.QL, K = QL.K, f = K.f;
  var LV = QC.DISTS;
  function frame(W, H, m) { m = m || {}; return { W: W, H: H, m: { l: m.l == null ? 46 : m.l, r: m.r == null ? 14 : m.r, t: m.t == null ? 14 : m.t, b: m.b == null ? 30 : m.b } }; }
  var BITS = function (v) { return v + '-bit · ' + Math.pow(2, v) + ' levels'; };

  // ------------------------------------------------------------ poster
  // A procedurally painted scene, quantized per channel or to a learned palette.
  var SCENE = {};
  function paintScene(kind, w, h) {
    var key = kind + w + 'x' + h; if (SCENE[key]) return SCENE[key];
    var img = new Float32Array(w * h * 3), r = QC.rng(21), x, y;
    function put(i, R, G, B) { img[i * 3] = R; img[i * 3 + 1] = G; img[i * 3 + 2] = B; }
    if (kind === 'ramp') {
      for (y = 0; y < h; y++) for (x = 0; x < w; x++) { var t = x / (w - 1), band = Math.floor(y / (h / 3)); put(y * w + x, band === 0 ? t : band === 1 ? 0.15 + 0.7 * t * t : 0.5 + 0.5 * Math.sin(t * Math.PI * 1.5), band === 0 ? t : band === 1 ? 0.3 + 0.5 * t : 0.4 * t, band === 0 ? t : band === 1 ? 0.9 - 0.6 * t : 0.8 - 0.5 * t); }
    } else {
      var hz = h * 0.58, sx = w * 0.66, sy = h * 0.47, sr = h * 0.09;
      var m1 = [], m2 = []; for (x = 0; x < w; x++) { var u = x / w; m1.push(hz - h * (0.13 + 0.07 * Math.sin(u * 7.1 + 1) + 0.04 * Math.sin(u * 17.3) + 0.02 * Math.sin(u * 41))); m2.push(hz - h * (0.05 + 0.05 * Math.sin(u * 5.3 + 3) + 0.025 * Math.sin(u * 23.7 + 1))); }
      for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
        var i = y * w + x, R, G, B;
        if (y < hz) {
          var t2 = y / hz; R = 0.10 + 0.95 * Math.pow(t2, 1.6); G = 0.12 + 0.48 * Math.pow(t2, 2.2); B = 0.34 + 0.22 * (1 - t2) + 0.12 * t2;
          var d = Math.hypot(x - sx, y - sy), glow = Math.exp(-d / (h * 0.16)) * 0.55; R += glow; G += glow * 0.75; B += glow * 0.35;
          if (d < sr) { R = 1; G = 0.93 - 0.2 * (d / sr); B = 0.62 - 0.25 * (d / sr); }
          if (y < m1[x]) {} else if (y < m2[x]) { var k = (y - m1[x]) / (hz - m1[x] + 1); R = R * 0.35 + 0.18 - 0.05 * k; G = G * 0.3 + 0.12; B = B * 0.3 + 0.26; }
          else { R = 0.10 + 0.08 * (y - m2[x]) / (hz - m2[x] + 1); G = 0.08; B = 0.16; }
          if (t2 < 0.35 && r() < 0.0009) { R = G = B = 0.9; }
        } else {
          var ry = 2 * hz - y - 1 + Math.sin(x * 0.21 + y * 0.9) * 1.8 * ((y - hz) / (h - hz)), ri = Math.max(0, Math.min(Math.floor(hz) - 1, Math.round(ry))) * w + x;
          var tt = (y - hz) / (h - hz); R = img[ri * 3] * (0.62 - 0.25 * tt) + 0.03; G = img[ri * 3 + 1] * (0.6 - 0.25 * tt) + 0.05; B = img[ri * 3 + 2] * (0.7 - 0.2 * tt) + 0.1;
        }
        put(i, Math.min(1, R), Math.min(1, G), Math.min(1, B));
      }
    }
    return (SCENE[key] = img);
  }
  var BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  QL.lab('poster', {
    title: 'Quantize a picture',
    seed: true,
    controls: [
      { k: 'bits', t: 'range', l: 'bits per colour channel', min: 1, max: 8, v: 3, f: BITS },
      { k: 'mode', t: 'seg', l: 'grid', o: [['uniform', 'uniform'], ['palette', 'learned palette']], v: 'uniform' },
      { k: 'dither', t: 'select', l: 'dither', o: [['none', 'none — plain rounding'], ['ordered', 'ordered (Bayer 4×4)'], ['noise', 'random noise'], ['fs', 'error diffusion (Floyd–Steinberg)']], v: 'none' },
      { k: 'show', t: 'seg', l: 'show', o: [['q', 'quantized'], ['split', 'split'], ['err', 'error ×8']], v: 'q' },
      { k: 'scene', t: 'seg', l: 'scene', o: [['sunset', 'sunset'], ['ramp', 'smooth ramps']], v: 'sunset' }
    ],
    presets: [{ n: 'Old GIF: 256-colour palette', s: { bits: 8, mode: 'palette' } }, { n: '1-bit newspaper', s: { bits: 1, dither: 'fs' } }, { n: 'INT4 on an image', s: { bits: 4 } }],
    tries: [
      { t: 'Slide to 2 bits: the sky turns into stripes (banding)', s: { bits: 2, dither: 'none', mode: 'uniform' } },
      { t: 'Same 2 bits, add error diffusion: noise hides the stripes', s: { bits: 2, dither: 'fs', mode: 'uniform' } },
      { t: 'Let the palette be learned: 8 colours chosen from the image', s: { bits: 1, mode: 'palette', dither: 'none' } },
      { t: 'Look at the error: it is structured, not random', s: { bits: 3, show: 'err', dither: 'none' } }
    ],
    render: function (s, ctx) {
      var w = 320, h = 180, img = paintScene(s.scene, w, h), L = Math.pow(2, s.bits), n = w * h, out = new Float32Array(n * 3), i, c;
      var cv = ctx.view.querySelector('canvas'); if (!cv) { ctx.view.innerHTML = '<canvas width="' + w + '" height="' + h + '" style="image-rendering:auto"></canvas>'; cv = ctx.view.querySelector('canvas'); }
      var pal = null, palN = 0;
      if (s.mode === 'palette') {
        palN = Math.min(256, Math.pow(2, Math.min(8, s.bits * 3 > 8 ? 8 : s.bits * 3)));
        pal = ctx.memo('pal' + s.scene + palN + s.seed, function () {
          var r = QC.rng(s.seed * 7 + palN), k = palN, cent = [], it, j;
          for (j = 0; j < k; j++) { var p = Math.floor(r() * n); cent.push([img[p * 3], img[p * 3 + 1], img[p * 3 + 2]]); }
          var sampleIdx = []; for (j = 0; j < 6000; j++) sampleIdx.push(Math.floor(r() * n));
          for (it = 0; it < 10; it++) {
            var sum = cent.map(function () { return [0, 0, 0, 0]; });
            sampleIdx.forEach(function (p) { var b = 0, bd = 1e9; for (var q = 0; q < k; q++) { var dr = img[p * 3] - cent[q][0], dg = img[p * 3 + 1] - cent[q][1], db = img[p * 3 + 2] - cent[q][2], dd = dr * dr + dg * dg + db * db; if (dd < bd) { bd = dd; b = q; } } sum[b][0] += img[p * 3]; sum[b][1] += img[p * 3 + 1]; sum[b][2] += img[p * 3 + 2]; sum[b][3]++; });
            for (j = 0; j < k; j++) if (sum[j][3]) cent[j] = [sum[j][0] / sum[j][3], sum[j][1] / sum[j][3], sum[j][2] / sum[j][3]];
          }
          return cent;
        });
      }
      var work = Float32Array.from(img), rr = QC.rng(s.seed);
      function qch(v) { return Math.max(0, Math.min(L - 1, Math.round(v * (L - 1)))) / (L - 1); }
      function qpix(R, G, B, o) {
        if (!pal) { out[o] = qch(R); out[o + 1] = qch(G); out[o + 2] = qch(B); return; }
        var b = 0, bd = 1e9; for (var q = 0; q < pal.length; q++) { var dr = R - pal[q][0], dg = G - pal[q][1], db = B - pal[q][2], dd = dr * dr + dg * dg + db * db; if (dd < bd) { bd = dd; b = q; } }
        out[o] = pal[b][0]; out[o + 1] = pal[b][1]; out[o + 2] = pal[b][2];
      }
      var step = pal ? 0.25 : 1 / (L - 1);
      for (var y = 0; y < h; y++) for (var x = 0; x < w; x++) {
        i = y * w + x; var o = i * 3, R = work[o], G = work[o + 1], B = work[o + 2];
        if (s.dither === 'ordered') { var t = (BAYER[(y & 3) * 4 + (x & 3)] + 0.5) / 16 - 0.5; R += t * step; G += t * step; B += t * step; }
        else if (s.dither === 'noise') { R += (rr() - rr()) * step * 0.5; G += (rr() - rr()) * step * 0.5; B += (rr() - rr()) * step * 0.5; }
        qpix(R, G, B, o);
        if (s.dither === 'fs') for (c = 0; c < 3; c++) {
          var e = work[o + c] - out[o + c];
          if (x + 1 < w) work[o + 3 + c] += e * 7 / 16;
          if (y + 1 < h) { if (x > 0) work[o + w * 3 - 3 + c] += e * 3 / 16; work[o + w * 3 + c] += e * 5 / 16; if (x + 1 < w) work[o + w * 3 + 3 + c] += e / 16; }
        }
      }
      var g = cv.getContext('2d'), id = g.createImageData(w, h), se = 0;
      for (i = 0; i < n; i++) for (c = 0; c < 3; c++) {
        var v = out[i * 3 + c], d = v - img[i * 3 + c]; se += d * d;
        var px = s.show === 'err' ? Math.min(1, Math.abs(d) * 8) : (s.show === 'split' && (i % w) < w / 2) ? img[i * 3 + c] : v;
        id.data[i * 4 + c] = Math.round(px * 255);
      }
      for (i = 0; i < n; i++) id.data[i * 4 + 3] = 255;
      g.putImageData(id, 0, 0);
      if (s.show === 'split') { g.fillStyle = 'rgba(255,255,255,.85)'; g.fillRect(w / 2 - 0.5, 0, 1, h); g.font = '9px monospace'; g.fillText('original', 6, 12); g.fillText('quantized', w / 2 + 6, 12); }
      var mseV = se / (n * 3), psnr = 10 * Math.log10(1 / Math.max(mseV, 1e-12)), bpp = pal ? Math.log2(pal.length) : 3 * s.bits;
      return {
        read: [['levels per channel', pal ? '—' : String(L)], ['colours possible', pal ? String(pal.length) + ' (palette)' : (L * L * L).toLocaleString()], ['bits per pixel', K.f(bpp, 2)], ['size vs 24-bit', K.f(24 / bpp, 2) + '× smaller'], ['PSNR', K.f(psnr, 1) + ' dB', psnr > 35 ? 'good' : psnr < 22 ? 'bad' : '']],
        note: s.mode === 'palette' ? 'A learned palette is <b>non-uniform quantization</b>: the levels sit where the data is (Chapter 16). With the same number of bits it beats a uniform grid on this image.' : s.dither !== 'none' ? 'Dithering trades <b>structured</b> error (bands) for <b>noise-like</b> error. The PSNR barely changes; what the eye sees changes completely. Networks care about structure too — this is the intuition behind stochastic rounding.' : s.bits <= 3 ? 'Each channel has only ' + L + ' allowed values, so smooth gradients collapse into flat bands. That staircase is quantization.' : 'At ' + s.bits + ' bits the difference is hard to see — the same is true of most networks at INT8.'
      };
    }
  });

  // ------------------------------------------------------------- ruler
  QL.lab('ruler', {
    title: 'Measuring toys with a ruler that has only a few marks',
    seed: true,
    controls: [
      { k: 'marks', t: 'range', l: 'marks on the ruler', min: 1, max: 5, v: 2, f: function (v) { return Math.pow(2, v) + ' marks (' + v + ' bits)'; } },
      { k: 'len', t: 'range', l: 'ruler length', min: 4, max: 14, step: 0.5, v: 10, f: function (v) { return v + ' cm'; } },
      { k: 'toys', t: 'range', l: 'toys', min: 3, max: 9, v: 6 },
      { k: 'how', t: 'seg', l: 'read the mark', o: [['near', 'nearest'], ['down', 'always down']], v: 'near' }
    ],
    tries: [
      { t: 'More marks: mistakes shrink by half each time', s: { marks: 4 } },
      { t: 'A short ruler: tall toys stick out (clipping)', s: { len: 6, marks: 3 } },
      { t: 'A very long ruler with few marks: everything rounds to the same mark', s: { len: 14, marks: 1 } },
      { t: '“Always round down”: every toy is measured too short (bias)', s: { how: 'down', marks: 2 } }
    ],
    render: function (s, ctx) {
      var W = ctx.W(320, 760), H = 270, r = QC.rng(s.seed * 13 + 3), toys = [], i, n = Math.pow(2, s.marks), step = s.len / (n - 1 || 1);
      for (i = 0; i < s.toys; i++) toys.push(1 + r() * 10.5);
      var g0 = H - 34, top = 26, sc = (g0 - top) / 14, x0 = 70, gap = (W - x0 - 20) / s.toys, out = '';
      out += K.rect(x0 - 44, g0 - s.len * sc, 22, s.len * sc, 'k-sunk', ' rx="3" stroke-width="1"') + K.rect(x0 - 44, g0 - s.len * sc, 22, s.len * sc, 'fn0 sr', ' rx="3"');
      for (i = 0; i < n; i++) { var my = g0 - i * step * sc; out += K.line(x0 - 44, my, x0 - 30, my, 'ln sa bold') + K.text(x0 - 48, my + 3.5, K.f(i * step, 1), 'k-lab', 'end'); }
      out += K.text(x0 - 33, g0 - s.len * sc - 8, 'ruler', 'k-txt', 'middle');
      out += K.line(10, g0, W - 10, g0, 'ln si3');
      var errs = [], clipped = 0, cols = ['f1', 'f2', 'f3', 'f4', 'f5', 'f6'];
      toys.forEach(function (hgt, k) {
        var cx = x0 + gap * (k + 0.5), bw = Math.min(46, gap * 0.55), q = s.how === 'down' ? Math.floor(hgt / step) : Math.round(hgt / step); q = Math.max(0, Math.min(n - 1, q));
        var meas = q * step, clip = hgt > s.len; if (clip) clipped++;
        errs.push(Math.abs(hgt - meas));
        out += K.rect(cx - bw / 2, g0 - hgt * sc, bw, hgt * sc, cols[k % 6], ' rx="4" fill-opacity=".85"');
        out += K.circle(cx - bw * 0.16, g0 - hgt * sc + 9, 2.2, 'k-surf') + K.circle(cx + bw * 0.16, g0 - hgt * sc + 9, 2.2, 'k-surf');
        out += K.line(cx - bw / 2 - 6, g0 - meas * sc, cx + bw / 2 + 6, g0 - meas * sc, 'ln si bold', ' stroke-dasharray="4 2"');
        out += K.text(cx, g0 + 14, K.f(hgt, 1) + ' cm', 'k-lab', 'middle');
        out += K.text(cx, g0 + 26, '→ ' + K.f(meas, 1), clip ? 'k-txt fb' : 'k-txt', 'middle');
        if (clip) out += K.text(cx, g0 - hgt * sc - 6, 'too tall!', 'k-txt fb', 'middle');
      });
      var avg = errs.reduce(function (a, b) { return a + b; }, 0) / errs.length, mx = Math.max.apply(null, errs);
      return {
        html: K.svg(W, H, out),
        read: [['marks', String(n)], ['gap between marks', K.f(step, 2) + ' cm'], ['average mistake', K.f(avg, 2) + ' cm'], ['biggest mistake', K.f(mx, 2) + ' cm', mx > step ? 'bad' : ''], ['toys taller than the ruler', String(clipped), clipped ? 'bad' : 'good']],
        note: clipped ? 'Toys taller than the ruler can only be called “' + K.f(s.len, 1) + ' cm” — that is <b>clipping</b>. Make the ruler longer and the gaps between marks grow: that is the <b>rounding</b> trade-off every quantizer faces.' : 'With nearest rounding no toy is ever off by more than half a gap (' + K.f(step / 2, 2) + ' cm). Every extra bit doubles the marks and halves that worst case.'
      };
    }
  });

  // ----------------------------------------------------------- formats
  var FKEYS = ['fp32', 'tf32', 'bf16', 'fp16', 'e4m3', 'e5m2', 'e4m3fnuz', 'e5m2fnuz', 'e3m2', 'e2m3', 'e2m1', 'e8m0', 'ue4m3', 'int8', 'uint8', 'int4', 'uint4', 'nf4', 'iq4nl', 'custom'];
  function fmtSpec(s) { if (s.fmt === 'custom') return { name: 'custom E' + s.ce + 'M' + s.cm, kind: 'fp', e: +s.ce, m: +s.cm, conv: s.cconv, bias: s.cbias === '' || s.cbias == null ? undefined : +s.cbias }; return QC.FMT[s.fmt]; }
  QL.lab('formats', {
    title: 'Number-format explorer: flip the bits',
    wide: true,
    controls: [
      { k: 'fmt', t: 'select', l: 'format', o: FKEYS.map(function (k) { return [k, k === 'custom' ? 'custom minifloat…' : QC.FMT[k].name]; }), v: 'e4m3', on: function (s) { s.pat = ''; } },
      { k: 'x', t: 'number', l: 'encode a real number', v: 0.3, step: 0.001, on: function (s) { s.pat = ''; } },
      { k: 'axis', t: 'seg', l: 'number line', o: [['lin', 'linear'], ['log', 'log₂']], v: 'lin' },
      { k: 'ce', t: 'range', l: 'exponent bits', min: 1, max: 8, v: 4, show: function (s) { return s.fmt === 'custom'; }, on: function (s) { s.pat = ''; } },
      { k: 'cm', t: 'range', l: 'mantissa bits', min: 0, max: 7, v: 3, show: function (s) { return s.fmt === 'custom'; }, on: function (s) { s.pat = ''; } },
      { k: 'cconv', t: 'select', l: 'special values', o: [['ieee', 'IEEE (top exponent = Inf/NaN)'], ['fn', 'FN (finite, one NaN)'], ['fnuz', 'FNUZ (no −0, no Inf)'], ['none', 'none (all finite)']], v: 'ieee', show: function (s) { return s.fmt === 'custom'; } },
      { k: 'pat', t: 'text', l: 'bit pattern (set by clicking bits)', v: '', show: function () { return false; } }
    ],
    presets: [{ n: 'FP8 for weights (E4M3)', s: { fmt: 'e4m3', x: 0.3 } }, { n: 'FP8 for gradients (E5M2)', s: { fmt: 'e5m2', x: 1e-4 } }, { n: 'FP4 E2M1', s: { fmt: 'e2m1', x: 2.4 } }, { n: 'BF16 vs FP16 range', s: { fmt: 'bf16', x: 1e20, axis: 'log' } }],
    tries: [
      { t: 'Encode 300 in E4M3: it rounds to 288 — only 3 mantissa bits', s: { fmt: 'e4m3', x: 300 } },
      { t: 'Encode 1000 in E4M3: saturates to 448', s: { fmt: 'e4m3', x: 1000 } },
      { t: 'FP4 has just 15 values — see them all', s: { fmt: 'e2m1', x: 2.4, axis: 'lin' } },
      { t: 'NF4: 16 levels bunched near zero, where Gaussian weights live', s: { fmt: 'nf4', x: 0.3 } },
      { t: 'Build your own: E3M4 with IEEE specials', s: { fmt: 'custom', ce: 3, cm: 4, cconv: 'ieee', x: 0.3 } }
    ],
    init: function (s, ctx) {
      ctx.view.addEventListener('click', function (e) {
        var b = e.target.closest('[data-bit]'); if (!b) return;
        var cur = parseInt(ctx.state.pat || ctx.cache.lastPat || '0', 2) || 0, k = +b.getAttribute('data-bit'), wd = +b.getAttribute('data-w');
        cur ^= (1 << (wd - 1 - k)); ctx.set({ pat: cur.toString(2).padStart(wd, '0') });
      });
    },
    render: function (s, ctx) {
      var F = fmtSpec(s), W = ctx.W(360, 1100), html = '', read = [], note = '';
      if (F.kind === 'fp') {
        var wd = QC.fpWidth(F), st = QC.fpStats(F), small = wd <= 16, pat;
        if (s.pat) pat = parseInt(s.pat, 2); else pat = small ? QC.fpEncode(+s.x, F) : null;
        if (pat == null) { var tmp = new Float32Array([+s.x]), u = new Uint32Array(tmp.buffer)[0]; pat = wd === 32 ? u : (u >>> (32 - wd)); }
        ctx.cache.lastPat = (pat >>> 0).toString(2).padStart(wd, '0');
        var dec = QC.decodeFP(pat, F), hasS = !(F.unsigned || F.conv === 'e8m0'), cells = '', cw = Math.min(34, (W - 40) / wd);
        for (var k = 0; k < wd; k++) {
          var bit = (pat >>> (wd - 1 - k)) & 1, role = hasS && k === 0 ? 's' : (k < (hasS ? 1 : 0) + F.e ? 'e' : 'm');
          cells += '<button type="button" class="fbit fb-' + role + (bit ? ' on' : '') + '" data-bit="' + k + '" data-w="' + wd + '" title="' + (role === 's' ? 'sign' : role === 'e' ? 'exponent' : 'mantissa') + ' bit">' + bit + '</button>';
        }
        var bias = QC.fbias(F), formula = '';
        if (F.conv === 'e8m0') formula = '2^(' + dec.E + ' − 127)';
        else if (dec.cls === 'normal') formula = (dec.s ? '−' : '+') + '2^(' + dec.E + ' − ' + bias + ') × (1 + ' + dec.M + '/' + Math.pow(2, F.m) + ')';
        else if (dec.cls === 'subnormal' || dec.cls === 'zero') formula = (dec.s ? '−' : '+') + '2^(1 − ' + bias + ') × (0 + ' + dec.M + '/' + Math.pow(2, F.m) + ')  — subnormal';
        else formula = dec.cls.toUpperCase();
        html += '<style>.fbits{display:flex;gap:3px;flex-wrap:wrap;margin:.2rem 0 .3rem}.fbit{width:' + K.r2(cw) + 'px;height:2.1rem;border-radius:5px;border:1px solid var(--rule-2);background:var(--surface);font-family:var(--f-mono);font-size:.78rem;color:var(--ink-3);cursor:pointer;padding:0}.fbit.on{color:var(--ink);font-weight:700}.fb-s{background:color-mix(in oklab,var(--c5) 14%,var(--surface))}.fb-s.on{background:color-mix(in oklab,var(--c5) 45%,var(--surface))}.fb-e{background:color-mix(in oklab,var(--c1) 12%,var(--surface))}.fb-e.on{background:color-mix(in oklab,var(--c1) 42%,var(--surface))}.fb-m{background:color-mix(in oklab,var(--c2) 12%,var(--surface))}.fb-m.on{background:color-mix(in oklab,var(--c2) 42%,var(--surface))}.fdec{font-family:var(--f-mono);font-size:.8rem;color:var(--ink-2)}.fdec b{font-size:1.15rem;color:var(--ink)}</style>';
        html += '<p class="vcap">' + K.esc(F.name || 'format') + ' — ' + wd + ' bits: ' + (hasS ? '1 sign · ' : '') + F.e + ' exponent · ' + F.m + ' mantissa · bias ' + bias + ' — click any bit</p><div class="fbits">' + cells + '</div>';
        html += '<div class="fdec">bits <b>' + ctx.cache.lastPat.replace(/(.{4})(?=.)/g, '$1 ') + '</b> → value <b>' + K.f(dec.v, 6) + '</b> &nbsp;=&nbsp; ' + K.esc(formula) + ' &nbsp;<span class="k-lab">[' + dec.cls + ']</span></div>';
        if (small) {
          var vals = QC.fpValues(F).filter(function (v) { return v >= 0; }), mx = vals[vals.length - 1], H = 120, m = { l: 20, r: 20, t: 20, b: 34 }, pos = vals.filter(function (v) { return v > 0; });
          var xs = s.axis === 'log' ? K.log(pos[0], mx, m.l, W - m.r, 2) : K.lin(0, mx, m.l, W - m.r), svg = '';
          if (wd <= 9) vals.forEach(function (v) { if (s.axis === 'log' && v <= 0) return; var X = xs(v), sub = v < st.minNormal && v > 0; svg += K.line(X, 40, X, 70, sub ? 'ln s3 thin' : 'ln s1 thin'); });
          else { var nb = 120, hb = new Float64Array(nb); pos.forEach(function (v) { var X = xs(v), b = Math.floor((X - m.l) / (W - m.l - m.r) * nb); if (b >= 0 && b < nb) hb[b]++; }); var hm = Math.max.apply(null, hb); for (var b2 = 0; b2 < nb; b2++) if (hb[b2]) { var bx = m.l + b2 * (W - m.l - m.r) / nb, hh = 34 * hb[b2] / hm; svg += K.rect(bx, 72 - hh, (W - m.l - m.r) / nb - 0.5, hh, 'f1', K.op(0.7)); } }
          var xv = Math.abs(dec.v); if (isFinite(xv) && (s.axis !== 'log' || xv > 0)) { var XX = xs(Math.min(xv, mx)); svg += K.line(XX, 28, XX, 80, 'ln sa bold') + K.text(XX, 24, (dec.v < 0 ? '|x̂| = ' : 'x̂ = ') + K.f(xv, 4), 'k-txt', 'middle'); }
          var tks = s.axis === 'log' ? K.logTicks(pos[0], mx, 2).filter(function (v, i, a) { return a.length < 14 || i % Math.ceil(a.length / 12) === 0; }) : K.ticks(0, mx, 8);
          tks.forEach(function (v) { svg += K.line(xs(v), 74, xs(v), 78, 'k-ax') + K.text(xs(v), 90, s.axis === 'log' ? '2^' + Math.round(Math.log2(v)) : K.f(v, 3), 'k-lab', 'middle'); });
          svg += K.line(m.l, 74, W - m.r, 74, 'k-ax') + K.text(m.l, 112, wd <= 9 ? 'every non-negative value; orange = subnormal' : 'density of representable values (' + vals.length.toLocaleString() + ' non-negative)', 'k-lab');
          html += K.svg(W, H, svg);
        }
        var xin = +s.x, rx = small ? QC.fpRound(xin, F) : Math.fround(xin), rel = xin ? Math.abs(rx - xin) / Math.abs(xin) : 0;
        read = [['max normal', K.f(st.maxNormal, 4)], ['min normal', K.f(st.minNormal, 4)], ['min subnormal', K.f(st.minSub, 4)], ['ε = 2^−m (rel. step)', K.f(st.eps, 4)], ['finite values', st.finite ? st.finite * (hasS ? 2 : 1) - (hasS ? 1 : 0) + '' : '≈ 2^' + wd], ['dynamic range', K.f(st.decades, 1) + ' decades'], ['x = ' + K.f(xin, 4) + ' → x̂', small ? K.f(rx, 5) : K.f(rx, 7), rel > 0.1 ? 'bad' : ''], ['relative error', K.f(rel * 100, 3) + '%']];
        note = F.conv === 'fn' ? 'E4M3<b>FN</b> drops infinities and keeps one NaN pattern (S.1111.111), which buys the exponent code 1111 for finite values: max 448 instead of 240.' : F.conv === 'ieee' && wd === 8 ? 'E5M2 keeps IEEE specials: wider range (57 344) but only 2 mantissa bits — the gradient format.' : F.e === 2 && F.m === 1 ? 'FP4 E2M1 has no Inf or NaN and only 15 distinct values. Everything else is in the block scale (MXFP4: E8M0 per 32; NVFP4: E4M3 per 16).' : F.conv === 'e8m0' ? 'E8M0 is all exponent: it can only represent powers of two. MX formats use it as a shared scale so rescaling is a shift.' : 'Floating point spends bits on <b>exponent</b> (range) or <b>mantissa</b> (precision). The relative step is constant (≈ 2^−m) across the normal range.';
      } else {
        var vals2 = QC.formatValues(s.fmt), xi = +s.x, idx2, xh;
        if (F.kind === 'int') { idx2 = vals2.indexOf(Math.max(vals2[0], Math.min(vals2[vals2.length - 1], Math.round(xi)))); xh = vals2[idx2]; }
        else { var norm = s.fmt === 'iq4nl' ? 1 : 1; idx2 = QC.nearestIdx(xi * norm, vals2); xh = vals2[idx2]; }
        var bb = Math.ceil(Math.log2(vals2.length)), code = F.kind === 'int' ? xh : idx2;
        var H2 = 120, m2 = { l: 24, r: 24 }, lo = vals2[0], hi = vals2[vals2.length - 1], xs2 = K.lin(lo, hi, m2.l, W - m2.r), svg2 = '';
        vals2.forEach(function (v, i) { var X = xs2(v); svg2 += K.line(X, 40, X, 70, i === idx2 ? 'ln sa bold' : 'ln s1 thin'); if (vals2.length <= 16) svg2 += K.text(X, 90, K.f(v, 3), 'k-lab', 'middle'); });
        svg2 += K.line(m2.l, 74, W - m2.r, 74, 'k-ax') + K.text(xs2(xh), 30, 'x̂ = ' + K.f(xh, 4) + '  (code ' + K.code(code, Math.max(2, bb)) + ')', 'k-txt', 'middle');
        html = '<p class="vcap">' + K.esc(F.name) + ' — ' + vals2.length + ' levels' + (F.kind === 'table' ? ' (a lookup table; the value is table[code] × block scale)' : ' (integer codes; the value is s·(x_q − z))') + '</p>' + K.svg(W, H2, svg2);
        read = [['levels', String(vals2.length)], ['bits', K.f(F.b, 2)], ['x → x̂', K.f(xi, 4) + ' → ' + K.f(xh, 4)], ['code', K.code(code, Math.max(2, bb))], ['use', F.use]];
        note = s.fmt === 'nf4' ? 'NF4 places its 16 levels at quantiles of a Gaussian, so each level is used equally often by normally distributed weights. It is asymmetric: 7 negative levels, 8 positive, and an exact zero.' : s.fmt === 'iq4nl' ? 'IQ4_NL is llama.cpp’s fixed non-linear 4-bit grid (kvalues_iq4nl), scaled per block of 32 by an FP16 d.' : 'Integer grids are uniform: the absolute step is constant, so small values get coarse relative precision. The scale s does the job a float’s exponent does — but once per group instead of per element.';
      }
      return { html: html, read: read, note: note };
    }
  });

  // ------------------------------------------------------------ ladder
  var LKEYS = ['fp32', 'bf16', 'fp16', 'e5m2', 'e4m3', 'e3m2', 'e2m3', 'e2m1', 'int8', 'int4'];
  QL.lab('ladder', {
    title: 'Range vs precision: where each format spends its bits',
    controls: LKEYS.map(function (k) { return { k: 'f_' + k, t: 'check', l: QC.FMT[k].name, v: ['bf16', 'fp16', 'e4m3', 'e5m2', 'e2m1', 'int8'].indexOf(k) !== -1 }; }).concat([{ k: 'yax', t: 'seg', l: 'y axis', o: [['rel', 'relative step'], ['abs', 'absolute step']], v: 'rel' }]),
    tries: [{ t: 'BF16 vs FP16: same width, 2^111 more range, 8× coarser', s: { f_bf16: true, f_fp16: true, f_e4m3: false, f_e5m2: false, f_e2m1: false, f_int8: false } }, { t: 'INT8 vs FP8: uniform vs logarithmic spacing', s: { f_int8: true, f_e4m3: true, f_bf16: false, f_fp16: false, f_e5m2: false, f_e2m1: false } }],
    render: function (s, ctx) {
      var W = ctx.W(340, 900), H = 300, fr = frame(W, H, { l: 52, b: 36 }), m = fr.m, on = LKEYS.filter(function (k) { return s['f_' + k]; });
      var x = K.lin(-26, 18, m.l, W - m.r), y = s.yax === 'rel' ? K.log(1, 1e-8, m.t, H - m.b) : K.log(1e-9, 1e4, H - m.b, m.t), svg = '', cls = ['s1', 's2', 's3', 's4', 's5', 's6'], leg = [];
      svg += K.axes({ x: x, y: y, w: W, h: H, m: m, xt: [-24, -16, -8, 0, 8, 16], xf: function (v) { return '2^' + v; }, yf: function (v) { return '1e' + Math.round(Math.log10(v)); }, xl: '|value| (log₂)', yl: s.yax === 'rel' ? 'gap to next value ÷ value' : 'gap to next value' });
      on.forEach(function (k, i) {
        var F = QC.FMT[k], pts = [];
        for (var e2 = -26; e2 <= 18; e2 += 0.25) {
          var v = Math.pow(2, e2), gapv;
          if (F.kind === 'int') { var qm = Math.pow(2, F.b - 1) - 1; if (v < 1 || v > qm) continue; gapv = 1; }
          else { var st = QC.fpStats(F); if (v < st.minSub || v > st.maxNormal) continue; var ex = Math.max(Math.floor(Math.log2(v)), Math.log2(st.minNormal)); gapv = Math.pow(2, ex - F.m); }
          var val = s.yax === 'rel' ? gapv / v : gapv; pts.push([x(e2), y(Math.max(1e-9, Math.min(1e4, val)))]);
        }
        svg += K.path(pts, 'ln ' + cls[i % 6] + (F.kind === 'int' ? ' dash' : '')); leg.push({ t: F.name, c: cls[i % 6], dash: F.kind === 'int' });
      });
      svg += K.legend(leg.slice(0, 4), m.l + 8, m.t + 12) + (leg.length > 4 ? K.legend(leg.slice(4), m.l + 8, m.t + 26) : '');
      return { html: K.svg(W, H, svg), note: 'Floats keep the <b>relative</b> step flat (≈ 2^−m) over a huge range, then degrade in the subnormals. Integers keep the <b>absolute</b> step flat, so relative precision collapses for small values — which is why INT needs a well-chosen scale and FP8 is more forgiving of outliers. INT curves are drawn for codes 1…2^(b−1)−1 with s = 1.' };
    }
  });

  // --------------------------------------------------------- quantizer
  QL.lab('quantizer', {
    title: 'The affine quantizer, end to end',
    seed: true,
    controls: [
      { k: 'dist', t: 'select', l: 'data', o: LV, v: 'gauss' },
      { k: 'bits', t: 'range', l: 'bit-width b', min: 1, max: 8, v: 4, f: BITS },
      { k: 'scheme', t: 'seg', l: 'scheme', o: [['asym', 'asymmetric'], ['sym', 'symmetric'], ['usym', 'unsigned, z=0']], v: 'asym' },
      { k: 'restricted', t: 'check', l: 'restricted range ±(2^(b−1)−1)', v: false, show: function (s) { return s.scheme === 'sym'; } },
      { k: 'clip', t: 'range', l: 'range = fraction of min–max', min: 0.1, max: 1, step: 0.01, v: 1, f: function (v) { return Math.round(v * 100) + '%'; } },
      { k: 'round', t: 'select', l: 'rounding', o: [['even', 'nearest, half to even'], ['away', 'nearest, half away'], ['floor', 'floor (truncate)'], ['stoch', 'stochastic']], v: 'even' },
      { k: 'frac', t: 'range', l: 'outlier fraction', min: 0, max: 0.02, step: 0.0005, v: 0.002, show: function (s) { return s.dist === 'outlier'; } }
    ],
    presets: [{ n: 'INT8 weights (symmetric)', s: { dist: 'laplace', bits: 8, scheme: 'sym', restricted: true } }, { n: 'UINT8 post-ReLU activations', s: { dist: 'relu', bits: 8, scheme: 'asym' } }, { n: 'INT4 with outliers', s: { dist: 'outlier', bits: 4, scheme: 'sym' } }],
    tries: [
      { t: 'Skewed data, symmetric grid: half the codes are wasted', s: { dist: 'relu', scheme: 'sym', bits: 4 } },
      { t: 'Same data, asymmetric: every code lands on data', s: { dist: 'relu', scheme: 'asym', bits: 4 } },
      { t: 'Outliers + min–max: most values share a handful of codes', s: { dist: 'outlier', frac: 0.002, bits: 4, scheme: 'sym', clip: 1 } },
      { t: 'Clip to 35% of the range: SQNR jumps', s: { dist: 'outlier', frac: 0.002, bits: 4, scheme: 'sym', clip: 0.35 } },
      { t: 'Floor rounding: the error histogram shifts (bias)', s: { round: 'floor', bits: 4 } }
    ],
    render: function (s, ctx) {
      var xs = ctx.memo('d' + s.dist + s.seed + s.frac, function () { return QC.sample(s.dist, 20000, s.seed, { frac: s.frac }); });
      var mm = QC.minmax(xs), lo = mm[0] * s.clip, hi = mm[1] * s.clip, p;
      if (s.scheme === 'usym') p = QC.qparams(0, hi, s.bits, { sym: true, signed: false });
      else p = QC.qparams(lo, hi, s.bits, { sym: s.scheme === 'sym', restricted: s.restricted });
      var fq = QC.fakeQuant(xs, p, s.round, s.seed), sq = QC.sqnrDb(xs, fq.xh), e = QC.mse(xs, fq.xh);
      var used = {}, i; for (i = 0; i < fq.codes.length; i++) used[fq.codes[i]] = (used[fq.codes[i]] || 0) + 1;
      var ncodes = p.qmax - p.qmin + 1, nused = Object.keys(used).length;
      var W = ctx.W(340, 860), H1 = 214, fr = frame(W, H1, { l: 40, b: 40 }), m = fr.m, span = Math.max(Math.abs(mm[0]), Math.abs(mm[1])) * 1.05, xlo = Math.min(mm[0], p.s * (p.qmin - p.z)) - 0.05 * span, xhi = Math.max(mm[1], p.s * (p.qmax - p.z)) + 0.05 * span;
      var x = K.lin(xlo, xhi, m.l, W - m.r), nb = 120, hb = K.bins(xs, nb, xlo, xhi), hm = Math.max.apply(null, hb), y = K.lin(0, hm, H1 - m.b, m.t + 18), svg = '';
      var rlo = p.s * (p.qmin - p.z), rhi = p.s * (p.qmax - p.z);
      svg += K.rect(m.l, m.t, x(rlo) - m.l, H1 - m.b - m.t, 'fb', K.op(0.06)) + K.rect(x(rhi), m.t, W - m.r - x(rhi), H1 - m.b - m.t, 'fb', K.op(0.06));
      var pts = []; for (i = 0; i < nb; i++) { pts.push([x(xlo + (i + 0.5) * (xhi - xlo) / nb), y(hb[i])]); }
      svg += K.area(pts, y(0), 'f1', K.op(0.22)) + K.path(pts, 'ln s1 thin');
      if (ncodes <= 64) for (var q = p.qmin; q <= p.qmax; q++) { var lv = p.s * (q - p.z), X = x(lv); svg += K.line(X, m.t + 14, X, H1 - m.b, used[q] ? 'ln sa thin' : 'ln sr thin', used[q] ? '' : ' stroke-dasharray="2 2"'); }
      svg += K.line(x(0), m.t + 4, x(0), H1 - m.b, 'ln si3 thin', ' stroke-dasharray="1 2"') + K.text(x(0), m.t + 8, 'x = 0 ↔ x_q = z = ' + K.code(p.z, s.bits), 'k-lab', 'middle');
      svg += K.axes({ x: x, y: y, w: W, h: H1, m: m, yt: [], xf: function (v) { return K.f(v, 2); } }) + K.text(W - m.r, H1 - 2, ncodes <= 64 ? 'solid = used level · dashed = wasted level · shaded = clipped region' : ncodes + ' levels (too many to draw)', 'k-lab', 'end');
      // transfer and error panels
      var H2 = 170, half = (W - 12) / 2, f2 = { l: 36, r: 8, t: 12, b: 24 }, xt = K.lin(xlo, xhi, f2.l, half - f2.r), yt = K.lin(xlo, xhi, H2 - f2.b, f2.t), tr = '';
      var stp = []; for (i = 0; i <= 400; i++) { var xv = xlo + (xhi - xlo) * i / 400, cq = QC.quant(xv, p, s.round === 'stoch' ? 'even' : s.round); stp.push([xt(xv), yt(QC.dequant(cq, p))]); }
      tr += K.line(xt(xlo), yt(xlo), xt(xhi), yt(xhi), 'ln si3 thin dash') + K.path(stp, 'ln sa') + K.axes({ x: xt, y: yt, w: half, h: H2, m: f2, nx: 4, ny: 4, grid: false }) + K.text(f2.l + 4, f2.t + 6, 'transfer x → x̂', 'k-tit');
      var errs = new Float64Array(xs.length); for (i = 0; i < xs.length; i++) errs[i] = xs[i] - fq.xh[i];
      var el = -p.s * 1.2, eh = p.s * 1.2, nbe = 48, he = K.bins(errs, nbe, el, eh), hem = Math.max.apply(null, he) || 1, xe = K.lin(el, eh, f2.l, half - f2.r), ye = K.lin(0, hem, H2 - f2.b, f2.t + 12), er = '';
      for (i = 0; i < nbe; i++) er += K.rect(xe(el + i * (eh - el) / nbe), ye(he[i]), (half - f2.l - f2.r) / nbe - 0.6, ye(0) - ye(he[i]), 'f3', K.op(0.7));
      er += K.line(xe(-p.s / 2), f2.t + 10, xe(-p.s / 2), H2 - f2.b, 'ln si3 thin dash') + K.line(xe(p.s / 2), f2.t + 10, xe(p.s / 2), H2 - f2.b, 'ln si3 thin dash');
      er += K.axes({ x: xe, y: ye, w: half, h: H2, m: f2, nx: 4, yt: [], xf: function (v) { return K.f(v / p.s, 1) + 's'; } }) + K.text(f2.l + 4, f2.t + 6, 'error Δ = x − x̂  (dashed: ±s/2)', 'k-tit');
      var html = K.svg(W, H1, svg) + '<div class="two">' + K.svg(half, H2, tr) + K.svg(half, H2, er) + '</div>';
      var clipPct = fq.clipped / xs.length * 100;
      return {
        html: html,
        read: [['scale s', K.f(p.s, 4)], ['zero-point z', K.code(p.z, s.bits)], ['code range', K.code(p.qmin, s.bits) + ' … ' + K.code(p.qmax, s.bits)], ['codes used', nused + ' / ' + ncodes, nused < ncodes * 0.5 ? 'bad' : ''], ['clipped', K.f(clipPct, 2) + '%', clipPct > 1 ? 'bad' : ''], ['MSE', K.f(e, 4)], ['SQNR', K.f(sq, 2) + ' dB', 'acc'], ['6.02b + 1.76', K.f(QC.sqnrTheory(s.bits), 2) + ' dB']],
        note: nused < ncodes * 0.5 ? 'Only <b>' + nused + ' of ' + ncodes + '</b> codes carry data. The range is set by a few extreme values or the grid is centred in the wrong place — every unused code is a wasted fraction of a bit.' : s.round === 'floor' ? 'Truncation shifts every error by −s/2 on average: a <b>bias</b> that accumulates through layers. Nearest rounding is unbiased for continuous data.' : 'In range, Δ is close to uniform on [−s/2, s/2], so MSE ≈ s²/12. Clipped values add an unbounded tail — the two errors calibration trades against each other.'
      };
    }
  });

  // ------------------------------------------------------------ ucurve
  QL.lab('ucurve', {
    title: 'The clipping–rounding U-curve',
    seed: true,
    controls: [
      { k: 'dist', t: 'select', l: 'data', o: LV.filter(function (d) { return ['gauss', 'laplace', 'heavy', 'outlier', 'uniform'].indexOf(d[0]) !== -1; }), v: 'laplace' },
      { k: 'bits', t: 'range', l: 'bit-width b', min: 2, max: 8, v: 4, f: BITS },
      { k: 'split', t: 'check', l: 'split into clip + rounding parts', v: true },
      { k: 'theory', t: 'check', l: 'overlay ACIQ prediction', v: true }
    ],
    tries: [{ t: 'At 2 bits the optimum clips hard (~40% of max)', s: { bits: 2 } }, { t: 'At 8 bits the optimum moves out toward the max', s: { bits: 8 } }, { t: 'Heavy tails: min–max is far from optimal', s: { dist: 'heavy', bits: 4 } }],
    render: function (s, ctx) {
      var xs = ctx.memo('u' + s.dist + s.seed, function () { return QC.sample(s.dist, 30000, s.seed); });
      var mx = QC.absmax(xs), N = 90, rows = [], best = { c: mx, e: Infinity }, i;
      for (i = 1; i <= N; i++) { var c = mx * Math.pow(i / N, 1.6), sp = QC.mseSplit(xs, c, s.bits); rows.push({ c: c, sp: sp }); if (sp.total < best.e) best = { c: c, e: sp.total }; }
      var W = ctx.W(340, 860), H = 280, fr = frame(W, H, { l: 54, b: 34 }), m = fr.m, all = [];
      rows.forEach(function (r) { all.push(r.sp.total); if (s.split) { if (r.sp.clip > 0) all.push(r.sp.clip); all.push(r.sp.round); } });
      var ymin = Math.max(1e-7, Math.min.apply(null, all.filter(function (v) { return v > 0; }))), ymax = Math.max.apply(null, all);
      var x = K.lin(0, mx, m.l, W - m.r), y = K.log(ymin * 0.7, ymax * 1.3, H - m.b, m.t), svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xf: function (v) { return K.f(v, 1); }, yf: function (v) { return v.toExponential(0); }, xl: 'clip threshold c (min–max = ' + K.f(mx, 2) + ')', yl: 'MSE (log)' });
      svg += K.path(rows.map(function (r) { return [x(r.c), y(r.sp.total)]; }), 'ln sa bold');
      if (s.split) { svg += K.path(rows.filter(function (r) { return r.sp.clip > 0; }).map(function (r) { return [x(r.c), y(r.sp.clip)]; }), 'ln s5 dash') + K.path(rows.map(function (r) { return [x(r.c), y(Math.max(ymin, r.sp.round))]; }), 'ln s1 dash'); }
      var sd = QC.std(xs), b = 0; for (i = 0; i < xs.length; i++) b += Math.abs(xs[i]); b /= xs.length;
      var aciq = s.dist === 'gauss' ? QC.aciqRatio('gauss', s.bits) * sd : QC.aciqRatio('laplace', s.bits) * b;
      if (s.theory && s.dist !== 'uniform') svg += K.line(x(aciq), m.t, x(aciq), H - m.b, 'ln s4 thin', ' stroke-dasharray="3 3"') + K.text(x(aciq) + 4, m.t + 24, 'ACIQ', 'k-lab');
      svg += K.circle(x(best.c), y(best.e), 4.5, 'fac') + K.text(x(best.c) + 7, y(best.e) - 7, 'optimum', 'k-txt');
      svg += K.legend([{ t: 'total MSE', c: 'sa' }].concat(s.split ? [{ t: 'clipping part', c: 's5', dash: 1 }, { t: 'rounding part', c: 's1', dash: 1 }] : []), m.l + 10, m.t + 10);
      var eMax = QC.mseSym(xs, mx, s.bits), p = xs.reduce(function (a, v) { return a + v * v; }, 0) / xs.length;
      return {
        html: K.svg(W, H, svg),
        read: [['optimal c / max|x|', K.f(best.c / mx, 3), 'acc'], ['optimal c / σ', K.f(best.c / sd, 2)], ['SQNR at optimum', K.f(10 * Math.log10(p / best.e), 2) + ' dB', 'good'], ['SQNR at min–max', K.f(10 * Math.log10(p / eMax), 2) + ' dB'], ['gain from clipping', K.f(10 * Math.log10(eMax / best.e), 2) + ' dB'], ['ACIQ predicts c/σ', s.dist === 'uniform' ? 'n/a' : K.f(aciq / sd, 2)]],
        csv: [['clip', 'mse_total', 'mse_clip', 'mse_round']].concat(rows.map(function (r) { return [r.c, r.sp.total, r.sp.clip, r.sp.round]; })),
        note: 'Moving c left shrinks the step s = c/(2^(b−1)−1) — rounding error falls as c² — but every value beyond c is clipped, and that error grows fast. The optimum is where the two slopes cancel. Fewer bits → coarser grid → the optimum clips harder.'
      };
    }
  });

  // --------------------------------------------------------------- sqnr
  var SQD = [['gauss', 'Gaussian'], ['laplace', 'Laplace'], ['uniform', 'uniform'], ['sine', 'sine'], ['heavy', 'Student-t'], ['outlier', 'with outliers']];
  QL.lab('sqnr', {
    title: '6 dB per bit — and where it breaks',
    seed: true,
    controls: SQD.map(function (d) { return { k: 'd_' + d[0], t: 'check', l: d[1], v: ['gauss', 'uniform', 'sine', 'outlier'].indexOf(d[0]) !== -1 }; }).concat([{ k: 'pol', t: 'seg', l: 'clip policy', o: [['minmax', 'min–max'], ['opt', 'MSE-optimal']], v: 'minmax' }]),
    tries: [{ t: 'Sine and uniform follow 6.02b + 1.76 almost exactly', s: { pol: 'minmax' } }, { t: 'Optimal clipping lifts heavy-tailed data by several dB', s: { pol: 'opt', d_heavy: true } }],
    render: function (s, ctx) {
      var W = ctx.W(340, 860), H = 280, fr = frame(W, H, { l: 46, b: 34 }), m = fr.m, x = K.lin(1, 8, m.l, W - m.r), y = K.lin(-5, 55, H - m.b, m.t), svg = '', cls = ['s1', 's2', 's3', 's4', 's5', 's6'], leg = [], read = [];
      svg += K.axes({ x: x, y: y, w: W, h: H, m: m, xt: [1, 2, 3, 4, 5, 6, 7, 8], xf: function (v) { return v + 'b'; }, xl: 'bits', yl: 'SQNR (dB)' });
      svg += K.path([[x(1), y(7.78)], [x(8), y(49.92)]], 'ln si3 dash'); leg.push({ t: '6.02b + 1.76', c: 'si3', dash: 1 });
      var csv = [['dist', 'bits', 'sqnr_db']];
      SQD.forEach(function (d, i) {
        if (!s['d_' + d[0]]) return;
        var xs = ctx.memo('s' + d[0] + s.seed, function () { return QC.sample(d[0], 20000, s.seed); }), pts = [], v8 = 0, v4 = 0;
        for (var b = 1; b <= 8; b++) {
          var mx = QC.absmax(xs), c = s.pol === 'opt' ? ctx.memo('c' + d[0] + b + s.seed, function () { return QC.calibrate(xs, 'mse', b); }) : mx, val;
          if (b === 1) { val = QC.sqnrDb(xs, Array.prototype.map.call(xs, function (v) { return Math.sign(v) * c / 2; })); }
          else val = QC.sqnrDb(xs, QC.qSymArr(xs, c, b));
          pts.push([x(b), y(Math.max(-5, val))]); if (b === 8) v8 = val; if (b === 4) v4 = val; csv.push([d[0], b, val]);
        }
        svg += K.path(pts, 'ln ' + cls[i]) + pts.map(function (pp) { return K.circle(pp[0], pp[1], 2.4, 'f' + (i + 1)); }).join('');
        leg.push({ t: d[1], c: cls[i] }); read.push([d[1] + ': slope 4→8 b', K.f((v8 - v4) / 4, 2) + ' dB/bit']);
      });
      svg += K.legend(leg.slice(0, 4), m.l + 8, m.t + 10) + (leg.length > 4 ? K.legend(leg.slice(4), m.l + 8, m.t + 24) : '');
      return { html: K.svg(W, H, svg), read: read, csv: csv, note: 'Every curve has the same <b>slope</b> once the grid is fine enough — about 6 dB per bit, because each bit halves s and quarters the noise power. The <b>offset</b> depends on the distribution: the more mass in the tails relative to the max, the lower the line. 1-bit uses sign × c/2.' };
    }
  });

  // ---------------------------------------------------------- rounding
  QL.lab('rounding', {
    title: 'Rounding modes: stagnation, bias and stochastic rounding',
    seed: true,
    controls: [
      { k: 'delta', t: 'range', l: 'update size ÷ step s', min: 0.02, max: 1.2, step: 0.01, v: 0.3 },
      { k: 'steps', t: 'range', l: 'updates', min: 10, max: 400, step: 10, v: 120 },
      { k: 'noise', t: 'range', l: 'update noise (σ ÷ s)', min: 0, max: 1, step: 0.05, v: 0 }
    ],
    tries: [{ t: 'Updates smaller than s/2 vanish under nearest rounding', s: { delta: 0.3, noise: 0 } }, { t: 'Updates above s/2 overshoot: nearest moves too fast', s: { delta: 0.6, noise: 0 } }, { t: 'Noisy updates: stochastic stays on the true line on average', s: { delta: 0.15, noise: 0.5 } }],
    render: function (s, ctx) {
      var r = QC.rng(s.seed), rs = QC.rng(s.seed + 99), wT = 0, wN = 0, wS = 0, wF = 0, T = [], N = [], S = [], F = [];
      for (var k = 0; k < s.steps; k++) {
        var u = s.delta + s.noise * QC.randn(r);
        wT += u; wN = QC.rhe(wN + u); wF = Math.floor(wF + u); var t = wS + u, fl = Math.floor(t); wS = fl + (rs() < t - fl ? 1 : 0);
        T.push(wT); N.push(wN); S.push(wS); F.push(wF);
      }
      var W = ctx.W(340, 860), H = 260, fr = frame(W, H, { l: 46, b: 32 }), m = fr.m, all = T.concat(N, S, F), lo = Math.min(0, Math.min.apply(null, all)), hi = Math.max(1, Math.max.apply(null, all));
      var x = K.lin(0, s.steps, m.l, W - m.r), y = K.lin(lo, hi, H - m.b, m.t), mk = function (a) { return a.map(function (v, i) { return [x(i + 1), y(v)]; }); };
      var svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xl: 'update number', yl: 'accumulated value (units of s)' });
      svg += K.path(mk(T), 'ln si3 bold') + K.step(mk(N), 'ln s5') + K.step(mk(S), 'ln s2') + K.step(mk(F), 'ln s4 dash');
      svg += K.legend([{ t: 'exact (FP32)', c: 'si3' }, { t: 'nearest', c: 's5' }, { t: 'stochastic', c: 's2' }, { t: 'floor', c: 's4', dash: 1 }], m.l + 8, m.t + 10);
      // half-integer bias table
      var halves = [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5], ev = 0, aw = 0; halves.forEach(function (v) { ev += QC.rhe(v) - v; aw += QC.roundBy(v, 'away') - v; });
      return {
        html: K.svg(W, H, svg),
        read: [['exact', K.f(wT, 2)], ['nearest', K.f(wN, 2), Math.abs(wN - wT) > 2 ? 'bad' : ''], ['stochastic', K.f(wS, 2), 'good'], ['floor', K.f(wF, 2)], ['mean error on ±0.5…±3.5, half-even', K.f(ev / 8, 3)], ['…half-away', K.f(aw / 8, 3)]],
        note: s.delta < 0.5 && s.noise < 0.1 ? 'Every update is below half a step, so <b>nearest rounding throws each one away</b> and the weight never moves. This is why low-precision training keeps FP32 master weights, or uses <b>stochastic rounding</b>, whose expectation equals the exact value. For inference, where nothing accumulates, nearest is the right choice.' : 'Stochastic rounding is unbiased in expectation: E[SR(x)] = x. It adds variance, which hurts a single forward pass but rescues long accumulations (gradient updates, optimizer states).'
      };
    }
  });

  // ------------------------------------------------------------ intpipe
  QL.lab('intpipe', {
    title: 'Integer-only inference for one linear layer, by the numbers',
    wide: true,
    seed: true,
    controls: [
      { k: 'x', t: 'text', l: 'input x (comma-separated)', v: '0.62, -0.31, 1.27, 0.05' },
      { k: 'yr', t: 'seg', l: 'output range', o: [['auto', 'from this input'], ['cal', 'calibrated [−2, 2]']], v: 'auto' }
    ],
    tries: [{ t: 'A larger input: x_q saturates at 255', s: { x: '0.62, -0.31, 3.9, 0.05' } }, { t: 'Calibrated output range: coarser y grid, bigger error', s: { yr: 'cal' } }],
    render: function (s, ctx) {
      var x = String(s.x).split(/[ ,;]+/).map(parseFloat).filter(function (v) { return !isNaN(v); }).slice(0, 8); if (x.length < 2) x = [0.62, -0.31, 1.27, 0.05];
      var r = QC.rng(s.seed * 5 + 1), N = 3, Wm = [], b = [], i, j;
      for (j = 0; j < N; j++) { var row = []; for (i = 0; i < x.length; i++) row.push(+(QC.randn(r) * 0.6).toFixed(2)); Wm.push(row); b.push(+(QC.randn(r) * 0.2).toFixed(2)); }
      var R = QC.intLinear(x, Wm, b, s.yr === 'cal' ? { yRange: [-2, 2] } : null), c = ctx.code;
      var t1 = K.table(['i', 'x (FP32)', 'x_q = clamp(⌊x/s_x⌉ + z_x)', 'x̂ = s_x(x_q − z_x)'], x.map(function (v, k) { return [String(k), K.f(v, 4), c(R.xc[k], 8), K.f(QC.dequant(R.xc[k], R.xq), 4)]; }));
      var t2 = K.table(['j', 'W row (FP32)', 'w_q = ⌊W/s_w⌉ (int8)', 'bias → b_q = ⌊b/(s_x s_w)⌉'], Wm.map(function (row, k) { return [String(k), row.map(function (v) { return K.f(v, 2); }).join(', '), R.wc[k].map(function (v) { return c(v, 8); }).join(', '), K.f(b[k], 2) + ' → ' + R.bc[k]]; }));
      var t3 = K.table(['j', 'acc = b_q + Σ w_q(x_q − z_x)  (int32)', 'y_q = (acc·M₀ ≫ 31+n) + z_y', 'ŷ = s_y(y_q − z_y)', 'y (FP32)', 'error'], R.acc.map(function (a, k) { return [String(k), String(a), c(R.yq[k], 8), K.f(R.yd[k], 4), K.f(R.yf[k], 4), K.f(R.yd[k] - R.yf[k], 4)]; }));
      var html = '<p class="vcap">① quantize the input (uint8, asymmetric)</p>' + t1 + '<p class="vcap">② weights (int8, symmetric per-tensor) and bias (int32 at scale s_x·s_w)</p>' + t2 + '<p class="vcap">③ integer accumulate, then requantize with a fixed-point multiplier</p>' + t3;
      var maxErr = Math.max.apply(null, R.yd.map(function (v, k) { return Math.abs(v - R.yf[k]); }));
      return {
        html: html,
        read: [['s_x, z_x', K.f(R.xq.s, 5) + ', ' + c(R.xq.z, 8)], ['s_w', K.f(R.ws, 5)], ['s_y, z_y', K.f(R.yp.s, 5) + ', ' + c(R.yp.z, 8)], ['M = s_x s_w / s_y', K.f(R.M, 6)], ['M₀ (Q31), shift n', c(R.qm.M0, 32) + ', ' + R.qm.shift], ['max |ŷ − y|', K.f(maxErr, 4), maxErr < R.yp.s ? 'good' : 'bad'], ['output step s_y', K.f(R.yp.s, 4)]],
        note: 'The only floating-point number left at run time is <b>M</b>, and even it is replaced by an int32 M₀ and a right shift: y_q = z_y + round(M₀ · acc / 2^(31+n)). The error is within about one output step s_y — exactly the error of quantizing y itself.'
      };
    }
  });

  // ------------------------------------------------------------ requant
  QL.lab('requant', {
    title: 'Three ways to multiply by a scale in hardware',
    seed: true,
    controls: [{ k: 'lm', t: 'range', l: 'multiplier M = s_x·s_w / s_y (log₁₀)', min: -6, max: -0.01, step: 0.01, v: -2.14, f: function (v) { return K.f(Math.pow(10, v), 6); } }, { k: 'acc', t: 'range', l: 'accumulator magnitude (log₁₀)', min: 2, max: 7, step: 0.1, v: 4.5 }],
    tries: [{ t: 'M = 0.0072: fixed-point is exact to 1 LSB; shift-only is off by 15%', s: { lm: -2.14 } }, { t: 'M near a power of two: shift-only is nearly free', s: { lm: Math.log10(1 / 256) } }],
    render: function (s, ctx) {
      var M = Math.pow(10, s.lm), qm = QC.quantizeMultiplier(M), n2 = Math.round(-Math.log2(M)), Mp = Math.pow(2, -n2), r = QC.rng(s.seed), A = Math.pow(10, s.acc), errFx = 0, errP2 = 0, maxFx = 0, maxP2 = 0, T = 400;
      for (var k = 0; k < T; k++) { var acc = Math.round((r() * 2 - 1) * A), ref = Math.round(acc * M), fx = QC.requant(acc, qm), p2 = QC.rdbpot(acc, n2); var d1 = Math.abs(fx - ref), d2 = Math.abs(p2 - ref); errFx += d1; errP2 += d2; maxFx = Math.max(maxFx, d1); maxP2 = Math.max(maxP2, d2); }
      var W = ctx.W(340, 860), H = 150, svg = '', rows = [['FP32 multiply', 'y = round(acc × ' + K.f(M, 6) + ')', 0, 'needs an FPU at every output'], ['fixed-point M₀·2^−n', 'M₀ = ' + ctx.code(qm.M0, 32) + ', n = ' + qm.shift, (qm.approx - M) / M, 'int32×int32 → int64 high half, then a rounding shift (TFLite, CMSIS-NN)'], ['power-of-two shift', 'y = acc ≫ ' + n2 + '  (M ≈ 2^−' + n2 + ' = ' + K.f(Mp, 6) + ')', (Mp - M) / M, 'one shifter; the scale itself is constrained (some NPUs, TQT)']];
      var x = K.lin(0, Math.max(0.01, Math.abs((Mp - M) / M)) * 1.15, 200, W - 20);
      rows.forEach(function (rw, i) { var yy = 22 + i * 40; svg += K.text(10, yy + 12, rw[0], 'k-tit') + K.rect(200, yy, x(Math.abs(rw[2])) - 200, 18, ['f2', 'f1', 'f5'][i], K.op(0.75)) + K.text(Math.max(204, x(Math.abs(rw[2])) + 4), yy + 13, K.f(Math.abs(rw[2]) * 100, 4) + '% scale error', 'k-lab'); });
      return {
        html: K.svg(W, H, svg) + K.table(['method', 'how', 'cost'], rows.map(function (rw) { return [rw[0], rw[1], rw[3]]; })),
        read: [['M', K.f(M, 7)], ['M₀ / 2^31', K.f(qm.M0 / 2147483648, 9)], ['shift n', String(qm.shift)], ['fixed-point: mean |Δ| (LSB)', K.f(errFx / T, 3), 'good'], ['…max |Δ|', String(maxFx)], ['shift-only: mean |Δ| (LSB)', K.f(errP2 / T, 2), errP2 / T > 1 ? 'bad' : ''], ['…max |Δ|', String(maxP2)]],
        note: 'M₀ is the mantissa of M as a 31-bit fraction (in [2^30, 2^31)), so M = M₀ · 2^−31 · 2^(−n). Its relative error is below 2^−31 — the output differs from the FP32 path by at most one rounding. A power-of-two scale is cheaper still, but only exact when the scales were trained to be powers of two.'
      };
    }
  });

  // -------------------------------------------------------------- accum
  QL.lab('accum', {
    title: 'Accumulator width and the channel-count ceiling',
    controls: [
      { k: 'lk', t: 'range', l: 'dot-product length K (log₂)', min: 4, max: 16, v: 9, f: function (v) { return 'K = ' + Math.pow(2, v); } },
      { k: 'bx', t: 'range', l: 'activation bits', min: 2, max: 8, v: 8 },
      { k: 'bw', t: 'range', l: 'weight bits', min: 2, max: 8, v: 8 },
      { k: 'dist', t: 'seg', l: 'codes', o: [['gauss', 'typical (σ = max/3)'], ['wide', 'wide (σ = max/2)']], v: 'gauss' }
    ],
    tries: [{ t: 'INT8×INT8 into 16 bits: worst case overflows at K = 2', s: { bx: 8, bw: 8, lk: 9 } }, { t: 'INT4×INT4 into 16 bits: worst case safe to K = 512', s: { bx: 4, bw: 4, lk: 9 } }],
    render: function (s, ctx) {
      var Kd = Math.pow(2, s.lk), opt = s.dist === 'wide' ? { sx: Math.pow(2, s.bx - 1) / 2, sw: Math.pow(2, s.bw - 1) / 2 } : {}, accs = [16, 20, 24, 32], cls = ['s5', 's3', 's1', 's2'];
      var W = ctx.W(340, 860), H = 260, fr = frame(W, H, { l: 52, b: 34 }), m = fr.m, x = K.lin(4, 16, m.l, W - m.r), y = K.log(1e-12, 1, H - m.b, m.t), svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xt: [4, 6, 8, 10, 12, 14, 16], xf: function (v) { return '2^' + v; }, yf: function (v) { return '1e' + Math.round(Math.log10(v)); }, xl: 'K (input channels × kernel taps)', yl: 'P(overflow) per output' }), leg = [], read = [];
      accs.forEach(function (A, i) {
        var pts = []; for (var e = 4; e <= 16; e += 0.25) { var rk = QC.accumRisk(Math.pow(2, e), s.bx, s.bw, A, opt); pts.push([x(e), y(Math.max(1e-12, rk.pOverflow))]); }
        svg += K.path(pts, 'ln ' + cls[i]); var safe = QC.accumRisk(Kd, s.bx, s.bw, A, opt).safeK;
        if (safe >= 16 && safe <= 65536) svg += K.line(x(Math.log2(safe)), m.t, x(Math.log2(safe)), H - m.b, 'ln ' + cls[i] + ' thin dot');
        leg.push({ t: A + '-bit acc', c: cls[i] });
        var rk2 = QC.accumRisk(Kd, s.bx, s.bw, A, opt); read.push([A + '-bit: worst-case safe K', rk2.safeK.toLocaleString(), rk2.safeK >= Kd ? 'good' : 'bad']);
      });
      svg += K.line(x(s.lk), m.t, x(s.lk), H - m.b, 'ln si thin') + K.legend(leg, m.l + 8, m.t + 10);
      var rk3 = QC.accumRisk(Kd, s.bx, s.bw, 16, opt);
      read.unshift(['worst-case |acc| at K', rk3.worst.toLocaleString()]);
      return { html: K.svg(W, H, svg), read: read, note: 'Each product of a b_x-bit and a b_w-bit code needs b_x + b_w − 1 bits; summing K of them needs log₂K more. INT8×INT8 needs 15 + log₂K bits — hence INT32 accumulators on every GPU and CPU. NPUs with 16-bit accumulators either saturate or <b>split K into chunks</b>, which costs extra passes. Dotted lines: K at which the worst case first overflows.' };
    }
  });

  // ----------------------------------------------------------- roofline
  QL.lab('roofline', {
    title: 'Roofline: when fewer bits make it faster',
    controls: [
      { k: 'hw', t: 'select', l: 'hardware', o: Object.keys(QC.HW).map(function (k) { return [k, QC.HW[k].name]; }), v: 'h100' },
      { k: 'lb', t: 'range', l: 'tokens in the batch M (log₂)', min: 0, max: 13, v: 0, f: function (v) { return 'M = ' + Math.pow(2, v); } },
      { k: 'dim', t: 'seg', l: 'layer K = N', o: [['4096', '4096'], ['8192', '8192'], ['16384', '16384']], v: '8192' },
      { k: 'cbw', t: 'range', l: 'custom bandwidth (TB/s)', min: 0.05, max: 10, step: 0.05, v: 1, show: function (s) { return s.hw === 'custom'; } },
      { k: 'cpk', t: 'range', l: 'custom BF16 peak (TFLOPS)', min: 1, max: 3000, step: 1, v: 100, show: function (s) { return s.hw === 'custom'; } }
    ],
    presets: [{ n: 'Batch-1 decode on H100', s: { hw: 'h100', lb: 0 } }, { n: 'Prefill 4096 tokens on H100', s: { hw: 'h100', lb: 12 } }, { n: 'Laptop-class edge device', s: { hw: 'orin', lb: 0 } }],
    tries: [{ t: 'Batch 1: every scheme is memory-bound — bits = speed', s: { lb: 0 } }, { t: 'Batch 4096: compute-bound — W4A16 buys nothing, FP8/INT8 math does', s: { lb: 12 } }, { t: 'Find the batch where W4A16 stops helping', s: { lb: 7 } }],
    render: function (s, ctx) {
      var h = JSON.parse(JSON.stringify(QC.HW[s.hw])); if (s.hw === 'custom') { h.bw = s.cbw; h.peak = { bf16: s.cpk, fp8: s.cpk * 2, int8: s.cpk * 2, int4: s.cpk * 4, fp4: s.cpk * 4 }; }
      var M = Math.pow(2, s.lb), D = +s.dim, schemes = [['BF16 (W16A16)', 16, 2, 'bf16', 's3'], ['W8A8 (INT8/FP8)', 8, 1, h.peak.fp8 ? 'fp8' : 'int8', 's1'], ['W4A16 (weight-only)', 4, 2, 'bf16', 's2'], ['W4A4 (NVFP4/INT4)', 4, 0.5, h.peak.fp4 ? 'fp4' : 'int4', 's6']];
      var W = ctx.W(340, 860), H = 290, fr = frame(W, H, { l: 56, b: 34 }), m = fr.m, x = K.log(0.25, 10000, m.l, W - m.r), pmax = Math.max.apply(null, Object.keys(h.peak).map(function (k) { return h.peak[k] || 0; })), y = K.log(0.1, pmax * 2, H - m.b, m.t);
      var svg = K.axes({ x: x, y: y, w: W, h: H, m: m, xf: function (v) { return v >= 1 ? String(v) : K.f(v, 2); }, yf: function (v) { return v >= 1 ? String(v) : K.f(v, 1); }, xl: 'arithmetic intensity (FLOP per byte)', yl: 'attainable TFLOPS' });
      ['bf16', 'fp8', 'int8', 'fp4', 'int4'].forEach(function (pk, i) { var P = h.peak[pk]; if (!P) return; var ridge = P / h.bw; svg += K.path([[x(0.25), y(Math.max(0.1, 0.25 * h.bw))], [x(ridge), y(P)], [x(10000), y(P)]], 'ln thin si3', ' stroke-opacity="' + (0.35 + 0.12 * i) + '"') + K.text(W - m.r - 2, y(P) - 3, pk.toUpperCase() + ' ' + P, 'k-lab', 'end'); });
      var read = [], base = null;
      schemes.forEach(function (sc) {
        var pk = h.peak[sc[3]] || h.peak.bf16, g = QC.gemmTime(M, D, D, sc[1], sc[2], pk, h.bw, sc[1] === 4 && sc[2] === 2 ? 0.85 : 1), att = g.flops / g.t / 1e12;
        if (!base) base = g.t;
        svg += K.circle(x(Math.min(9999, Math.max(0.26, g.I))), y(Math.max(0.11, att)), 5, 'f' + sc[4].slice(1)) + K.text(x(Math.min(9999, Math.max(0.26, g.I))) + 7, y(Math.max(0.11, att)) + 4, sc[0].split(' ')[0], 'k-lab');
        read.push([sc[0], K.f(base / g.t, 2) + '× · ' + g.bound + '-bound', g.bound === 'memory' ? '' : 'acc']);
      });
      read.push(['ridge point (BF16)', K.f(h.peak.bf16 / h.bw, 0) + ' FLOP/B']);
      return { html: K.svg(W, H, svg), read: read, note: 'A GEMM of M tokens × K × N moves ≈ K·N·b/8 bytes of weights and does 2·M·K·N FLOPs, so its intensity grows with M. Left of the ridge, time = bytes / bandwidth and <b>fewer weight bits are pure speed</b>. Right of the ridge, time = FLOPs / peak and only a <b>faster math path</b> (FP8, INT8, FP4) helps. W4A16 dequantizes in registers, modelled here at 85% tensor-core efficiency.' };
    }
  });

  // --------------------------------------------------------- granularity
  function makeW(rows, cols, seed, spread, outl) { var r = QC.rng(seed), Wm = new Float64Array(rows * cols), rs = [], cs = []; for (var i = 0; i < rows; i++) rs.push(Math.exp(spread * QC.randn(r))); for (var j = 0; j < cols; j++) cs.push(r() < outl ? 6 + 4 * r() : 1); for (i = 0; i < rows; i++) for (j = 0; j < cols; j++) Wm[i * cols + j] = QC.randn(r) * 0.02 * rs[i] * cs[j]; return Wm; }
  QL.lab('granularity', {
    title: 'Granularity: who shares a scale',
    wide: true,
    seed: true,
    controls: [
      { k: 'scheme', t: 'seg', l: 'scale granularity', o: [['tensor', 'per-tensor'], ['channel', 'per-channel'], ['group', 'per-group'], ['block', 'per-block (memory)'], ['mx', 'MXFP4'], ['nvfp4', 'NVFP4']], v: 'channel' },
      { k: 'g', t: 'select', l: 'group / block size g', o: [['8', '8'], ['16', '16'], ['32', '32'], ['64', '64']], v: '16', show: function (s) { return s.scheme === 'group' || s.scheme === 'block'; } },
      { k: 'order', t: 'seg', l: 'memory order (for blocks)', o: [['row', 'row-major'], ['col', 'column-major']], v: 'row', show: function (s) { return s.scheme === 'block'; } },
      { k: 'bits', t: 'range', l: 'bits', min: 2, max: 8, v: 4, show: function (s) { return s.scheme !== 'mx' && s.scheme !== 'nvfp4'; } },
      { k: 'spread', t: 'range', l: 'row-to-row scale spread', min: 0, max: 1.5, step: 0.05, v: 0.7 },
      { k: 'outl', t: 'range', l: 'outlier input columns', min: 0, max: 0.2, step: 0.01, v: 0.06 },
      { k: 'view', t: 'seg', l: 'show', o: [['w', 'weights'], ['err', 'error |W − Ŵ|']], v: 'w' }
    ],
    tries: [{ t: 'Per-tensor: small rows get crushed to zero', s: { scheme: 'tensor' } }, { t: 'Per-channel fixes the rows; outlier columns remain', s: { scheme: 'channel' } }, { t: 'Per-group g=16 isolates the outlier columns', s: { scheme: 'group', g: '16' } }, { t: 'Blocks in column-major memory cross rows', s: { scheme: 'block', order: 'col', g: '16' } }, { t: 'NVFP4: tiny blocks with FP8 scales', s: { scheme: 'nvfp4' } }],
    render: function (s, ctx) {
      var rows = 16, cols = 64, Wm = ctx.memo('w' + s.seed + s.spread + s.outl, function () { return makeW(rows, cols, s.seed, s.spread, s.outl); }), g = +s.g;
      var src = Wm, tr = s.scheme === 'block' && s.order === 'col';
      if (tr) src = QC.transpose(Wm, rows, cols);
      var R = QC.quantMatrix(src, tr ? cols : rows, tr ? rows : cols, s.bits, s.scheme, g), Wh = tr ? QC.transpose(R.W, cols, rows) : R.W, sid = tr ? (function () { var o = new Int32Array(rows * cols); for (var i = 0; i < rows; i++) for (var j = 0; j < cols; j++) o[i * cols + j] = R.scaleId[j * rows + i]; return o; })() : R.scaleId;
      var W = ctx.W(360, 1000), cw = Math.max(5, (W - 60) / cols), ch = cw * 1.25, H = rows * ch + 40, x0 = 40, y0 = 22, svg = '', E = new Float64Array(rows * cols), i, j;
      for (i = 0; i < E.length; i++) E[i] = Math.abs(Wm[i] - Wh[i]);
      svg += K.heat(s.view === 'err' ? E : Wm, rows, cols, { x: x0, y: y0, cw: cw, ch: ch, seq: s.view === 'err' ? '--c5' : null });
      // outline scale-sharing regions
      for (i = 0; i < rows; i++) for (j = 0; j < cols; j++) { var id = sid[i * cols + j], X = x0 + j * cw, Y = y0 + i * ch; if (j === cols - 1 || sid[i * cols + j + 1] !== id) svg += K.line(X + cw, Y, X + cw, Y + ch, 'ln si', ' stroke-width="1.4"'); if (i === rows - 1 || sid[(i + 1) * cols + j] !== id) svg += K.line(X, Y + ch, X + cw, Y + ch, 'ln si', ' stroke-width="1.4"'); }
      svg += K.rect(x0, y0, cols * cw, rows * ch, 'fn0 si', ' stroke-width="1.4"');
      svg += K.text(x0, 14, 'input channel (K) →', 'k-lab') + '<text class="k-lab" transform="translate(28,' + (y0 + rows * ch / 2) + ') rotate(-90)" text-anchor="middle">output channel ↓</text>';
      var sq = QC.sqnrDb(Wm, Wh), worst = Infinity; for (i = 0; i < rows; i++) worst = Math.min(worst, QC.sqnrDb(Wm.subarray(i * cols, (i + 1) * cols), Wh.subarray(i * cols, (i + 1) * cols)));
      var bpw = s.scheme === 'mx' ? 4 + 8 / 32 : s.scheme === 'nvfp4' ? 4 + 8 / 16 + 32 / (rows * cols) : s.bits + 16 * R.nScales / (rows * cols);
      return {
        html: K.svg(W, H, svg),
        read: [['scales', String(R.nScales)], ['elements per scale', K.f(rows * cols / R.nScales, 1)], ['bits per weight', K.f(bpw, 3)], ['SQNR (whole matrix)', K.f(sq, 2) + ' dB', 'acc'], ['worst row SQNR', K.f(worst, 2) + ' dB', worst < 8 ? 'bad' : '']],
        note: s.scheme === 'block' ? 'A <b>block</b> is defined by position in linear memory, not by a tensor axis. In row-major order a block of g never leaves its row, so it equals a group; in column-major order the same block runs <b>down a column, across output channels</b>. GGUF and MX are blocks because their kernels stream memory sequentially (Chapter 4).' : s.scheme === 'tensor' ? 'One scale is set by the largest weight anywhere. Rows with small weights use only a couple of codes — their SQNR collapses.' : 'Black lines outline the elements that share one scale. Finer granularity buys SQNR and costs metadata: here scales are counted at 16 bits each (MX: 8-bit E8M0; NVFP4: 8-bit E4M3 plus one FP32 per tensor).'
      };
    }
  });

  // --------------------------------------------------------------- bpw
  QL.lab('bpw', {
    title: 'Effective bits per weight, metadata included',
    controls: [
      { k: 'preset', t: 'select', l: 'format', o: Object.keys(QC.BPW).map(function (k) { return [k, k]; }).concat([['custom', 'custom…']]), v: 'Q4_K' },
      { k: 'b', t: 'range', l: 'payload bits b', min: 1, max: 16, v: 4, show: function (s) { return s.preset === 'custom'; } },
      { k: 'g', t: 'select', l: 'group size g', o: [['16', '16'], ['32', '32'], ['64', '64'], ['128', '128'], ['256', '256'], ['1024', '1024']], v: '128', show: function (s) { return s.preset === 'custom'; } },
      { k: 'sb', t: 'select', l: 'scale bits', o: [['4', '4'], ['6', '6'], ['8', '8'], ['16', '16'], ['32', '32']], v: '16', show: function (s) { return s.preset === 'custom'; } },
      { k: 'zb', t: 'select', l: 'zero-point bits', o: [['0', 'none (symmetric)'], ['4', '4'], ['8', '8'], ['16', '16']], v: '0', show: function (s) { return s.preset === 'custom'; } },
      { k: 'P', t: 'range', l: 'model size (billion params)', min: 1, max: 700, step: 1, v: 70 }
    ],
    tries: [{ t: 'INT4 g128 with FP16 scale and zero is 4.25, not 4.5', s: { preset: 'INT4 g128 asym, FP16 zero' } }, { t: 'Double quantization saves 0.37 bits/weight in NF4', s: { preset: 'NF4 g64 + double quant' } }, { t: 'NVFP4 pays twice MXFP4’s metadata for smaller blocks', s: { preset: 'NVFP4' } }],
    render: function (s, ctx) {
      var c = s.preset === 'custom' ? { b: s.b, g: +s.g, sb: +s.sb, zb: +s.zb } : QC.BPW[s.preset], tot = QC.effBits(c);
      var pay = c.b, meta1 = ((c.sb || 0) + (c.zb || 0)) / (c.g || Infinity), meta2 = ((c.ssb || 0) + (c.szb || 0)) / (c.G || Infinity), meta3 = (c.tb || 0) / (c.N || Infinity);
      var W = ctx.W(340, 860), x = K.lin(0, 17, 10, W - 10), svg = '', parts = [['payload', pay, 'f1'], ['group scale/zero', meta1, 'f4'], ['superblock', meta2, 'f6'], ['tensor', meta3, 'f5']], cx = x(0);
      parts.forEach(function (p) { var w = x(p[1]) - x(0); if (w > 0.2) { svg += K.rect(cx, 18, w, 26, p[2], K.op(0.8)); if (w > 40) svg += K.text(cx + w / 2, 35, K.f(p[1], 3), 'k-txt', 'middle'); } cx += w; });
      svg += K.text(10, 12, K.esc(s.preset === 'custom' ? 'custom' : s.preset) + ' — ' + K.f(tot, 4) + ' bits per weight', 'k-tit') + K.legend(parts.map(function (p) { return { t: p[0], c: p[2], box: 1 }; }), 10, 62);
      var list = Object.keys(QC.BPW).map(function (k) { return [k, QC.effBits(QC.BPW[k]), QC.BPW[k].note]; }).sort(function (a, b) { return b[1] - a[1]; });
      var tbl = K.table(['format', 'bits / weight', 'GB for ' + s.P + 'B params', 'where the metadata lives'], list.map(function (r) { return [r[0], K.f(r[1], 4), K.f(s.P * r[1] / 8, 1), r[2]]; }), function (r) { return r[0] === s.preset; });
      return { html: K.svg(W, 70, svg) + tbl, read: [['effective bits', K.f(tot, 4), 'acc'], ['metadata overhead', K.f((tot - pay) / pay * 100, 2) + '%'], ['model size', QC.fmtBytes(s.P * tot / 8)], ['vs BF16', K.f(16 / tot, 2) + '× smaller']], note: 'Effective bits = b + (scale bits + zero bits)/g + (second-level bits)/G. GGUF numbers equal sizeof(block)·8 / elements, read directly from <code>ggml-common.h</code>.' };
    }
  });

  // ---------------------------------------------------------- blockmem
  QL.lab('blockmem', {
    title: 'Where the scales sit in memory',
    wide: true,
    controls: [
      { k: 'layout', t: 'seg', l: 'storage layout', o: [['gguf', 'GGUF Q4_0 blocks (inline)'], ['gptq', 'GPTQ g=32 (separate scales)'], ['chan', 'per-channel (separate)']], v: 'gguf' },
      { k: 'row', t: 'range', l: 'output row the kernel computes', min: 0, max: 7, v: 2 }
    ],
    tries: [{ t: 'GGUF: each scale sits right before its 16 payload bytes', s: { layout: 'gguf' } }, { t: 'GPTQ: payload and scales are two separate streams', s: { layout: 'gptq' } }],
    render: function (s, ctx) {
      var rows = 8, cols = 64, W = ctx.W(360, 1100), cells = [], i, j;
      if (s.layout === 'gguf') { for (i = 0; i < rows; i++) for (j = 0; j < cols / 32; j++) { cells.push({ t: 'd', r: i, n: 2 }); for (var k = 0; k < 16; k++) cells.push({ t: 'q', r: i, n: 1 }); } }
      else { for (i = 0; i < rows; i++) for (j = 0; j < cols / 2; j++) cells.push({ t: 'q', r: i, n: 1 }); cells.push({ t: 'gap' }); var ns = s.layout === 'gptq' ? cols / 32 : 1; for (i = 0; i < rows; i++) for (j = 0; j < ns; j++) cells.push({ t: 'd', r: i, n: 2 }); }
      var bw = Math.max(4, (W - 20) / 64), x = 10, y = 26, svg = '', perRow = Math.floor((W - 20) / bw), col = 0, first = null, last = null, bytesRow = 0;
      cells.forEach(function (c) {
        if (c.t === 'gap') { if (col) { y += 16; col = 0; } y += 22; svg += K.text(10, y - 6, s.layout === 'gptq' ? 'scales tensor [out, in/32] (FP16)' : 'scales tensor [out] (FP16)', 'k-lab'); return; }
        for (var b = 0; b < c.n; b++) {
          if (col >= perRow) { col = 0; y += 16; }
          var hit = c.r === s.row, X = x + col * bw;
          svg += K.rect(X, y, bw - 1, 13, c.t === 'd' ? 'f4' : 'f1', K.op(hit ? 0.95 : 0.22));
          if (hit) { bytesRow++; if (first === null) first = X; last = X; }
          col++;
        }
      });
      svg = K.text(10, 14, s.layout === 'gguf' ? 'one tensor, blocks of 18 bytes: [d (2 B) | 16 bytes of nibbles] × …' : 'qweight: packed INT4 nibbles, row after row', 'k-lab') + svg;
      var H = y + 24;
      return { html: K.svg(W, H, svg + K.legend([{ t: 'payload byte', c: 'f1', box: 1 }, { t: 'scale byte', c: 'f4', box: 1 }, { t: 'highlighted: bytes read for row ' + s.row, c: 'fi', box: 1 }], 10, H - 6)), read: [['bytes read for one row', String(bytesRow)], ['separate streams', s.layout === 'gguf' ? '1' : '2'], ['scale is next to its data', s.layout === 'gguf' ? 'yes — same cache line' : 'no — another tensor', s.layout === 'gguf' ? 'good' : '']], note: 'A CPU dot-product kernel walks memory forward and dequantizes into SIMD registers. GGUF puts each block’s scale <b>immediately before</b> its values, so one sequential stream carries both. GPU kernels (GPTQ/AWQ/Marlin) instead load scale tiles once per threadblock and keep them in registers, so a separate scales tensor costs nothing.' };
    }
  });

  // ------------------------------------------------------------ bnfold
  QL.lab('bnfold', {
    title: 'Folding BatchNorm into the weights — and what it does to ranges',
    seed: true,
    controls: [{ k: 'lv', t: 'range', l: 'running variance of channel 2 (log₁₀)', min: -5, max: 0, step: 0.1, v: -0.5, f: function (v) { return 'σ² = ' + K.f(Math.pow(10, v), 5); } }, { k: 'gam', t: 'range', l: 'γ of channel 2', min: 0.1, max: 3, step: 0.05, v: 1 }],
    tries: [{ t: 'A near-dead channel (σ² = 1e−4) explodes after folding', s: { lv: -4 } }, { t: 'Healthy statistics: per-tensor INT8 is fine', s: { lv: -0.3 } }],
    render: function (s, ctx) {
      var r = QC.rng(s.seed), C = 4, In = 6, Wm = [], b = [], gam = [], bet = [], mu = [], v = [], eps = 1e-5, i, j;
      for (i = 0; i < C; i++) { var row = []; for (j = 0; j < In; j++) row.push(QC.randn(r) * 0.3); Wm.push(row); b.push(QC.randn(r) * 0.1); gam.push(0.8 + 0.4 * r()); bet.push(QC.randn(r) * 0.1); mu.push(QC.randn(r) * 0.2); v.push(0.2 + 0.6 * r()); }
      v[2] = Math.pow(10, s.lv); gam[2] = s.gam;
      var Wf = Wm.map(function (row, i2) { var k = gam[i2] / Math.sqrt(v[i2] + eps); return row.map(function (w) { return w * k; }); }), bf = b.map(function (bb, i2) { var k = gam[i2] / Math.sqrt(v[i2] + eps); return (bb - mu[i2]) * k + bet[i2]; });
      var xin = []; for (j = 0; j < In; j++) xin.push(QC.randn(r)); var md = 0;
      for (i = 0; i < C; i++) { var z = b[i], zf = bf[i]; for (j = 0; j < In; j++) { z += Wm[i][j] * xin[j]; zf += Wf[i][j] * xin[j]; } var ybn = gam[i] * (z - mu[i]) / Math.sqrt(v[i] + eps) + bet[i]; md = Math.max(md, Math.abs(ybn - zf)); }
      var flat = function (M) { var o = []; M.forEach(function (rw) { rw.forEach(function (x) { o.push(x); }); }); return Float64Array.from(o); };
      var A = flat(Wm), B = flat(Wf), sqA = QC.sqnrDb(A, QC.qSymArr(A, QC.absmax(A), 8)), sqB = QC.sqnrDb(B, QC.qSymArr(B, QC.absmax(B), 8)), sqC = QC.sqnrDb(B, QC.quantMatrix(B, C, In, 8, 'channel').W);
      var rows = Wf.map(function (row, i2) { return ['ch ' + i2, K.f(gam[i2], 2), K.f(v[i2], 5), K.f(gam[i2] / Math.sqrt(v[i2] + eps), 2) + '×', K.f(QC.absmax(Wm[i2]), 3) + ' → ' + K.f(QC.absmax(row), 3)]; });
      return { html: K.table(['channel', 'γ', 'σ²', 'scale γ/√(σ²+ε)', 'max|W| before → after'], rows, function (rw, k) { return k === 2; }), read: [['max |y_BN − y_folded|', K.f(md, 8), 'good'], ['per-tensor INT8 SQNR before folding', K.f(sqA, 1) + ' dB'], ['…after folding', K.f(sqB, 1) + ' dB', sqB < sqA - 6 ? 'bad' : ''], ['per-channel INT8 after folding', K.f(sqC, 1) + ' dB', 'good']], note: 'Folding is exact algebra: W′ = W·γ/√(σ²+ε), b′ = (b − μ)·γ/√(σ²+ε) + β. But it multiplies each output channel by a different factor, so a channel with tiny running variance gets a huge range. Per-tensor weight scales then fail; per-channel scales absorb it — one reason per-channel weights became the CNN default.' };
    }
  });

  // ---------------------------------------------------------------- qdq
  QL.lab('qdq', {
    title: 'The three lives of a Q/DQ pair',
    wide: true,
    controls: [
      { k: 'mode', t: 'seg', l: 'what executes', o: [['fake', 'A · simulated (fake quant)'], ['fold', 'B · folded into INT8 kernels'], ['bound', 'C · boundary conversions']], v: 'fold' },
      { k: 'addint', t: 'check', l: 'backend has an INT8 Add', v: true, show: function (s) { return s.mode !== 'fake'; } },
      { k: 'relufuse', t: 'check', l: 'backend fuses Conv+ReLU', v: true, show: function (s) { return s.mode !== 'fake'; } }
    ],
    tries: [{ t: 'Fake quant: every Q/DQ runs in FP32 — slower than no quantization', s: { mode: 'fake' } }, { t: 'Missing INT8 Add: DQ/Q survive around the residual', s: { mode: 'fold', addint: false } }],
    render: function (s, ctx) {
      var nodes = [['in', 'input', 'fp'], ['q1', 'Q', 'qdq'], ['dq1', 'DQ', 'qdq'], ['conv', 'Conv (W: Q→DQ)', 'op'], ['relu', 'ReLU', 'op'], ['q2', 'Q', 'qdq'], ['dq2', 'DQ', 'qdq'], ['add', 'Add (+skip)', 'op'], ['q3', 'Q', 'qdq'], ['dq3', 'DQ', 'qdq'], ['out', 'output', 'fp']];
      var exec = {}, conv = 0, i8 = 0;
      nodes.forEach(function (n) {
        var id = n[0];
        if (s.mode === 'fake') { exec[id] = n[2] === 'qdq' ? 'runfp' : n[2] === 'op' ? 'fp' : 'fp'; if (n[2] === 'qdq') conv++; return; }
        if (id === 'conv') { exec[id] = 'int'; i8++; return; }
        if (id === 'relu') { exec[id] = s.relufuse ? 'fused' : 'int'; if (!s.relufuse) i8++; return; }
        if (id === 'add') { exec[id] = s.addint ? 'int' : 'fp'; if (s.addint) i8++; return; }
        if (id === 'q1') { exec[id] = 'conv'; conv++; return; }
        if (id === 'dq3') { exec[id] = 'conv'; conv++; return; }
        if (id === 'dq1' || id === 'q3') { exec[id] = 'folded'; return; }
        if (id === 'q2') { exec[id] = 'folded'; return; }
        if (id === 'dq2') { exec[id] = s.addint ? 'folded' : 'conv'; if (!s.addint) conv++; return; }
        exec[id] = 'fp';
      });
      if (s.mode !== 'fake' && !s.addint) { exec.q3 = 'conv'; conv++; }
      if (s.mode === 'bound') { exec.q2 = 'conv'; exec.dq2 = 'conv'; exec.relu = 'fp'; conv += 2; }
      var W = ctx.W(360, 1100), n = nodes.length, bw = (W - 20) / n, H = 150, svg = '', cmap = { fp: 'f3', int: 'f2', fused: 'f2', runfp: 'f5', conv: 'f5', folded: 'k-rule2' };
      nodes.forEach(function (nd, k) {
        var X = 10 + k * bw, e = exec[nd[0]], qd = nd[2] === 'qdq';
        svg += K.rect(X + 3, qd ? 52 : 40, bw - 6, qd ? 34 : 58, cmap[e] || 'f3', K.op(e === 'folded' ? 0.35 : 0.8) + ' rx="6"' + (e === 'folded' ? ' stroke-dasharray="3 3" stroke="currentColor"' : ''));
        svg += K.text(X + bw / 2, qd ? 73 : 73, nd[1].length > 10 && bw < 90 ? nd[1].split(' ')[0] : nd[1], 'k-txt', 'middle');
        svg += K.text(X + bw / 2, 118, { fp: 'FP32', int: 'INT8 kernel', fused: 'fused', runfp: 'runs (FP32)', conv: 'real convert', folded: 'folded away' }[e], 'k-lab', 'middle');
        if (k < n - 1) svg += K.line(X + bw - 3, 69, X + bw + 3, 69, 'ln si3');
      });
      svg += K.text(10, 20, { fake: 'A — simulated: Q/DQ execute as float ops; arithmetic stays FP32. Useful for QAT and accuracy estimates; never faster.', fold: 'B — the runtime pattern-matches DQ→Op→Q and replaces the triple with one integer kernel.', bound: 'C — where the next op has no integer kernel, DQ/Q become real conversions that cost memory traffic.' }[s.mode], 'k-txt');
      return { html: K.svg(W, H, svg), read: [['runtime conversions', String(conv), conv > 2 ? 'bad' : 'good'], ['integer kernels', String(i8)], ['Q/DQ folded away', String(nodes.filter(function (nd) { return exec[nd[0]] === 'folded'; }).length)]], note: 'A Q/DQ pair is an <b>annotation</b>: “this tensor may be represented in INT8 with scale s and zero-point z here.” Whether it becomes arithmetic depends entirely on which fused integer kernels the backend has.' };
    }
  });

  // -------------------------------------------------------------- calib
  QL.lab('calib', {
    title: 'Calibration bench: six ways to choose the range',
    seed: true,
    controls: [
      { k: 'dist', t: 'select', l: 'activation distribution', o: LV, v: 'outlier' },
      { k: 'bits', t: 'range', l: 'bits', min: 2, max: 8, v: 8, f: BITS },
      { k: 'frac', t: 'range', l: 'outlier fraction', min: 0, max: 0.02, step: 0.0005, v: 0.001, show: function (s) { return s.dist === 'outlier'; } },
      { k: 'mag', t: 'range', l: 'outlier magnitude (σ)', min: 4, max: 60, v: 20, show: function (s) { return s.dist === 'outlier'; } },
      { k: 'p', t: 'select', l: 'percentile', o: [['99', '99'], ['99.9', '99.9'], ['99.99', '99.99'], ['99.999', '99.999']], v: '99.99' },
      { k: 'logy', t: 'check', l: 'log-scale histogram', v: true }
    ],
    tries: [{ t: 'One rare 20σ outlier: min–max loses ~20 dB at INT8', s: { dist: 'outlier', bits: 8, frac: 0.001, mag: 20 } }, { t: 'At 4 bits even the Gaussian wants clipping', s: { dist: 'gauss', bits: 4 } }, { t: 'Post-ReLU: a spike at zero, a long right tail', s: { dist: 'relu', bits: 8 } }],
    render: function (s, ctx) {
      var xs = ctx.memo('c' + s.dist + s.seed + s.frac + s.mag, function () { return QC.sample(s.dist, 24000, s.seed, { frac: s.frac, mag: s.mag }); });
      var meth = [['minmax', 'min–max', 's3'], ['pct', 'percentile ' + s.p, 's4'], ['mse', 'MSE', 's2'], ['cos', 'cosine', 's6'], ['kl', 'KL (TensorRT)', 's1'], ['aciq', 'ACIQ', 's5']], res = [];
      meth.forEach(function (m) { var c = ctx.memo('t' + m[0] + s.dist + s.seed + s.frac + s.mag + s.bits + s.p, function () { return QC.calibrate(xs, m[0], s.bits, { p: +s.p }); }); var xh = QC.qSymArr(xs, c, s.bits), cl = 0; for (var i = 0; i < xs.length; i++) if (Math.abs(xs[i]) > c) cl++; res.push({ m: m, c: c, sq: QC.sqnrDb(xs, xh), cl: cl / xs.length }); });
      var mx = QC.absmax(xs), W = ctx.W(340, 860), H = 240, fr = frame(W, H, { l: 40, b: 30 }), m2 = fr.m, nb = 160, ab = Array.prototype.map.call(xs, Math.abs), hb = K.bins(ab, nb, 0, mx), hm = Math.max.apply(null, hb);
      var x = K.lin(0, mx, m2.l, W - m2.r), y = s.logy ? K.log(0.8, hm * 1.5, H - m2.b, m2.t + 4) : K.lin(0, hm, H - m2.b, m2.t + 4), svg = '';
      for (var i = 0; i < nb; i++) if (hb[i] > 0) svg += K.rect(x(i * mx / nb), y(Math.max(hb[i], s.logy ? 0.8 : 0)), (W - m2.l - m2.r) / nb - 0.3, y(s.logy ? 0.8 : 0) - y(Math.max(hb[i], s.logy ? 0.8 : 0)), 'k-ink4', K.op(0.55));
      svg += K.axes({ x: x, y: y, w: W, h: H, m: m2, yt: [], xl: '|x|' });
      res.forEach(function (r, k) { var X = x(Math.min(r.c, mx)); svg += K.line(X, m2.t + 8 + k * 10, X, H - m2.b, 'ln ' + r.m[2]) + K.text(X + 3, m2.t + 14 + k * 10, r.m[1], 'k-lab'); });
      var best = res.reduce(function (a, b) { return b.sq > a.sq ? b : a; });
      var tbl = K.table(['method', 'threshold', '÷ max', 'clipped', 'SQNR'], res.map(function (r) { return [r.m[1], K.f(r.c, 4), K.f(r.c / mx, 3), K.f(r.cl * 100, 3) + '%', K.f(r.sq, 2) + ' dB']; }), function (r) { return r[0] === best.m[1]; });
      return { html: K.svg(W, H, svg) + tbl, read: [['best here', best.m[1], 'good'], ['best SQNR', K.f(best.sq, 2) + ' dB'], ['min–max SQNR', K.f(res[0].sq, 2) + ' dB'], ['kurtosis', K.f(QC.kurtosis(xs), 1)]], note: 'Every calibrator answers the same question — where to put c — under a different objective: the extremes (min–max), a fixed tail mass (percentile), squared error (MSE), direction (cosine), information (KL) or an assumed prior (ACIQ). Which wins depends on the tail and on the bit-width.' };
    }
  });

  // ------------------------------------------------------------- klcal
  QL.lab('klcal', {
    title: 'Inside entropy calibration: P, Q and the KL curve',
    seed: true,
    controls: [
      { k: 'dist', t: 'select', l: 'data', o: LV.filter(function (d) { return ['gauss', 'laplace', 'heavy', 'outlier', 'relu', 'gelu'].indexOf(d[0]) !== -1; }), v: 'laplace' },
      { k: 'bits', t: 'range', l: 'bits (quantized bins = 2^(b−1))', min: 3, max: 8, v: 8, f: function (v) { return v + '-bit → ' + Math.pow(2, v - 1) + ' bins'; } },
      { k: 'tf', t: 'range', l: 'candidate threshold (fraction of max)', min: 0.05, max: 1, step: 0.005, v: 0.4 }
    ],
    tries: [{ t: 'Slide the threshold: KL is high at both ends', s: { tf: 0.15 } }, { t: '3 bits: the optimum moves in sharply', s: { bits: 3 } }],
    render: function (s, ctx) {
      var xs = ctx.memo('k' + s.dist + s.seed, function () { return QC.sample(s.dist, 60000, s.seed); });
      var nbins = 512, nq = Math.pow(2, s.bits - 1), res = ctx.memo('kc' + s.dist + s.seed + s.bits, function () { return QC.klCalibrate(xs, s.bits, nbins, true); });
      var t = Math.max(nq, Math.round(s.tf * nbins)), out = {}, klv = QC.klAt(res.hist, t, nq, out), W = ctx.W(340, 860), H = 200, m = { l: 40, r: 12, t: 16, b: 26 };
      var x = K.lin(0, t, m.l, W - m.r), pm = Math.max.apply(null, out.P) || 1, y = K.log(0.5, pm * 1.4, H - m.b, m.t), sp = 0, sq = 0, i;
      for (i = 0; i < t; i++) { sp += out.P[i]; sq += out.Q[i]; }
      var svg = '', bw = (W - m.l - m.r) / t;
      for (i = 0; i < t; i++) { if (out.P[i] > 0) svg += K.rect(x(i), y(out.P[i]), Math.max(0.6, bw), y(0.5) - y(out.P[i]), 'f1', K.op(0.45)); }
      svg += K.path(Array.prototype.map.call(out.Q, function (q, k) { return [x(k + 0.5), y(Math.max(0.5, q * sp / sq))]; }), 'ln s3 thin');
      svg += K.axes({ x: x, y: y, w: W, h: H, m: m, yt: [], xf: function (v) { return K.f(v * res.w, 2); }, xl: '|x| up to the threshold' }) + K.legend([{ t: 'P (reference, tail folded into last bin)', c: 'f1', box: 1 }, { t: 'Q (quantized to ' + nq + ' bins, expanded)', c: 's3' }], m.l + 6, m.t + 4);
      var H2 = 150, x2 = K.lin(0, QC.absmax(xs), m.l, W - m.r), kls = res.curve.map(function (c) { return c.kl; }), y2 = K.log(Math.max(1e-6, Math.min.apply(null, kls)), Math.max.apply(null, kls) * 1.5, H2 - m.b, m.t), s2 = '';
      s2 += K.axes({ x: x2, y: y2, w: W, h: H2, m: m, yt: [], xl: 'threshold' }) + K.path(res.curve.map(function (c) { return [x2(c.t), y2(Math.max(1e-6, c.kl))]; }), 'ln sa');
      s2 += K.line(x2(res.t), m.t, x2(res.t), H2 - m.b, 'ln s2 dash') + K.text(x2(res.t) + 4, m.t + 10, 'argmin KL', 'k-lab') + K.line(x2((t + 0.5) * res.w), m.t, x2((t + 0.5) * res.w), H2 - m.b, 'ln si thin') + K.text(m.l + 6, m.t + 2, 'KL(P‖Q) vs threshold', 'k-tit');
      var sqAt = QC.sqnrDb(xs, QC.qSymArr(xs, (t + 0.5) * res.w, s.bits)), sqBest = QC.sqnrDb(xs, QC.qSymArr(xs, res.t, s.bits));
      return { html: K.svg(W, H, svg) + K.svg(W, H2, s2), read: [['KL at this threshold', K.f(klv, 5)], ['best threshold', K.f(res.t, 3)], ['best ÷ max', K.f(res.t / QC.absmax(xs), 3), 'acc'], ['SQNR here', K.f(sqAt, 2) + ' dB'], ['SQNR at argmin KL', K.f(sqBest, 2) + ' dB', 'good']], note: 'P keeps the clipped mass in its last bin, so clipping hard makes P spiky there; Q spreads each merged bin evenly over its non-empty source bins, so a too-wide threshold smears detail. KL is minimized between — TensorRT’s INT8 entropy calibrator does this per tensor on a 2048-bin histogram (here 512).' };
    }
  });

  // --------------------------------------------------------- calibsize
  QL.lab('calibsize', {
    title: 'How many calibration samples is enough?',
    seed: true,
    controls: [{ k: 'dist', t: 'select', l: 'data', o: LV.filter(function (d) { return ['gauss', 'laplace', 'heavy', 'outlier'].indexOf(d[0]) !== -1; }), v: 'heavy' }, { k: 'bits', t: 'range', l: 'bits', min: 4, max: 8, v: 8 }, { k: 'per', t: 'seg', l: 'values per sample', o: [['64', '64'], ['256', '256'], ['2048', '2048']], v: '256' }],
    tries: [{ t: 'Heavy tails: min–max keeps growing as you add data', s: { dist: 'heavy' } }, { t: 'Gaussian: everything converges fast', s: { dist: 'gauss' } }],
    render: function (s, ctx) {
      var per = +s.per, Ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512], reps = 10, test = ctx.memo('te' + s.dist + s.seed, function () { return QC.sample(s.dist, 40000, s.seed + 1000); });
      var meths = [['minmax', 'min–max', 's3'], ['pct', 'p99.99', 's4'], ['mse', 'MSE', 's2'], ['meanmax', 'mean of per-sample max', 's6']];
      var out = ctx.memo('cs' + s.dist + s.seed + s.bits + per, function () {
        var res = {}; meths.forEach(function (m) { res[m[0]] = Ns.map(function () { return []; }); });
        for (var rp = 0; rp < reps; rp++) {
          var pool = QC.sample(s.dist, per * 512, s.seed * 100 + rp);
          Ns.forEach(function (n, ni) {
            var sub = pool.subarray(0, n * per);
            meths.forEach(function (m) {
              var c;
              if (m[0] === 'meanmax') { var bs = []; for (var b = 0; b < n; b++) bs.push(sub.subarray(b * per, (b + 1) * per)); c = QC.batchRange(bs, 'mean'); }
              else c = QC.calibrate(sub.length > 8192 && m[0] === 'mse' ? sub.subarray(0, 8192) : sub, m[0], s.bits, { p: 99.99, grid: 60 });
              res[m[0]][ni].push(QC.sqnrDb(test, QC.qSymArr(test, c, s.bits)));
            });
          });
        }
        return res;
      });
      var W = ctx.W(340, 860), H = 260, fr = frame(W, H, { l: 46, b: 34 }), mg = fr.m, all = [];
      meths.forEach(function (m) { out[m[0]].forEach(function (a) { all = all.concat(a); }); });
      var x = K.log(1, 512, mg.l, W - mg.r, 2), y = K.lin(Math.min.apply(null, all) - 1, Math.max.apply(null, all) + 1, H - mg.b, mg.t), svg = K.axes({ x: x, y: y, w: W, h: H, m: mg, xf: function (v) { return String(v); }, xl: 'calibration samples (' + per + ' values each)', yl: 'held-out SQNR (dB)' }), read = [];
      meths.forEach(function (m) {
        var mean = out[m[0]].map(function (a) { return a.reduce(function (p, q) { return p + q; }, 0) / a.length; }), lo = out[m[0]].map(function (a) { return Math.min.apply(null, a); }), hi = out[m[0]].map(function (a) { return Math.max.apply(null, a); });
        svg += K.area(Ns.map(function (n, i) { return [x(n), y(hi[i])]; }).concat(Ns.slice().reverse().map(function (n, i) { return [x(n), y(lo[Ns.length - 1 - i])]; })), 0, 'f' + m[2].slice(1), K.op(0.1)).replace(/L[\d.]+,0Z$/, 'Z');
        svg += K.path(Ns.map(function (n, i) { return [x(n), y(mean[i])]; }), 'ln ' + m[2]);
        read.push([m[1] + ' @ 512', K.f(mean[mean.length - 1], 2) + ' dB']);
      });
      svg += K.legend(meths.map(function (m) { return { t: m[1], c: m[2] }; }), mg.l + 8, mg.t + 10);
      return { html: K.svg(W, H, svg), read: read, note: 'Shaded bands span ' + reps + ' independent calibration draws. Min–max <b>gets worse with more data</b> on heavy-tailed activations, because the expected maximum keeps growing. Percentile and MSE estimates converge and their variance shrinks like 1/√n — the reason 128–512 samples is the folk standard.' };
    }
  });

  // ------------------------------------------------------------- memory
  var WOPT = [['16', 'BF16 (16)'], ['8.5', 'Q8_0 (8.5)'], ['8', 'FP8 / INT8 (8)'], ['6.5625', 'Q6_K (6.56)'], ['5.5', 'Q5_K (5.5)'], ['4.5', 'NVFP4 / Q4_K (4.5)'], ['4.25', 'MXFP4 / INT4 g128+zero (4.25)'], ['4.125', 'INT4 g128 sym (4.125)'], ['3.4375', 'Q3_K (3.44)'], ['2.625', 'Q2_K (2.63)'], ['2.0625', 'IQ2_XXS (2.06)'], ['1.58', 'ternary (1.58)']];
  QL.lab('memory', {
    title: 'Where the memory goes: weights, KV cache, activations',
    controls: [
      { k: 'model', t: 'select', l: 'model', o: Object.keys(QC.MODELS).map(function (k) { return [k, QC.MODELS[k].name]; }), v: 'llama31-70b' },
      { k: 'wb', t: 'select', l: 'weight format (bits/weight)', o: WOPT, v: '4.5' },
      { k: 'kvb', t: 'seg', l: 'KV-cache bits', o: [['16', '16'], ['8', '8'], ['4', '4'], ['2', '2']], v: '16' },
      { k: 'lctx', t: 'range', l: 'context length (log₂)', min: 10, max: 20, v: 15, f: function (v) { return (Math.pow(2, v) / 1024) + 'K tokens'; } },
      { k: 'batch', t: 'range', l: 'concurrent sequences', min: 1, max: 128, v: 8 },
      { k: 'gpu', t: 'select', l: 'GPU', o: [['24', '24 GB (RTX 4090)'], ['48', '48 GB (L40S)'], ['80', '80 GB (H100)'], ['141', '141 GB (H200)'], ['180', '180 GB (B200)']], v: '80' }
    ],
    tries: [{ t: '70B, 4-bit, 8 users × 32K: the KV cache outweighs the model', s: { model: 'llama31-70b', wb: '4.5', kvb: '16', lctx: 15, batch: 8 } }, { t: 'Same, FP8 KV: KV halves', s: { kvb: '8' } }, { t: '8B on a 24 GB card at 128K context', s: { model: 'llama31-8b', wb: '4.5', lctx: 17, batch: 1, gpu: '24' } }, { t: 'MLA (DeepSeek-V3): tiny KV per token', s: { model: 'dsv3', wb: '4.25', kvb: '8', lctx: 17, batch: 8, gpu: '141' } }],
    render: function (s, ctx) {
      var M = QC.MODELS[s.model], ctxl = Math.pow(2, s.lctx), R = QC.servingMemory(M, +s.wb, +s.kvb, ctxl, s.batch), cap = +s.gpu, nG = Math.ceil(R.total / (cap * 0.92));
      var W = ctx.W(340, 860), H = 130, x = K.lin(0, Math.max(R.total, cap) * 1.08, 12, W - 12), svg = '', cx = x(0), parts = [['weights', R.weights, 'f1'], ['KV cache', R.kv, 'f3'], ['activations + workspace', R.act, 'f4']];
      parts.forEach(function (p) { var w = x(p[1]) - x(0); svg += K.rect(cx, 30, w, 34, p[2], K.op(0.8)); if (w > 56) svg += K.text(cx + w / 2, 51, QC.fmtBytes(p[1]), 'k-txt', 'middle'); cx += w; });
      for (var g = 1; g <= Math.min(16, Math.ceil(Math.max(R.total, cap) * 1.08 / cap)); g++) { var X = x(g * cap); if (X > W - 12) break; svg += K.line(X, 20, X, 76, 'ln si3 thin dash') + K.text(X, 16, g + '× ' + cap + ' GB', 'k-lab', 'middle'); }
      svg += K.legend(parts.map(function (p) { return { t: p[0], c: p[2], box: 1 }; }), 12, 100);
      var kvTok = QC.kvBytesPerToken(M, +s.kvb);
      return { html: K.svg(W, H, svg), read: [['weights', QC.fmtBytes(R.weights)], ['KV per token', K.f(kvTok / 1024, 1) + ' KiB'], ['KV total', QC.fmtBytes(R.kv), R.kv > R.weights ? 'bad' : ''], ['total', QC.fmtBytes(R.total), 'acc'], ['GPUs needed (92% usable)', String(nG)]], note: 'KV bytes per token = 2 (K and V) × layers × KV heads × head dim × bytes' + (M.mla ? '; MLA caches one compressed latent of 576 values per layer instead' : '') + '. Weights are paid once; the KV cache is paid <b>per token per sequence</b> — at long context and high concurrency it dominates, which is why KV quantization (Chapter 31) is its own field.' };
    }
  });
})();
