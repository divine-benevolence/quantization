/* ==========================================================================
   Quantization — lab kit
   A declarative lab framework (controls, presets, guided experiments,
   shareable state, SVG/PNG/CSV export, lazy mounting) and a small SVG
   chart vocabulary whose colours are all theme tokens.
     QL.lab(name, spec)      register a lab
     <div class="lab" data-lab="name" data-set="bits=3" data-hide="seed">
   ========================================================================== */
(function () {
  'use strict';
  var QC = window.QC;
  var LABS = {}, mounted = [];
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function prefs() { var d = document.documentElement; return { codes: d.getAttribute('data-codes') || 'dec', motion: d.getAttribute('data-motion') || 'full', figs: d.getAttribute('data-figs') || 'lattice' }; }

  // ============================================================ charts ==
  var K = {};
  K.esc = esc;
  K.lin = function (d0, d1, r0, r1) { var k = (r1 - r0) / ((d1 - d0) || 1); var f = function (v) { return r0 + (v - d0) * k; }; f.inv = function (p) { return d0 + (p - r0) / k; }; f.d = [d0, d1]; f.r = [r0, r1]; return f; };
  K.log = function (d0, d1, r0, r1, base) { var L = function (v) { return Math.log(Math.max(v, 1e-300)) / Math.log(base || 10); }, a = L(d0), b = L(d1), k = (r1 - r0) / ((b - a) || 1); var f = function (v) { return r0 + (L(v) - a) * k; }; f.inv = function (p) { return Math.pow(base || 10, a + (p - r0) / k); }; f.d = [d0, d1]; f.r = [r0, r1]; f.isLog = true; f.base = base || 10; return f; };
  K.ticks = function (lo, hi, n) {
    n = n || 5; if (hi === lo) return [lo]; var span = hi - lo, step = Math.pow(10, Math.floor(Math.log10(span / n))), err = n / span * step;
    if (err <= 0.15) step *= 10; else if (err <= 0.35) step *= 5; else if (err <= 0.75) step *= 2;
    var t = [], s = Math.ceil(lo / step) * step; for (var v = s; v <= hi + step * 1e-9; v += step) t.push(+v.toFixed(12)); return t;
  };
  K.logTicks = function (lo, hi, base) { base = base || 10; var t = [], a = Math.floor(Math.log(lo) / Math.log(base) + 1e-9), b = Math.ceil(Math.log(hi) / Math.log(base) - 1e-9); for (var e = a; e <= b; e++) { var v = Math.pow(base, e); if (v >= lo * 0.999 && v <= hi * 1.001) t.push(v); } return t; };
  K.f = function (v, d) { return QC.fmt(v, d); };
  K.svg = function (w, h, inner, attrs) { return '<svg viewBox="0 0 ' + w + ' ' + h + '" width="' + w + '" height="' + h + '" role="img" xmlns="http://www.w3.org/2000/svg"' + (attrs || '') + '>' + inner + '</svg>'; };
  K.text = function (x, y, s, cls, anchor, extra) { return '<text x="' + r2(x) + '" y="' + r2(y) + '" class="' + (cls || 'k-lab') + '"' + (anchor ? ' text-anchor="' + anchor + '"' : '') + (extra || '') + '>' + esc(s) + '</text>'; };
  K.line = function (x1, y1, x2, y2, cls, extra) { return '<line x1="' + r2(x1) + '" y1="' + r2(y1) + '" x2="' + r2(x2) + '" y2="' + r2(y2) + '" class="' + (cls || 'k-ax') + '"' + (extra || '') + '/>'; };
  K.rect = function (x, y, w, h, cls, extra) { return '<rect x="' + r2(x) + '" y="' + r2(y) + '" width="' + r2(Math.max(0, w)) + '" height="' + r2(Math.max(0, h)) + '"' + (cls ? ' class="' + cls + '"' : '') + (extra || '') + '/>'; };
  K.circle = function (x, y, r, cls, extra) { return '<circle cx="' + r2(x) + '" cy="' + r2(y) + '" r="' + r2(r) + '" class="' + (cls || 'f1') + '"' + (extra || '') + '/>'; };
  K.path = function (pts, cls, extra) { if (!pts.length) return ''; var d = 'M' + pts.map(function (p) { return r2(p[0]) + ',' + r2(p[1]); }).join('L'); return '<path d="' + d + '" class="' + (cls || 'ln s1') + '"' + (extra || '') + '/>'; };
  K.area = function (pts, y0, cls, extra) { if (!pts.length) return ''; var d = 'M' + r2(pts[0][0]) + ',' + r2(y0) + 'L' + pts.map(function (p) { return r2(p[0]) + ',' + r2(p[1]); }).join('L') + 'L' + r2(pts[pts.length - 1][0]) + ',' + r2(y0) + 'Z'; return '<path d="' + d + '" class="' + (cls || 'f1') + '"' + (extra || '') + '/>'; };
  K.step = function (pts, cls) { if (!pts.length) return ''; var d = 'M' + r2(pts[0][0]) + ',' + r2(pts[0][1]); for (var i = 1; i < pts.length; i++) d += 'H' + r2(pts[i][0]) + 'V' + r2(pts[i][1]); return '<path d="' + d + '" class="' + (cls || 'ln s1') + '"/>'; };
  K.op = function (o) { return ' fill-opacity="' + o + '"'; };
  K.sop = function (o) { return ' stroke-opacity="' + o + '"'; };
  K.style = function (s) { return ' style="' + s + '"'; };
  K.title = function (s) { return '<title>' + esc(s) + '</title>'; };
  function r2(v) { return Math.round(v * 100) / 100; }
  K.r2 = r2;
  /** Axes frame. o: {x, y (scales), w, h, m:{l,r,t,b}, xt, yt (tick arrays), xf, yf (formatters), xl, yl (labels), grid} */
  K.axes = function (o) {
    var m = o.m, s = '', xt = o.xt || (o.x.isLog ? K.logTicks(o.x.d[0], o.x.d[1], o.x.base) : K.ticks(o.x.d[0], o.x.d[1], o.nx || 6)), yt = o.yt || (o.y.isLog ? K.logTicks(Math.min(o.y.d[0], o.y.d[1]), Math.max(o.y.d[0], o.y.d[1]), o.y.base) : K.ticks(Math.min(o.y.d[0], o.y.d[1]), Math.max(o.y.d[0], o.y.d[1]), o.ny || 5));
    var xf = o.xf || function (v) { return K.f(v, 2); }, yf = o.yf || function (v) { return K.f(v, 2); }, y0 = o.h - m.b, x0 = m.l;
    yt.forEach(function (v) { var y = o.y(v); if (y < m.t - 1 || y > y0 + 1) return; if (o.grid !== false) s += K.line(x0, y, o.w - m.r, y, 'k-gr'); s += K.text(x0 - 5, y + 3.5, yf(v), 'k-lab', 'end'); });
    xt.forEach(function (v) { var x = o.x(v); if (x < x0 - 1 || x > o.w - m.r + 1) return; if (o.gridx) s += K.line(x, m.t, x, y0, 'k-gr'); s += K.line(x, y0, x, y0 + 4, 'k-ax'); s += K.text(x, y0 + 15, xf(v), 'k-lab', 'middle'); });
    s += K.line(x0, y0, o.w - m.r, y0, 'k-ax') + K.line(x0, m.t, x0, y0, 'k-ax');
    if (o.xl) s += K.text((x0 + o.w - m.r) / 2, o.h - 3, o.xl, 'k-lab', 'middle');
    if (o.yl) s += '<text class="k-lab" text-anchor="middle" transform="translate(11,' + r2((m.t + y0) / 2) + ') rotate(-90)">' + esc(o.yl) + '</text>';
    return s;
  };
  K.legend = function (items, x, y, gap) { var s = '', cx = x; items.forEach(function (it) { s += (it.dash ? K.line(cx, y - 3, cx + 14, y - 3, 'ln ' + it.c + ' dash') : it.box ? K.rect(cx, y - 8, 10, 8, it.c) : K.line(cx, y - 3, cx + 14, y - 3, 'ln ' + it.c)); s += K.text(cx + 18, y, it.t, 'k-txt'); cx += 26 + it.t.length * 5.6 + (gap || 8); }); return s; };
  /** Histogram bins of xs in [lo, hi]. */
  K.bins = function (xs, nb, lo, hi) { return QC.histogram(xs, nb, lo, hi); };
  /** Colour for a value in a diverging (or sequential) map, as an inline style fill using theme tokens. */
  K.div = function (v, vmax, neg, pos) { var t = Math.max(-1, Math.min(1, v / (vmax || 1))), a = Math.round(Math.abs(t) * 20) * 5; return 'fill:color-mix(in oklab, var(' + (t < 0 ? (neg || '--c1') : (pos || '--c3')) + ') ' + a + '%, var(--surface))'; };
  K.seq = function (t, c) { var a = Math.round(Math.max(0, Math.min(1, t)) * 20) * 5; return 'fill:color-mix(in oklab, var(' + (c || '--c1') + ') ' + a + '%, var(--surface))'; };
  /** Heatmap of a rows×cols matrix (row-major). o: {x, y, cw, ch, vmax, neg, pos, seq, title(i,j,v), cls(i,j)} */
  K.heat = function (M, rows, cols, o) {
    var s = '', vmax = o.vmax; if (!vmax) { vmax = 0; for (var k = 0; k < M.length; k++) vmax = Math.max(vmax, Math.abs(M[k])); }
    for (var i = 0; i < rows; i++) for (var j = 0; j < cols; j++) {
      var v = M[i * cols + j], st = o.seq ? K.seq(Math.abs(v) / vmax, o.seq) : K.div(v, vmax, o.neg, o.pos);
      s += '<rect x="' + r2(o.x + j * o.cw) + '" y="' + r2(o.y + i * o.ch) + '" width="' + r2(o.cw) + '" height="' + r2(o.ch) + '" class="k-cell' + (o.cls ? ' ' + o.cls(i, j) : '') + '" style="' + st + '">' + (o.title ? '<title>' + esc(o.title(i, j, v)) + '</title>' : '') + '</rect>';
    }
    return s;
  };
  K.readouts = function (items) { return items.map(function (it) { return '<div class="' + (it[2] || '') + '"><b>' + esc(it[1]) + '</b><span>' + esc(it[0]) + '</span></div>'; }).join(''); };
  K.table = function (head, rows, hl) { return '<table class="lt"><thead><tr>' + head.map(function (h) { return '<th>' + esc(h) + '</th>'; }).join('') + '</tr></thead><tbody>' + rows.map(function (r, i) { return '<tr' + (hl && hl(r, i) ? ' class="hl"' : '') + '>' + r.map(function (c) { return '<td' + (typeof c === 'number' ? ' class="num"' : '') + '>' + (typeof c === 'number' ? esc(K.f(c, 3)) : c) + '</td>'; }).join('') + '</tr>'; }).join('') + '</tbody></table>'; };
  K.code = function (q, bits) { return QC.fmtCode(q, bits, prefs().codes); };
  /** Resolve a CSS custom property to a concrete colour (for canvas drawing). */
  K.css = function (name, el) { return getComputedStyle(el || document.documentElement).getPropertyValue(name).trim() || '#888'; };
  K.mix = function (c1, c2, t) { var a = hex(c1), b = hex(c2); if (!a || !b) return c1; return 'rgb(' + Math.round(a[0] + (b[0] - a[0]) * t) + ',' + Math.round(a[1] + (b[1] - a[1]) * t) + ',' + Math.round(a[2] + (b[2] - a[2]) * t) + ')'; };
  function hex(c) { c = c.trim(); var m; if ((m = /^#([0-9a-f]{6})$/i.exec(c))) return [parseInt(m[1].slice(0, 2), 16), parseInt(m[1].slice(2, 4), 16), parseInt(m[1].slice(4, 6), 16)]; if ((m = /^#([0-9a-f]{3})$/i.exec(c))) return [17 * parseInt(m[1][0], 16), 17 * parseInt(m[1][1], 16), 17 * parseInt(m[1][2], 16)]; if ((m = /rgba?\(([^)]+)\)/.exec(c))) { var p = m[1].split(/[ ,/]+/).map(parseFloat); return [p[0], p[1], p[2]]; } return null; }
  K.rgb = hex;

  // ======================================================= lab framework ==
  function parseQS(s) { var o = {}; (s || '').split('&').forEach(function (kv) { if (!kv) return; var i = kv.indexOf('='), k = decodeURIComponent(i < 0 ? kv : kv.slice(0, i)), v = i < 0 ? '1' : decodeURIComponent(kv.slice(i + 1)); o[k] = v; }); return o; }
  function coerce(spec, v) { if (spec.t === 'range' || spec.t === 'number') { var n = parseFloat(v); return isNaN(n) ? spec.v : n; } if (spec.t === 'check') return v === true || v === '1' || v === 'true'; return v; }
  function ctlHTML(c, id) {
    if (c.g) return '<div class="ctl-group">' + esc(c.g) + '</div>';
    var cid = id + '-' + c.k, lab = esc(c.l || c.k);
    if (c.t === 'range') return '<label class="ctl" data-k="' + c.k + '"><span>' + lab + '<output></output></span><input type="range" id="' + cid + '" min="' + c.min + '" max="' + c.max + '" step="' + (c.step || 1) + '"></label>';
    if (c.t === 'select') return '<label class="ctl" data-k="' + c.k + '"><span>' + lab + '</span><select id="' + cid + '">' + c.o.map(function (o) { return '<option value="' + esc(o[0]) + '">' + esc(o[1]) + '</option>'; }).join('') + '</select></label>';
    if (c.t === 'seg') return '<div class="ctl" data-k="' + c.k + '"><span>' + lab + '</span><div class="seg" role="radiogroup" aria-label="' + lab + '">' + c.o.map(function (o) { return '<button type="button" role="radio" data-v="' + esc(o[0]) + '">' + esc(o[1]) + '</button>'; }).join('') + '</div></div>';
    if (c.t === 'check') return '<label class="ctl chk" data-k="' + c.k + '"><input type="checkbox" id="' + cid + '"><span>' + lab + '</span></label>';
    if (c.t === 'number') return '<label class="ctl" data-k="' + c.k + '"><span>' + lab + '</span><input type="number" id="' + cid + '" step="' + (c.step || 'any') + '"' + (c.min != null ? ' min="' + c.min + '"' : '') + (c.max != null ? ' max="' + c.max + '"' : '') + '></label>';
    if (c.t === 'text') return '<label class="ctl" data-k="' + c.k + '"><span>' + lab + '</span><input type="text" id="' + cid + '" spellcheck="false"></label>';
    if (c.t === 'button') return '<div class="ctl" data-k="' + c.k + '"><span>' + lab + '</span><div class="seg">' + c.o.map(function (o) { return '<button type="button" data-act="' + esc(o[0]) + '">' + esc(o[1]) + '</button>'; }).join('') + '</div></div>';
    return '';
  }
  var counter = {};
  function mount(el) {
    var name = el.getAttribute('data-lab'), spec = LABS[name];
    if (!spec || el.__ql) return;
    if (!el.id) { counter[name] = (counter[name] || 0) + 1; el.id = 'lab-' + name + (counter[name] > 1 ? '-' + counter[name] : ''); }
    var id = el.id, defaults = {}, hide = (el.getAttribute('data-hide') || '').split(',').filter(Boolean), ctls = (spec.controls || []);
    ctls.forEach(function (c) { if (c.k && c.t !== 'button') defaults[c.k] = c.v; });
    if (spec.seed) defaults.seed = spec.seed === true ? 1 : spec.seed;
    var local = parseQS(el.getAttribute('data-set') || ''), base = Object.assign({}, defaults);
    Object.keys(local).forEach(function (k) { var c = ctls.filter(function (x) { return x.k === k; })[0]; base[k] = c ? coerce(c, local[k]) : (k === 'seed' ? +local[k] : local[k]); });
    var state = Object.assign({}, base);
    var h = location.hash.slice(1), qi = h.indexOf('?');
    if (qi > 0 && h.slice(0, qi) === id) { var hs = parseQS(h.slice(qi + 1)); Object.keys(hs).forEach(function (k) { var c = ctls.filter(function (x) { return x.k === k; })[0]; if (c) state[k] = coerce(c, hs[k]); else if (k === 'seed') state.seed = +hs[k]; }); }
    var title = el.getAttribute('data-title') || spec.title;
    var presets = spec.presets || [], tries = spec.tries || [];
    el.innerHTML = '<div class="lab-head"><span class="lab-k">Lab</span><span class="lab-t">' + esc(title) + '</span><span class="lab-tools">' +
      (presets.length ? '<select class="lt-preset" aria-label="Presets"><option value="">presets…</option>' + presets.map(function (p, i) { return '<option value="' + i + '">' + esc(p.n) + '</option>'; }).join('') + '</select>' : '') +
      (spec.seed ? '<button type="button" class="lt-seed" title="New random draw">⟳ reseed</button>' : '') +
      '<button type="button" class="lt-link" title="Copy a link to this exact configuration">⧉ link</button>' +
      '<button type="button" class="lt-export" title="Download the figure">↓ figure</button>' +
      '<button type="button" class="lt-csv" title="Download the data behind the figure" hidden>↓ data</button>' +
      '<button type="button" class="lt-reset" title="Back to this lab’s defaults">reset</button></span></div>' +
      '<div class="lab-body"><div class="lab-ctl">' + ctls.map(function (c) { return ctlHTML(c, id); }).join('') + '</div><div class="lab-view"><div class="lab-v"></div><div class="readouts"></div><p class="lab-insight"></p>' + (spec.note ? '<p class="lab-note">' + spec.note + '</p>' : '') + '</div></div>' +
      (tries.length ? '<div class="lab-tries"><span>Try</span>' + tries.map(function (t, i) { return '<button type="button" data-try="' + i + '"><i>' + (i + 1) + '</i>' + esc(t.t) + '</button>'; }).join('') + '</div>' : '');
    if (spec.wide || el.classList.contains('is-wide')) el.classList.add('is-wide');
    if (!ctls.length) $('.lab-ctl', el).remove();
    hide.forEach(function (k) { var c = $('.ctl[data-k="' + k + '"]', el); if (c) c.style.display = 'none'; });
    var view = $('.lab-v', el), ro = $('.readouts', el), ins = $('.lab-insight', el), csvBtn = $('.lt-csv', el);
    var ctx = { el: el, view: view, id: id, spec: spec, cache: {}, timer: null, raf: null, lastCsv: null, K: K, Q: QC };
    ctx.W = function (min, max) { var w = view.clientWidth || el.clientWidth || 640; return Math.round(Math.max(min || 320, Math.min(max || 760, w))); };
    ctx.memo = function (key, fn) { if (!(key in ctx.cache)) { var ks = Object.keys(ctx.cache); if (ks.length > 40) delete ctx.cache[ks[0]]; ctx.cache[key] = fn(); } return ctx.cache[key]; };
    ctx.prefs = prefs;
    ctx.code = K.code;
    ctx.stop = function () { if (ctx.raf) cancelAnimationFrame(ctx.raf); ctx.raf = null; if (ctx.timer) clearInterval(ctx.timer); ctx.timer = null; };
    /** Animation loop: fn(dt) returns false to stop. Honors the motion preference. */
    ctx.loop = function (fn, done) {
      ctx.stop(); var mo = prefs().motion;
      if (mo === 'off') { var guard = 0; while (fn(1) !== false && guard++ < 100000) {} if (done) done(); return; }
      var speed = mo === 'calm' ? 0.4 : 1, last = performance.now();
      var tick = function (t) { var dt = Math.min(64, t - last) * speed; last = t; if (fn(dt) === false) { ctx.raf = null; if (done) done(); return; } ctx.raf = requestAnimationFrame(tick); };
      ctx.raf = requestAnimationFrame(tick);
    };
    ctx.set = function (patch, silent) { Object.assign(state, patch); sync(); if (!silent) render(); };
    ctx.state = state;
    function sync() {
      ctls.forEach(function (c) {
        if (!c.k || c.g) return; var box = $('.ctl[data-k="' + c.k + '"]', el); if (!box) return;
        var v = state[c.k];
        if (c.t === 'range') { var inp = $('input', box); inp.value = v; $('output', box).textContent = c.f ? c.f(+v, state) : String(v); }
        else if (c.t === 'select') { $('select', box).value = v; }
        else if (c.t === 'seg') $$('button', box).forEach(function (b) { b.setAttribute('aria-checked', String(b.getAttribute('data-v') === String(v))); });
        else if (c.t === 'check') $('input', box).checked = !!v;
        else if (c.t === 'number' || c.t === 'text') { var ip = $('input', box); if (document.activeElement !== ip) ip.value = v; }
        if (c.show && hide.indexOf(c.k) === -1) box.style.display = c.show(state) ? '' : 'none';
      });
      $$('.lab-tries button', el).forEach(function (b) { var t = tries[+b.getAttribute('data-try')]; var on = Object.keys(t.s).every(function (k) { return String(state[k]) === String(t.s[k]); }); b.classList.toggle('on', on); });
    }
    var pending = false;
    function render() {
      if (pending) return; pending = true;
      requestAnimationFrame(function () {
        pending = false;
        try {
          var out = spec.render(state, ctx) || {};
          if (out.html != null) view.innerHTML = out.html;
          ro.innerHTML = out.read ? K.readouts(out.read) : ''; ro.style.display = out.read && out.read.length ? '' : 'none';
          ins.innerHTML = out.note || '';
          ctx.lastCsv = out.csv || null; csvBtn.hidden = !out.csv;
        } catch (e) { view.innerHTML = '<div class="lab-err">This lab hit an error: ' + esc(e.message) + '</div>'; if (window.console) console.error(e); }
      });
    }
    ctx.render = render;
    el.addEventListener('input', function (e) {
      var box = e.target.closest('.ctl'); if (!box) return; var k = box.getAttribute('data-k'), c = ctls.filter(function (x) { return x.k === k; })[0]; if (!c) return;
      if (c.t === 'range' || c.t === 'number') { var v = parseFloat(e.target.value); if (isNaN(v)) return; state[k] = v; }
      else if (c.t === 'text') state[k] = e.target.value;
      else if (c.t === 'check') state[k] = e.target.checked;
      else if (c.t === 'select') state[k] = e.target.value;
      if (c.on) c.on(state, ctx);
      sync(); render();
    });
    el.addEventListener('change', function (e) { if (e.target.tagName === 'SELECT' && e.target.closest('.ctl')) { var box = e.target.closest('.ctl'), k = box.getAttribute('data-k'), c = ctls.filter(function (x) { return x.k === k; })[0]; state[k] = e.target.value; if (c && c.on) c.on(state, ctx); sync(); render(); } });
    el.addEventListener('click', function (e) {
      var b = e.target.closest('button'); if (!b || !el.contains(b)) return;
      var box = b.closest('.ctl');
      if (box && b.hasAttribute('data-v')) { var k = box.getAttribute('data-k'), c = ctls.filter(function (x) { return x.k === k; })[0]; state[k] = b.getAttribute('data-v'); if (c && c.on) c.on(state, ctx); sync(); render(); return; }
      if (box && b.hasAttribute('data-act')) { if (spec.act) spec.act(b.getAttribute('data-act'), state, ctx); sync(); render(); return; }
      if (b.hasAttribute('data-try')) { var t = tries[+b.getAttribute('data-try')]; ctx.stop(); Object.assign(state, base, t.s); sync(); render(); return; }
      if (b.classList.contains('lt-seed')) { state.seed = ((state.seed || 1) % 997) + 1; ctx.cache = {}; render(); return; }
      if (b.classList.contains('lt-reset')) { ctx.stop(); Object.keys(state).forEach(function (k) { delete state[k]; }); Object.assign(state, base); ctx.cache = {}; sync(); render(); if (spec.reset) spec.reset(state, ctx); return; }
      if (b.classList.contains('lt-link')) {
        var diff = Object.keys(state).filter(function (k) { return String(state[k]) !== String(defaults[k]); }).map(function (k) { return encodeURIComponent(k) + '=' + encodeURIComponent(state[k] === true ? 1 : state[k] === false ? 0 : state[k]); }).join('&');
        var url = location.href.split('#')[0] + '#' + id + (diff ? '?' + diff : '');
        var ok = function () { b.textContent = '✓ copied'; b.classList.add('ok'); setTimeout(function () { b.textContent = '⧉ link'; b.classList.remove('ok'); }, 1500); };
        if (navigator.clipboard) navigator.clipboard.writeText(url).then(ok, function () { history.replaceState(null, '', url); ok(); }); else { history.replaceState(null, '', url); ok(); }
        return;
      }
      if (b.classList.contains('lt-export')) { exportFigure(view, (spec.file || name)); return; }
      if (b.classList.contains('lt-csv') && ctx.lastCsv) { download(name + '.csv', 'text/csv', ctx.lastCsv.map(function (r) { return r.map(function (c) { return typeof c === 'string' && /[,"]/.test(c) ? '"' + c.replace(/"/g, '""') + '"' : c; }).join(','); }).join('\n')); return; }
    });
    $$('.lt-preset', el).forEach(function (s) { s.addEventListener('change', function () { var p = presets[+s.value]; if (p) { ctx.stop(); Object.assign(state, base, p.s); ctx.cache = {}; sync(); render(); } s.value = ''; }); });
    if (spec.init) spec.init(state, ctx);
    sync();
    el.__ql = ctx; mounted.push(ctx);
    return ctx;
  }
  function download(name, type, data) { var a = document.createElement('a'), blob = data instanceof Blob ? data : new Blob([data], { type: type }); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 500); }
  /** Export the lab's first figure: canvas → PNG; SVG → standalone SVG with computed colours inlined. */
  function exportFigure(view, name) {
    var cv = $('canvas', view);
    if (cv) { cv.toBlob(function (b) { download(name + '.png', 'image/png', b); }); return; }
    var svg = $('svg', view); if (!svg) return;
    var clone = svg.cloneNode(true), src = $$('*', svg), dst = $$('*', clone);
    var props = ['fill', 'stroke', 'stroke-width', 'stroke-dasharray', 'opacity', 'fill-opacity', 'stroke-opacity', 'font-family', 'font-size', 'font-weight', 'text-anchor'];
    src.forEach(function (n, i) { var cs = getComputedStyle(n), st = ''; props.forEach(function (p) { var v = cs.getPropertyValue(p); if (v) st += p + ':' + v + ';'; }); dst[i].setAttribute('style', st); dst[i].removeAttribute('class'); });
    clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    var bg = getComputedStyle(view.closest('.lab')).backgroundColor, vb = (clone.getAttribute('viewBox') || '0 0 640 300').split(' ');
    clone.insertBefore(Object.assign(document.createElementNS('http://www.w3.org/2000/svg', 'rect'), {}), clone.firstChild);
    var r = clone.firstChild; r.setAttribute('x', vb[0]); r.setAttribute('y', vb[1]); r.setAttribute('width', vb[2]); r.setAttribute('height', vb[3]); r.setAttribute('style', 'fill:' + bg);
    download(name + '.svg', 'image/svg+xml', '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone));
  }

  // ---------------------------------------------------------- mounting
  var io = 'IntersectionObserver' in window ? new IntersectionObserver(function (es) {
    es.forEach(function (e) { if (e.isIntersecting) { var c = e.target.__ql; if (c && !c.shown) { c.shown = true; c.render(); } io.unobserve(e.target); } });
  }, { rootMargin: '600px 0px' }) : null;
  function mountAll(root) {
    $$('.lab[data-lab]', root).forEach(function (el) {
      var c = mount(el); if (!c) return;
      if (io) io.observe(el); else { c.shown = true; c.render(); }
    });
  }
  var rz = null;
  function rerenderVisible() { mounted.forEach(function (c) { if (c.shown && c.el.offsetParent) c.render(); }); }
  window.addEventListener('resize', function () { clearTimeout(rz); rz = setTimeout(rerenderVisible, 160); });
  document.addEventListener('ql:prefs', function () { mounted.forEach(function (c) { if (c.shown) c.render(); }); });
  document.addEventListener('ql:rungs', function () { setTimeout(rerenderVisible, 30); });
  window.QL = window.QL || {};
  window.QL.lab = function (name, spec) { LABS[name] = spec; };
  window.QL.K = K;
  window.QL.mountAll = mountAll;
  window.QL.labs = LABS;
  window.QL.mounted = mounted;
  document.addEventListener('DOMContentLoaded', function () { mountAll(document); });
})();
