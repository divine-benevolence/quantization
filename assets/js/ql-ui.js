/* ==========================================================================
   Quantization — site chrome (vanilla JS, no dependencies)
   preferences · the depth ladder (rungs, map, rail) · contents rail with
   per-rung TOC · read tracking · quantized progress · tables, code bars,
   algorithm steppers · search palette. Degrades to plain HTML.
   ========================================================================== */
(function () {
  'use strict';
  var QL = window.QL || { base: '', path: '/', n: '', home: false, chapter: false, chapters: [] };
  var doc = document.documentElement;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var store = {
    get: function (k, d) { try { var v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set: function (k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
    del: function (k) { try { localStorage.removeItem(k); } catch (e) {} }
  };
  var norm = function (p) { return (p || '/').replace(/\.html$/, '').replace(/\/index$/, '/').replace(/\/$/, '') || '/'; };
  var here = norm(QL.path);
  var chapterPaths = (QL.chapters || []).map(norm);
  var UI = window.QLUI = {};

  // ------------------------------------------------------- preferences
  var CODE_THEMES = [
    { v: 'auto', name: 'Match page', bg: 'var(--cd-bg)', fg: 'var(--cd-fg)' },
    { v: 'porcelain', name: 'Porcelain', bg: '#F6F8FA', fg: '#1F2328', k: '#CF222E', s: '#0A3069', c: '#6E7781' },
    { v: 'parchment', name: 'Parchment', bg: '#EFE7D8', fg: '#3B3328', k: '#9A3B2A', s: '#4F7A28', c: '#8C8070' },
    { v: 'solarized', name: 'Solarized', bg: '#FDF6E3', fg: '#586E75', k: '#859900', s: '#2AA198', c: '#93A1A1' },
    { v: 'nord', name: 'Nord', bg: '#2E3440', fg: '#D8DEE9', k: '#81A1C1', s: '#A3BE8C', c: '#6F7B94' },
    { v: 'gruvbox', name: 'Gruvbox', bg: '#282828', fg: '#EBDBB2', k: '#FB4934', s: '#B8BB26', c: '#928374' },
    { v: 'tokyo', name: 'Tokyo Night', bg: '#1A1B26', fg: '#C0CAF5', k: '#BB9AF7', s: '#9ECE6A', c: '#565F89' },
    { v: 'monokai', name: 'Monokai', bg: '#272822', fg: '#F8F8F2', k: '#F92672', s: '#E6DB74', c: '#8F8A70' }
  ];
  var DEFAULTS = { theme: 'graph', accent: 'auto', code: 'auto', size: 'm', prose: 'serif', measure: 'normal', figs: 'lattice', codes: 'dec', motion: 'full', grid: 'on', rungs: 'color' };
  var saved = store.get('ql-prefs', {});
  if (!saved.theme && window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches) saved.theme = 'slate';
  var prefs = Object.assign({}, DEFAULTS, saved);
  var THEME_COLOR = { graph: '#F4F5F8', paper: '#F3EEE4', slate: '#10131A', ink: '#000000', blueprint: '#0E2A4C', phosphor: '#07120A', amber: '#140C03', solder: '#0B2A21', neon: '#0D0720' };
  function applyPrefs() {
    Object.keys(DEFAULTS).forEach(function (k) { doc.setAttribute('data-' + k, prefs[k]); });
    var m = $('meta[name="theme-color"]'); if (m) m.setAttribute('content', THEME_COLOR[prefs.theme] || THEME_COLOR.graph);
    $$('[data-pref]').forEach(function (g) {
      $$('[data-v]', g).forEach(function (b) { b.setAttribute('aria-checked', String(b.getAttribute('data-v') === prefs[g.getAttribute('data-pref')])); });
    });
    $$('.cb-menu button[data-v]').forEach(function (b) { b.setAttribute('aria-checked', String(b.getAttribute('data-v') === prefs.code)); });
    document.dispatchEvent(new CustomEvent('ql:prefs', { detail: prefs }));
  }
  function setPref(k, v) { prefs[k] = v; var s = store.get('ql-prefs', {}); s[k] = v; store.set('ql-prefs', s); applyPrefs(); }
  UI.prefs = prefs; UI.setPref = setPref;

  var THEMES = [
    { v: 'graph', name: 'Graph', bg: '#F4F5F8', ink: '#14161B', acc: '#2B4FD8', fx: 'linear-gradient(rgba(40,70,160,.3) 1px, transparent 1px), linear-gradient(90deg, rgba(40,70,160,.3) 1px, transparent 1px)', fxs: '5px 5px' },
    { v: 'paper', name: 'Paper', bg: '#F3EEE4', ink: '#2A251E', acc: '#2B4FD8' },
    { v: 'slate', name: 'Slate', bg: '#10131A', ink: '#E7EAF0', acc: '#93A9FF' },
    { v: 'ink', name: 'Ink', bg: '#000000', ink: '#F3F3F3', acc: '#93A9FF' },
    { v: 'blueprint', name: 'Blueprint', bg: '#0E2A4C', ink: '#EEF4FF', acc: '#FFD27A', fx: 'linear-gradient(rgba(150,190,255,.35) 1px, transparent 1px), linear-gradient(90deg, rgba(150,190,255,.35) 1px, transparent 1px)', fxs: '5px 5px' },
    { v: 'phosphor', name: 'Phosphor', bg: '#07120A', ink: '#C9F5D0', acc: '#4DFF88', fx: 'repeating-linear-gradient(0deg, rgba(0,0,0,.35) 0, rgba(0,0,0,.35) 1px, transparent 1px, transparent 3px)', fxs: 'auto' },
    { v: 'amber', name: 'Amber', bg: '#140C03', ink: '#FFE2A8', acc: '#FFB000', fx: 'repeating-linear-gradient(0deg, rgba(0,0,0,.35) 0, rgba(0,0,0,.35) 1px, transparent 1px, transparent 3px)', fxs: 'auto' },
    { v: 'solder', name: 'Solder', bg: '#0B2A21', ink: '#F0ECDC', acc: '#E3B341', fx: 'radial-gradient(circle at center, rgba(227,179,65,.55) 1px, transparent 1.4px)', fxs: '5px 5px' },
    { v: 'neon', name: 'Neon', bg: '#0D0720', ink: '#F5ECFF', acc: '#FF5FA8', fx: 'radial-gradient(40px 24px at 15% 0%, rgba(255,95,168,.55), transparent 70%), radial-gradient(40px 24px at 100% 0%, rgba(61,235,208,.4), transparent 70%)', fxs: 'auto' }
  ];
  var thBox = $('.themegrid');
  if (thBox) THEMES.forEach(function (t) {
    var b = document.createElement('button'); b.type = 'button'; b.className = 'th-opt'; b.setAttribute('role', 'radio'); b.setAttribute('data-v', t.v);
    b.style.setProperty('--pb', t.bg); b.style.setProperty('--pi', t.ink); b.style.setProperty('--pa', t.acc);
    if (t.fx) { b.style.setProperty('--pfx', t.fx); b.style.setProperty('--pfs', t.fxs || 'auto'); }
    b.innerHTML = '<span class="th-pv"><i></i><i></i><b></b></span><span class="th-n">' + t.name + '</span>';
    thBox.appendChild(b);
  });
  var ctBox = $('.codethemes');
  if (ctBox) CODE_THEMES.forEach(function (t) {
    var b = document.createElement('button'); b.type = 'button'; b.className = 'ct-opt'; b.setAttribute('role', 'radio'); b.setAttribute('data-v', t.v);
    b.style.setProperty('--ctb', t.bg); b.style.setProperty('--ctf', t.fg);
    b.style.setProperty('--ctk', t.k || 'var(--cd-k)'); b.style.setProperty('--cts', t.s || 'var(--cd-s)'); b.style.setProperty('--ctc', t.c || 'var(--cd-c)');
    b.innerHTML = '<b>def</b> q(x): <span>"int4"</span><em>' + t.name + '</em>';
    ctBox.appendChild(b);
  });
  $$('[data-pref]').forEach(function (g) {
    g.addEventListener('click', function (e) {
      var b = e.target.closest('[data-v]'); if (!b || !g.contains(b)) return;
      setPref(g.getAttribute('data-pref'), b.getAttribute('data-v'));
    });
  });
  var pfDefaults = $('#pfDefaults');
  if (pfDefaults) pfDefaults.addEventListener('click', function () { store.del('ql-prefs'); store.del('ql-rungs'); store.del('ql-qbits'); prefs = Object.assign({}, DEFAULTS); UI.prefs = prefs; applyPrefs(); setRungs('012345'); setQbits(3); });

  var prefsBtn = $('#prefsOpen'), prefsBox = $('#prefs'), depthBtn = $('#depthOpen');
  function openPrefs(open, focusDepth) {
    if (!prefsBox) return;
    prefsBox.hidden = !open; if (prefsBtn) prefsBtn.setAttribute('aria-expanded', String(open));
    if (open) { paintProgress(); if (focusDepth) { prefsBox.scrollTop = 0; var t = $('#rungToggles button'); if (t) t.focus(); } }
  }
  if (prefsBtn) prefsBtn.addEventListener('click', function (e) { e.stopPropagation(); openPrefs(prefsBox.hidden); });
  if (depthBtn) depthBtn.addEventListener('click', function (e) { e.stopPropagation(); openPrefs(prefsBox.hidden, true); });
  document.addEventListener('click', function (e) {
    if (prefsBox && !prefsBox.hidden && !prefsBox.contains(e.target) && e.target !== prefsBtn && !(depthBtn && depthBtn.contains(e.target))) openPrefs(false);
    $$('.cb-menu').forEach(function (m) { if (!m.hidden && !m.parentNode.contains(e.target)) m.hidden = true; });
  });

  // ------------------------------------------------------ the depth ladder
  var RUNGS = [
    { n: 'Story', d: 'as you would tell it to a six-year-old' },
    { n: 'Picture', d: 'the intuition — pictures, no equations' },
    { n: 'Mechanism', d: 'how it actually works, with real numbers' },
    { n: 'Derivation', d: 'the mathematics, every step checked' },
    { n: 'Practice', d: 'code, tools, hardware and failure modes' },
    { n: 'Frontier', d: 'the research edge and the open questions' }
  ];
  UI.RUNGS = RUNGS;
  var PRESETS = { '01': 'Curious', '0124': 'Engineer', '1234': 'Practitioner', '012345': 'All rungs' };
  var rungsOn = String(store.get('ql-rungs', '012345'));
  var localOverride = {}; // rung index → true (forced open on this page)
  function rungEnabled(r) { return rungsOn.indexOf(String(r)) !== -1 || localOverride[r]; }
  function setRungs(s) {
    s = s.split('').filter(function (c, i, a) { return /[0-5]/.test(c) && a.indexOf(c) === i; }).sort().join('');
    if (!s) s = '0';
    rungsOn = s; store.set('ql-rungs', s); localOverride = {};
    paintDepth(); applyRungs();
  }
  UI.setRungs = setRungs;
  function paintDepth() {
    $$('#rungToggles button').forEach(function (b) { b.setAttribute('aria-pressed', String(rungsOn.indexOf(b.getAttribute('data-r')) !== -1)); });
    $$('#depthPresets button').forEach(function (b) { b.setAttribute('aria-pressed', String(b.getAttribute('data-set') === rungsOn)); });
    $$('#depthGlyph i').forEach(function (g, i) { g.classList.toggle('on', rungsOn.indexOf(String(i)) !== -1); });
    var nm = $('#depthName'); if (nm) nm.textContent = PRESETS[rungsOn] || ('Rungs ' + rungsOn.split('').join('·'));
  }
  var rt = $('#rungToggles');
  if (rt) rt.addEventListener('click', function (e) {
    var b = e.target.closest('button[data-r]'); if (!b) return;
    var r = b.getAttribute('data-r');
    setRungs(rungsOn.indexOf(r) !== -1 ? rungsOn.replace(r, '') : rungsOn + r);
  });
  var dp = $('#depthPresets');
  if (dp) dp.addEventListener('click', function (e) { var b = e.target.closest('button[data-set]'); if (b) setRungs(b.getAttribute('data-set')); });

  // ---------------------------------------------- quantized progress bar
  var qbits = +store.get('ql-qbits', 3) || 3;
  var qprog = $('#qprog'), qtag = $('#qprogTag');
  function buildQprog() {
    if (!qprog) return;
    var n = Math.pow(2, qbits); qprog.style.setProperty('--qn', n); qprog.innerHTML = '';
    for (var i = 0; i < n; i++) qprog.appendChild(document.createElement('i'));
    $$('#qbitsSeg button').forEach(function (b) { b.setAttribute('aria-checked', String(+b.getAttribute('data-q') === qbits)); });
  }
  function setQbits(b) { qbits = b; store.set('ql-qbits', b); buildQprog(); onScroll(); }
  var qs = $('#qbitsSeg'); if (qs) qs.addEventListener('click', function (e) { var b = e.target.closest('[data-q]'); if (b) setQbits(+b.getAttribute('data-q')); });

  // --------------------------------------------------------- navigator
  var navBtn = $('#navToggle'), scrim = $('#scrim');
  var desktop = function () { return window.innerWidth >= 1180; };
  function setNav(open, persist) {
    document.body.classList.toggle('rf-open', open);
    if (scrim) scrim.hidden = !(open && !desktop());
    if (navBtn) navBtn.setAttribute('aria-expanded', String(open));
    if (persist && desktop()) store.set('ql-rf-closed', !open);
  }
  setNav(desktop() && !store.get('ql-rf-closed', false) && !document.body.classList.contains('is-wide'), false);
  if (navBtn) navBtn.addEventListener('click', function () { setNav(!document.body.classList.contains('rf-open'), true); });
  if (scrim) scrim.addEventListener('click', function () { setNav(false, false); });
  var curItem = $('.rf-item.is-here'), rfList = $('#rfList');
  if (curItem && rfList) rfList.scrollTop = Math.max(0, curItem.offsetTop - 120);
  var filter = $('#navFilter');
  if (filter) {
    filter.addEventListener('input', function () {
      var q = filter.value.trim().toLowerCase(), part = null, hit = false;
      $$('#rfList > li').forEach(function (li) {
        if (li.classList.contains('rf-part')) { if (part) part.classList.toggle('filtered-out', q !== '' && !hit); part = li; hit = false; return; }
        var ok = q === '' || li.textContent.toLowerCase().indexOf(q) !== -1;
        li.classList.toggle('filtered-out', !ok); if (ok) hit = true;
      });
      if (part) part.classList.toggle('filtered-out', q !== '' && !hit);
    });
    filter.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { var a = $('#rfList .rf-item:not(.filtered-out) a'); if (a) location.href = a.href; }
      if (e.key === 'Escape') { filter.value = ''; filter.dispatchEvent(new Event('input')); filter.blur(); }
    });
  }

  // ---------------------------------------------------- content polish
  var content = $('#content');
  var slug = function (s) { return s.toLowerCase().replace(/<[^>]+>/g, '').replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '-').slice(0, 64); };
  if (content) {
    $$('p', content).forEach(function (p) { if (/^←\s*Back to (the )?(Table of )?Contents/i.test(p.textContent.trim())) p.classList.add('backlink'); });
    var h1 = $('h1', content);
    if (h1) { var nx = h1.nextElementSibling; if (nx && nx.tagName === 'BLOCKQUOTE') nx.classList.add('epi'); }
    $$('table', content).forEach(function (t) {
      if (t.closest('.lab, .table-wrap')) return;
      var w = document.createElement('div'); w.className = 'table-wrap';
      var ths = $$('thead th', t);
      if (ths.length && ths.every(function (th) { return th.textContent.trim() === ''; })) w.classList.add('fact');
      var prev = t.previousElementSibling, hd = null, el = t;
      while (el && !hd) { el = el.previousElementSibling; if (el && /^H2$/.test(el.tagName)) hd = el; }
      if (hd && /references|sources/i.test(hd.textContent)) w.classList.add('refs');
      if ($$('th', t).length > 6) w.classList.add('wide');
      t.parentNode.insertBefore(w, t); w.appendChild(t);
    });
    $$('h2', content).forEach(function (h) {
      if (/key takeaways/i.test(h.textContent)) { h.classList.add('h-end'); var ul = h.nextElementSibling; if (ul && ul.tagName === 'UL') ul.classList.add('takeaways'); }
      if (/^(references|check yourself|sources)/i.test(h.textContent.trim())) h.classList.add('h-end');
    });
    $$('h2, h3', content).forEach(function (h) {
      if (h.closest('.lab, .hs-head')) return;
      if (!h.id) h.id = slug(h.textContent);
      var a = document.createElement('a'); a.className = 'anchor'; a.href = '#' + h.id; a.setAttribute('aria-label', 'Link to this section'); a.textContent = '#'; h.appendChild(a);
    });
  }

  // ---------------------------------------------- rungs: sections & banner
  var rungSecs = [];
  if (content) {
    var markers = $$('#content > .rung');
    markers.forEach(function (mk, idx) {
      var r = Math.max(0, Math.min(5, +mk.getAttribute('data-r') || 0));
      var sec = document.createElement('section'); sec.className = 'rung-sec rung-' + r; sec.setAttribute('data-r', r);
      sec.id = mk.id || ('rung-' + r + (idx ? '-' + idx : ''));
      var title = mk.getAttribute('data-t') || mk.textContent.trim() || RUNGS[r].n;
      mk.parentNode.insertBefore(sec, mk);
      var node = mk.nextSibling;
      while (node) {
        var nxt = node.nextSibling;
        if (node.nodeType === 1 && (node.classList.contains('rung') || node.classList.contains('rung-end') || (node.tagName === 'H2' && node.classList.contains('h-end')))) break;
        sec.appendChild(node); node = nxt;
      }
      mk.parentNode.removeChild(mk);
      var stair = ''; for (var i = 0; i < 6; i++) stair += '<i' + (i <= r ? ' class="on"' : '') + '></i>';
      var band = document.createElement('div'); band.className = 'rung-band';
      band.innerHTML = '<span class="rung-stair" aria-hidden="true">' + stair + '</span><span class="rung-txt"><span class="rung-k">Rung ' + r + ' · ' + RUNGS[r].n + '</span><span class="rung-n"></span><span class="rung-d">' + RUNGS[r].d + '</span></span><span class="rung-act"><button type="button" class="rb-toggle"></button></span>';
      band.querySelector('.rung-n').textContent = title;
      sec.insertBefore(band, sec.firstChild);
      band.querySelector('.rb-toggle').addEventListener('click', function () {
        if (sec.classList.contains('is-off')) localOverride[r] = true;
        else if (rungsOn.indexOf(String(r)) !== -1) { setRungs(rungsOn.replace(String(r), '')); return; }
        else localOverride[r] = false;
        applyRungs();
      });
      $$('h2', sec).forEach(function (h) { h.setAttribute('data-rung', 'R' + r + ' · ' + RUNGS[r].n); });
      rungSecs.push({ el: sec, r: r, title: title });
    });
    $$('#content > .rung-end').forEach(function (e) { e.parentNode.removeChild(e); });
    var cr = $('#chRungs');
    if (cr) { if (rungSecs.length) cr.innerHTML = '<b>' + rungSecs.length + '</b> rungs · Story → ' + RUNGS[rungSecs[rungSecs.length - 1].r].n; else cr.parentNode.removeChild(cr); }
  }
  // ladder map under the epigraph
  var map = null;
  if (rungSecs.length > 1) {
    map = document.createElement('nav'); map.className = 'ladder-map'; map.setAttribute('aria-label', 'The rungs of this chapter');
    for (var r = 0; r < 6; r++) {
      var rs = rungSecs.filter(function (x) { return x.r === r; })[0];
      var a = document.createElement('a'); a.className = 'lm-step rung-' + r + (rs ? '' : ' absent');
      if (rs) { a.href = '#' + rs.el.id; a.innerHTML = '<span class="lm-k">' + r + ' · ' + RUNGS[r].n + '</span><span class="lm-t"></span>'; a.querySelector('.lm-t').textContent = rs.title; rs.map = a; }
      map.appendChild(a);
    }
    var epi = $('#content > blockquote.epi') || $('#content > h1');
    if (epi) epi.parentNode.insertBefore(map, epi.nextSibling);
  }
  // the rail
  var rail = $('#rail');
  if (rail && rungSecs.length) rungSecs.forEach(function (rs) {
    var a = document.createElement('a'); a.href = '#' + rs.el.id; a.className = 'rung-' + rs.r;
    a.innerHTML = '<i></i><span>' + rs.r + ' · ' + RUNGS[rs.r].n + ' — </span>';
    a.querySelector('span').textContent += rs.title;
    rail.appendChild(a); rs.rail = a;
  });
  function applyRungs() {
    rungSecs.forEach(function (rs) {
      var on = rungEnabled(rs.r) && localOverride[rs.r] !== false;
      rs.el.classList.toggle('is-off', !on);
      var b = rs.el.querySelector('.rb-toggle'); if (b) b.textContent = on ? 'Skip this rung' : 'Show it here';
      if (rs.map) rs.map.classList.toggle('off', !on);
      if (rs.rail) rs.rail.classList.toggle('off', !on);
    });
    $$('#rfToc li[data-r]').forEach(function (li) { var r = +li.getAttribute('data-r'); li.classList.toggle('off', !(rungEnabled(r) && localOverride[r] !== false)); });
    onScroll();
    document.dispatchEvent(new CustomEvent('ql:rungs', { detail: rungsOn }));
  }
  // anchor into a hidden rung → open it
  function revealHash() {
    var id = decodeURIComponent(location.hash.slice(1).split('?')[0]); if (!id) return;
    var t = document.getElementById(id); if (!t) return;
    var sec = t.closest('.rung-sec');
    if (sec && sec.classList.contains('is-off')) { localOverride[+sec.getAttribute('data-r')] = true; applyRungs(); setTimeout(function () { t.scrollIntoView(); }, 30); }
  }
  window.addEventListener('hashchange', revealHash);

  // ------------------------------------------------------- per-page TOC
  var toc = $('#rfToc'), tocLinks = [];
  if (toc && content) {
    var lastR = -1;
    $$('h2', content).forEach(function (h) {
      if (h.closest('.lab')) return;
      var sec = h.closest('.rung-sec'), r = sec ? +sec.getAttribute('data-r') : -1;
      if (r !== lastR && r >= 0) { var g = document.createElement('li'); g.className = 'rt-rung'; g.setAttribute('data-r', r); g.textContent = r + ' · ' + RUNGS[r].n; toc.appendChild(g); lastR = r; }
      var li = document.createElement('li'); if (r >= 0) li.setAttribute('data-r', r);
      var a = document.createElement('a'); a.href = '#' + h.id; a.textContent = h.textContent.replace(/#$/, '').trim();
      li.appendChild(a); toc.appendChild(li); tocLinks.push({ a: a, h: h });
    });
  }

  // ------------------------------------------------- reading state
  var READ_KEY = 'ql-read';
  function readState() { return store.get(READ_KEY, {}); }
  function saveRead(st) { store.set(READ_KEY, st); }
  var rs0 = readState()[here] || { s: 0, done: false };
  var seenMask = rs0.s || 0;
  function paintMeters() {
    var st = readState(), nread = 0;
    $$('.rf-item.is-ch a, .part li a').forEach(function (a) {
      var p = norm(a.getAttribute('data-path') || ''), e = st[p] || {};
      var li = a.closest('li'); if (li) li.classList.toggle('is-read', !!e.done);
      $$('.rf-meter i', a).forEach(function (i, k) { i.classList.toggle('on', !!e.done || !!((e.s || 0) & (1 << k))); });
    });
    var cells = chapterPaths.map(function (p) { var e = st[p] || {}; if (e.done) nread++; return e.done ? 'on' : (e.s ? 'half' : ''); });
    ['#rfWord', '#pfWord'].forEach(function (sel) { var w = $(sel); if (!w) return; w.innerHTML = cells.map(function (c) { return '<i class="' + c + '"></i>'; }).join(''); });
    var c1 = $('#rfCount'); if (c1) c1.textContent = nread + '/' + chapterPaths.length + ' read';
    var c2 = $('#pfCount'); if (c2) c2.textContent = nread + ' of ' + chapterPaths.length + ' chapters read';
    var mr = $('#markRead'); if (mr) { var d = !!(st[here] || {}).done; mr.setAttribute('aria-pressed', String(d)); $('.mr-t', mr).textContent = d ? 'Read — click to unmark' : 'Mark chapter as read'; }
  }
  function paintProgress() { paintMeters(); }
  function markRungSeen(r) {
    if (seenMask & (1 << r)) return;
    seenMask |= (1 << r);
    var st = readState(), e = st[here] || {}; e.s = seenMask;
    var need = rungSecs.filter(function (x) { return rungEnabled(x.r); }).every(function (x) { return seenMask & (1 << x.r); });
    if (need && rungSecs.length) e.done = true;
    st[here] = e; saveRead(st); paintMeters();
  }
  var mark = $('#markRead');
  if (mark) mark.addEventListener('click', function () { var st = readState(), e = st[here] || {}; e.done = !e.done; st[here] = e; saveRead(st); paintMeters(); });
  function confirmReset(btn) {
    if (!btn) return;
    btn.addEventListener('click', function () {
      if (!btn.classList.contains('confirm')) { btn.classList.add('confirm'); btn.dataset.t = btn.textContent; btn.textContent = 'Click again to clear'; setTimeout(function () { btn.classList.remove('confirm'); btn.textContent = btn.dataset.t; }, 3000); return; }
      store.del(READ_KEY); seenMask = 0; btn.classList.remove('confirm'); btn.textContent = btn.dataset.t; paintMeters();
    });
  }
  confirmReset($('#rfReset')); confirmReset($('#pfReset'));

  // --------------------------------------------------- scroll: everything
  var ticking = false;
  function onScroll() {
    if (ticking) return; ticking = true;
    requestAnimationFrame(function () {
      ticking = false;
      var y = window.scrollY, vh = window.innerHeight, H = document.documentElement.scrollHeight - vh;
      var p = H > 0 ? Math.min(1, Math.max(0, y / H)) : 0;
      if (qprog) {
        var n = Math.pow(2, qbits), lvl = p > 0.995 ? n : Math.floor(p * n);
        $$('i', qprog).forEach(function (c, i) { c.classList.toggle('on', i < lvl); });
        if (qtag) qtag.textContent = 'x_q = ⌊p·2^b⌋ = ' + lvl + ' of ' + n + ' · ' + qbits + '-bit progress';
      }
      rungSecs.forEach(function (rs) {
        var b = rs.el.getBoundingClientRect(), tot = b.height || 1;
        var f = Math.min(1, Math.max(0, (vh * 0.6 - b.top) / tot));
        var q = Math.round(f * 4) / 4;
        if (rs.rail) { rs.rail.style.setProperty('--p', (q * 100) + '%'); rs.rail.classList.toggle('cur', b.top < vh * 0.5 && b.bottom > vh * 0.5); }
        if (rs.map) rs.map.style.setProperty('--h', (q * 100) + '%');
        if (b.bottom < vh * 0.95 && !rs.el.classList.contains('is-off') && b.height > 0) markRungSeen(rs.r);
      });
      var cur = null;
      tocLinks.forEach(function (t) { var top = t.h.getBoundingClientRect().top; if (top < vh * 0.3 && t.h.offsetParent) cur = t; if (top < vh * 0.9 && t.h.offsetParent) t.a.classList.add('seen'); });
      tocLinks.forEach(function (t) { t.a.classList.toggle('cur', t === cur); });
    });
  }
  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll);

  // --------------------------------------------------------- code bars
  var LANG = { python: 'Python', py: 'Python', bash: 'Shell', sh: 'Shell', shell: 'Shell', console: 'Shell', text: 'Output', yaml: 'YAML', json: 'JSON', c: 'C', cpp: 'C++', cuda: 'CUDA', toml: 'TOML', diff: 'Diff', javascript: 'JS', js: 'JS', plaintext: 'Text' };
  $$('#content div.highlighter-rouge').forEach(function (blk) {
    if (blk.closest('.lab')) return;
    var m = /language-(\w+)/.exec(blk.className), lang = m ? m[1] : 'text';
    if (lang === 'text' || lang === 'plaintext') { var prev = blk.previousElementSibling; if (prev && prev.classList.contains('highlighter-rouge')) blk.classList.add('is-output'); }
    var bar = document.createElement('div'); bar.className = 'code-bar';
    bar.innerHTML = '<span class="cb-lang">' + (LANG[lang] || lang) + '</span><button class="cb-btn cb-theme" type="button" aria-label="Code theme"><span class="cb-dot"></span>theme</button><button class="cb-btn cb-copy" type="button">copy</button><div class="cb-menu" hidden></div>';
    blk.insertBefore(bar, blk.firstChild);
    var menu = $('.cb-menu', bar);
    CODE_THEMES.forEach(function (t) { var b = document.createElement('button'); b.type = 'button'; b.setAttribute('data-v', t.v); b.innerHTML = '<i class="sw" style="background:' + t.bg + '"></i>' + t.name; menu.appendChild(b); });
    $('.cb-theme', bar).addEventListener('click', function (e) { e.stopPropagation(); menu.hidden = !menu.hidden; });
    menu.addEventListener('click', function (e) { var b = e.target.closest('[data-v]'); if (b) { setPref('code', b.getAttribute('data-v')); menu.hidden = true; } });
    $('.cb-copy', bar).addEventListener('click', function () {
      var code = $('pre', blk), btn = this; if (!code) return;
      var txt = code.innerText;
      var done = function () { btn.textContent = 'copied'; btn.classList.add('ok'); setTimeout(function () { btn.textContent = 'copy'; btn.classList.remove('ok'); }, 1400); };
      if (navigator.clipboard) navigator.clipboard.writeText(txt).then(done, done); else done();
    });
  });
  $$('details.code-fold > summary').forEach(function (s) {
    var m = /\(([^)]*lines?)\)\s*$/.exec(s.textContent);
    if (m && !s.querySelector('span')) { s.innerHTML = s.innerHTML.replace(/\(([^)]*lines?)\)\s*$/, '<span>$1</span>'); }
  });

  // ------------------------------------------------- algorithm steppers
  $$('figure.algo').forEach(function (fig, fi) {
    var lines = $$('.algo-lines li', fig); if (!lines.length) return;
    var note = $('.an-t', fig), pos = $('.algo-pos', fig), intro = fig.getAttribute('data-intro') || (note ? note.innerHTML : '');
    var step = -1, timer = null;
    function show(k) {
      step = Math.max(-1, Math.min(lines.length - 1, k));
      lines.forEach(function (li, i) { li.classList.toggle('on', i === step); li.classList.toggle('done', i < step); });
      if (note) note.innerHTML = step < 0 ? intro : (lines[step].getAttribute('data-note') || '');
      if (pos) pos.textContent = (step + 1) + ' / ' + lines.length;
      fig.dispatchEvent(new CustomEvent('ql:step', { detail: step, bubbles: true }));
    }
    lines.forEach(function (li, i) { li.addEventListener('click', function () { stop(); show(i); }); });
    function stop() { if (timer) { clearInterval(timer); timer = null; var pb = $('[data-a="play"]', fig); if (pb) pb.textContent = '▶'; } }
    fig.addEventListener('click', function (e) {
      var b = e.target.closest('[data-a]'); if (!b) return;
      var a = b.getAttribute('data-a');
      if (a === 'prev') { stop(); show(step - 1); }
      if (a === 'next') { stop(); show(step + 1); }
      if (a === 'reset') { stop(); show(-1); }
      if (a === 'play') {
        if (timer) { stop(); return; }
        b.textContent = '❚❚';
        var ms = prefs.motion === 'calm' ? 2600 : prefs.motion === 'off' ? 0 : 1500;
        if (!ms) { show(lines.length - 1); stop(); return; }
        if (step >= lines.length - 1) show(-1);
        timer = setInterval(function () { if (step >= lines.length - 1) stop(); else show(step + 1); }, ms);
      }
    });
    show(-1);
  });

  // ------------------------------------------------------------ search
  var pal = $('#palette'), palIn = $('#palInput'), palRes = $('#palResults'), idx = null, sel = 0, hits = [];
  function loadIdx(cb) {
    if (idx) return cb();
    fetch((QL.base || '') + '/assets/data/search.json').then(function (r) { return r.json(); }).then(function (j) { idx = j; cb(); }).catch(function () { idx = []; cb(); });
  }
  function score(item, terms) {
    var t = (item.t || '').toLowerCase(), s = ((item.s || '') + ' ' + (item.k || '')).toLowerCase(), sc = 0;
    for (var i = 0; i < terms.length; i++) {
      var q = terms[i], ti = t.indexOf(q);
      if (ti === 0) sc += 12; else if (ti > 0) sc += 7; else if (s.indexOf(q) !== -1) sc += 2; else return 0;
    }
    return sc + (item.kind === 'page' ? 3 : item.kind === 'lab' ? 2 : 0);
  }
  function runSearch() {
    var q = palIn.value.trim().toLowerCase(), terms = q.split(/\s+/).filter(Boolean);
    if (!terms.length) hits = (idx || []).filter(function (x) { return x.kind === 'page'; }).slice(0, 14);
    else hits = (idx || []).map(function (x) { return { x: x, s: score(x, terms) }; }).filter(function (h) { return h.s > 0; }).sort(function (a, b) { return b.s - a.s; }).slice(0, 30).map(function (h) { return h.x; });
    sel = 0; paintHits();
  }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function paintHits() {
    if (!hits.length) { palRes.innerHTML = '<li class="pal-empty">Nothing matches. Try a method (“GPTQ”), a format (“Q4_K”, “E4M3”) or an idea (“outlier”, “Hessian”).</li>'; return; }
    palRes.innerHTML = hits.map(function (h, i) {
      var kind = { page: 'chapter', sec: 'section', lab: 'lab', method: 'method', term: 'term' }[h.kind] || h.kind;
      return '<li' + (i === sel ? ' class="on"' : '') + ' role="option"><a href="' + (QL.base || '') + esc(h.u) + '"><span class="pr-k">' + kind + '</span><span><span class="pr-t">' + esc(h.t) + '</span>' + (h.s ? '<span class="pr-s">' + esc(h.s) + '</span>' : '') + '</span><span class="pr-n">' + esc(h.n || '') + '</span></a></li>';
    }).join('');
  }
  function openPal() { if (!pal) return; pal.hidden = false; palIn.value = ''; loadIdx(runSearch); setTimeout(function () { palIn.focus(); }, 10); }
  function closePal() { if (pal) pal.hidden = true; }
  var so = $('#searchOpen'); if (so) so.addEventListener('click', openPal);
  if (pal) {
    pal.addEventListener('click', function (e) { if (e.target === pal) closePal(); });
    palIn.addEventListener('input', function () { loadIdx(runSearch); });
    palIn.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowDown') { sel = Math.min(hits.length - 1, sel + 1); paintHits(); e.preventDefault(); }
      else if (e.key === 'ArrowUp') { sel = Math.max(0, sel - 1); paintHits(); e.preventDefault(); }
      else if (e.key === 'Enter') { var a = $$('a', palRes)[sel]; if (a) { location.href = a.href; closePal(); } }
      else if (e.key === 'Escape') closePal();
    });
  }
  document.addEventListener('keydown', function (e) {
    var tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || e.target.isContentEditable) return;
    if (e.key === '/' || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k')) { e.preventDefault(); openPal(); }
    else if (e.key === 'Escape') { closePal(); openPrefs(false); }
    else if (e.key === '[' || e.key === ']') { var pg = $(e.key === '[' ? '.pg-prev' : '.pg-next'); if (pg) location.href = pg.href; }
    else if (e.key === 'd' && !e.metaKey && !e.ctrlKey) { var order = ['01', '0124', '1234', '012345'], i = order.indexOf(rungsOn); setRungs(order[(i + 1) % order.length]); }
  });

  // ------------------------------------------------------------- start
  applyPrefs(); paintDepth(); buildQprog(); applyRungs(); paintMeters(); revealHash(); onScroll();
})();
