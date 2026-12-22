/* The Big Picture, narrated: the scene list seeks the video, and the scene playing now is highlighted
   in the list and in the transcript. A link to #t=SECONDS starts the video there. */
(function () {
  'use strict';
  var v = document.getElementById('bpVideo');
  if (!v) return;
  var links = Array.prototype.slice.call(document.querySelectorAll('[data-t]'));
  var marks = links.filter(function (a) { return a.closest('.vid-scenes'); }).map(function (a) { return +a.getAttribute('data-t'); });
  function go(t) {
    if (v.readyState >= 1) v.currentTime = t;
    else v.addEventListener('loadedmetadata', function () { v.currentTime = t; }, { once: true });
    var p = v.play(); if (p && p.catch) p.catch(function () {});
    v.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
  links.forEach(function (a) {
    a.addEventListener('click', function (e) { e.preventDefault(); go(+a.getAttribute('data-t')); history.replaceState(null, '', '#t=' + Math.round(+a.getAttribute('data-t'))); });
  });
  var cur = -1;
  v.addEventListener('timeupdate', function () {
    var t = v.currentTime, k = 0;
    while (k < marks.length - 1 && t >= marks[k + 1]) k++;
    if (k === cur) return;
    cur = k;
    links.forEach(function (a) { a.classList.toggle('on', +a.getAttribute('data-t') === marks[k]); });
  });
  var m = /^#t=(\d+(?:\.\d+)?)$/.exec(location.hash);
  if (m) {
    if (v.readyState >= 1) v.currentTime = +m[1];
    else v.addEventListener('loadedmetadata', function () { v.currentTime = +m[1]; }, { once: true });
  }
})();
