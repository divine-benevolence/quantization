#!/usr/bin/env node
/* Render the Big Picture video frames.
     node tools/render_video.js TIMELINE.json OUT.mp4 POSTER.jpg
   Opens tools/video/stage.html in headless Chromium (Playwright), calls setup() with the timeline that
   tools/build_video.py wrote, then frame(t) for every frame at the timeline's fps. A frame is captured only
   when its signature changes (most of each scene is still once its build has finished); otherwise the last
   capture is repeated. JPEG frames are piped to ffmpeg and encoded as H.264. */
'use strict';
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');
const { chromium } = require('playwright');

(async () => {
  const [tlPath, outPath, posterPath] = process.argv.slice(2);
  if (!tlPath || !outPath) { console.error('usage: node tools/render_video.js TIMELINE.json OUT.mp4 [POSTER.jpg]'); process.exit(2); }
  const TL = JSON.parse(fs.readFileSync(tlPath, 'utf8'));
  const fps = TL.fps || 25, n = Math.ceil(TL.duration * fps);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto('file://' + path.resolve(__dirname, 'video', 'stage.html'));
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(500);
  await page.evaluate(v => window.setup(v), TL);

  const ff = spawn('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '22', '-tune', 'animation', '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-r', String(fps),
    '-g', String(fps * 4), outPath], { stdio: ['pipe', 'inherit', 'inherit'] });
  const write = buf => new Promise(res => { if (ff.stdin.write(buf)) res(); else ff.stdin.once('drain', res); });

  let last = null, lastSig = '', shots = 0;
  const t0 = Date.now();
  for (let i = 0; i < n; i++) {
    const t = i / fps;
    const sig = await page.evaluate(t => window.frame(t), t);
    if (sig !== lastSig || !last) { last = await page.screenshot({ type: 'jpeg', quality: 93 }); lastSig = sig; shots++; }
    await write(last);
    if (i % (fps * 30) === 0) process.stdout.write(`  ${Math.round(t)} s / ${Math.round(TL.duration)} s, ${shots} captures, ${((Date.now() - t0) / 1000).toFixed(0)} s elapsed\n`);
  }
  ff.stdin.end();
  await new Promise((res, rej) => ff.on('close', c => c === 0 ? res() : rej(new Error('ffmpeg exited ' + c))));
  if (posterPath) {
    // the poster: the first scene of Act I once its build has finished
    const s = TL.scenes.find(x => x.id === 'numbers') || TL.scenes[0];
    await page.evaluate(t => window.frame(t), Math.min(s.end - 0.2, s.start + 14));
    await page.screenshot({ type: 'jpeg', quality: 86, path: posterPath });
  }
  await browser.close();
  if (errors.length) { console.error('page errors:\n' + errors.join('\n')); process.exit(1); }
  console.log(`rendered ${n} frames (${shots} captured) in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
})().catch(e => { console.error(e); process.exit(1); });
