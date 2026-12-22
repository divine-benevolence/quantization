---
title: "The Big Picture, Narrated"
description: "The Big Picture as a narrated video: the same 24 animated scenes, from one rounded weight to GGUF files and kernels, with a spoken explanation of what each one shows, captions, a scene list and a full transcript."
wide: true
scripts: [ql-video.js]
---

[← Back to Table of Contents](./README.md)

# The Big Picture, Narrated

{% assign V = site.data.bigpic_video -%}
{%- assign dur = V.duration | floor -%}{%- assign dm = dur | divided_by: 60 -%}{%- assign ds = dur | modulo: 60 | prepend: "0" | slice: -2, 2 -%}{%- assign vmin = V.duration | divided_by: 60 | round -%}
<div class="bp-intro">
<p class="hh-dek">The whole guide in about {{ vmin }} minutes: what quantization is, what it buys, the formats and methods, the outlier problem, ConvNets and LLMs, and how a quantized model is stored and run. A voice explains each scene while it builds on screen.</p>
<p>Prefer to read at your own pace? <a href="big_picture.html">The scroll version</a> tells the same story in the same scenes, with a card of text beside each one and links into every chapter.</p>
</div>

<div class="vid"><video id="bpVideo" controls preload="metadata" playsinline poster="assets/video/big-picture-poster.jpg" aria-describedby="bp-transcript">
<source src="assets/video/big-picture.mp4" type="video/mp4">
<track kind="captions" src="assets/video/big-picture.en.vtt" srclang="en" label="English">
<track kind="chapters" src="assets/video/big-picture.chapters.vtt" srclang="en" label="Scenes">
Your browser cannot play this video. <a href="assets/video/big-picture.mp4">Download it (MP4)</a> or read the transcript below.
</video></div>
<div class="vid-meta"><span><b>{{ dm }}:{{ ds }}</b> long</span><span><b>{{ V.nPage }}</b> scenes in five acts</span><span>captions: the <b>CC</b> button</span><span>voice: <b>synthetic</b>, see below</span><span><a href="assets/video/big-picture.mp4" download>download MP4</a></span></div>

## Scenes

Click a scene to jump to it. The scene playing now is highlighted.

<ol class="vid-scenes">
{%- for s in V.scenes -%}
{%- assign tm = s.start | floor -%}{%- assign mm = tm | divided_by: 60 -%}{%- assign ss = tm | modulo: 60 | prepend: "0" | slice: -2, 2 -%}
{%- assign a = V.acts[s.act] %}
<li><a href="#t={{ tm }}" data-t="{{ s.start }}"><span class="ts">{{ mm }}:{{ ss }}</span><span><span class="ak">{% if s.video %}{% if forloop.first %}opening{% else %}closing{% endif %}{% else %}act {{ a.n }} · scene {{ s.n }}{% endif %}</span>{{ s.h }}</span></a></li>
{%- endfor %}
</ol>

## Transcript

<div class="transcript" id="bp-transcript">
{%- for s in V.scenes -%}
{%- assign tm = s.start | floor -%}{%- assign mm = tm | divided_by: 60 -%}{%- assign ss = tm | modulo: 60 | prepend: "0" | slice: -2, 2 %}
<h3><a class="ts" href="#t={{ tm }}" data-t="{{ s.start }}">{{ mm }}:{{ ss }}</a>{{ s.h }}</h3>
<p>{{ s.lines | map: "text" | join: " " }}</p>
{%- endfor %}
</div>

## How this video was made

Nothing in it was filmed or recorded, and nothing was drawn by hand:

- **The pictures** are the 24 scenes of [the scroll version](./big_picture.md), drawn by `assets/js/ql-bigpic.js` from the same functions the chapters and labs use, plus a title card and an end card. `tools/render_video.js` opens `tools/video/stage.html` in headless Chromium, steps every animation to the exact time of each frame (25 per second, 1920 × 1080), and hands the frames to FFmpeg, which encodes them as H.264.
- **The voice** is synthetic. It is **Kokoro-82M**, an open-weight text-to-speech model (Apache 2.0), with its US-English male voice `am_michael`, run through `kokoro-onnx`. No person recorded it. For the voice only, acronyms are respelled (GPTQ as "G P T Q", INT8 as "int eight"); the captions and the transcript keep the written form.
- **The script** is the `say` field of each scene in `_data/bigpic.yml`, next to the text of the scroll version's card, so the two cannot drift apart. Every number it speaks is computed in `ql-bigpic.js` and checked in `tools/test_labs.js`.
- **The timing** comes from the voice. Each sentence is spoken separately, so the captions start exactly when it does and each scene lasts as long as its narration. As a rough check, an independent offline speech recognizer (CMU PocketSphinx, a far weaker listener than a person) transcribes the finished narration, and it follows the script, numbers included.

To rebuild it after changing a scene or the script, run `python3 tools/build_video.py --kokoro DIR`, where `DIR` holds `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the kokoro-onnx releases.

## References

The sources for what the video says are listed on [the scroll version](./big_picture.md#references). These are the tools that made it.

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Kokoro-82M | hexgrad, 2024 | [huggingface.co/hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | The text-to-speech model and the `am_michael` voice of the narration (Apache 2.0) |
| kokoro-onnx | thewh1teagle | [github.com/thewh1teagle/kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) | Runs Kokoro on ONNX Runtime; source of the model files `kokoro-v1.0.onnx` and `voices-v1.0.bin` |
| eSpeak NG | eSpeak NG contributors | [github.com/espeak-ng/espeak-ng](https://github.com/espeak-ng/espeak-ng) | Turns the script into phonemes for Kokoro |
| FFmpeg | FFmpeg developers | [ffmpeg.org](https://ffmpeg.org/) | H.264 and AAC encoding, loudness normalization (EBU R128 `loudnorm`), muxing for streaming |
| Playwright | Microsoft | [playwright.dev](https://playwright.dev/) | Drives headless Chromium to draw every frame |
| CMU PocketSphinx | Carnegie Mellon University | [github.com/cmusphinx/pocketsphinx](https://github.com/cmusphinx/pocketsphinx) | The offline recognizer used to check that the narration is intelligible |
| WebVTT: The Web Video Text Tracks Format | W3C | [w3.org/TR/webvtt1](https://www.w3.org/TR/webvtt1/) | The caption and chapter tracks |
