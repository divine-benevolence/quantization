---
title: "Quantization — The Deep Guide"
permalink: /
description: "How neural networks are compressed into integers and small floats — from a ruler with too few marks to GPTQ, rotations, NVFP4 and GGUF K-quants. Fifty chapters that each climb six rungs, from a six-year-old's story to the research frontier, with 57 configurable labs. Edition of November 2026."
---

# Quantization — The Deep Guide

<div class="home-hero">
<div class="hh-left">
<div class="hh-kicker">The deep guide · <b>edition of November 2026</b></div>
<h1 class="hh-title">Quanti<span class="q">z</span>ation<span class="stair" aria-hidden="true"><i></i><i></i><i></i><i></i></span></h1>
<p class="hh-dek">How a neural network survives being rounded. Fifty chapters, each told six ways — from the version you would tell a six-year-old to the derivation and the research frontier — with fifty-seven live, configurable labs that let you turn every knob yourself.</p>
<div class="hh-cta">
<a class="primary" href="big_picture.html">The Big Picture →</a>
<a class="watch" href="big_picture_video.html">Watch the explainer</a>
<a href="00_grand_overview.html">Start at the beginning</a>
<a href="labs.html">The Lab Bench</a>
<a href="49_decision_guide.html">What should I use?</a>
</div>
<div class="hh-stats">
<div class="hh-stat"><b>50</b><span>chapters</span></div>
<div class="hh-stat"><b>6</b><span>rungs each</span></div>
<div class="hh-stat"><b>57</b><span>live labs</span></div>
<div class="hh-stat"><b>65</b><span>methods indexed</span></div>
<div class="hh-stat"><b>60</b><span>experiments that run</span></div>
</div>
</div>
<div class="lab" data-lab="poster" data-title="Fig. 0 — every quantizer is a posterizer"><noscript>A painted scene quantized to 1–8 bits per colour channel, with dithering and a learned palette.</noscript></div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-ladder">Read at the depth you want</h2><p>every chapter climbs the same six rungs · choose which to show with the Depth button or press <kbd>d</kbd></p></div>
<div class="ladder-explain">
<a class="le rung-0" href="03_the_quantization_formula.html#rung-0"><span class="lm-k">rung 0</span><b>Story</b><span>As you would tell a six-year-old: rulers with too few marks, suitcases, sticky notes on recipes.</span></a>
<a class="le rung-1" href="03_the_quantization_formula.html#rung-1"><span class="lm-k">rung 1</span><b>Picture</b><span>The intuition in pictures: staircases, histograms, coloured tiles. No equations.</span></a>
<a class="le rung-2" href="03_the_quantization_formula.html#rung-2"><span class="lm-k">rung 2</span><b>Mechanism</b><span>How it actually works, worked with real numbers and real formats.</span></a>
<a class="le rung-3" href="03_the_quantization_formula.html#rung-3"><span class="lm-k">rung 3</span><b>Derivation</b><span>The mathematics, each derivation ending in a numerical check.</span></a>
<a class="le rung-4" href="03_the_quantization_formula.html#rung-4"><span class="lm-k">rung 4</span><b>Practice</b><span>Code that has been run, library configs, hardware reality, the bugs that ship.</span></a>
<a class="le rung-5" href="03_the_quantization_formula.html#rung-5"><span class="lm-k">rung 5</span><b>Frontier</b><span>2025–26 research and the questions nobody has answered yet.</span></a>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-course">The course</h2><p>seven parts and five appendices · the six bars next to each chapter fill as you climb its rungs</p></div>
<div class="parts">
{%- assign open = false -%}{%- assign skip = false -%}
{%- for item in site.navigation -%}
{%- if item.url == "" -%}
{%- if item.title == "Instruments" -%}{%- assign skip = true -%}{%- continue -%}{%- endif -%}{%- assign skip = false -%}
{%- if open %}</ol></div>{% endif -%}{%- assign open = true %}
<div class="part"><div class="part-h"><b>{{ item.title | split: " · " | first }}</b><span>{{ item.title | split: " · " | last }}</span></div><ol>
{%- elsif item.url != "/" and skip == false -%}
<li><a href="{{ item.url | relative_url }}" data-path="{{ item.url }}"><span class="rf-addr">{{ item.n }}</span><span class="ct-t">{{ item.title }}</span>{% if item.ch %}<span class="rf-meter" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i></span>{% endif %}</a></li>
{%- endif -%}
{%- endfor %}
</ol></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="labs">Turn the knobs yourself</h2><p>every lab has presets, guided experiments, a link that encodes its exact state, and figure and data export</p></div>
<div class="bench">
{%- assign picks = "ruler,formats,quantizer,granularity,calib,outliers,gptq,rotate,fp4,gguf,kvquant,klppl" | split: "," -%}
{%- for p in picks -%}{%- assign lab = site.data.labs | where: "name", p | first %}
<a href="{{ lab.ch }}.html#lab-{{ lab.name }}"><span class="wk">{{ lab.kind }} · ch {{ lab.ch | split: "_" | first }}</span><b>{{ lab.title }}</b>{{ lab.desc }}</a>
{%- endfor %}
</div>
<p class="lab-note"><a href="labs.html">All 57 labs on one page →</a></p>
</div>

<div class="hs">
<div class="hs-head"><h2 id="paths">Five ways in</h2><p>pick the path that matches what you are trying to do</p></div>
<div class="ways">
<a class="way" href="01_hardware_and_the_qdq_contract.html"><span class="wk">Edge & NPUs</span><b>I deploy CNNs on an NPU</b>Hardware contract → formula → calibration → what breaks in a ConvNet → CNN PTQ and QAT recipes → toolchains → debugging.<span class="wgo">Chapters 1, 3, 6, 17–19, 39, 47 →</span></a>
<a class="way" href="22_why_llms_differ.html"><span class="wk">GPUs</span><b>I serve LLMs</b>Why LLMs differ → outliers → GPTQ, AWQ, SmoothQuant → FP8 and FP4 → KV cache → kernels → hands-on.<span class="wgo">Chapters 22, 15, 24–26, 29, 31, 41, 45 →</span></a>
<a class="way" href="35_gguf_part1.html"><span class="wk">Local</span><b>I run models with llama.cpp</b>Granularity → GGUF blocks byte by byte → K-quants, I-quants and imatrix → hands-on → evaluating honestly.<span class="wgo">Chapters 4, 35, 36, 46, 48 →</span></a>
<a class="way" href="47_debugging_playbook.html"><span class="wk">Broken</span><b>Something is wrong</b>A symptom-indexed playbook, then the graph, calibration and outlier chapters where most root causes live.<span class="wgo">Chapters 47, 5, 6, 15, 48 →</span></a>
<a class="way" href="03_the_quantization_formula.html"><span class="wk">Theory</span><b>I want the math, properly</b>The formula → reconstruction PTQ → QAT → GPTQ's derivation → rotations → the math appendix.<span class="wgo">Chapters 3, 11, 12, 24, 27, App. B →</span></a>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="what-changed">What changed in 2025–26</h2><p>the shifts this edition is built around</p></div>
<div class="cards">
<div class="card c1"><span class="k">formats</span><h4>FP4 went to production</h4><p>NVFP4 — E2M1 values with an E4M3 scale per 16 and an FP32 scale per tensor — runs W4A4 natively on Blackwell; MXFP4 ships in open checkpoints. llama.cpp added NVFP4 blocks in 2026. <a href="29_fp8_and_fp4.html">Ch 29</a></p></div>
<div class="card c2"><span class="k">recovery</span><h4>Distil, don't fine-tune</h4><p>Quantization-aware distillation against the BF16 model recovers NVFP4 accuracy even after SFT and RL, where task-loss QAT struggles. <a href="13_quantization_aware_distillation.html">Ch 13</a></p></div>
<div class="card c3"><span class="k">scales</span><h4>The innovation moved into the scale</h4><p>Four Over Six chooses each NVFP4 block's scale between two candidates; adaptive formats pick INT4 or FP4 per block. Element formats are frozen in silicon; scales are not. <a href="02_number_formats.html">Ch 2</a></p></div>
<div class="card c4"><span class="k">transforms</span><h4>Rotations matter less, but not nowhere</h4><p>Block-scaled floats absorb much of what Hadamard rotations fixed for INT4 W4A4; MXFP4 and integer targets still benefit. <a href="27_rotation_methods.html">Ch 27</a></p></div>
<div class="card c5"><span class="k">training</span><h4>4-bit pretraining works</h4><p>Multi-trillion-token NVFP4 pretraining matches FP8 using random Hadamard transforms, 2-D block scales and stochastic rounding on gradients. <a href="29_fp8_and_fp4.html">Ch 29</a></p></div>
<div class="card c6"><span class="k">evaluation</span><h4>KL replaced perplexity</h4><p>KL-divergence to the full-precision model and top-token agreement are now the first numbers to report for LLM quantization. <a href="48_evaluating_quantized_models.html">Ch 48</a></p></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="for-agents">For agents and tools</h2><p>the same knowledge, machine-readable</p></div>
<div class="agentbox">
<div>
<p>If you are an agent choosing a quantization method, start at <a href="llms.txt"><code>llms.txt</code></a>: it lists every chapter with a one-line summary and a short procedure. The method index is <a href="assets/data/methods.json"><code>assets/data/methods.json</code></a> — 65 records with year, class, target tensors, bits, calibration needs, granularity, hardware, tooling, the chapter that explains it, and its coordinates on the six axes of <a href="00_grand_overview.html">Chapter 0</a>.</p>
<p>All lab arithmetic lives in pure functions in <code>assets/js/ql-core.js</code> and runs under Node: the same code that draws the GGUF hex dump can quantize a block for you.</p>
</div>
<div markdown="1">

```python
import json, urllib.request
url = "https://divine-benevolence.github.io/quantization/assets/data/methods.json"
methods = json.load(urllib.request.urlopen(url))["methods"]
# weight-only methods that need no calibration data, newest first
for m in sorted(methods, key=lambda m: -m["year"]):
    if m["target"] == "W" and m["axes"]["data"] == "none":
        print(m["year"], m["name"], "·", m["bits"], "·", m["ch"])
```

</div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="companions">Companion guides</h2><p>chapters link to these where they go deeper</p></div>
<div class="rel-grid">
{%- assign rel = "mo,mo-atlas,langmod-qtech,langmod-dtypes,chips,inference,nvidia,weight-analysis" | split: "," -%}
{%- for p in rel -%}{%- assign g = site.data.related[p] %}
<a class="rel-card" href="{{ g.url }}" rel="noopener"><span class="rel-k">{% if g.site %}guide{% else %}repository{% endif %}</span><span class="rel-n">{{ g.name }}</span><span class="rel-d">{{ g.about }}</span><span class="rel-u">{{ g.url | remove: "https://" }} ↗</span></a>
{%- endfor %}
</div>
</div>

---

*Part of a knowledge base published at [divine-benevolence.github.io](https://divine-benevolence.github.io). Companion repos: [language-modelling](https://divine-benevolence.github.io/language-modelling), [inference](https://divine-benevolence.github.io/inference), [model-optimization](https://divine-benevolence.github.io/model-optimization), [vision](https://divine-benevolence.github.io/vision).*
