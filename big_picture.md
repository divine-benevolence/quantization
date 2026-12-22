---
title: "The Big Picture"
description: "Quantization in one scroll: 24 animated scenes that build the whole field from a single rounded weight to formats, methods, outliers, ConvNets and LLMs, GGUF files and kernels, each linked to the chapters that teach it properly. Also available as a narrated video."
wide: true
scripts: [ql-bigpic.js, ql-scrolly.js]
---

[← Back to Table of Contents](./README.md)

# The Big Picture

<div class="bp-intro">
<p class="hh-dek">Quantization stores a neural network's numbers with fewer bits, so that the model is smaller and faster. The hard part is choosing <i>which</i> few values to keep so that the network barely notices. This page builds that idea from a single rounded weight to the files and kernels that ship it, and tells you which chapter teaches each piece properly.</p>
<p>Scroll slowly. The stage on the right redraws itself as each card reaches the middle of the screen, and every number on it is computed by the same code the chapters and labs use. Words in <b>bold</b> are new; you will meet each of them again in its chapter, and in the <a href="appendix_a_glossary.html">glossary</a>.</p>
</div>

{% assign vmin = site.data.bigpic_video.duration | divided_by: 60 | round -%}
<div class="bp-watch"><a class="bp-play" href="big_picture_video.html">Watch the narrated version</a><span>The same story as a video, about {{ vmin }} minutes, with a spoken explanation of every scene, captions and a transcript.</span></div>

{% assign bp = site.data.bigpic -%}
{%- assign nsc = 0 -%}{%- for sc in bp.scenes -%}{%- unless sc.video -%}{%- assign nsc = nsc | plus: 1 -%}{%- endunless -%}{%- endfor -%}
<div class="scrolly">
<div class="sc-stage" aria-live="polite">
<div class="sc-top"><span class="sc-act">Act I · {{ bp.acts[0].title }}</span><span class="sc-num">scene 1 / {{ nsc }}</span><span class="sc-scale"></span></div>
<div class="sc-title">{{ bp.scenes[1].h }}</div>
<div class="sc-view"><div class="sc-noscript">The stage needs JavaScript. The cards still tell the whole story in words.</div></div>
<div class="sc-strip" aria-label="Jump to a scene"></div>
<div class="sc-legend"></div>
</div>
<div class="sc-steps">
{%- assign i = 0 -%}
{%- for sc in bp.scenes -%}
{%- if sc.video -%}{%- continue -%}{%- endif -%}
{%- assign i = i | plus: 1 -%}
{%- for a in bp.acts -%}{%- if a.from == sc.id %}
<div class="sc-act-h"><h2 id="act-{{ forloop.index }}">Act {{ a.n }} · {{ a.title }}</h2><p>{{ a.dek }}</p></div>
{%- endif -%}{%- endfor %}
<section class="sc-step" data-scene="{{ sc.id }}" id="scene-{{ sc.id }}"><div class="sc-card"><span class="sc-k">scene {{ i }} · {{ sc.k }}</span><h3>{{ sc.h }}</h3>
{%- for para in sc.p %}<p>{{ para }}</p>{% endfor -%}
{%- if sc.new %}<div class="sc-new">{% for t in sc.new %}<span>{{ t }}</span>{% endfor %}</div>{% endif -%}
{%- for g in sc.go -%}{%- assign u = "/" | append: g -%}{%- assign nv = site.navigation | where: "url", u | first -%}
<a class="sc-go" href="{{ g }}.html">{% if nv.ch %}Chapter {{ nv.n | plus: 0 }} · {% elsif nv.n.size == 1 and nv.n != "L" %}Appendix {{ nv.n }} · {% endif %}{{ nv.title }} →</a>{% unless forloop.last %}<br>{% endunless %}
{%- endfor -%}
</div></section>
{%- endfor %}
</div>
</div>

## The guide on one map

Seven parts, then the instruments and the appendices. The stage above walked through them in order; here is where each one lives. Every chapter title is a link.

<div class="bp-map">
{%- assign open = false -%}{%- assign k = 0 -%}
{%- for item in site.navigation -%}
{%- if item.url == "" -%}
{%- if open %}</ol></div>{% endif -%}{%- assign open = true -%}
{%- assign key = item.title | split: " · " | first -%}{%- assign k = k | modulo: 6 | plus: 1 %}
<div class="bp-part c{{ k }}"><span class="k">{% if item.title contains " · " %}part {{ key }}{% else %}and{% endif %}</span><b>{{ item.title | split: " · " | last }}</b>{{ bp.parts[key] }}<ol>
{%- elsif item.url != "/" -%}
<li><a href="{{ item.url | relative_url }}" title="{{ item.title }}">{{ item.n }}</a></li>
{%- endif -%}
{%- endfor %}
</ol></div>
</div>

## What every chapter gives you

| On every chapter page | What it is | Try it on |
|---|---|---|
| Six rungs | The same idea told six ways: story, picture, mechanism, derivation, practice, frontier. The Depth button (or <kbd>d</kbd>) hides the rungs you do not want. | [The Quantization Formula](./03_the_quantization_formula.md) |
| Live labs | 57 configurable instruments with presets, guided experiments, a link that encodes their exact state, and figure and data export. | [The Lab Bench](./labs.md) |
| Experiments that run | Code blocks that have been executed, with their real output; the numbers in the text are checked against them. | [GPTQ](./24_gptq.md) |
| A method index | 65 methods with year, targets, bits, calibration needs and their six coordinates, also as JSON for tools and agents. | [Method Index](./appendix_c_method_index.md) |
| Sources | Every chapter ends with its references; Appendix E collects all of them. | [Bibliography & Sources](./appendix_e_bibliography.md) |

## The whole field in ten sentences

1. A model is a long list of numbers; quantization stores them with fewer bits, which buys memory, bandwidth and, on the right chip, faster math.
2. Quantizing is rounding to a ruler with few marks: a scale sets the step, a zero-point says where zero is.
3. A wide range gives coarse steps and a narrow one clips the tails; the best range is in between, and calibration finds it.
4. More scales (per channel, per group) follow the data better but cost bits and need a kernel that can read them.
5. The chip decides what is fast: a format that is not on its menu saves memory but not time.
6. Methods differ on six axes, not one; climb the escalation ladder only as far as your measurements demand.
7. Outliers are the hard case for LLM activations; clip, isolate, equalize or rotate them.
8. Below about 3 bits an even grid is the wrong shape; codebooks and training take over.
9. ConvNets on NPUs and LLMs on GPUs use the same ideas under different pressure: per-channel INT8 for one, memory-bound decode for the other.
10. Shipping means a file format, a kernel that really runs, and an honest measurement against the original model.

Where next? [Chapter 0](./00_grand_overview.md) puts the whole field on one page, the home page has [five ways in](./README.md#paths) by what you are trying to do, and [the decision guide](./49_decision_guide.md) turns your hardware, model and data into a recipe.

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| A Survey of Quantization Methods for Efficient Neural Network Inference | Gholami et al., 2021 | [arXiv:2103.13630](https://arxiv.org/abs/2103.13630) | The vocabulary and the PTQ/QAT split the scenes start from |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | The ruler, the formula, granularity and the escalation from PTQ to QAT |
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | The affine scheme and the INT8 recipe for ConvNets (scenes 3 and 17) |
| Post-training 4-bit quantization of convolution networks for rapid-deployment (ACIQ) | Banner, Nahshan, Soudry, 2019 | [arXiv:1810.05723](https://arxiv.org/abs/1810.05723) | The clipping-versus-rounding trade and the 2.56σ optimum for a Gaussian at 4 bits (scene 4) |
| NVIDIA A100 Tensor Core GPU Architecture | NVIDIA, 2020 | [nvidia.com](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) | A100 dense peaks on the hardware menu (scene 6) |
| NVIDIA H100 Tensor Core GPU Architecture | NVIDIA, 2022 | [nvidia.com](https://resources.nvidia.com/en-us-tensor-core) | H100 dense peaks and the absence of INT4 tensor-core math (scenes 5, 6, 18) |
| NVIDIA H100 Tensor Core GPU datasheet | NVIDIA | [nvidia.com](https://www.nvidia.com/en-us/data-center/h100/) | 80 GB and 3.35 TB/s for the H100 SXM (scenes 1, 5, 18) |
| NVIDIA Blackwell Architecture Technical Brief | NVIDIA, 2024 | [nvidia.com](https://resources.nvidia.com/en-us-blackwell-architecture) | B200 peaks, FP4 on the menu (scene 6) |
| FP8 Formats for Deep Learning | Micikevicius et al., 2022 | [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) | E4M3 and E5M2, maxima 448 and 57,344 (scene 8) |
| OCP Microscaling Formats (MX) Specification v1.0 | Open Compute Project, 2023 | [opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | MXFP4 with an E8M0 scale per 32 (scene 9) |
| Introducing NVFP4 for Efficient and Accurate Low-Precision Inference | NVIDIA, 2025 | [developer.nvidia.com](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | NVFP4's E4M3 scale per 16 and FP32 scale per tensor (scene 9) |
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | The NF4 grid (scene 8) and quantized fine-tuning (scene 19) |
| Llama 3.1 model configurations | Meta, 2024 | [huggingface.co/meta-llama](https://huggingface.co/meta-llama/Llama-3.1-8B) | Layers, KV heads and head size behind 128 KiB of KV cache per token (scene 11) |
| LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale | Dettmers et al., 2022 | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) | Outlier channels and the isolate fix (scenes 14, 15) |
| SmoothQuant | Xiao et al., 2022 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | Equalizing activations into weights (scenes 15, 20) |
| QuaRot | Ashkboos et al., 2024 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) | Hadamard rotations of the residual stream (scenes 15, 20) |
| QuIP: 2-Bit Quantization of Large Language Models With Guarantees | Chee et al., 2023 | [arXiv:2307.13304](https://arxiv.org/abs/2307.13304) | Incoherence processing, the first rotation method (scene 20) |
| Data-Free Quantization Through Weight Equalization and Bias Correction | Nagel et al., 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | Cross-layer equalization on MobileNets (scenes 17, 20) |
| MobileNetV2: Inverted Residuals and Linear Bottlenecks | Sandler et al., 2018 | [arXiv:1801.04381](https://arxiv.org/abs/1801.04381) | Depthwise convolutions and their per-channel ranges (scene 17) |
| Up or Down? Adaptive Rounding for Post-Training Quantization (AdaRound) | Nagel et al., 2020 | [arXiv:2004.10568](https://arxiv.org/abs/2004.10568) | Learned rounding, a rung of the ladder (scenes 13, 20) |
| BRECQ | Li et al., 2021 | [arXiv:2102.05426](https://arxiv.org/abs/2102.05426) | Block reconstruction (scene 20) |
| Optimal Brain Compression | Frantar & Alistarh, 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) | OBQ, the step from Optimal Brain Surgeon (Hassibi and Stork, 1993) to GPTQ (scene 20) |
| GPTQ | Frantar et al., 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | Error-compensating weight quantization (scenes 13, 19, 20) |
| AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration | Lin et al., 2023 | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) | Activation-aware scales (scene 19) |
| Extreme Compression of Large Language Models via Additive Quantization | Egiazarian et al., 2024 | [arXiv:2401.06118](https://arxiv.org/abs/2401.06118) | AQLM, a learned codebook (scene 16) |
| QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks | Tseng et al., 2024 | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) | Lattice codebooks below 3 bits (scene 16) |
| QTIP | Tseng et al., 2024 | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) | Trellis codebooks below 3 bits (scene 16) |
| The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | Ma et al., 2024 | [arXiv:2402.17764](https://arxiv.org/abs/2402.17764) | Ternary weights trained from the start (scenes 13, 16) |
| llama.cpp `ggml-common.h` (block structs) | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) | The Q4_0 and Q4_K block layouts drawn byte for byte (scene 21) |
| GGUF specification | ggml-org | [github.com/ggml-org/ggml/blob/master/docs/gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | The container around the blocks (scene 21) |
| Introducing Machete, a mixed-input GEMM kernel optimized for NVIDIA Hopper GPUs | Neural Magic, 2024 | [neuralmagic.com](https://neuralmagic.com/blog/introducing-machete-a-mixed-input-gemm-kernel-optimized-for-nvidia-hopper-gpus/) | How a W4A16 kernel unpacks in registers (scene 22) |
| Hardware Engineering: The Big Picture | divine-benevolence, companion guide | [divine-benevolence.github.io/hardware/big_picture](https://divine-benevolence.github.io/hardware/big_picture) | The scroll-driven stage this page adapts |
