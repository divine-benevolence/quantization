---
title: "Chapter 0 — The Whole Field on One Page"
description: "Quantization reduced to its six independent axes — what is quantized, where the scales live, when it happens, which format, which algorithm, and what hardware executes it — with every named method placed as a point in that space, the five chapters to read first, and how the depth ladder works."
related:
  - { id: mo, why: "The companion atlas: quantization as one family among ten kinds of optimization." }
  - { id: mo-atlas, why: "Every optimization technique as a filterable tile." }
---

[← Back to Table of Contents](./README.md)

# Chapter 0 — The Whole Field on One Page

> *"Quantization is one formula. Everything hard about it is a choice made around that formula."*

<div class="rung" data-r="0" data-t="Fewer marks on the ruler"></div>

## The idea in a sentence a child can say

A computer stores every number in a neural network using lots of tiny on/off switches — usually 16 or 32 of them per number. That's a lot of switches, and moving them around takes time and power. **Quantization** means storing each number with fewer switches — 8, or 4, or even 2 — by rounding it to the nearest number on a short list.

It's like measuring with a ruler that has fewer marks. You lose a little accuracy. In exchange, everything gets smaller and faster. The whole field is about one question: **how do we choose the marks so that the network barely notices?**

<div class="lab" data-lab="poster"><noscript>Interactive: a painted scene quantized to 1–8 bits per colour channel.</noscript></div>

<div class="rung" data-r="1" data-t="Six questions every method answers"></div>

## Six independent questions

Every quantization method — GPTQ, AWQ, SmoothQuant, QAT, NVFP4, GGUF's Q4_K_M — is a set of answers to six questions. The questions are independent: you can change any one answer without changing the others. Learning to see a method as its six answers is the fastest way to understand a new paper.

<div class="cards">
<div class="card c1"><span class="k">Axis 1</span><h4>What is quantized?</h4><p>Weights only, weights and activations, the KV cache, gradients, optimizer states. Decides what you save: memory, bandwidth, FLOPs or context length. <a href="07_what_to_quantize.html">Ch 7</a></p></div>
<div class="card c2"><span class="k">Axis 2</span><h4>Where do the scales live?</h4><p>Per-tensor, per-channel, per-group, per-block, per-token. Decides accuracy against metadata overhead and which kernels can run it. <a href="04_granularity.html">Ch 4</a></p></div>
<div class="card c3"><span class="k">Axis 3</span><h4>When does it happen?</h4><p>After training (PTQ), during fine-tuning, during training (QAT), or from the start (native low-bit training). Decides cost and achievable bits. <a href="08_method_taxonomy.html">Ch 8</a></p></div>
<div class="card c4"><span class="k">Axis 4</span><h4>Which format?</h4><p>Integer, float (FP8, FP4), lookup table (NF4), vector codebook (AQLM, QTIP), and block-scaled variants. Decides the grid's shape. <a href="02_number_formats.html">Ch 2</a></p></div>
<div class="card c5"><span class="k">Axis 5</span><h4>Which algorithm picks the parameters?</h4><p>Min–max, calibrated clipping, learned rounding, second-order updates, equivalent transforms, rotations. Decides how close to the best grid you get. <a href="06_calibration.html">Ch 6</a>–<a href="16_nonuniform_and_codebook.html">16</a></p></div>
<div class="card c6"><span class="k">Axis 6</span><h4>What hardware runs it?</h4><p>Tensor cores, NPU MAC arrays, CPU SIMD — each with its own menu of formats and granularities. Decides whether any of it is faster. <a href="01_hardware_and_the_qdq_contract.html">Ch 1</a></p></div>
</div>

The usual "PTQ versus QAT" picture is axis 3 alone. Most confusion about which method to use comes from collapsing six questions into one.

<div class="rung" data-r="2" data-t="Methods as points, and the core loop"></div>

## Every named method is a point in this space

| Method | What | Where the scales live | When | Format | Algorithm | Hardware target |
|---|---|---|---|---|---|---|
| **INT8 PTQ (TFLite / TensorRT)** | W + A | per-channel W, per-tensor A | PTQ | INT8 | calibrated clipping | NPUs, CPUs, GPUs |
| **GPTQ** | W | group 128 along input | PTQ | INT4 (+ zero) | second-order error compensation | GPU weight-only kernels |
| **AWQ** | W | group 128 | PTQ | INT4 | activation-aware scaling | GPU weight-only kernels |
| **SmoothQuant** | W + A | per-channel W, per-token A | PTQ | INT8 | equivalent transform | INT8 tensor cores |
| **QuaRot / SpinQuant** | W + A + KV | per-channel / per-token | PTQ | INT4 | rotation (+ GPTQ) | INT4 GEMM + Hadamard |
| **LSQ / PACT** | W + A | per-tensor or per-channel | QAT | INT2–8 | learned scales via STE | any integer target |
| **QLoRA (NF4)** | W (frozen base) | block 64, double-quantized | fine-tuning | NF4 table | fixed quantile grid | GPU (bitsandbytes) |
| **FP8 W8A8** | W + A (+ KV) | per-tensor / per-channel / per-token | PTQ | FP8 E4M3 | amax scaling | Hopper, Ada, Blackwell, MI300 |
| **NVFP4 + QAD** | W + A | block 16 (E4M3) + tensor (FP32) | PTQ then distillation | FP4 E2M1 | block scaling + KL to teacher | Blackwell |
| **GGUF Q4_K_M** | W | superblock 256 / sub-block 32, type mix | PTQ (+ imatrix) | INT4/INT6 blocks | min–max refinement, importance-weighted | CPU, Metal, CUDA |
| **BitNet b1.58** | W (+ A at 8 bits) | per-tensor absmean | native training | ternary | trained from scratch | CPU kernels, custom silicon |
| **KIVI** | KV | per-channel K, per-token V | PTQ | INT2 | min–max with residual window | GPU |

The interactive version plots every method in [Appendix C](./appendix_c_method_index.md) across the six axes; pick one to highlight it.

<div class="lab" data-lab="axes"><noscript>Interactive: parallel coordinates of every method in the book across six axes: data needed, timing, activation handling, grid type, bit allocation and pre-quantization transform.</noscript></div>

## The core loop, in five steps

Whatever the method, a quantization project runs the same loop:

<div class="flow v">
<div class="fn ca"><span class="k">1 · target</span><b>Read the hardware's menu</b>Which formats, granularities and fused kernels exist on the device you will deploy to (Ch 1).</div>
<div class="fa">→</div>
<div class="fn c1"><span class="k">2 · choose</span><b>Pick what to quantize and the format</b>Weights first; activations if compute-bound; KV if context-bound (Ch 2, 4, 7).</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">3 · fit</span><b>Choose the grid</b>Calibrate, then escalate: better clipping → transforms → reconstruction → QAT/QAD (Ch 6, 8–16).</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">4 · ship</span><b>Export and prove the kernels ran</b>Q/DQ representation, the right checkpoint format, a profiler trace (Ch 5, 35–43).</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">5 · measure</span><b>Evaluate honestly</b>KL to the full-precision model, task metrics, latency at your batch size (Ch 47–48).</div>
</div>

<div class="rung" data-r="3" data-t="The two equations"></div>

## The two equations everything is built on

Quantize and dequantize, in this book's notation ([Chapter 3](./03_the_quantization_formula.md)):

$$x_q = \operatorname{clamp}\!\left(\left\lfloor \frac{x}{s} \right\rceil + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s\,(x_q - z).$$

Every axis maps onto these symbols. Axis 1 says which tensors $x$ go through them. Axis 2 says how many elements share one $(s, z)$. Axis 3 says whether $s$, $z$ and the rounding are chosen before, during or instead of training. Axis 4 replaces the integer grid with a float or a table. Axis 5 is the algorithm that chooses $s$, $z$ and $\lfloor\cdot\rceil$. Axis 6 decides which of these choices the silicon can execute. The error that results, $\Delta = x - \hat{x}$, has two parts — rounding, bounded by $s/2$, and clipping, unbounded — and the whole field is the management of those two errors.

| Symbol | Meaning |
|:---:|---|
| $x,\ x_q,\ \hat{x}$ | a real value, its integer code, its dequantized approximation |
| $s,\ z$ | scale (positive real) and zero-point (integer) |
| $b,\ q_{\min},\ q_{\max}$ | bit-width and code range |
| $\Delta = x - \hat{x}$ | quantization error |
| $W,\ X,\ Y$ | weights, input activations, output activations |
| $g$ | group or block size |
| $H = 2XX^\top$ | the layer Hessian of OBS-family methods |
| $\alpha$ | SmoothQuant's migration strength |

<div class="rung" data-r="4" data-t="Where to start reading"></div>

## How to read this book

### The depth ladder

Every chapter climbs the same six rungs. You choose which ones to show with the **Depth** button in the top bar (or press <kbd>d</kbd> to cycle presets):

<div class="ladder-explain">
<div class="le rung-0"><span class="lm-k">rung 0</span><b>Story</b><span>As you'd tell a six-year-old. No jargon.</span></div>
<div class="le rung-1"><span class="lm-k">rung 1</span><b>Picture</b><span>The intuition, no equations.</span></div>
<div class="le rung-2"><span class="lm-k">rung 2</span><b>Mechanism</b><span>How it works, with real numbers.</span></div>
<div class="le rung-3"><span class="lm-k">rung 3</span><b>Derivation</b><span>The math, every step checked numerically.</span></div>
<div class="le rung-4"><span class="lm-k">rung 4</span><b>Practice</b><span>Code, tools, hardware, failure modes.</span></div>
<div class="le rung-5"><span class="lm-k">rung 5</span><b>Frontier</b><span>The research edge and open questions.</span></div>
</div>

The presets: **Curious** (rungs 0–1), **Engineer** (0, 1, 2, 4), **Practitioner** (1–4) and **Researcher** (everything). Hidden rungs collapse to a single line you can open in place. The ladder on the right edge of every chapter fills as you read.

### Read these five chapters first

1. [Chapter 3 — The Quantization Formula](./03_the_quantization_formula.md): the two equations, the two errors, and integer-only arithmetic.
2. [Chapter 1 — Hardware & the Q/DQ Contract](./01_hardware_and_the_qdq_contract.md): why quantization is or is not faster on your device.
3. [Chapter 4 — Granularity](./04_granularity.md): where the scales live, and the true cost in bits.
4. [Chapter 6 — Calibration](./06_calibration.md): where most of the accuracy is won or lost.
5. [Chapter 15 — The Outlier Problem](./15_outliers.md): why LLMs are hard, and the four families of fixes.

Then follow your use case: CNNs on NPUs → Part III; LLMs on GPUs → Part IV; local inference with llama.cpp → Part V; something broken → [Chapter 47](./47_debugging_playbook.md). The [Decision Guide](./49_decision_guide.md) maps starting points to recipes.

### What this book assumes

You know PyTorch and linear algebra (matrix products, eigenvalues, the Cholesky decomposition by name). You have run a model and want to know *why* a quantized version works or does not. Every derivation ends in a numerical check you can reproduce; every lab is a pure function with a test in `tools/test_labs.js`; every Python block that prints output has been run, and the printed output is what it produced.

<div class="rung" data-r="5" data-t="The state of the field, late 2026"></div>

## Where the field is, late 2026

- **4 bits is the production default for LLM weights**, and on Blackwell-class hardware **for activations too**: NVFP4 W4A4 with quantization-aware distillation recovers close to BF16 accuracy ([arXiv:2601.20088](https://arxiv.org/abs/2601.20088)).
- **Below 3 bits, codebooks and training win.** Trellis and lattice codebooks (QTIP, EXL3, IQ-quants) own 2–3 bits post-training; ParetoQ-style QAT and native ternary training own the region below ([Chapter 30](./30_extreme_low_bit.md)).
- **Outlier fighting has moved from methods into formats.** Block-scaled floats absorb much of what rotations used to fix; rotations still matter for integer W4A4 and MXFP4 ([Chapter 27](./27_rotation_methods.md)).
- **The edge is still INT8.** CNNs and small transformers on NPUs run the per-channel INT8 recipe of 2018, now with better calibration and occasional INT4 weights.
- **Evaluation has caught up.** KL-divergence to the full-precision model has displaced perplexity as the first metric for LLM quantization damage ([Chapter 48](./48_evaluating_quantized_models.md)).

<div class="callout frontier"><span class="ct">The open questions this book keeps returning to</span>How to predict quantization damage without running the model; how many bits a weight really carries (the low-bit scaling laws); how to quantize models trained with RL and long reasoning chains without hurting the behaviours that training added; and how far below 4 bits post-training methods can go before training becomes unavoidable.</div>

<div class="rung-end"></div>

## Key Takeaways

- Every quantization method answers six independent questions: what, where the scales live, when, which format, which algorithm, which hardware.
- "PTQ vs QAT" is one axis of six; comparing methods on that axis alone hides most of what separates them.
- All methods manage the same two errors — rounding (bounded by $s/2$) and clipping (unbounded).
- The project loop is the same everywhere: read the hardware's menu, choose tensors and format, fit the grid, prove the kernels ran, measure honestly.
- In late 2026, 4-bit weights are the LLM default, NVFP4 W4A4 is production on Blackwell, INT8 remains the edge default, and codebooks or training own the sub-3-bit region.

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| A Survey of Quantization Methods for Efficient Neural Network Inference | Gholami et al., 2021 | [arXiv:2103.13630](https://arxiv.org/abs/2103.13630) | The classic taxonomy this chapter extends |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | Notation and the PTQ/QAT pipeline |
| Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery | NVIDIA, 2026 | [arXiv:2601.20088](https://arxiv.org/abs/2601.20088) | NVFP4 + QAD as the 2026 default on Blackwell |
| ParetoQ | Liu et al., 2025 | [arXiv:2502.02631](https://arxiv.org/abs/2502.02631) | The sub-4-bit frontier |
| QTIP | Tseng et al., 2024 | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) | Trellis codebooks at 2–3 bits |
| Transforms for LLM Quantization: the Great Inversion | 2026 | [arXiv:2608.25188](https://arxiv.org/abs/2608.25188) | Block-scaled formats reduce the value of rotations |

---

**Next:** [Chapter 1 — Hardware Compatibility & the Q/DQ Contract](./01_hardware_and_the_qdq_contract.md) — because every other choice is downstream of what your hardware can execute.
