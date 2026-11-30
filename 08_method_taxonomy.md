---
title: "Chapter 8 — Beyond PTQ vs QAT"
description: "The common mental model has one axis; real methods differ on at least six — data requirement, timing, static vs dynamic activations, uniform vs non-uniform grids, fixed vs searched bit allocation, and whether the model is transformed first — plus who applies the quantization. A hierarchy of objectives derived from one Taylor expansion, a master decision tree, and every method in the book placed on the axes."
related:
  - { id: mo-ptq, why: "Classic PTQ techniques as stackable building blocks." }
  - { id: mo-qat, why: "QAT among the other training-aware compression methods." }
  - { id: mo-stack, why: "The order in which these methods compose." }
---

[← Back to Table of Contents](./README.md)

# Chapter 8 — Beyond PTQ vs QAT

> *"'PTQ or QAT?' is one question. A method is the answer to six."*

<div class="rung" data-r="0" data-t="Sorting toys by more than one question"></div>

## Sorting the toy box

If you sort a toy box by only one question — "is it big or small?" — a teddy bear ends up next to a fire truck, and a marble next to a toy soldier. They're the same size, but they're nothing alike.

Sort by more questions — "is it soft?", "does it have wheels?", "does it need batteries?" — and the groups start making sense. Two toys that look different at first turn out to be nearly the same, and two that seemed alike turn out to be very different.

People often sort quantization methods with one question: "is it done **after** training, or **during** training?" That puts very different methods in the same box. This chapter adds the other questions — what data does it need, does it change the model first, does it pick a different number of bits for different parts — so the groups make sense.

<div class="rung" data-r="1" data-t="Six axes and a seventh question"></div>

## Six axes

<div class="cards">
<div class="card c1"><span class="k">1 · data</span><h4>What data does it need?</h4><p>None → a few calibration samples → enough unlabeled data to reconstruct layer outputs → a full training set (or a teacher).</p></div>
<div class="card c2"><span class="k">2 · timing</span><h4>When does it happen?</h4><p>After training → during a short fine-tune → during full training → from the very first step (native low-bit models).</p></div>
<div class="card c3"><span class="k">3 · activations</span><h4>Static or dynamic?</h4><p>Activation ranges fixed at calibration, or computed per input at run time — or activations not quantized at all.</p></div>
<div class="card c4"><span class="k">4 · grid</span><h4>Uniform, float, table or codebook?</h4><p>Evenly spaced integers, a float format, a fixed non-uniform table (NF4), or learned vectors (AQLM, QTIP).</p></div>
<div class="card c5"><span class="k">5 · bits</span><h4>Fixed or searched?</h4><p>Same bit-width everywhere, or a per-layer allocation found by sensitivity analysis or search.</p></div>
<div class="card c6"><span class="k">6 · transform</span><h4>Is the model changed first?</h4><p>Equalization, smoothing, rotation or learned transforms that make the model easier to quantize without changing its function.</p></div>
</div>

And a seventh question that is not about the method but about the workflow: **who applies it?** The framework at load time (bitsandbytes `load_in_4bit`, TorchAO `quantize_`, HQQ), an offline pipeline that writes a quantized checkpoint (llm-compressor, ModelOpt, GPTQModel, llama.cpp's `llama-quantize`), or the compiler during a build (TensorRT's implicit INT8, the TFLite converter). The same method behaves differently in each: load-time quantization cannot afford a Hessian; a compiler can see fusion opportunities a pipeline cannot.

<div class="lab" data-lab="axes"><noscript>Interactive: every method in the book as a line across the six axes, coloured by family or by the tensors it quantizes.</noscript></div>

<div class="rung" data-r="2" data-t="Each axis, with the methods that sit on it"></div>

## The axes in detail

### Axis 1 — data requirement

| Level | What the method sees | Examples | Typical cost | Choose this when |
|---|---|---|---|---|
| **Data-free** | weights only (maybe BatchNorm statistics) | RTN, HQQ, DFQ/CLE, ZeroQ, SQuant | seconds–minutes | Data is private, regulated or absent |
| **Calibration** | activation statistics from ~100–1000 samples | min–max/percentile/KL, AWQ, SmoothQuant, FP8 static | minutes | The default for PTQ |
| **Reconstruction** | layer or block inputs *and outputs*, optimized against | AdaRound, BRECQ, GPTQ, OmniQuant | minutes–hours | 4 bits and below, or W4A4 |
| **Training** | labels, or a teacher's outputs | QAT, LSQ, QAD, EfficientQAT, BitNet | hours–weeks of GPU time | PTQ is not enough, and you can afford it |

### Axis 2 — timing

**Post-training** quantization never updates the weights with gradients from a training loss (though reconstruction methods do optimize them against layer outputs). **Quantization-aware fine-tuning** — QLoRA, EfficientQAT, QAD — runs a short training phase on a pretrained model. **Quantization-aware training** keeps fake quantization in the loop for a full or substantial training run. **Native low-bit training** never has a high-precision model at all: BitNet b1.58 and FP4-pretrained models are born quantized.

### Axis 3 — static vs dynamic activations

Static scales are calibrated once and baked in; dynamic scales are computed from each input (usually per token) at run time. Dynamic quantization trades a reduction per token for robustness to input variation — cheap in memory-bound LLM decode, less so in latency-critical CNNs ([Chapter 9](./09_dynamic_vs_static.md)). Weight-only methods have no activation quantization at all.

### Axis 4 — the grid

Uniform integers (INT8/INT4), floats (FP8/FP4), fixed non-uniform tables (NF4, IQ4_NL), and learned codebooks over vectors of weights (AQLM, QuIP#, QTIP). Moving down the list improves fidelity per bit and makes dequantization more expensive ([Chapter 16](./16_nonuniform_and_codebook.md)).

### Axis 5 — fixed vs searched bit allocation

Uniform bit-width everywhere, or a per-layer (or per-tensor) allocation chosen from sensitivity: HAWQ, HAQ, EXL2's bit search, GGUF's `_S`/`_M`/`_L` mixes, ModelOpt's AutoQuantize ([Chapter 14](./14_mixed_precision_search.md)).

### Axis 6 — transform first

An entire family that is neither PTQ nor QAT in the usual sense: rewrite the model into a functionally equivalent one that is easier to quantize, then quantize it with any method on the other axes. Cross-layer equalization and SmoothQuant rescale channels; QuaRot and SpinQuant rotate; OmniQuant and FlatQuant learn the transform. These compose with everything: QuaRot is usually followed by GPTQ; AWQ is a transform followed by RTN.

## Who applies it, and when it matters

| Who | Examples | What it can afford | What it cannot | Choose this when |
|---|---|---|---|---|
| **Framework at load time** | bitsandbytes NF4/INT8, TorchAO `quantize_`, HQQ, transformers `load_in_*` | data-free methods, seconds | Hessians, calibration passes, reconstruction | Experimentation; fine-tuning with QLoRA |
| **Offline pipeline** | llm-compressor, ModelOpt, GPTQModel, `llama-quantize` | calibration, reconstruction, QAD | knowledge of the deployment kernels' fusion rules | Producing a checkpoint to serve many times |
| **Compiler / converter** | TensorRT implicit INT8, TFLite converter, QNN converter | layer fusion, per-layer precision choices for the device | expensive optimization; your intent if not annotated | Edge deployment; vendor-controlled stacks |

<div class="rung" data-r="3" data-t="One Taylor expansion, five objectives"></div>

## A hierarchy of objectives from one expansion

The axes look like a list of choices, but most of the algorithmic axis follows from a single expansion. Let $\mathcal{L}(w)$ be the task loss and $\Delta w = \hat{w} - w$ the weight perturbation quantization causes. To second order,

$$\mathcal{L}(w + \Delta w) - \mathcal{L}(w) \approx g^\top \Delta w + \tfrac12\, \Delta w^\top \mathbf{H}\, \Delta w,$$

with gradient $g$ and loss Hessian $\mathbf{H}$. For a converged model $g \approx 0$, leaving the quadratic term. Every PTQ objective is an approximation of $\Delta w^\top \mathbf{H} \Delta w$ at a different level of fidelity:

1. **Tensor MSE**, $\|\Delta w\|^2$: assume $\mathbf{H} \propto I$. This is min–max, percentile and MSE calibration ([Chapter 6](./06_calibration.md)).
2. **Diagonal Hessian**, $\sum_i \mathbf{H}_{ii}\,\Delta w_i^2$: per-weight importance. Sensitivity-weighted k-means (SqueezeLLM), HAWQ's traces, SQuant.
3. **Layer-wise reconstruction.** Assume $\mathbf{H}$ is block-diagonal by layer and, for a linear layer $y = Wx$ whose output error matters through an MSE-like proxy, the layer's block is $\mathbf{H}_\ell \propto \mathbb{E}[xx^\top] \otimes I$. Then
$$\Delta w^\top \mathbf{H}_\ell\, \Delta w \;\propto\; \mathbb{E}\,\|\Delta W\, x\|^2 = \frac{1}{N}\,\|\Delta W X\|_F^2 = \operatorname{tr}\!\left(\Delta W\, \tfrac{1}{N}XX^\top \Delta W^\top\right).$$
This is AdaRound's and GPTQ's objective; GPTQ's $H = 2XX^\top$ is exactly this block ([Chapter 11](./11_reconstruction_ptq.md), [Chapter 24](./24_gptq.md)).
4. **Block-wise reconstruction**: keep the off-diagonal Hessian terms *within* a residual block (BRECQ), reconstructing the block's output instead of each layer's.
5. **Full loss**: no approximation — train through the quantizer with the task loss (QAT) or with KL to the full-precision model's outputs (QAD).

Moving down the list, the objective gets closer to what you care about, the data requirement rises (axis 1), and the cost rises by orders of magnitude.

<div class="callout check"><span class="ct">Numerical check</span>For a single linear layer with input covariance $\Sigma_x = \frac1N XX^\top$, the reconstruction error of a perturbation $\Delta W$ is $\operatorname{tr}(\Delta W \Sigma_x \Delta W^\top)$. With uncorrelated, unit-variance inputs ($\Sigma_x = I$) this reduces to $\|\Delta W\|_F^2$ — tensor MSE. GPTQ beats round-to-nearest only to the extent that $\Sigma_x$ is <em>not</em> a multiple of the identity: correlated or unequal-variance inputs. On the GPTQ lab's synthetic 8 × 32 layer at 3 bits, inputs with correlation 0.75 and three channels five times larger give RTN 14.95 dB and GPTQ 19.53 dB of output SQNR — a 4.6 dB gain. The same layer with uncorrelated inputs gives 14.90 and 15.32 dB: the gain falls to 0.4 dB (computed with <code>gptq()</code> and <code>rtn()</code> in <code>ql-core.js</code>).</div>

The expansion also explains the **data axis**. Tensor MSE needs no data. The diagonal Hessian needs gradients or activation statistics. Layer reconstruction needs inputs $X$. The full loss needs labels or a teacher. Each step down the hierarchy needs strictly more information about the data distribution, and that — not the algorithm's cleverness — is why it does better.

<div class="rung" data-r="4" data-t="A decision tree and the master table"></div>

## The master decision tree

<div class="flow v">
<div class="fn ca"><span class="k">start</span><b>What bits and hardware?</b>From Chapter 1: what the device executes natively, and whether you are memory- or compute-bound.</div>
<div class="fa">→</div>
<div class="fn c1"><span class="k">8 bits</span><b>Calibration-only PTQ</b>INT8 per-channel W, static or dynamic A; FP8 on GPUs. Add SmoothQuant if LLM activations clip. Almost always enough.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">4 bits, weights only</span><b>Reconstruction or activation-aware PTQ</b>GPTQ or AWQ, group 128; or GGUF K-quants with an imatrix. Mixed precision for sensitive layers.</div>
<div class="fa">→</div>
<div class="fn c6"><span class="k">4 bits, W and A</span><b>Transform, then reconstruct</b>NVFP4/MXFP4 on Blackwell-class hardware; rotations (QuaRot/SpinQuant) + GPTQ for integer W4A4.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">still short</span><b>Train</b>QAD against the full-precision model (LLMs), QAT with LSQ (CNNs), EfficientQAT for 2–3-bit weights.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">below 3 bits</span><b>Codebooks or native training</b>QTIP/EXL3/AQLM/IQ-quants post-training; ParetoQ-style QAT or ternary training for 1–2 bits.</div>
</div>

### Cost by family

| Family | Data | Wall clock, 8B LLM, one GPU | GPU memory | Engineering effort | Choose this when |
|---|---|---|---|---|---|
| **RTN / HQQ** | none | seconds–minutes | one layer | trivial | Baselines; fast iteration |
| **Calibration (FP8, INT8, SmoothQuant)** | ~512 samples | minutes | model + activations | low | 8-bit targets |
| **AWQ** | ~128 samples | ~10–20 min | one block at a time | low | 4-bit weights, fast |
| **GPTQ** | 128 × 2048 tokens | ~10–30 min | one layer + its Hessian | low | 4-bit weights, best RTN-free baseline |
| **Rotation + GPTQ** | 128–800 samples | ~30 min–hours (learned rotations) | full model for SpinQuant | moderate | W4A4 integer |
| **QAD / QAT** | 10⁸–10¹⁰ tokens | hours–days, multi-GPU | full training state | high | PTQ falls short |

Wall-clock ranges are orders of magnitude from the methods' papers and toolkits' documentation, not benchmarks; see the method chapters for measured conditions.

## Every method on the axes

The table below is generated from the same data as [Appendix C](./appendix_c_method_index.md) and the lab above, so the three always agree.

| Method | Year | Data | Timing | Activations | Grid | Bits | Transform | Chapter |
|---|:---:|---|---|---|---|---|---|:---:|
{% for m in site.data.methods %}| **{{ m.name }}** | {{ m.year }} | {{ m.axes.data }} | {{ m.axes.time }} | {{ m.axes.act }} | {{ m.axes.grid }} | {{ m.axes.bits }} | {{ m.axes.xform }} | [{{ m.ch | split: "_" | first }}](./{{ m.ch }}.html) |
{% endfor %}

<div class="callout practice"><span class="ct">Reading a new paper</span>Place it on the six axes before reading the results. If it differs from the strongest existing method on only one axis, its comparison should isolate that axis — same data, same timing, same grid. Many published gains vanish when, say, a reconstruction method is compared against a calibration-only baseline and credited to its grid.</div>

<div class="rung" data-r="5" data-t="The axes are converging"></div>

## Where the taxonomy is blurring

- **PTQ is becoming short QAT.** Reconstruction methods optimize weights against outputs; OmniQuant and FlatQuant learn transforms with gradient descent; QAD is a few billion tokens of fine-tuning. The line between "post-training" and "training" is now a matter of how many tokens you spend.
- **Scaling laws for precision.** Studies of how quantization interacts with model size and training tokens find that models trained on more tokens degrade more under post-training quantization ([Kumar et al., 2024](https://arxiv.org/abs/2411.04330); [Ouyang et al., 2024](https://arxiv.org/abs/2411.17691)). If that holds, the data and timing axes become coupled: the more over-trained the model, the further down the hierarchy you must go.
- **The format absorbs the transform.** Block-scaled floats do part of what transforms did for integer grids ([Chapter 27](./27_rotation_methods.md)), merging axes 4 and 6.

<div class="callout frontier"><span class="ct">Open question</span>Is there a quantity, measurable on the float model, that predicts how far down the objective hierarchy a given model and bit-width will need to go? Hessian spectra, kurtosis and outlier counts each predict part of it; none predicts it reliably across model families.</div>

<div class="rung-end"></div>

## Key Takeaways

- Methods differ on at least six independent axes — data, timing, static/dynamic activations, grid, bit allocation, transform — plus who applies them; PTQ vs QAT is only the timing axis.
- Most PTQ objectives are approximations of the same second-order term $\Delta w^\top \mathbf{H} \Delta w$: tensor MSE, diagonal Hessian, layer reconstruction, block reconstruction, full loss.
- Each step down that hierarchy needs more information about the data and costs more, and that information — not cleverness — is why it does better.
- Transforms (equalization, rotation, learned) are their own family and compose with every other method.
- When comparing methods, hold all axes but one fixed.

## Check yourself

<details class="check"><summary>Where do AWQ and GPTQ differ on the six axes?</summary><p>Both are calibration-to-reconstruction PTQ for 4-bit uniform weights with fixed bits. AWQ is a transform (activation-aware channel scaling) followed by round-to-nearest; GPTQ is a reconstruction algorithm with no transform. Axis 6 and the data level differ; the grid and timing do not.</p></details>

<details class="check"><summary>Why does GPTQ need calibration data while HQQ does not?</summary><p>GPTQ minimizes layer-output error, which depends on the input covariance $XX^\top$ — data. HQQ minimizes a weight-space objective that needs only the weights.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| A Survey of Quantization Methods for Efficient Neural Network Inference | Gholami et al., 2021 | [arXiv:2103.13630](https://arxiv.org/abs/2103.13630) | The standard PTQ/QAT taxonomy |
| Up or Down? Adaptive Rounding for Post-Training Quantization (AdaRound) | Nagel et al., 2020 | [arXiv:2004.10568](https://arxiv.org/abs/2004.10568) | The Taylor-expansion argument to layer-wise reconstruction |
| BRECQ | Li et al., 2021 | [arXiv:2102.05426](https://arxiv.org/abs/2102.05426) | Block-wise reconstruction and the Fisher argument |
| GPTQ | Frantar et al., 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | $H = 2XX^\top$ as the layer Hessian |
| Scaling Laws for Precision | Kumar et al., 2024 | [arXiv:2411.04330](https://arxiv.org/abs/2411.04330) | Post-training quantization degrades more with more training data |
| Low-Bit Quantization Favors Undertrained LLMs | Ouyang et al., 2024 | [arXiv:2411.17691](https://arxiv.org/abs/2411.17691) | Quantization-induced degradation vs training tokens |
| Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery | NVIDIA, 2026 | [arXiv:2601.20088](https://arxiv.org/abs/2601.20088) | QAD as short training with a teacher |

---

**Next:** [Chapter 9 — Dynamic vs Static Quantization](./09_dynamic_vs_static.md) — axis 3 in depth.
