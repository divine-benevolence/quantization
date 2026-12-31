---
title: "Chapter 29 — FP8 and FP4"
description: "Floating-point quantization in practice: FP8 recipes (per-tensor static and dynamic, per-token and per-channel, fine-grained blocks, delayed scaling with an amax history), E4M3 forward and E5M2 backward and why, Transformer Engine; then FP4 — NVFP4's 16-element blocks with an E4M3 scale and a per-tensor FP32 scale against MXFP4's 32-element blocks with a power-of-two E8M0 scale, compared directly; Blackwell's native FP4 path; and what is and isn't known about FP4 quality. Measured with a from-scratch minifloat rounder."
related:
  - { id: mo-formats, why: "Number formats in the model-optimization guide." }
  - { id: langmod-dtypes, why: "Datatypes for language models, FP8 and FP4 included." }
  - { id: nvidia, why: "Hopper and Blackwell tensor-core formats." }
---

[← Back to Table of Contents](./README.md)

# Chapter 29 — FP8 and FP4

> *"An integer grid spends its levels evenly. A float grid spends them where the numbers are small — and most numbers in a neural network are small."*

<div class="rung" data-r="0" data-t="A ruler whose marks get further apart"></div>

## The stretchy ruler

A normal ruler has marks at 1, 2, 3, 4… evenly spaced. If you measure an ant and an elephant with the same ruler, the ant gets no marks at all — it's smaller than one gap — and the elephant needs a ruler a mile long.

Imagine a stranger ruler: the marks are **close together near zero and spread out as you go up** — 1, 1.5, 2, 3, 4, 6, 8, 12, 16… Now the ant gets careful measurements, and the elephant still fits, just more roughly. Being "off by 1" matters for the ant; being "off by 1" doesn't matter for the elephant.

That stretchy ruler is a **floating-point** format. FP8 has 256 marks spread this way, FP4 only 16. The trick that makes FP4 usable is to give every small block of 16 or 32 numbers its own **zoom setting**, so the ruler's fine part lands where that block's numbers actually are.

<div class="rung" data-r="1" data-t="The formats and where they run"></div>

## The low-precision float family

<div class="bitrows">
<div class="bitrow"><span class="bn">E4M3</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>max 448 · smallest subnormal 2⁻⁹ · weights and activations</span></div>
<div class="bitrow"><span class="bn">E5M2</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i></span><span>max 57344 · smallest subnormal 2⁻¹⁶ · gradients</span></div>
<div class="bitrow"><span class="bn">E2M1</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="m"></i></span><span>0, 0.5, 1, 1.5, 2, 3, 4, 6 · the FP4 element</span></div>
<div class="bitrow"><span class="bn">E8M0</span><span class="bits"><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i></span><span>a power of two · the MX block scale</span></div>
</div>

<div class="cards">
<div class="card c1"><span class="k">Hopper (H100/H200)</span><h4>FP8 tensor cores</h4><p>E4M3 and E5M2 at twice BF16's throughput. Scales are applied in software (per tensor, per row, per block).</p></div>
<div class="card c5"><span class="k">Blackwell (B200/GB200)</span><h4>Block-scaled FP8, FP6, FP4</h4><p>MXFP8, MXFP6, MXFP4 and NVFP4 with block scales applied <em>inside</em> the tensor core; FP4 at twice FP8's throughput.</p></div>
<div class="card c2"><span class="k">Elsewhere</span><h4>Ada, AMD, Intel</h4><p>FP8 on Ada (L40S, RTX 40), AMD MI300 (FNUZ variants) and Intel Gaudi; FP4 on AMD MI350-class.</p></div>
</div>

<div class="lab" data-lab="fp4"><noscript>Interactive: INT4, MXFP4 and NVFP4 head to head on several distributions, including MXFP4's scale-rounding clip and NVFP4 with and without its per-tensor scale.</noscript></div>

<div class="rung" data-r="2" data-t="FP8 recipes, then FP4 formats"></div>

## FP8 recipes

FP8 is a float, so its **relative** error is roughly constant (about 2⁻⁴ for E4M3) across its whole range of 2⁻⁹ to 448. A scale is still needed — to place the tensor's values inside that range — but the scale only has to avoid **overflow** at the top and **underflow** at the bottom, not to resolve fine detail. That makes FP8 far more forgiving of outliers than INT8.

| Recipe | Weight scale | Activation scale | Runtime cost | Robustness | Choose this when |
|---|---|---|---|---|---|
| **Per-tensor static** | per tensor | per tensor, calibrated | none | good; a calibration outlier wastes range | Simplest deployment (vLLM/TensorRT static FP8) |
| **Per-tensor dynamic** | per tensor | per tensor, amax computed each forward | one reduction per tensor (fusable) | good | No calibration data |
| **Per-token / per-channel** ("FP8 dynamic") | per output channel | per token, dynamic | one reduction per token (fused) | very good | Default for LLM inference |
| **Fine-grained blocks** | 128 × 128 blocks | 1 × 128 tiles per token | scale per tile in the main loop | best | FP8 training at scale (DeepSeek-V3 style); MXFP8 on Blackwell |
| **Delayed scaling** (training) | from amax history | from amax history | none at the GEMM; history bookkeeping | good if amax drifts slowly | Transformer Engine's classic training recipe |

### Delayed scaling and the amax history

In training, computing a tensor's absolute maximum before quantizing it costs an extra pass over memory. **Delayed scaling** uses the maximum of the last $H$ steps' recorded amaxes instead — the current step's amax is recorded during the cast and used in future steps. The history length trades **saturation** (the current amax exceeds a scale computed from the past, and values clip at 448) against **headroom** (a long history remembers old spikes and wastes range). Transformer Engine adds an optional power-of-two **margin**. Newer recipes use "current scaling" (compute the amax just in time) or block scaling, which the hardware makes cheaper.

<div class="lab" data-lab="fp8scale"><noscript>Interactive: FP8 delayed scaling with amax history length, margin, spikes and drift; saturation and wasted range.</noscript></div>

### E4M3 forward, E5M2 backward

Forward tensors — weights and activations — need **precision**: three mantissa bits give E4M3 twice the resolution of E5M2. Gradients need **range**: their magnitudes span many orders, and a per-tensor scale set by the largest gradient pushes the smallest below E4M3's 2⁻⁹ floor, where they flush to zero. E5M2 reaches 2⁻¹⁶. Transformer Engine's **HYBRID** format is exactly this split. Fine-grained scaling changes the calculus: with a scale per 128 elements, each tile's range is small enough for E4M3, and DeepSeek-V3 trained with E4M3 for all tensors using 1 × 128 activation tiles and 128 × 128 weight blocks.

<details class="walk" id="walk-fp8" data-walk="qat/fp8"><summary>Casting to FP8 (E4M3): sign, exponent, mantissa</summary></details>

<details class="walk" id="walk-lptrain" data-walk="qat/lptrain"><summary>Training in FP8: which tensor is rounded where</summary></details>

## FP4: NVFP4 and MXFP4

FP4 (E2M1) has only 15 distinct values, ±{0.5, 1, 1.5, 2, 3, 4, 6} and 0. One scale per tensor is hopeless; both FP4 formats in production attach a scale to every small block.

<div class="compare">
<div><h4>MXFP4 (OCP Microscaling)</h4><ul><li>Blocks of <b>32</b> elements</li><li>Scale: <b>E8M0</b>, a pure power of two</li><li>Shared exponent = ⌊log₂ amax⌋ − 2 (E2M1's max exponent)</li><li>Effective 4.25 bits per element</li><li>Scale rounding is coarse: the block max lands anywhere in [4, 8) and values above 6 <b>clip</b></li><li>Open standard (OCP MX v1.0): MXFP8, MXFP6, MXFP4, MXINT8</li></ul></div>
<div><h4>NVFP4 (NVIDIA)</h4><ul><li>Blocks of <b>16</b> elements</li><li>Scale: <b>E4M3</b>, a float with 3 mantissa bits</li><li>Block scale ≈ amax / 6, so the block max maps close to 6 — no systematic clip</li><li>Plus one <b>FP32 per-tensor</b> scale so block scales stay inside E4M3's range</li><li>Effective 4.5 bits per element</li><li>Blackwell-native; also emulated elsewhere</li></ul></div>
</div>

The block size and the scale format **are** the whole difference. Smaller blocks contain fewer outliers, so each block's range is tighter. A fractional scale lands each block's maximum on the top of the grid; a power-of-two scale lands it anywhere in a factor-of-two window, wasting up to a bit at the low end and clipping at the high end. The per-tensor FP32 scale exists because E4M3 block scales, alone, cannot represent the tiny scales of small-valued tensors (2⁻⁹ is their floor) — without it, those blocks quantize to zero.

### Blackwell's native FP4 path

Blackwell's fifth-generation tensor cores take FP4 elements and their block scales as inputs and apply the scales inside the MMA, accumulating in FP32 — so W4A4 FP4 GEMMs run with no software dequantization at all, at twice the FP8 rate. That is what makes NVFP4 W4A4 the first 4-bit format that speeds up both prefill and decode ([Chapter 22](./22_why_llms_differ.md)), and why the dequantization engineering of [Chapter 28](./28_w4a8_and_fullstack.md) becomes a format choice on this hardware.

<details class="walk" id="walk-fp4" data-walk="qat/fp4"><summary>Block-scaled FP4: MXFP4 and NVFP4</summary></details>

## What is known about FP4 quality

- **Weights in FP4 work.** OpenAI's gpt-oss models were released with their MoE weights in MXFP4; NVIDIA publishes NVFP4 checkpoints of large open models and reports accuracy within about a point of FP8 on standard benchmarks for the largest ones.
- **NVFP4 is more accurate than MXFP4 at the same element format**, because of the smaller block and the fractional scale; MXFP4 typically needs rotation ([Chapter 27](./27_rotation_methods.md)) or careful scale rounding to close the gap.
- **Training in FP4 is possible.** NVIDIA reported pretraining a 12B-parameter hybrid Mamba-Transformer on 10 trillion tokens with NVFP4 GEMMs — using random Hadamard transforms, two-dimensional weight scaling, stochastic rounding for gradients and about 15% of linear layers kept in BF16 — with loss and downstream accuracy comparable to an FP8 baseline. It is one vendor's result, not yet independently replicated.

### Where the honest uncertainty is

- **4-bit activations on small models.** Most strong FP4 results are on large models; W4A4 on 1–8B models loses more and is less studied.
- **Long-context and reasoning tasks.** Short benchmarks dominate published evaluations; multi-step reasoning, long-context retrieval and code generation are where small per-token errors compound, and evidence there is thinner.
- **Which recipe.** Rotations, block-size choices, which layers stay in FP8, and scale-calibration choices vary between reports, so "FP4 quality" is really "this recipe's quality".
- **Perplexity vs KL.** Many reports use perplexity, which hides damage that KL-divergence and per-token flip rates reveal ([Chapter 48](./48_evaluating_quantized_models.md)).

<div class="rung" data-r="3" data-t="FP8 and FP4, measured"></div>

## The experiment

The code implements round-to-nearest for any minifloat (with subnormals and saturation), then: **A** compares INT8 and E4M3 on activations with 60× outlier channels, and E4M3 vs E5M2 on gradients spanning 12 decades; **B** compares INT4 g32, MXFP4, NVFP4 and INT4 g16 on three distributions, measures MXFP4's scale-rounding clip, and shows NVFP4 with and without its per-tensor scale on tiny-valued weights; **C** simulates delayed scaling with a drifting, spiky amax.

<details class="code-fold" markdown="1">
<summary>A minifloat rounder, FP8 recipes and FP4 block formats (54 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
FMT = {"e4m3": (3, -6, 448.0), "e5m2": (2, -14, 57344.0), "e2m1": (1, 0, 6.0)}   # mantissa bits, min exponent, max
def fp_round(x, fmt):                                          # round to nearest (ties to even), saturate, with subnormals
    m, emin, vmax = FMT[fmt]; a = np.abs(x)
    e = np.maximum(np.floor(np.log2(np.maximum(a, 1e-300))), emin)
    step = 2.0 ** (e - m); return np.sign(x) * np.minimum(np.round(a / step) * step, vmax)
print("E2M1 values:", np.unique(np.abs(fp_round(np.linspace(-7, 7, 2001), "e2m1"))))

# A. FP8 for activations: relative precision makes it robust to outliers; per-tensor vs per-token scales
X = rng.standard_normal((512, 4096)); X[:, rng.choice(4096, 8, replace=False)] *= 60
i8 = lambda x, s: np.clip(np.round(x / s), -127, 127) * s
for name, s_t in (("per-tensor", np.abs(X).max()), ("per-token", np.abs(X).max(1, keepdims=True))):
    print(f"activations with 60x channels, {name:10s}: INT8 {sqnr(X, i8(X, s_t / 127)):5.1f} dB | "
          f"E4M3 {sqnr(X, fp_round(X / (s_t / 448), 'e4m3') * (s_t / 448)):5.1f} dB")
g = np.exp(rng.normal(-12, 3, 200_000)) * rng.choice([-1, 1], 200_000)          # gradients: many decades of magnitude
for fmt in ("e4m3", "e5m2"):
    s = np.abs(g).max() / FMT[fmt][2]; q = fp_round(g / s, fmt) * s
    print(f"gradients spanning {np.log10(np.abs(g).max() / np.abs(g).min()):.0f} decades, {fmt.upper()} per-tensor: "
          f"{(q == 0).mean():6.2%} flushed to zero, SQNR {sqnr(g, q):5.1f} dB, median relative error {np.median(np.abs(q - g) / np.abs(g)):.1%}")

# B. FP4: MXFP4 (32-element blocks, E8M0 power-of-two scale) vs NVFP4 (16-element blocks, E4M3 scale + FP32 tensor scale)
def mxfp4(x):
    b = x.reshape(-1, 32); amax = np.abs(b).max(1, keepdims=True)
    sc = 2.0 ** (np.floor(np.log2(amax)) - 2)                # OCP MX: shared exponent = floor(log2 amax) - emax(E2M1)
    return (fp_round(b / sc, "e2m1") * sc).reshape(x.shape), (np.abs(b / sc) > 6).mean()
def nvfp4(x, tensor_scale=True):
    b = x.reshape(-1, 16); amax = np.abs(b).max(1, keepdims=True)
    ts = np.abs(x).max() / (448 * 6) if tensor_scale else 1.0  # FP32 per-tensor scale keeps block scales inside E4M3
    sc = fp_round(amax / 6 / ts, "e4m3") * ts                 # block scale stored in E4M3
    with np.errstate(divide="ignore", invalid="ignore"): q = np.where(sc > 0, fp_round(b / sc, "e2m1") * sc, 0)
    return q.reshape(x.shape)
def int4(x, g):
    b = x.reshape(-1, g); s = np.abs(b).max(1, keepdims=True) / 7; return (np.clip(np.round(b / s), -7, 7) * s).reshape(x.shape)
data = {"Gaussian": rng.standard_normal(1 << 16), "Laplace": rng.laplace(size=1 << 16),
        "Student-t (3)": rng.standard_t(3, 1 << 16)}
print(f"{'':14s}{'INT4 g32':>10s}{'MXFP4':>9s}{'NVFP4':>9s}{'INT4 g16':>10s}   bits/element: 4.50, 4.25, 4.50, 5.00")
for name, x in data.items():
    mx, clip = mxfp4(x)
    print(f"{name:14s}{sqnr(x, int4(x, 32)):10.2f}{sqnr(x, mx):9.2f}{sqnr(x, nvfp4(x)):9.2f}{sqnr(x, int4(x, 16)):10.2f}"
          f"   (MXFP4 elements clipped by the power-of-two scale: {clip:.2%})")
tiny = rng.standard_normal(1 << 16) * 1e-4
print(f"tiny weights (std 1e-4): NVFP4 with tensor scale {sqnr(tiny, nvfp4(tiny)):5.2f} dB, without {sqnr(tiny, nvfp4(tiny, False)):6.2f} dB"
      f" (block scales underflow E4M3's 2^-9)")

# C. Delayed scaling in FP8 training: scale from the amax history vs the current amax
amax = np.exp(np.cumsum(rng.normal(0.004, 0.02, 2000)))                        # drifting activation amax
spikes = rng.random(2000) < 0.01; amax[spikes] *= rng.uniform(2, 6, spikes.sum())
for H in (1, 16, 1024):
    hist = np.array([amax[max(0, t - H):t].max() if t else amax[0] for t in range(2000)])   # scale uses past steps only
    sat = (amax > hist).mean(); headroom = np.median(hist / amax)
    print(f"delayed scaling, amax history {H:4d}: {sat:5.1%} of steps saturate (current amax above the scale), "
          f"median headroom {headroom:4.2f}x (wasted range)")
```

```text
E2M1 values: [0.  0.5 1.  1.5 2.  3.  4.  6. ]
activations with 60x channels, per-tensor: INT8  13.8 dB | E4M3  31.7 dB
activations with 60x channels, per-token : INT8  20.9 dB | E4M3  33.7 dB
gradients spanning 12 decades, E4M3 per-tensor: 49.87% flushed to zero, SQNR  34.7 dB, median relative error 97.9%
gradients spanning 12 decades, E5M2 per-tensor:  0.07% flushed to zero, SQNR  28.7 dB, median relative error 4.3%
                INT4 g32    MXFP4    NVFP4  INT4 g16   bits/element: 4.50, 4.25, 4.50, 5.00
Gaussian           20.31    18.80    20.39     21.45   (MXFP4 elements clipped by the power-of-two scale: 2.28%)
Laplace            18.32    17.91    20.67     19.88   (MXFP4 elements clipped by the power-of-two scale: 2.17%)
Student-t (3)      16.75    16.88    20.81     18.88   (MXFP4 elements clipped by the power-of-two scale: 1.78%)
tiny weights (std 1e-4): NVFP4 with tensor scale 20.43 dB, without   0.00 dB (block scales underflow E4M3's 2^-9)
delayed scaling, amax history    1: 57.3% of steps saturate (current amax above the scale), median headroom 1.00x (wasted range)
delayed scaling, amax history   16: 24.2% of steps saturate (current amax above the scale), median headroom 1.03x (wasted range)
delayed scaling, amax history 1024:  2.1% of steps saturate (current amax above the scale), median headroom 3.21x (wasted range)
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>With 60× outlier channels, per-tensor INT8 gives 13.8 dB and per-tensor E4M3 31.7 dB; per-token scales lift INT8 to 20.9 dB and E4M3 to 33.7 dB — FP8's relative precision makes the scale choice nearly irrelevant. On gradients spanning 12 decades, a per-tensor E4M3 cast flushes half the entries to zero (median relative error 98%) while still reporting 34.7 dB SQNR, because the flushed values carry little energy; E5M2 flushes 0.07% with a 4.3% median relative error. At FP4, NVFP4 matches INT4 g32 on Gaussian data and beats it by 2.4–4.1 dB on Laplace and Student-t at the same 4.5 bits; MXFP4 (4.25 bits) clips about 2% of elements and trails NVFP4 by 1.6–3.9 dB. Without its per-tensor scale, NVFP4 turns weights with a standard deviation of 1e−4 into zeros. Delayed scaling with a history of 1 saturates on 57% of steps; a history of 1024 saturates on 2% but wastes 3.2× of range.</div>

### Why SQNR lied about the gradients

SQNR weights errors by energy: losing half the gradient entries costs almost nothing if they are all small. But each gradient entry updates a different parameter, and a parameter whose gradient is flushed to zero **doesn't learn at all** that step. For gradients, the right metrics are the fraction flushed and the per-entry relative error — and on those, E5M2's extra range wins decisively. This is the formal reason behind E4M3-forward/E5M2-backward, and why fine-grained scaling (which shrinks each block's dynamic range) is what allowed E4M3 everywhere.

### Why MXFP4 clips

With shared exponent $e = \lfloor \log_2 \text{amax} \rfloor - 2$, the block's maximum divided by $2^e$ lands in $[4, 8)$. E2M1's largest value is 6, so whenever the ratio is in $(6, 8)$ — a quarter of the log-range, for uniformly distributed exponents — the block's largest elements clip to 6. And when it lands near 4, the top 1.5 levels of the grid (4 → 6) go unused. NVFP4's E4M3 scale lands the maximum within a few percent of 6 every time.

<div class="rung" data-r="4" data-t="FP8 and FP4 in practice"></div>

## FP8 training with Transformer Engine

```python
# no-run — FP8 GEMMs in training with delayed scaling (E4M3 forward, E5M2 backward)
import torch, transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Format
recipe = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=16, amax_compute_algo="max")
layer = te.Linear(4096, 4096, bias=True).cuda()
with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
    y = layer(torch.randn(8192, 4096, device="cuda"))
y.sum().backward()
```

Transformer Engine 2.x adds current-scaling and block-scaling recipes (including MXFP8 on Blackwell) through the same `fp8_autocast` interface.

## FP8 and NVFP4 for inference

```python
# no-run — llm-compressor: FP8 dynamic (per-channel weights, per-token activations) and NVFP4 W4A4
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
fp8 = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", recipe=fp8, output_dir="Llama-3.1-8B-Instruct-FP8-dynamic")
nvfp4 = QuantizationModifier(targets="Linear", scheme="NVFP4", ignore=["lm_head"])   # calibrates global scales
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", dataset="open_platypus", recipe=nvfp4,
        num_calibration_samples=512, output_dir="Llama-3.1-8B-Instruct-NVFP4")
```

```python
# no-run — NVIDIA ModelOpt for TensorRT-LLM / vLLM
import modelopt.torch.quantization as mtq
model = mtq.quantize(model, mtq.NVFP4_DEFAULT_CFG, forward_loop)   # or mtq.FP8_DEFAULT_CFG
```

## Choosing a float format

| Situation | Format | Why | Choose this when |
|---|---|---|---|
| Hopper inference, accuracy first | W8A8 FP8, per-channel / per-token | near-lossless, 2× math, outlier-tolerant | Default on H100/H200 |
| Hopper inference, memory first | W4A16 (GPTQ/AWQ) or W4A8 FP8 | 4-bit weights, FP8 or BF16 math | Large models on few GPUs |
| Blackwell inference | NVFP4 W4A4 (FP8 for sensitive layers) | 4× math vs BF16, hardware block scales | B200/GB200 serving |
| Open-format FP4 | MXFP4 weights, with rotation for activations | portable across vendors | Cross-vendor checkpoints |
| Training on Hopper | FP8 with delayed or current scaling, HYBRID | proven, Transformer Engine | Large-scale pretraining |
| Training on Blackwell | MXFP8 block scaling; NVFP4 experimentally | hardware block scales | New training runs |

<div class="callout pitfall"><span class="ct">FP8/FP4 pitfalls</span><ul><li><b>E4M3 vs E4M3FNUZ.</b> AMD's FNUZ variants have a different bias and max (240); checkpoints are not interchangeable without rescaling.</li><li><b>Missing the NVFP4 global scale.</b> Exporters that drop the per-tensor FP32 scale silently zero out small-valued tensors.</li><li><b>Judging FP8 gradients by SQNR.</b> Count flushed entries instead.</li><li><b>Assuming FP4 is lossless because FP8 was.</b> FP8 has 7 bits of relative precision headroom over FP4; evaluate FP4 with KL-divergence and real tasks.</li><li><b>MXFP4 activations without rotation.</b> The power-of-two scale and 32-element blocks are much less forgiving than NVFP4 on outlier-heavy activations.</li></ul></div>

<div class="rung" data-r="5" data-t="Where low-precision floats are going"></div>

## Toward 4-bit everything

- **FP4 training.** NVFP4 and MXFP4 pretraining recipes — Hadamard transforms on the GEMM inputs, stochastic rounding for gradients, a few high-precision layers — are moving from research to production.
- **FP6.** MXFP6 (E3M2/E2M3) sits between FP8's safety and FP4's speed; it is supported on Blackwell and AMD's newest accelerators and may become the "safe 4-bit" for sensitive layers.
- **Scales in hardware everywhere.** Block-scaled formats make per-block scaling free, which turns many software quantization methods into format and block-size choices.

<div class="callout frontier"><span class="ct">Open question</span>Is NVFP4's 16-element block with an E4M3 scale the end point, or will smaller blocks, two-level scales or learned codebooks inside the tensor core follow? The trade-off is scale overhead (already 0.5 bits per element) against accuracy, and it will be settled by the next hardware generation as much as by algorithms.</div>

<div class="rung-end"></div>

## Key Takeaways

- FP8's relative precision makes it robust to outliers: the scale only has to avoid overflow and underflow.
- FP8 inference: per-channel weights and per-token dynamic activations are the robust default; training uses delayed, current or fine-grained block scaling.
- E4M3 for forward tensors (precision), E5M2 for gradients (range) — unless block scaling shrinks each block's range enough for E4M3 everywhere.
- NVFP4: 16-element blocks, E4M3 block scale, FP32 tensor scale, 4.5 bits. MXFP4: 32-element blocks, power-of-two E8M0 scale, 4.25 bits, and a systematic clip.
- Blackwell applies FP4 block scales inside the tensor core, making W4A4 fast for both prefill and decode.
- FP4 weights are proven; FP4 activations on small models and on long reasoning tasks are where the uncertainty is.

## Check yourself

<details class="check"><summary>Why does a per-tensor E4M3 cast of a gradient tensor need E5M2 instead, unless the scale is fine-grained?</summary><p>Gradients span many orders of magnitude; a per-tensor scale set by the largest pushes the smallest below E4M3's 2⁻⁹ floor, so they flush to zero and their parameters stop learning. E5M2 reaches 2⁻¹⁶. With a scale per small block, each block's range fits E4M3.</p></details>

<details class="check"><summary>Why does NVFP4 need a per-tensor FP32 scale in addition to its E4M3 block scales?</summary><p>Block scale ≈ amax/6 must be representable in E4M3, whose smallest value is 2⁻⁹ and largest 448. For tensors with very small (or very large) values, the block scales would underflow (or overflow); the tensor scale shifts them into range.</p></details>

<details class="check"><summary>Compute MXFP4's and NVFP4's bits per element.</summary><p>MXFP4: 4 + 8/32 = 4.25. NVFP4: 4 + 8/16 = 4.5, plus a negligible 32 bits per tensor.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| FP8 Formats for Deep Learning | Micikevicius et al., 2022 | [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) | E4M3 and E5M2 definitions; FP8 training and inference |
| OCP Microscaling Formats (MX) v1.0 Specification | Open Compute Project, 2023 | [opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | MXFP8/6/4 and E8M0 scales, block size 32 |
| Microscaling Data Formats for Deep Learning | Rouhani et al., 2023 | [arXiv:2310.10537](https://arxiv.org/abs/2310.10537) | MX format evaluation |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Fine-grained FP8 training with E4M3 everywhere |
| Introducing NVFP4 for Efficient and Accurate Low-Precision Inference | NVIDIA, 2025 | [developer.nvidia.com](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | NVFP4 structure and reported accuracy |
| Pretraining Large Language Models with NVFP4 | NVIDIA, 2025 | [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) | FP4 pretraining recipe and results |
| Transformer Engine | NVIDIA | [github.com/NVIDIA/TransformerEngine](https://github.com/NVIDIA/TransformerEngine) | Delayed scaling, HYBRID format, block-scaling recipes |
| gpt-oss model card | OpenAI, 2025 | [openai.com](https://openai.com/index/gpt-oss-model-card/) | MXFP4 MoE weights in a released model |
