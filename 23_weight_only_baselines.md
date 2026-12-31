---
title: "Chapter 23 — Weight-Only Baselines"
description: "The zero-calibration options every LLM quantization method must beat: round-to-nearest with groups, LLM.int8()'s outlier decomposition and its 6.0 threshold, bitsandbytes NF4 with double quantization exactly as QLoRA uses it, HQQ's half-quadratic zero-point optimization, optimum-quanto and TorchAO's int4/int8 weight-only configs with the tinygemm layout — measured side by side on an LLM-shaped layer."
related:
  - { id: mo-llm, why: "LLM quantization methods in the model-optimization guide." }
  - { id: mo-lora, why: "QLoRA and the NF4 base model it trains against." }
  - { id: langmod-qtech, why: "Quantization techniques for language models." }
---

[← Back to Table of Contents](./README.md)

# Chapter 23 — Weight-Only Baselines

> *"Before you calibrate anything, round to nearest in groups of 128 and measure. That number is what every clever method has to beat."*

<div class="rung" data-r="0" data-t="A shop that rounds its prices"></div>

## Rounding the price tags

A toy shop wants smaller price tags, so it rounds every price. The simplest rule: round everything to the nearest dollar. A $3.20 toy becomes $3 — fine. But a 40-cent sticker becomes $0, and that's a problem.

So the shop gets cleverer. **Each shelf gets its own unit**: the sticker shelf rounds to the nearest 5 cents, the bicycle shelf to the nearest 10 dollars. Now every shelf is rounded sensibly. That's grouping.

Next idea: most toys cost between $1 and $10, very few cost $90. So put **more possible prices where most toys are** — lots of tags around $2–$8, only a couple up near $90. That's NF4.

And one last trick: a handful of items are wildly expensive — a giant dollhouse, a robot. Rounding those causes the biggest mistakes, so **keep their exact prices** and round everything else. That's LLM.int8().

None of these needs to know which toys customers buy. They only look at the prices themselves. That makes them fast and simple — and a good starting point to compare the fancier methods against.

<div class="rung" data-r="1" data-t="The baselines at a glance"></div>

## What "zero-calibration" buys and costs

Every method in this chapter looks **only at the weights** (LLM.int8() also looks at activations at runtime, but needs no calibration set). They quantize a 70B model in minutes, need no data, and cannot overfit to a calibration domain. What they cannot do is use the **input statistics** to decide which weight errors matter — the thing GPTQ ([Chapter 24](./24_gptq.md)) and AWQ ([Chapter 25](./25_awq.md)) add.

<div class="cards">
<div class="card c1"><span class="k">RTN + groups</span><h4>Round to nearest, scale per 64–128 weights</h4><p>The true baseline. INT4 g128 costs 4.125–4.25 bits per weight and is surprisingly strong on large models.</p></div>
<div class="card c4"><span class="k">LLM.int8()</span><h4>INT8 everywhere except outlier features</h4><p>Activation columns with any value ≥ 6.0 stay in FP16. Near-lossless 8-bit, but slower than FP16.</p></div>
<div class="card c2"><span class="k">NF4</span><h4>16 levels at Gaussian quantiles</h4><p>Absmax per 64 weights, levels placed where normally distributed weights are dense; double quantization brings it to ~4.127 bits.</p></div>
<div class="card c5"><span class="k">HQQ</span><h4>Optimize the zero-points</h4><p>A few iterations of half-quadratic splitting fit scales and zero-points to a sparsity-promoting error; seconds per model.</p></div>
<div class="card c6"><span class="k">TorchAO</span><h4>Kernel-first configs</h4><p><code>Int4WeightOnlyConfig</code> with the tinygemm layout; <code>Int8WeightOnlyConfig</code>. Integrates with <code>torch.compile</code>.</p></div>
</div>

<div class="lab" data-lab="bpw"><noscript>Interactive: effective bits per weight — payload plus scales, zero-points and second-level scales — for 30 formats.</noscript></div>

<div class="rung" data-r="2" data-t="Each baseline, mechanism by mechanism"></div>

## Round-to-nearest with groups: the true baseline

Per-output-channel scales put one scale on 4096 or more weights; a single large weight sets the step for all of them, and at 4 bits that is ruinous. **Groups** of 32–128 consecutive weights along the input dimension, each with its own scale (and optionally zero-point), shrink that blast radius. The cost is scale storage: a 16-bit scale per 128 weights adds 0.125 bits, a scale and zero-point 0.25 ([Chapter 4](./04_granularity.md)). INT4 g128 is the default unit of LLM weight quantization — GPTQ, AWQ, Marlin kernels and most checkpoints use it — so RTN at INT4 g128 is the number every method is measured against.

## LLM.int8(): mixed-precision decomposition

LLM.int8() (Dettmers et al., 2022) does 8-bit matrix multiplication with two ingredients:

1. **Vector-wise quantization.** Activations get one absmax scale per token (row) and weights one per output column. Both scales factor out of each dot product, so the INT8 × INT8 → INT32 product is dequantized with an outer product of scales.
2. **Outlier decomposition.** Feature dimensions where any activation reaches the **threshold, 6.0 by default**, are pulled out and multiplied in FP16:

$$XW = \underbrace{X_{:,O}\,W_{O,:}}_{\text{FP16, outlier features}} + \underbrace{\operatorname{deq}\!\big(\operatorname{int8}(X_{:,\bar O})\,\operatorname{int8}(W_{\bar O,:})\big)}_{\text{INT8, everything else}}.$$

The paper found these outlier features to be systematic — the same few hidden dimensions across tokens and layers — and pervasive in models past about 6.7B parameters, while being a tiny fraction of all features. Removing them from the INT8 path keeps per-token scales small for everything else, and 8-bit inference becomes essentially lossless.

**Why it is slow.** Every forward pass must find the outlier columns, gather them, run two matrix multiplications (one INT8, one FP16) and add the results. That irregular work, plus INT8 quantization of activations on the fly, makes it slower than plain FP16 inference in typical bitsandbytes use. LLM.int8() is a **memory** method: it halves weight memory with almost no quality loss, and pays for it in speed.

<details class="walk" id="walk-oclip" data-walk="calib/oclip"><summary>Outlier decomposition: a dense small part and a sparse exact part</summary></details>

## bitsandbytes NF4 and double quantization

NF4 (Dettmers et al., 2023, the QLoRA paper) is a 4-bit **non-uniform** format: 16 levels placed at quantiles of a standard normal distribution, normalized to [−1, 1], with an exact zero ([Chapter 16](./16_nonuniform_and_codebook.md)). Each block of 64 consecutive weights is divided by its absolute maximum, rounded to the nearest NF4 level, and stored as a 4-bit index plus the block's absmax.

**Double quantization** compresses the absmaxes themselves. With a 32-bit absmax per 64 weights, scales cost $32/64 = 0.5$ bits per weight. QLoRA quantizes the absmaxes to 8 bits in blocks of 256 (after subtracting their mean), with one 32-bit second-level scale per block:

$$\frac{8}{64} + \frac{32}{64 \times 256} = 0.125 + 0.002 = 0.127 \text{ bits per weight},$$

so NF4 + double quantization costs about **4.127 bits per weight**. This is exactly what QLoRA uses for the frozen base model during fine-tuning ([Chapter 32](./32_quantized_finetuning.md)): NF4 storage, double-quantized absmaxes, and BF16 compute (each block is dequantized to BF16 before the matmul).

<div class="lab" data-lab="lloyd"><noscript>Interactive: where uniform, NF4 and Lloyd–Max levels go on a weight distribution, and the error each gives.</noscript></div>

<details class="walk" id="walk-qlora" data-walk="kd/qlora"><summary>QLoRA: a 4-bit base with a float adapter</summary></details>

## HQQ: half-quadratic quantization

HQQ (Badri and Shaji, 2023) keeps the uniform asymmetric grid but **optimizes the zero-point** (and optionally the scale) per group to minimize an $\ell_p$ error with $p < 1$, which tolerates a few large errors in exchange for many small ones — matching the heavy-tailed shape of weight errors. It solves the problem by half-quadratic splitting: alternate a closed-form shrinkage step on the error and a closed-form update of the zero-point. It needs no data and runs in seconds even for 70B models. The gain over RTN is modest at 4 bits and larger at 2–3 bits, where the error model matters more.

<details class="walk" id="walk-hqq" data-walk="llmq/hqq"><summary>HQQ: a robust fit without calibration data</summary></details>

## optimum-quanto

Hugging Face's `optimum-quanto` provides device-agnostic weight quantization (int2/int4/int8/float8 weights) through a simple `quantize` / `freeze` API, with optional activation quantization. Its value is portability — CPU, CUDA, MPS — rather than peak kernel speed.

## TorchAO weight-only configs and the tinygemm layout

TorchAO is PyTorch's native quantization library. Its weight-only configs:

- **`Int8WeightOnlyConfig`** — per-channel INT8 weights, dequantized in the matmul; a reliable 2× memory reduction.
- **`Int4WeightOnlyConfig(group_size=128)`** — asymmetric INT4 with groups. Its default CUDA layout is **tinygemm**'s tensor-core-tiled layout: weights are pre-packed into the order a tensor-core kernel loads them, and scales and zero-points are stored together in BF16 with the zero-point in the *floating-point* domain, so dequantization is a single fused multiply-add, $\hat w = (q - 8)\,s + z$.

Both compose with `torch.compile`, which fuses the dequantization into the surrounding graph.

## Comparison: quality, speed, time to apply

| Method | Bits/weight | Quality at that size | Decode speed vs BF16 | Time to quantize a 70B model | Choose this when |
|---|---|---|---|---|---|
| **INT8 per-channel RTN** | ~8.0 | near-lossless | ~2× with a good kernel | seconds | Safe memory halving |
| **LLM.int8()** | ~8.0 (+ outliers in FP16) | near-lossless, even with outlier features | slower than FP16 | at load time | Memory-limited, speed irrelevant |
| **INT4 g128 RTN** | 4.125–4.25 | the baseline; fine on large models, weaker on small | ~3–3.5× (Marlin, tinygemm) | seconds | Establishing the baseline |
| **NF4 + DQ** (bitsandbytes) | ~4.127 | better than INT4 RTN at the same size | below INT4 kernels; dequantizes to BF16 | at load time | QLoRA fine-tuning; quick experiments |
| **HQQ** | 4.25–4.5 (2–8 supported) | slightly better than RTN at 4 bits, clearly at 2–3 | depends on backend kernel | seconds–minutes | Data-free low-bit, fast iteration |
| **TorchAO int4/int8** | 4.25 / 8 | as RTN | fast (tinygemm, compiled) | seconds | PyTorch-native deployment |
| *GPTQ / AWQ (next chapters)* | 4.125–4.25 | better than RTN, using calibration data | same kernels as INT4 | minutes–hours | The methods that must beat this table |

<details class="walk" id="walk-autoround" data-walk="llmq/autoround"><summary>AutoRound: learn the rounding with the sign of the gradient</summary></details>

<div class="rung" data-r="3" data-t="The baselines, measured on one layer"></div>

## Measuring the baselines

The code builds an LLM-shaped linear layer — 4096 inputs, 1024 outputs, heavy-tailed (Student-t) weights with column scales that vary, and 256 tokens of activations with six systematic outlier features 15–40× larger than the rest. It applies each weight-only baseline and reports bits per weight, weight SQNR and output SQNR, then runs LLM.int8()'s vector-wise INT8 matmul with and without the outlier decomposition.

<details class="code-fold" markdown="1">
<summary>RTN, NF4, HQQ and LLM.int8() on one layer (60 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
K, N, T = 4096, 1024, 256                                  # input features, output features, tokens
W = rng.standard_t(5, (K, N)) * 0.015                      # heavy-tailed weights, as trained LLM weights are
W *= np.exp(0.3 * rng.standard_normal((1, N)))             # output columns of different scale
X = rng.standard_normal((T, K))
out_ch = rng.choice(K, 6, replace=False); X[:, out_ch] *= rng.uniform(15, 40, 6)   # systematic outlier features
Y = X @ W
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())

def rtn(W, b, g=None, sym=True):                           # round-to-nearest; groups of g along the input dimension
    Wg = W.reshape(-1, g if g else K, N)
    if sym:
        s = np.abs(Wg).max(1, keepdims=True) / (2 ** (b - 1) - 1)
        return (np.clip(np.round(Wg / s), 1 - 2 ** (b - 1), 2 ** (b - 1) - 1) * s).reshape(K, N)
    lo, hi = Wg.min(1, keepdims=True), Wg.max(1, keepdims=True); s = (hi - lo) / (2 ** b - 1); z = np.round(-lo / s)
    return ((np.clip(np.round(Wg / s) + z, 0, 2 ** b - 1) - z) * s).reshape(K, N)

NF4 = np.array([-1, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                -0.18477343022823334, -0.09105003625154495, 0, 0.07958029955625534, 0.16093020141124725,
                0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1])
def nf4(W, g=64, double_quant=True):                       # bitsandbytes NF4: absmax per block of 64 consecutive weights
    flat = W.T.reshape(-1, g)                              # (bitsandbytes blocks the flattened [out, in] weight)
    absmax = np.abs(flat).max(1)
    if double_quant:                                       # the absmaxes themselves: 8-bit, blocks of 256, mean-centred
        mu = absmax.mean(); c = (absmax - mu).reshape(-1, 256); s2 = np.abs(c).max(1, keepdims=True) / 127
        absmax = (np.round(c / s2) * s2).ravel() + mu
    v = flat / absmax[:, None]
    q = NF4[np.abs(v[..., None] - NF4).argmin(-1)]
    return (q * absmax[:, None]).reshape(N, K).T

def hqq(W, b=4, g=64, p=0.7, beta=10.0, iters=20):          # HQQ: optimize zero-points against an l_p (p < 1) error model
    Wg = W.T.reshape(-1, g); lo, hi = Wg.min(1, keepdims=True), Wg.max(1, keepdims=True)
    s = (hi - lo) / (2 ** b - 1); z = np.round(-lo / s)
    for _ in range(iters):
        Wq = np.clip(np.round(Wg / s + z), 0, 2 ** b - 1); e = Wg - (Wq - z) * s
        e = np.sign(e) * np.maximum(np.abs(e) - (p / beta) * np.abs(e + 1e-8) ** (p - 1), 0)   # generalized shrinkage
        z = np.mean(Wq - (Wg - e) / s, axis=1, keepdims=True); beta *= 1.01                     # closed-form zero-point
    return ((np.clip(np.round(Wg / s + z), 0, 2 ** b - 1) - z) * s).reshape(N, K).T

print(f"{'weight-only scheme':38s}{'bits/weight':>12s}{'weight SQNR':>13s}{'output SQNR':>13s}")
for name, Wq, bpw in (("INT8 per-channel (RTN)", rtn(W, 8), 8 + 16 / K),
                      ("INT4 per-channel (RTN)", rtn(W, 4), 4 + 16 / K),
                      ("INT4 g128 symmetric (RTN)", rtn(W, 4, 128), 4 + 16 / 128),
                      ("INT4 g128 asymmetric (RTN)", rtn(W, 4, 128, sym=False), 4 + 32 / 128),
                      ("INT4 g64 asymmetric (RTN)", rtn(W, 4, 64, sym=False), 4 + 32 / 64),
                      ("INT4 g64 asymmetric (HQQ zero-points)", hqq(W), 4 + 32 / 64),
                      ("NF4 g64, no double quant", nf4(W, double_quant=False), 4 + 32 / 64),
                      ("NF4 g64 + double quant (QLoRA)", nf4(W), 4 + 8 / 64 + 32 / (64 * 256))):
    print(f"{name:38s}{bpw:12.3f}{sqnr(W, Wq):11.2f} dB{sqnr(Y, X @ Wq):11.2f} dB")

# LLM.int8(): INT8 vector-wise (per token row of X, per output column of W), outlier features kept in FP16
def int8_vw(X, W):
    sx = np.abs(X).max(1, keepdims=True) / 127; sw = np.abs(W).max(0, keepdims=True) / 127
    return (np.round(X / sx) @ np.round(W / sw)) * sx * sw  # exact int32 accumulate, then dequantize
for thr in (None, 6.0):
    cols = np.zeros(K, bool) if thr is None else (np.abs(X) >= thr).any(0)
    Yq = int8_vw(X[:, ~cols], W[~cols]) + X[:, cols] @ W[cols]
    print(f"LLM.int8() W8A8 vector-wise, threshold {str(thr):4s}: {cols.sum():4d} of {K} features in FP16 "
          f"({cols.mean():.2%}) -> output SQNR {sqnr(Y, Yq):5.2f} dB")
```

```text
weight-only scheme                     bits/weight  weight SQNR  output SQNR
INT8 per-channel (RTN)                       8.004      34.05 dB      33.86 dB
INT4 per-channel (RTN)                       4.004       9.06 dB       8.97 dB
INT4 g128 symmetric (RTN)                    4.125      15.29 dB      15.17 dB
INT4 g128 asymmetric (RTN)                   4.250      17.50 dB      17.31 dB
INT4 g64 asymmetric (RTN)                    4.500      19.01 dB      18.78 dB
INT4 g64 asymmetric (HQQ zero-points)        4.500      19.40 dB      19.19 dB
NF4 g64, no double quant                     4.500      19.60 dB      19.45 dB
NF4 g64 + double quant (QLoRA)               4.127      19.60 dB      19.46 dB
LLM.int8() W8A8 vector-wise, threshold None:    0 of 4096 features in FP16 (0.00%) -> output SQNR 21.38 dB
LLM.int8() W8A8 vector-wise, threshold 6.0 :    6 of 4096 features in FP16 (0.15%) -> output SQNR 36.85 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Per-channel INT4 is unusable (9.0 dB): heavy-tailed columns of 4096 weights get one scale each. Groups of 128 lift it to 15.2 dB (symmetric, 4.125 bits) and 17.3 dB (asymmetric, 4.25 bits); groups of 64 to 18.8 dB. HQQ's zero-point optimization adds 0.4 dB at the same size. NF4 with double quantization reaches 19.5 dB at 4.127 bits — better than asymmetric INT4 g64 at 4.5 bits, because its levels match the weight distribution and double quantization makes small blocks affordable. LLM.int8()'s decomposition moves just 6 of 4096 features (0.15%) to FP16 and lifts the W8A8 output from 21.4 to 36.9 dB.</div>

Two lessons generalize. First, **granularity is the biggest lever** among zero-calibration methods: per-channel → g128 is worth 6–8 dB, and everything else is worth less than 2. Second, **the activation outliers do not affect weight-only methods at all** — the weight-only rows' output SQNR tracks their weight SQNR — but they wreck W8A8 until they are removed. That asymmetry is why weight-only quantization became the LLM default.

### Why vector-wise scales factor out

With per-token scales $s^x_t$ and per-column scales $s^w_n$, each output element is

$$Y_{tn} = \sum_k X_{tk} W_{kn} \approx \sum_k (s^x_t\, q^x_{tk})(s^w_n\, q^w_{kn}) = s^x_t\, s^w_n \sum_k q^x_{tk}\, q^w_{kn},$$

an exact INT32 dot product followed by one multiplication by $s^x_t s^w_n$. Both scales sit outside the sum, which is why "per-token × per-output-channel" is the finest granularity an integer GEMM supports without extra work ([Chapter 4](./04_granularity.md)).

<div class="rung" data-r="4" data-t="Applying each baseline"></div>

## Recipes

```python
# no-run — bitsandbytes through transformers: LLM.int8() and NF4 + double quantization
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
int8 = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
nf4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", quantization_config=nf4, device_map="auto")
```

```python
# no-run — HQQ through transformers
from transformers import AutoModelForCausalLM, HqqConfig
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", device_map="cuda",
                                             quantization_config=HqqConfig(nbits=4, group_size=64))
```

```python
# no-run — TorchAO weight-only, compiled
import torch
from torchao.quantization import quantize_, Int4WeightOnlyConfig, Int8WeightOnlyConfig
quantize_(model, Int4WeightOnlyConfig(group_size=128))        # tinygemm layout on CUDA
model = torch.compile(model, mode="max-autotune")
```

```python
# no-run — optimum-quanto
from optimum.quanto import quantize, freeze, qint4
quantize(model, weights=qint4); freeze(model)
```

## How to use the baselines

1. **Always run INT4 g128 RTN first** and measure it with KL-divergence to the BF16 model and a downstream task ([Chapter 48](./48_evaluating_quantized_models.md)). If it is within your budget — common for 70B-class models — you are done.
2. **Use NF4 + DQ for fine-tuning** (QLoRA) and quick experiments; it is not the fastest inference format.
3. **Use HQQ** when you need 2–3-bit weights without data, or want to iterate on settings in seconds.
4. **Move to GPTQ or AWQ** when RTN's loss is too large — typically for models under ~13B, at 3 bits, or when the task is sensitive.

<div class="callout pitfall"><span class="ct">Baseline pitfalls</span><ul><li><b>Comparing a method against per-channel RTN.</b> Per-channel INT4 is a straw man; the real baseline is grouped RTN at the same bits per weight.</li><li><b>Ignoring the scale overhead.</b> NF4 without double quantization is 4.5 bits per weight, not 4.</li><li><b>Benchmarking LLM.int8() for speed.</b> It exists for memory, not throughput.</li><li><b>NF4 for serving.</b> bitsandbytes dequantizes to BF16 per matmul; dedicated INT4 kernels (Marlin, tinygemm, Machete) are faster for inference.</li></ul></div>

<div class="rung" data-r="5" data-t="How strong is round-to-nearest?"></div>

## The baseline keeps getting stronger

- **Large models quantize better.** Weight-only INT4 g128 RTN loses less on 70B-class models than on 7B-class ones; the gap that GPTQ and AWQ close is largest on small models and at 3 bits.
- **Better grids without data.** Non-uniform grids (NF4), optimized zero-points (HQQ) and microscaling formats (MXFP4, NVFP4) all improve on uniform RTN without calibration.
- **Trained-for-quantization checkpoints.** Models released with quantization-aware training or post-training quantization recipes from the vendor (for example, QAT-trained 4-bit releases) make zero-calibration RTN of the published weights the right deployment choice.

<div class="callout frontier"><span class="ct">Open question</span>How much of the GPTQ/AWQ advantage over RTN survives at the largest model sizes and with better grids? Published comparisons show the gap shrinking with scale and with non-uniform or microscaled formats, but a systematic study across model families, formats and tasks — with KL-divergence rather than perplexity — is still missing.</div>

<div class="rung-end"></div>

## Key Takeaways

- INT4 g128 round-to-nearest is the baseline every LLM weight quantization method must beat, at 4.125–4.25 bits per weight.
- LLM.int8() keeps feature dimensions with activations ≥ 6.0 in FP16 and the rest in vector-wise INT8: near-lossless and slow — a memory method.
- NF4 places 16 levels at normal quantiles with absmax blocks of 64; double quantization of the absmaxes brings it to ~4.127 bits. This is QLoRA's frozen base format.
- HQQ optimizes zero-points against a heavy-tailed error model in seconds and helps most at 2–3 bits.
- TorchAO's int4 weight-only uses the tinygemm tiled layout with float-domain zero-points for fast fused dequantization.
- Granularity is the biggest zero-calibration lever; activation outliers don't touch weight-only methods.

## Check yourself

<details class="check"><summary>Derive NF4 + double quantization's bits per weight.</summary><p>4 bits per weight, plus an 8-bit absmax per 64 weights (0.125 bits), plus a 32-bit second-level scale per 256 absmaxes, i.e. per 16,384 weights (0.002 bits): about 4.127.</p></details>

<details class="check"><summary>Why does LLM.int8() keep outlier <em>feature dimensions</em> rather than outlier tokens in FP16?</summary><p>The outliers are systematic in a few hidden dimensions across all tokens. Removing those columns of X (and the matching rows of W) takes them out of every token's absmax, so the per-token INT8 scales of the remaining features stay small.</p></details>

<details class="check"><summary>Why can INT4 g128 RTN be fine for a 70B model and not for a 7B model?</summary><p>Larger models are more redundant and tolerate the same per-weight noise with less output degradation; the gap that data-aware methods close is largest on smaller models.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale | Dettmers et al., 2022 | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) | Vector-wise quantization; outlier decomposition; the 6.0 threshold |
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4, double quantization |
| Half-Quadratic Quantization of Large Machine Learning Models | Badri & Shaji, 2023 | [mobiusml.github.io/hqq_blog](https://mobiusml.github.io/hqq_blog/) | HQQ's formulation and solver |
| bitsandbytes | bitsandbytes maintainers | [github.com/bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | `Linear8bitLt`, `Linear4bit`, NF4 table |
| TorchAO | PyTorch | [github.com/pytorch/ao](https://github.com/pytorch/ao) | `Int4WeightOnlyConfig`, tinygemm layout |
| optimum-quanto | Hugging Face | [github.com/huggingface/optimum-quanto](https://github.com/huggingface/optimum-quanto) | Device-agnostic weight quantization |
| The case for 4-bit precision: k-bit Inference Scaling Laws | Dettmers & Zettlemoyer, 2022 | [arXiv:2212.09720](https://arxiv.org/abs/2212.09720) | Block size and data type trade-offs for zero-shot quantization |
