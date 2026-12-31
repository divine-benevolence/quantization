---
title: "Chapter 16 — Non-Uniform and Codebook Quantization"
description: "When the uniform grid is the wrong grid: Lloyd–Max and k-means, SqueezeLLM's sensitivity-weighted k-means, NF4 built from Gaussian quantiles, log and power-of-two grids, vector and product quantization, AQLM's additive codebooks, QuIP#'s E8 lattice, QTIP's trellis codes, GGUF's I-quant grids — against the rate-distortion bound, and the cost that unites them: a lookup in the inner loop."
related:
  - { id: mo-lowrank, why: "Weight clustering and palettization, the codebook cousins." }
  - { id: mo-llm, why: "Codebook methods among the LLM weight-only options." }
  - { id: math, why: "Rate–distortion theory and k-means." }
---

[← Back to Table of Contents](./README.md)

# Chapter 16 — Non-Uniform and Codebook Quantization

> *"Put the marks where the data is. Then pay for looking them up."*

<div class="rung" data-r="0" data-t="A ruler bent to fit the toys"></div>

## A ruler with marks where you need them

Most of the toys in the box are small — little cars, marbles, building blocks — and only a few are big. An ordinary ruler has its marks evenly spaced, so it spends as many marks on the big sizes, where there are hardly any toys, as on the small sizes, where almost every toy lives.

What if you could draw your own ruler? You'd crowd lots of marks together near the small end, where most toys are, and leave just a few marks far apart at the big end. Same number of marks — but most toys would land very close to one.

You could go further. Instead of measuring one thing at a time, measure **pairs**: "a small car next to a big block". If you know which pairs usually go together, you can make a list of common pairs and just say which one it is. That's even more efficient.

Both ideas are in this chapter: rulers with uneven marks (**non-uniform quantization**) and lists of common combinations (**codebooks** and **vector quantization**).

<div class="rung" data-r="1" data-t="Marks that follow the histogram"></div>

## The picture

A uniform grid places its $2^b$ levels evenly across the range. Real weights are bell-shaped or heavier-tailed: most values are near zero. A non-uniform grid places levels densely where the density is high, and sparsely in the tails.

<div class="lab" data-lab="lloyd"><noscript>Interactive: a histogram with the levels of a uniform min–max grid, a uniform grid with MSE-optimal clipping, an NF grid from Gaussian quantiles, and Lloyd–Max (k-means) levels, with the SQNR of each.</noscript></div>

Go one step further and quantize **vectors** — groups of 2, 4 or 8 weights — to entries of a learned list of vectors (a **codebook**). A scalar grid applied to each coordinate makes a rectangular lattice of cells, many of them in regions with no data. A vector codebook places its entries where the data actually falls, and its cells take better-packed shapes.

<div class="lab" data-lab="vq"><noscript>Interactive: 2-D data (correlated, clustered or ring-shaped) with the Voronoi cells of a k-means vector codebook against a scalar grid at the same bits per dimension.</noscript></div>

The price is in the arithmetic. A uniform grid dequantizes with a multiply and an add, right in the registers of the matrix-multiply kernel. A codebook dequantizes with a **table lookup** — which breaks the fused-dequant pattern that makes uniform low-bit kernels fast.

<div class="rung" data-r="2" data-t="Every non-uniform family"></div>

## Scalar non-uniform grids

### Lloyd–Max and k-means

The MSE-optimal scalar quantizer for a density $p(x)$ with $k$ levels $c_1 < \dots < c_k$ satisfies two conditions (Lloyd, 1957/1982; Max, 1960):

1. **Nearest neighbour:** each decision boundary is halfway between adjacent levels, $t_j = (c_j + c_{j+1})/2$.
2. **Centroid:** each level is the mean of the data in its cell, $c_j = \mathbb{E}[x \mid t_{j-1} < x \le t_j]$.

Alternating the two is Lloyd's algorithm — one-dimensional k-means. Applied per tensor or per channel to weights, it is **weight clustering** or **palettization**: store a small table of centroids and a $b$-bit index per weight. Core ML and many mobile toolchains support it natively ([Chapter 37](./37_other_formats.md)).

<details class="walk" id="walk-palett" data-walk="prune/palett"><summary>Palettization: a short list of values and an index for each weight</summary></details>

### SqueezeLLM: sensitivity-weighted k-means

| | |
|---|---|
| **Introduced** | Kim et al., 2023 (arXiv:2306.07629) |
| **Class** | Post-training, non-uniform, dense-and-sparse |
| **Quantizes** | Weights only |
| **Typical bits** | 3, 4 |
| **Granularity** | One lookup table per output channel |
| **Calibration** | ~100 samples (gradients for the Fisher diagonal) |
| **Cost to apply** | Minutes to an hour for 7–13B models |
| **Runtime support** | Custom LUT kernels (SqueezeLLM, some vLLM versions) |
| **Known failure modes** | Kernel availability; gains shrink at 4 bits with small groups |

SqueezeLLM weights each weight's squared error by the diagonal of the Fisher information, $\sum_i F_{ii}(w_i - c(w_i))^2$, so k-means places centroids near the weights that matter most to the loss. It also pulls a small fraction (~0.5%) of outlier and high-sensitivity weights into a sparse FP16 matrix — the **dense-and-sparse** decomposition — so the dense part has a smaller range.

### NF4: a grid fitted to a Gaussian, once

NF4 ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) fixes the levels in advance at quantiles of $\mathcal{N}(0, 1)$, so that a Gaussian-distributed block uses every level equally often. To include an exact zero, it builds 8 positive levels and 7 negative levels from two halves of the quantile function and merges them with 0, then normalizes to $[-1, 1]$; a block's absmax scales the table. With $\Phi^{-1}$ the normal quantile and an offset $\delta = 0.9677$ that keeps the extreme quantiles finite, the positive levels are $\Phi^{-1}$ evaluated at 8 equally spaced probabilities in $(0.5, \delta]$. The resulting 16 values are hard-coded in bitsandbytes — and reproduced exactly by this book's `nfLevels()`. Because the grid is fixed, NF4 needs no fitting and dequantizes with a 16-entry lookup.

<details class="walk" id="walk-qlora" data-walk="kd/qlora"><summary>QLoRA: a 4-bit base with a float adapter</summary></details>

### Log and power-of-two grids

A logarithmic grid places one level per octave: $\{0, \pm 2^{-k}, \ldots, \pm 2^{0}\}$. Multiplying by such a weight is a bit shift, so log-quantized networks need no multipliers — attractive for FPGAs and shift-only accelerators. Its relative step is 100%, far too coarse for most weights; its successful niche is **softmax probabilities** in ViTs, which span many decades and where order of magnitude is what matters ([Chapter 21](./21_vision_transformers.md)).

<details class="walk" id="walk-apot" data-walk="qat/apot"><summary>Powers of two: multiply by shifting</summary></details>

## Vector quantization

### Product quantization and codebooks

Split each weight row into vectors of $d$ consecutive weights and replace each vector by the index of its nearest entry in a codebook $\mathcal{C} = \{c_1, \ldots, c_K\}$ of $d$-dimensional vectors. The rate is $\log_2 K / d$ bits per weight: a codebook of $2^{16}$ entries over 8-dimensional vectors costs 2 bits per weight. **Product quantization** uses separate codebooks for separate sub-vectors to keep $K$ manageable.

### AQLM: additive multi-codebook quantization

| | |
|---|---|
| **Introduced** | Egiazarian et al., 2024 (arXiv:2401.06118) |
| **Class** | Post-training (+ fine-tuning), additive vector quantization |
| **Quantizes** | Weights only |
| **Typical bits** | 2–3 |
| **Granularity** | 8-dimensional vectors, M codebooks |
| **Calibration** | Calibration set plus a fine-tuning phase |
| **Cost to apply** | Many GPU-hours for a 70B model |
| **Runtime support** | `aqlm` kernels, transformers |
| **Known failure modes** | Slow to quantize; decode-time LUT cost at larger batch |

AQLM represents each 8-weight vector as the **sum** of one codeword from each of $M$ learned codebooks, $\hat{v} = \sum_{m=1}^{M} c^{(m)}_{i_m}$, chosen by beam search to minimize the layer's output error; codebooks are then fine-tuned. With $M = 1$ codebook of $2^{16}$ entries over 8 weights it reaches 2 bits per weight; more codebooks add bits.

<details class="walk" id="walk-aqlm" data-walk="llmq/aqlm"><summary>AQLM: a group of weights as a sum of code words</summary></details>

### QuIP#: incoherence plus a lattice

| | |
|---|---|
| **Introduced** | Tseng et al., 2024 (arXiv:2402.04396) |
| **Class** | Post-training, rotation + lattice vector quantization |
| **Quantizes** | Weights only |
| **Typical bits** | 2–4 |
| **Granularity** | 8-dimensional vectors on the E8 lattice |
| **Calibration** | Hessians from calibration data; optional fine-tuning |
| **Cost to apply** | Hours for 70B |
| **Runtime support** | quip-sharp kernels |
| **Known failure modes** | Requires the randomized Hadamard transform at inference |

QuIP# first applies a randomized Hadamard transform to make weights **incoherent** — no large entries, approximately Gaussian ([Chapter 27](./27_rotation_methods.md)). Gaussian-like data in 8 dimensions is quantized best by the **E8 lattice**, the densest sphere packing in 8 dimensions; QuIP# uses a 2-bit codebook built from E8 points ("E8P") that can be decoded with arithmetic instead of a large table, plus a residual stage for 3 and 4 bits.

<details class="walk" id="walk-quip" data-walk="llmq/quip"><summary>QuIP# and QTIP: mix the weights, then round them in groups</summary></details>

### QTIP: trellis-coded quantization

| | |
|---|---|
| **Introduced** | Tseng et al., 2024 (arXiv:2406.11235) |
| **Class** | Post-training, trellis-coded quantization |
| **Quantizes** | Weights only |
| **Typical bits** | 2–4 |
| **Granularity** | Long sequences decoded by a bit-shift trellis |
| **Calibration** | Hessians from calibration data |
| **Cost to apply** | Hours for 70B |
| **Runtime support** | qtip kernels; ExLlamaV3's EXL3 format |
| **Known failure modes** | Decode is sequential within a trellis; kernel complexity |

Vector quantization in very high dimension approaches the rate–distortion bound, but codebooks grow exponentially with dimension. Trellis-coded quantization escapes this by encoding a long sequence as a path through a trellis, decoded by a Viterbi search at quantization time and by a cheap sliding window at inference. QTIP's "bit-shift" trellis and computed (rather than stored) codes make decoding fast enough for GPU inference; it underlies the EXL3 format.

### GGUF's I-quants

llama.cpp's `IQ1_S` … `IQ3_XXS` types quantize groups of 8 weights (with signs stored separately) to entries of fixed grids inspired by the E8 lattice, scaled per 32-weight sub-block, and fitted with an importance matrix from calibration text. They are the codebook branch of GGUF, reaching under 2 bits per weight on CPU ([Chapter 36](./36_gguf_part2.md)).

## The cost that unites them

| Grid | Dequantize | Fits in the GEMM inner loop? | Speed at batch 1 | At large batch | Choose this when |
|---|---|---|---|---|---|
| **Uniform INT** | $s \cdot (q - z)$: one FMA | yes, fused into register loads | memory-bound speed-up ≈ $16/b$ | weight-only gains vanish; INT/FP GEMM if both quantized | The default |
| **Fixed table (NF4, IQ4_NL)** | 16-entry LUT | yes, small LUT in registers/shared memory | close to uniform | compute-bound like any weight-only | Better fit at 4 bits, same cost |
| **Learned scalar LUT (SqueezeLLM, palettization)** | per-channel LUT | mostly, with shared-memory LUTs | close to uniform | LUT bandwidth becomes the bottleneck | 3–4 bits on GPUs or Core ML |
| **Vector codebook (AQLM)** | large codebook gather + sums | partially; codebooks in shared/L1 | good at batch 1 | poor | 2 bits, single-user |
| **Lattice / trellis (QuIP#, QTIP)** | computed decode | yes, with custom kernels | good | moderate | 2–3 bits with custom kernels |

<div class="rung" data-r="3" data-t="How close to the bound each grid gets"></div>

## The rate–distortion bound

For a Gaussian source with variance $\sigma^2$, no quantizer of any kind, at $R$ bits per sample, can achieve lower mean squared error than

$$D(R) = \sigma^2\, 2^{-2R} \quad\Longleftrightarrow\quad \mathrm{SNR} \le 6.02\,R\ \text{dB}.$$

Shannon's bound assumes coding over arbitrarily long blocks. A **fixed-rate scalar** quantizer cannot reach it: at high rate, the Panter–Dite formula for the optimal scalar quantizer of a density $p$ gives

$$D \approx \frac{1}{12}\left(\int p(x)^{1/3}\,dx\right)^{3} 2^{-2R},$$

which for a Gaussian is $\frac{\sqrt{3}\,\pi}{2}\,\sigma^2\, 2^{-2R}$ — a gap of $10\log_{10}(\sqrt{3}\pi/2) = 4.35$ dB to the bound. Vector quantization closes the gap in two ways: a **space-filling** gain from better cell shapes (at most 1.53 dB, $10\log_{10}(\pi e/6)$) and a **shape** gain from placing codewords where the density concentrates.

The code below measures each grid on Gaussian data, and vector quantization at a fixed 1 bit per dimension in 1, 2, 4 and 8 dimensions.

<details class="code-fold" markdown="1">
<summary>Uniform, NF, Lloyd–Max and vector quantizers against the rate–distortion bound (43 lines)</summary>

```python
import numpy as np
from scipy.stats import norm
rng = np.random.default_rng(0)
x = rng.standard_normal(200_000)

def snr(x, xh): return 10 * np.log10((x ** 2).mean() / ((x - xh) ** 2).mean())
def nearest(x, levels):
    levels = np.sort(levels); i = np.clip(np.searchsorted(levels, x), 1, len(levels) - 1)
    lo, hi = levels[i - 1], levels[i]
    return np.where(x - lo < hi - x, lo, hi)
def lloyd(x, k, iters=60):                         # Lloyd-Max = 1-D k-means: nearest-neighbour + centroid steps
    lv = np.quantile(x, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        idx = np.searchsorted((lv[1:] + lv[:-1]) / 2, x)
        lv = np.array([x[idx == j].mean() for j in range(k)])
    return lv
def uniform_best(x, k):                            # uniform grid with the MSE-optimal range
    best = None
    for c in np.linspace(0.5, 4.5, 81):
        lv = np.linspace(-c, c, k); e = ((x - nearest(x, lv)) ** 2).mean()
        best = e if best is None or e < best else best
    return 10 * np.log10((x ** 2).mean() / best)
def nf_levels(b):                                  # NF-b: Gaussian quantiles, exact zero (Dettmers et al. 2023)
    off = 0.9677083; pos = norm.ppf(np.linspace(0.5, off, 2 ** (b - 1) + 1))[1:]
    neg = -norm.ppf(np.linspace(0.5, off, 2 ** (b - 1)))[1:]
    v = np.sort(np.concatenate([neg, [0], pos])); return v / np.abs(v).max()
def nf_best(x, b):
    lv = nf_levels(b); return max(snr(x, nearest(x, lv * c)) for c in np.linspace(1.5, 4.5, 61))

print(f"{'bits':>4s} {'uniform (best clip)':>20s} {'NF (best scale)':>16s} {'Lloyd-Max':>10s} {'rate-distortion bound':>22s}")
for b in (1, 2, 3, 4):
    print(f"{b:4d} {uniform_best(x, 2 ** b):17.2f} dB {nf_best(x, b) if b > 1 else float('nan'):13.2f} dB "
          f"{snr(x, nearest(x, lloyd(x, 2 ** b))):7.2f} dB {6.02 * b:19.2f} dB")

# vector quantization of i.i.d. Gaussians at a fixed 1 bit per dimension: k-means codebooks in n dimensions
for n in (1, 2, 4, 8):
    X = rng.standard_normal((20_000, n)); k = 2 ** n
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(40):
        a = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.array([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    a = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    print(f"VQ, {n}-D, {k:3d} codewords (1 bit/dim): {snr(X, C[a]):5.2f} dB")
```

```text
bits  uniform (best clip)  NF (best scale)  Lloyd-Max  rate-distortion bound
   1              4.40 dB           nan dB    4.40 dB                6.02 dB
   2              9.24 dB          8.15 dB    9.29 dB               12.04 dB
   3             14.24 dB         13.89 dB   14.59 dB               18.06 dB
   4             19.34 dB         20.03 dB   20.16 dB               24.08 dB
VQ, 1-D,   2 codewords (1 bit/dim):  4.42 dB
VQ, 2-D,   4 codewords (1 bit/dim):  4.39 dB
VQ, 4-D,  16 codewords (1 bit/dim):  4.69 dB
VQ, 8-D, 256 codewords (1 bit/dim):  5.22 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Lloyd–Max reproduces the classic Gaussian values (4.40, 9.30, 14.6, 20.2 dB at 1–4 bits) and sits 1.6 to 3.9 dB below the bound, the gap widening toward the 4.35 dB high-rate limit. A uniform grid with the right clip is within 0.1–0.8 dB of Lloyd–Max; NF4 is within 0.15 dB at 4 bits but loses a level to its exact zero and falls behind at 2 bits. Vector quantization at 1 bit per dimension climbs from 4.4 dB in one dimension to about 5.2 dB in eight, toward the 6.02 dB bound — the gain AQLM, QuIP# and QTIP exploit at 2 bits.</div>

## Why 2-bit LLMs need vectors

At 4 bits, uniform grids are within a fraction of a decibel of the best scalar grid, so non-uniform scalar quantization buys little. At 2 bits the picture changes: every scalar grid is at least 2.7 dB from the bound, and with only four levels the shape of the grid matters a great deal. The only way past the scalar limit is to quantize several weights jointly. That is why every successful post-training method at 2 bits — AQLM, QuIP#, QTIP, GGUF's IQ2 types — is a vector quantizer, and why uniform-grid methods (GPTQ, AWQ) stop working there without heavy fine-tuning ([Chapter 30](./30_extreme_low_bit.md)).

<div class="rung" data-r="4" data-t="Using codebook formats"></div>

## Codebook methods in practice

| Need | Format / tool | Notes | Choose this when |
|---|---|---|---|
| **4-bit, fine-tuning with LoRA** | NF4 (bitsandbytes) | fixed table, double-quantized scales | QLoRA ([Chapter 32](./32_quantized_finetuning.md)) |
| **4-bit on Apple devices** | Core ML palettization (k-means LUTs) | per-tensor or grouped LUTs, 2–8 bits | iOS/macOS deployment |
| **3–4-bit on GPUs with LUT kernels** | SqueezeLLM | sensitivity-weighted k-means + sparse outliers | You have its kernels |
| **2–3-bit on a GPU** | QTIP / EXL3, QuIP#, AQLM | vector/lattice/trellis codes | Memory is the constraint at batch 1 |
| **Sub-3-bit on CPU** | GGUF IQ2/IQ3 with an imatrix | lattice-inspired grids | llama.cpp deployment |

```python
# no-run — AQLM and HQQ-vs-codebook comparisons are usually done through transformers integrations
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("ISTA-DASLab/Meta-Llama-3.1-8B-Instruct-AQLM-PV-2Bit-1x16-hf",
                                             torch_dtype="auto", device_map="cuda")   # 2-bit, 1 codebook of 2^16
```

<div class="callout pitfall"><span class="ct">Codebook pitfalls</span><ul><li><b>Batch size changes the verdict.</b> LUT and codebook kernels shine at batch 1; at large batch they can be slower than FP16. Benchmark at your serving batch size.</li><li><b>Calibration-heavy fitting.</b> AQLM and QTIP fit to calibration data and can take many GPU-hours; budget for it.</li><li><b>Format lock-in.</b> Each codebook family needs its own kernels; check that your serving stack supports it before quantizing.</li></ul></div>

<div class="rung" data-r="5" data-t="Codebooks at the frontier"></div>

## Where codebooks are heading

- **Computed codebooks.** QTIP's insight — generate codewords from a cheap function of the index instead of storing them — removes the table-size limit on dimension, and is spreading into kernels and formats (EXL3).
- **Hardware support for non-uniform grids.** FP4's E2M1 is itself a fixed non-uniform grid; research formats that pick a grid per block (Chapter 2's adaptive formats) blur the line between block-scaled floats and codebooks.
- **Codebooks plus training.** At 1–2 bits, combining vector codebooks with QAT or QAD outperforms either alone; the frontier between "post-training codebook" and "low-bit training" is closing.

<div class="callout frontier"><span class="ct">Open question</span>The rate–distortion bound applies to independent Gaussian weights; real weights are neither independent nor Gaussian. How much further than today's 2-bit vector quantizers a method could go by exploiting the structure of trained weights — and what that bound is — is not known.</div>

<div class="rung-end"></div>

## Key Takeaways

- Non-uniform grids place levels where the data is; Lloyd–Max (1-D k-means) is the MSE-optimal scalar grid, and NF4 is a fixed grid built from Gaussian quantiles with an exact zero.
- At 4 bits, a well-clipped uniform grid is within a fraction of a decibel of the best scalar grid; non-uniform scalar grids matter more at 2–3 bits.
- No scalar quantizer gets closer than about 4.35 dB to the rate–distortion bound at high rate; vector quantization closes the gap through space-filling and shape gains.
- AQLM (additive codebooks), QuIP# (incoherence + E8 lattice) and QTIP (trellis codes) own the 2-bit post-training regime; GGUF's IQ types are the CPU counterpart.
- Every non-uniform method pays with a lookup or decode in the inner loop, which favours batch-1 serving and needs custom kernels.

## Check yourself

<details class="check"><summary>A codebook has 2^16 entries over vectors of 8 weights. How many bits per weight is that, before scales?</summary><p>$16 / 8 = 2$ bits per weight.</p></details>

<details class="check"><summary>Why does NF4 have 7 negative and 8 positive levels?</summary><p>To include an exact zero with 16 levels, one side must have one more level than the other; NF4 builds the two halves from quantiles separately and merges them with 0.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Least squares quantization in PCM | Lloyd, 1982 (1957 report) | [doi:10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489) | The Lloyd algorithm and optimality conditions |
| Quantizing for minimum distortion | Max, 1960 | [doi:10.1109/TIT.1960.1057548](https://doi.org/10.1109/TIT.1960.1057548) | Lloyd–Max tables for the Gaussian |
| Quantization (survey) | Gray & Neuhoff, 1998 | [doi:10.1109/18.720541](https://doi.org/10.1109/18.720541) | Panter–Dite, space-filling and shape gains |
| SqueezeLLM: Dense-and-Sparse Quantization | Kim et al., 2023 | [arXiv:2306.07629](https://arxiv.org/abs/2306.07629) | Sensitivity-weighted k-means, dense-and-sparse split |
| QLoRA | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4 construction |
| Extreme Compression of Large Language Models via Additive Quantization (AQLM) | Egiazarian et al., 2024 | [arXiv:2401.06118](https://arxiv.org/abs/2401.06118) | Additive multi-codebook quantization |
| QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks | Tseng et al., 2024 | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) | E8P lattice codebook, incoherence |
| QTIP: Quantization with Trellises and Incoherence Processing | Tseng et al., 2024 | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) | Trellis-coded quantization, computed codes |
| ExLlamaV3 | turboderp, 2025 | [github.com/turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | EXL3 built on QTIP |
| llama.cpp i-quants and imatrix | Kawrakow, 2024 | [PR #4861](https://github.com/ggml-org/llama.cpp/pull/4861) | GGUF lattice-inspired grids |
