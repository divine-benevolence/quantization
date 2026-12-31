---
title: "Chapter 4 — Granularity: Where the Scales Live"
description: "Per-tensor, per-channel, per-group, per-block, per-token, per-head and micro-scaling — which elements share a scale, why a block (indexed by memory position) is not a channel (indexed by a tensor axis), effective bits per weight with every scale and zero-point counted, double quantization, and when a finer grid is worth its metadata."
related:
  - { id: mo-fund, why: "Granularity in the context of the optimization atlas." }
  - { id: mo-bits, why: "Packing and bit layouts for odd widths." }
  - { id: langmod-qtech, why: "How group sizes show up in LLM checkpoints." }
---

[← Back to Table of Contents](./README.md)

# Chapter 4 — Granularity: Where the Scales Live

> *"One scale for how many numbers? Every answer is a trade between error and metadata."*

<div class="rung" data-r="0" data-t="How many rulers does the class need?"></div>

## One ruler for the whole class

A class has to measure everything on their tables. Some tables have ants and beetles. Some have pencils. One table has a chair.

If the whole class shares **one** ruler, it has to be long enough for the chair — say, a metre stick with a mark every 10 centimetres. The children at the bug table can't measure anything: every ant is "zero". The chair table is happy; nobody else is.

If **every table** gets its own ruler, made to fit what's on it, the bug table gets a tiny ruler with marks every millimetre. Everyone measures well. But now there are many rulers to make and carry, and each one has to be written down somewhere.

There is a third way: hand out rulers by **seat**. Every four chairs in a row share a ruler, no matter what's on their tables. That's simple to organize — the teacher just walks down the row — but sometimes four seats contain both an ant and a chair.

That's this chapter. "One ruler for everything" is per-tensor. "One ruler per table" is per-channel. "One per four seats" is per-block. More rulers measure better but cost more to carry.

<div class="rung" data-r="1" data-t="Coloured tiles on a matrix"></div>

## Who shares a scale

Picture a weight matrix as a grid of tiles: rows are output channels, columns are input channels. Colour the tiles that share one scale the same colour.

- **Per-tensor:** one colour for everything. One scale, set by the single largest weight.
- **Per-channel (per-axis):** one colour per row. Each output channel gets its own scale.
- **Per-group:** each row is cut into strips of $g$ columns, each strip its own colour.
- **Per-block:** strips of $g$ consecutive *memory positions*, whatever rows or columns those happen to be.
- **Micro-scaling (MX, NVFP4):** tiny blocks of 32 or 16, with the scale itself stored in a small float format.

<div class="lab" data-lab="granularity"><noscript>Interactive: a 16×64 weight matrix with uneven rows and outlier columns, outlined by scale-sharing regions for per-tensor, per-channel, per-group, per-block (row- or column-major memory), MXFP4 and NVFP4, with SQNR and bits per weight.</noscript></div>

Two pictures to carry forward. First: **finer is more accurate** because each scale only has to cover a small, similar neighbourhood. Second: **finer is more expensive** because every scale is extra bits that travel with the weights — and at 2–3 bits per weight, the scales can become a large fraction of the file.

<div class="rung" data-r="2" data-t="Every granularity, and the block-vs-channel distinction"></div>

## The granularities

| Granularity | Elements per scale | Indexed by | Typical tensor | Overhead at 4 bits, FP16 scale | Choose this when |
|---|:---:|---|---|:---:|---|
| **Per-tensor** | all | nothing | activations (static), FP8 weights | ~0 | Hardware requires it, or the tensor is well-behaved |
| **Per-channel / per-axis** | one row ($K$ values) | output channel | CNN weights, INT8 LLM weights | $16/K$ (0.004 at $K=4096$) | The default for weights everywhere |
| **Per-token** | one row of activations | token | LLM activations (dynamic) | computed at run time | Activations vary across tokens ([Ch 9](./09_dynamic_vs_static.md)) |
| **Per-head** | one attention head | head | KV cache, attention maps | small | Heads differ in range |
| **Per-group** | $g$ along the input dim | (row, group) | INT4 LLM weights | $16/g$ (0.125 at $g=128$) | 4-bit weights; outlier columns |
| **Per-block** | $g$ contiguous in memory | memory position | GGUF, MX, NVFP4 | $16/g$ or $8/g$ | The kernel streams memory and wants the scale adjacent |
| **Micro-scaled** | 16 or 32, scale in FP8/E8M0 | memory position | MXFP4, NVFP4 | 0.25 or 0.5 | Native FP4/FP6/FP8 hardware |
| **2-D block** | $g \times g$ tile | (row block, col block) | weights in FP4 training | $8/g^2$ | The same tensor is read along both axes |

### Per-channel weights cost nothing in the GEMM

For $Y = XW^\top$ with $W \in \mathbb{R}^{N \times K}$, a scale per output channel $n$ factors out of the dot product:

$$y_{t,n} = \sum_k x_{t,k}\, w_{n,k} \approx s_x\, s_{w,n} \sum_k x_{q,t,k}\, w_{q,n,k}.$$

The integer sum is unchanged; only the final rescale differs per output — one multiplier per column of the output. That is why per-channel weights are free on every integer pipeline and the universal default. A scale per **input** channel $k$ would sit inside the sum and break the integer GEMM; this is the same algebra that forbids per-channel activation scales ([Chapter 15](./15_outliers.md)).

### Per-group along the input dimension

At 4 bits, one scale per 4096-wide row is not enough: a few large weights in the row set the step for all of them. **Per-group** quantization cuts each row into groups of $g$ consecutive input positions ($g = 128$ is the GPTQ/AWQ default; 32 and 64 are common) with a scale (and often a zero-point) per group. Now the scale *does* sit inside the dot product, so the kernel must rescale partial sums per group:

$$y_{t,n} = \sum_{j} s_{w,n,j} \sum_{k \in \text{group } j} x_{t,k}\, w_{q,n,k}.$$

Weight-only kernels do exactly that: they dequantize each group of weights to FP16 with its own scale *before* the tensor-core multiply, so the extra cost is one multiply per weight in registers. Integer W×A kernels with per-group weights must accumulate each group separately and scale the partial sums — possible (QServe does it, [Chapter 28](./28_w4a8_and_fullstack.md)), but not free.

### A block is not a channel

This distinction is easy to blur and important to keep.

- A **channel** or **group** scale is indexed by a **semantic axis** of the tensor: "output channel 17", "input positions 128–255 of output channel 17".
- A **block** scale is indexed by **linear memory position**: "elements 4096–4127 of the buffer". Which tensor coordinates those are depends on the layout.

For a weight matrix stored row-major with the input dimension contiguous — GGUF's layout, where `ne0` is the row and the reduction dimension — a block of 32 consecutive elements lies inside one row, and is numerically the same as a group of 32 along the input dimension. The difference is in **where the scale lives and why**: llama.cpp's dot-product kernels walk a row of weights from start to end, dequantizing into SIMD registers as they go. Putting each block's FP16 scale immediately in front of its 16 bytes of nibbles means one sequential stream carries both, with the scale already in cache when its values arrive.

<div class="lab" data-lab="blockmem"><noscript>Interactive: the memory layout of GGUF Q4_0 blocks with inline scales against GPTQ's separate qweight and scales tensors, highlighting the bytes a kernel reads for one output row.</noscript></div>

When the layout is *not* reduction-dimension-contiguous, the block definition shows its teeth: a 32-element block in a column-major buffer runs down a column, across 32 output channels. Try it in the granularity lab with "block" and column-major order. This is not academic:

- **MX and NVFP4 blocks are defined along the GEMM's reduction dimension.** A weight used in a forward pass (reducing over $K$) and in a backward pass (reducing over $N$) needs blocks along different axes, so FP4 training recipes either quantize the weight twice or use **2-D blocks** of 16 × 16 that work in both orientations ([NVIDIA, 2025](https://arxiv.org/abs/2509.25149)).
- **Transposing a block-quantized tensor is not free.** It requires dequantizing and re-quantizing, unlike a per-tensor scale.

### Why GGUF and MX are blocks and GPTQ is groups

| Format | Granularity | Where scales are stored | Kernel style it serves | Choose this when |
|---|---|---|---|---|
| **GGUF Q4_0 … Q6_K, IQ*** | blocks of 32 (or superblocks of 256) | inline, before each block's payload | CPU SIMD streaming a row; also CUDA/Metal | CPU or mixed CPU/GPU inference |
| **MXFP4 / NVFP4** | blocks of 32 / 16 | separate scale tensor, swizzled for the tensor core | tensor core consumes scales directly | Native Blackwell / MI350 math |
| **GPTQ / AWQ (compressed-tensors)** | groups of $g$ along K | separate `scales` (and `zeros`) tensor | GPU threadblock loads a scale tile per K-tile, keeps it in registers | GPU weight-only serving |

The underlying reason is the access pattern. A GPU GEMM tiles $K$ into chunks (e.g. 64 or 128), and each threadblock loads one scale per row per chunk into registers — whether scales are inline or in a separate tensor hardly matters. A CPU dot product touches each weight once in order, so locality decides performance, and inline wins.

### Activations: per-tensor static vs per-token dynamic

Activation scales follow different rules because activations change with every input. A **static per-tensor** scale is fixed at calibration and costs nothing at run time; a **dynamic per-token** scale is computed from each token's row on the fly (one max-reduction per token) and adapts to every input. [Chapter 9](./09_dynamic_vs_static.md) covers the trade in full; the granularity point is that per-token is the finest activation granularity an integer GEMM accepts, because the scale must factor out of the sum over $K$.

<details class="walk" id="walk-granularity" data-walk="calib/granularity"><summary>Per tensor, per channel, per group: how many scales one weight gets</summary></details>

<div class="rung" data-r="3" data-t="What granularity buys, in decibels and bits"></div>

## Effective bits per weight

Every scale, zero-point and second-level scale travels with the weights. With $b$ payload bits, a group of $g$ elements sharing a scale of $b_s$ bits and a zero-point of $b_z$ bits, and (optionally) a superblock of $G$ elements sharing second-level metadata of $b_S$ bits, the effective bits per weight are

$$b_{\text{eff}} = b + \frac{b_s + b_z}{g} + \frac{b_S}{G}.$$

| Configuration | $b$ | $g$ | Per-group metadata | Second level | $b_{\text{eff}}$ |
|---|:---:|:---:|---|---|:---:|
| **INT4 g128, FP16 scale (symmetric GPTQ)** | 4 | 128 | 16 | — | 4.125 |
| **INT4 g128, FP16 scale + FP16 zero** | 4 | 128 | 32 | — | **4.25** |
| **INT4 g128, FP16 scale + 4-bit packed zero** | 4 | 128 | 20 | — | 4.156 |
| **INT4 g32, FP16 scale + FP16 zero** | 4 | 32 | 32 | — | 5.0 |
| **GGUF Q4_0** | 4 | 32 | 16 | — | 4.5 |
| **GGUF Q4_K** | 4 | 32 | 6 + 6 | 32 bits per 256 | 4.5 |
| **NF4 g64, FP32 absmax** | 4 | 64 | 32 | — | 4.5 |
| **NF4 g64 + double quant** | 4 | 64 | 8 | 32 bits per 16,384 | 4.127 |
| **MXFP4** | 4 | 32 | 8 (E8M0) | — | 4.25 |
| **NVFP4** | 4 | 16 | 8 (E4M3) | 32 per tensor | 4.5 |

<div class="callout disagree"><span class="ct">A number that is often misquoted</span>INT4 with $g = 128$ and FP16 scale <em>and</em> zero-point is 4.25 bits per weight, not 4.5: $4 + 32/128 = 4.25$. The 4.5 figure belongs to $g = 64$ with scale and zero, or to $g = 32$ with scale only (Q4_0). The difference matters: for a 70B model it is 2.2 GB.</div>

### Q4_K's two-level scheme, byte by byte

A Q4_K superblock holds 256 weights as 8 sub-blocks of 32. Each sub-block has a 6-bit scale and a 6-bit minimum; these 16 six-bit numbers are themselves quantized against two FP16 superblock values, `d` and `dmin`:

$$\hat{w} = d \cdot \text{sc}_j \cdot q - d_{\min} \cdot m_j, \qquad q \in [0, 15],\ \text{sc}_j, m_j \in [0, 63].$$

Count the bytes, from `block_q4_K` in `ggml-common.h`: `d` and `dmin` (2 + 2 bytes), `scales[12]` (8 × 6 + 8 × 6 = 96 bits = 12 bytes), `qs[128]` (256 × 4 bits). Total $4 + 12 + 128 = 144$ bytes for 256 weights: $144 \times 8 / 256 = 4.5$ bits per weight. Compared with Q4_1 (asymmetric, FP16 scale and min per 32 → 5.0 bits), the two-level scheme buys the same per-32 asymmetric granularity for half a bit less. [Chapter 36](./36_gguf_part2.md) walks every K-quant.

### Double quantization

QLoRA's double quantization applies the same idea to NF4: the FP32 absmax of each 64-weight block is quantized to FP8 with a second-level FP32 scale per 256 blocks. The metadata falls from $32/64 = 0.5$ bits per weight to $8/64 + 32/(64 \cdot 256) = 0.127$ — the 0.373-bit saving the QLoRA paper reports, about 3 GB on a 65B model ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)).

<div class="lab" data-lab="bpw"><noscript>Interactive: effective bits per weight for 30 formats, with a breakdown into payload, group metadata, superblock metadata and tensor metadata, plus a custom calculator and model sizes.</noscript></div>

## How much does a finer grid buy?

For a symmetric $b$-bit quantizer scaled to a group's maximum, the step is $s \approx 2c/2^b$ with $c = \max_{i \in \text{group}} |w_i|$, and (from [Chapter 3](./03_the_quantization_formula.md)) the in-range SQNR is

$$\mathrm{SQNR} \approx \frac{\sigma^2}{c^2/(3 \cdot 4^b)} = 3 \cdot 4^b\, \frac{\sigma^2}{c^2}.$$

For Gaussian weights, the expected maximum of $g$ samples grows like $\sigma\sqrt{2\ln g}$, so

$$\mathrm{SQNR}_{\text{dB}} \approx 6.02\,b + 4.77 - 10\log_{10}(2\ln g).$$

The group size enters only through $\ln g$: going from a 4096-wide channel to $g = 128$ buys about 2.4 dB; going from 128 to 32 buys another 1.5 dB. The code below checks it against simulation on Gaussian, Laplace and outlier-contaminated weights at 4 bits.

```python
import numpy as np
rng = np.random.default_rng(0)
K, N, b = 4096, 512, 4

def sqnr(x, xh): return 10 * np.log10((x ** 2).mean() / ((x - xh) ** 2).mean())

def group_q(W, g, b):                    # symmetric, scale from each group's absmax
    qm = 2 ** (b - 1) - 1
    Wg = W.reshape(W.shape[0], -1, g)
    s = np.abs(Wg).max(-1, keepdims=True) / qm
    return (np.clip(np.round(Wg / s), -qm, qm) * s).reshape(W.shape)

weights = {"Gaussian": rng.standard_normal((N, K)),
           "Laplace": rng.laplace(size=(N, K)),
           "Gaussian, 0.5% at 10x": np.where(rng.random((N, K)) < 0.005, 10, 1) * rng.standard_normal((N, K))}
print("g:".ljust(24) + "".join(f"{g:>8d}" for g in (4096, 1024, 128, 64, 32, 16)))
for name, W in weights.items():
    print(name.ljust(24) + "".join(f"{sqnr(W, group_q(W, g, b)):8.2f}" for g in (4096, 1024, 128, 64, 32, 16)))
print("theory, Gaussian".ljust(24) + "".join(f"{6.02*b + 4.77 - 10*np.log10(2*np.log(g)):8.2f}" for g in (4096, 1024, 128, 64, 32, 16)))
```

```text
g:                          4096    1024     128      64      32      16
Gaussian                   16.04   16.93   18.61   19.36   20.26   21.39
Laplace                    11.80   13.19   15.91   17.04   18.35   19.91
Gaussian, 0.5% at 10x       3.63    5.78   11.92   14.33   16.72   19.13
theory, Gaussian           16.64   17.43   18.98   19.65   20.44   21.41
```

The theory tracks the Gaussian row within about half a decibel (the $\sqrt{2\ln g}$ approximation slightly overestimates the expected maximum).

### Is the metadata worth it?

Each extra bit of payload is worth about 6.02 dB. So $\Delta b$ bits of metadata pay for themselves only if they buy more than $6.02\,\Delta b$ dB:

| Change | Extra bits (FP16 scale) | Break-even | Gaussian gain | Laplace gain | 0.5% outliers gain | Choose this when |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **per-channel → g128** | 0.121 | 0.73 dB | 2.6 dB | 4.1 dB | 8.3 dB | Almost always at 4 bits |
| **g128 → g32** | 0.375 | 2.26 dB | 1.6 dB | 2.4 dB | 4.8 dB | Heavy tails or outliers; at 3 bits and below |
| **g32 → g16** | 0.5 | 3.01 dB | 1.1 dB | 1.6 dB | 2.4 dB | Rarely, unless the scale is cheaper (NVFP4's 8-bit scales halve the cost) |

The gains come from the simulation above. On well-behaved weights, $g = 128$ is the sweet spot, which is why it became the default; heavy-tailed and outlier-laden tensors justify smaller groups. Two ways out of the trade-off: make the scales cheaper (6-bit sub-block scales in K-quants, 8-bit scales in MX/NVFP4, double quantization), or make the weights better-behaved before quantizing (rotations, [Chapter 27](./27_rotation_methods.md)).

<div class="rung" data-r="4" data-t="Granularity in configs, kernels and exports"></div>

## Granularity in practice

Every toolchain spells granularity differently. The same INT4 g128 asymmetric weight scheme in four libraries:

```python
# no-run
# llm-compressor (vLLM): scheme presets or explicit compressed-tensors QuantizationArgs
from llmcompressor.modifiers.quantization import GPTQModifier
recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])          # symmetric, group 128

# GPTQModel / transformers
from gptqmodel import QuantizeConfig
cfg = QuantizeConfig(bits=4, group_size=128, sym=False, desc_act=True)

# TorchAO
from torchao.quantization import quantize_, Int4WeightOnlyConfig
quantize_(model, Int4WeightOnlyConfig(group_size=128))

# ONNX (opset 21+): DequantizeLinear with block_size expresses per-group along an axis
#   DequantizeLinear(x_q, scale[N, K/128], zero_point[N, K/128], axis=1, block_size=128)
```

| Toolchain | Per-tensor | Per-channel | Per-group / block | 2-level / micro-scaling |
|---|---|---|---|---|
| **PyTorch eager/FX** | `per_tensor_affine` | `per_channel_affine`, `ch_axis` | — | — |
| **PT2E / TorchAO** | yes | yes | `group_size` in configs | MX and NVFP4 tensor subclasses |
| **ONNX** | scalar scale | `axis` | `block_size` (opset 21) | — |
| **compressed-tensors** | `strategy="tensor"` | `"channel"` | `"group"`, `"block"` | `"tensor_group"` (NVFP4) |
| **GGUF** | — | — | fixed by the type (32 / 256) | K-quants, IQ superblocks |
| **TensorRT** | yes | yes (weights) | INT4 AWQ blocks | NVFP4, MXFP8 |

<div class="callout pitfall"><span class="ct">Granularity bugs that ship</span><ul><li><b>Wrong axis on export.</b> Per-channel weights for <code>ConvTranspose</code> use axis 1, not 0; for <code>MatMul</code> weights stored as $K \times N$ the output axis is 1. An axis mismatch quantizes along the wrong dimension and the model degrades without crashing.</li><li><b>$K$ not divisible by $g$.</b> Models with hidden sizes like 11 008 (Llama-2-7B FFN) still divide by 128, but some vision and speech layers do not; libraries pad, skip the layer, or error.</li><li><b>Act-order plus groups.</b> GPTQ's act-order permutes columns; if groups are formed in the permuted order, each output needs a <code>g_idx</code> lookup per input column, which some kernels do not support. Static groups (formed in original order) avoid it ([Chapter 24](./24_gptq.md)).</li></ul></div>

<div class="callout hw"><span class="ct">Hardware reality</span>Per-channel weights are supported almost everywhere. Per-group weights need a weight-only GPU kernel (Marlin, Machete, ExLlama), a CPU block format (GGUF), or a block-scaled tensor core (MX, NVFP4). Most mobile NPUs support per-channel INT8 and some per-channel INT4, but per-group support varies by SDK version — check [Appendix D](./appendix_d_hardware_matrix.md).</div>

<div class="rung" data-r="5" data-t="Scales are becoming tensors of their own"></div>

## Where granularity is heading

- **Scales as first-class quantized tensors.** K-quants, double quantization, NVFP4's FP32-over-E4M3 hierarchy and IQ superblocks all quantize the scales themselves. At 2–3 bits, scale bits can be a third of the file, so their own precision and granularity become design variables.
- **Learned and adaptive scales.** Instead of setting each block scale from its max, methods search it (MSE-optimal block scales in ModelOpt's NVFP4 recipes), learn it during QAT (LSQ-style), or choose between candidate scales (Four Over Six, [Chapter 29](./29_fp8_and_fp4.md)).
- **2-D and tile-shaped blocks.** Training in FP4 reads weights along both axes; 16 × 16 blocks make one quantized copy valid for both, at the price of coarser effective granularity per row.

<div class="callout frontier"><span class="ct">Open question</span>The $\ln g$ law says group-size gains are logarithmic for well-behaved data, so the remaining large gains come from changing the data (rotations) or the grid (non-uniform, vector codebooks). How to jointly choose granularity, scale format and transform for a given bit budget — rather than fixing two and tuning the third — has no settled answer.</div>

<div class="rung-end"></div>

## Key Takeaways

- Granularity decides which elements share $(s, z)$: finer granularity buys SQNR and costs metadata bits.
- Per-output-channel weight scales factor out of the integer GEMM and are free; per-input-channel or per-group scales sit inside the sum and need kernel support.
- A block is indexed by memory position, a channel or group by a tensor axis; they coincide only when the reduction dimension is contiguous. GGUF and MX are blocks because their kernels stream memory and consume scales in place.
- Effective bits $= b + (b_s + b_z)/g + b_S/G$; INT4 g128 with FP16 scale and zero is 4.25, Q4_K is 4.5, NF4 with double quantization is 4.127.
- For Gaussian data, SQNR grows only like $-10\log_{10}(2\ln g)$: per-channel → g128 is clearly worth it at 4 bits, g128 → g32 only with heavy tails or outliers.
- Two-level schemes (K-quants, NVFP4, double quantization) buy fine granularity cheaply by quantizing the scales themselves.

## Check yourself

<details class="check"><summary>Why can't an INT8 GEMM use a separate activation scale for each input channel?</summary><p>The sum runs over input channels: $\sum_k s_{x,k} x_{q,k} w_{q,k}$ cannot be written as one scale times an integer sum. Per-token (per-row) activation scales and per-output-channel weight scales both factor out.</p></details>

<details class="check"><summary>Compute the effective bits of INT3 with g = 64, an FP16 scale and a 3-bit zero-point.</summary><p>$3 + (16 + 3)/64 = 3.297$ bits per weight.</p></details>

<details class="check"><summary>A Q4_0 tensor is transposed in memory so that its contiguous axis is the output dimension. What do its blocks now mean?</summary><p>Each block of 32 spans 32 output channels at one input position — a completely different grouping, and not what GGUF kernels expect. GGUF always keeps the reduction dimension contiguous (<code>ne0</code>) for this reason.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | Per-tensor vs per-channel, why per-channel weights are free |
| GPTQ | Frantar et al., 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | Group-wise quantization along the input dimension |
| QLoRA | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | Double quantization and its 0.373-bit saving |
| llama.cpp `ggml-common.h` (block structs) | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) | Q4_0 and Q4_K byte layouts |
| llama.cpp k-quants PR | Kawrakow, 2023 | [PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684) | Two-level superblock scheme |
| OCP Microscaling Formats (MX) Specification v1.0 | OCP, 2023 | [opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | Block-32 E8M0 scaling along the reduction dimension |
| Pretraining Large Language Models with NVFP4 | NVIDIA, 2025 | [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) | 2-D 16×16 weight blocks for training |
| ONNX DequantizeLinear (opset 21) | ONNX | [onnx.ai](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) | `axis` and `block_size` attributes |
| compressed-tensors | Neural Magic / Red Hat | [github.com/neuralmagic/compressed-tensors](https://github.com/neuralmagic/compressed-tensors) | Quantization strategies tensor/channel/group/block/tensor_group |
| TorchAO API reference | PyTorch | [docs.pytorch.org/ao](https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html) | `quantize_` configs with `group_size` |
