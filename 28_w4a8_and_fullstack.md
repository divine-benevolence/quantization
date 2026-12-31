---
title: "Chapter 28 — W4A8 and Full-Stack Schemes"
description: "The schemes that quantize weights, activations and the KV cache together, and the engineering that makes them fast: QServe/QoQ's progressive group quantization with an INT8 intermediate and protective range, SmoothAttention and W4A8KV4; Atom's mixed-precision channel reordering; ZeroQuant v1, v2 (low-rank compensation) and FP; OmniQuant's learnable clipping and equivalent transformation — and the theme that ties them together: dequantization must be cheap. Measured from scratch, including INT8 wrap-around."
related:
  - { id: mo-llm, why: "Full-stack LLM quantization in the model-optimization guide." }
  - { id: langmod-serve, why: "Serving systems that run these schemes." }
  - { id: nvidia, why: "GPU tensor-core datatypes that decide what is fast." }
---

[← Back to Table of Contents](./README.md)

# Chapter 28 — W4A8 and Full-Stack Schemes

> *"Anyone can store weights in 4 bits. The hard part is getting them back out fast enough that the GPU never notices."*

<div class="rung" data-r="0" data-t="Packing the suitcase so you can unpack fast"></div>

## The suitcase

You're going on holiday with a tiny suitcase, so you fold everything very tightly. Good: it all fits. But when you arrive and need a shirt *right now*, you have to unfold three layers of tricks to get it out. If unpacking takes longer than the trip, the tiny suitcase wasn't worth it.

The best packers fold things **so they unfold in one easy move**. Shirts rolled, not origami. Nearly as small — and you can grab one instantly.

Squeezing a model's weights into 4 bits is packing. Every time the model runs, the GPU has to unpack those 4-bit numbers into something it can multiply. If the unpacking is slow, the model isn't faster at all. The methods in this chapter are clever packers: they choose number formats and scales so that unpacking is one cheap step that happens right next to the multiplication — and they squeeze the activations and the KV cache too, not just the weights.

<div class="rung" data-r="1" data-t="Why full-stack, and why dequantization is the bottleneck"></div>

## The three things to quantize

<div class="cards">
<div class="card c1"><span class="k">W</span><h4>Weights to 4 bits</h4><p>Memory and decode bandwidth: the W4A16 story of Chapters 22–25.</p></div>
<div class="card c2"><span class="k">A</span><h4>Activations to 8 (or 4) bits</h4><p>Lets the GEMM run on INT8 or INT4 tensor cores: faster prefill and large-batch decode.</p></div>
<div class="card c5"><span class="k">KV</span><h4>KV cache to 4 or 8 bits</h4><p>More sequences per GPU and less attention bandwidth at long context (Chapter 31).</p></div>
</div>

Serving systems need all three at once: large batches for throughput (so the GEMMs become compute-bound and need low-precision math), long contexts (so the KV cache needs compressing), and big models (so the weights need 4 bits). **W4A8KV4** is the target QServe named for this.

## Where the dequantization happens

| Scheme | GEMM runs on | Weight dequantization | Group scales | Main-loop overhead | Choose this when |
|---|---|---|---|---|---|
| **W4A16** | BF16/FP16 tensor cores | INT4 → FP16 per weight, in registers | FP16, applied to weights before the MMA | moderate (convert + FMA per weight) | Small batch, memory-bound |
| **W8A8** | INT8 / FP8 tensor cores | none | per-channel only: in the epilogue | none | Large batch, 8-bit weights acceptable |
| **W4A8, FP16 group scales** | INT8 tensor cores | INT4 → INT8 | FP16 **along K**: needs per-group partial sums converted to float and scaled | high | Avoid |
| **W4A8, QServe progressive** | INT8 tensor cores | INT4 → INT8 with **integer** scale and zero | integer, applied to weights before the MMA | low (integer multiply-subtract) | High-throughput serving on INT8 GPUs |
| **W4A4 with groups** (Atom, QuaRot) | INT4 tensor cores | none | per-group along K: partial sums per group | moderate | GPUs with INT4 tensor cores |
| **W4A4 NVFP4/MXFP4** | FP4 tensor cores | none: hardware applies block scales | per 16 / 32 along K, **in hardware** | none | Blackwell |

The pattern: a scale that varies **along the output dimension** (per channel, per token) factors out of the dot product and is applied once in the epilogue. A scale that varies **along the reduction dimension K** (groups) cannot — it must be applied to each group separately, inside the main loop, unless it is folded into the weights before the multiply. Every scheme in this chapter is a way of dealing with that one fact.

<div class="lab" data-lab="blockmem"><noscript>Interactive: where block scales sit in memory for GGUF-style inline blocks vs GPTQ-style separate scale tensors, as a kernel streams them.</noscript></div>

<div class="rung" data-r="2" data-t="QServe, Atom, ZeroQuant, OmniQuant"></div>

## QServe and QoQ: progressive group quantization

QServe (Lin et al., 2024) and its quantization algorithm QoQ ("quattuor-octō-quattuor", 4-8-4) target W4A8KV4 on INT8 tensor cores. The central trick is **progressive group quantization** of the weights:

1. **Level 1:** quantize each output channel to INT8 with an FP16 per-channel scale $s_1$: $W \approx s_1 \cdot Q_8$.
2. **Level 2:** quantize the INT8 values $Q_8$ in groups of 128 along K to UINT4, with an **integer** scale $s_2$ and an integer zero-point $z$ per group: $Q_8 \approx (Q_4 - z)\, s_2$.

At inference the kernel loads 4-bit $Q_4$, computes $(Q_4 - z)\, s_2$ **in INT8 arithmetic** to recover $Q_8$, and feeds it straight into an INT8 × INT8 tensor-core MMA with the INT8 activations. The only floating-point scales left are $s_1$ (per output channel) and the activations' per-token scale — both along the output dimensions, both applied once in the epilogue:

$$y_{tn} = s^x_t\, s_{1,n} \sum_k x_{q,tk}\, \underbrace{(Q_{4,kn} - z_{g(k),n})\, s_{2,g(k),n}}_{\text{an INT8 weight, built in registers}}.$$

### The protective range

There is a catch. Level 2 rounds $Q_8$ to a coarser grid, and the reconstructed $(Q_4 - z)s_2$ can land *outside* $[-128, 127]$ — and INT8 arithmetic doesn't saturate, it **wraps around**: 130 becomes −126. QServe's fix is the **protective range**: level 1 uses $[-119, 119]$ instead of $[-127, 127]$, leaving enough headroom that level 2's rounding can never overflow. Rung 3 measures both the overflow and what it does.

### SmoothAttention and the KV4 part

For 4-bit KV caches, keys have outlier channels (like activations, [Chapter 31](./31_kv_cache_quantization.md)). QServe's **SmoothAttention** applies SmoothQuant's per-channel scaling to the keys — dividing key channels by $s$ and multiplying the matching query channels by $s$, which leaves $QK^\top$ unchanged — and folds the scales into the query and key projections. Values are quantized per token. Together with compute-aware weight reordering and kernels that keep dequantization in registers, QServe reported serving throughput gains over TensorRT-LLM of 1.2–1.4× for Llama-3-8B and 2.4–3.5× for Qwen1.5-72B on A100 and L40S.

## Atom: mixed-precision channel reordering

Atom (Zhao et al., 2023) targets W4A4 on INT4 tensor cores. Its activation outliers sit in a few channels, so it **reorders channels** — offline, by permuting the rows of the next layer's weight and the columns of the previous layer's output — so that all the outlier channels land in one final group. That group is kept in INT8; every other group of 128 channels is INT4 with its own per-token scale. Group scales along K are handled by accumulating each group's partial sum separately inside the kernel. Rung 3 measures what the reordering buys.

<details class="walk" id="walk-rptq" data-walk="llmq/rptq"><summary>RPTQ: sort the channels, then share scales</summary></details>

## ZeroQuant: v1, v2 and FP

- **ZeroQuant** (Yao et al., 2022): group-wise weight quantization, **token-wise** (per-token dynamic) activation quantization — then novel for transformers — and **layer-by-layer knowledge distillation** to fine-tune each quantized layer against its float version, with fused kernels.
- **ZeroQuant-V2** (Yao et al., 2023): a systematic study of where PTQ fails in LLMs, and **Low-Rank Compensation** (LoRC): approximate the weight quantization error $E = W - \widehat W$ by a low-rank $U_r S_r V_r^\top$ and add it back at inference.
- **ZeroQuant-FP** (Wu et al., 2023): FP8 activations with FP4 weights, and scale constraints (powers of two) so the FP4 → FP8 weight conversion is a cheap exponent shift — the same "make dequantization cheap" move in floating point.

<details class="walk" id="walk-zeroq" data-walk="llmq/zeroq"><summary>ZeroQuant: many small scales, chosen on the fly</summary></details>

## OmniQuant: learning the clipping and the transformation

OmniQuant (Shao et al., 2023) makes two quantities learnable and trains them block by block against the float block's output:

- **Learnable Weight Clipping (LWC):** each output channel's quantization range is $[\sigma(\beta)\min W, \sigma(\gamma)\max W]$ with learned $\beta, \gamma$, replacing hand-searched clipping (AWQ's grid search, [Chapter 25](./25_awq.md)).
- **Learnable Equivalent Transformation (LET):** per-channel **scales and shifts** on activations, folded into adjacent weights and biases as in SmoothQuant — but learned by gradient descent rather than set by a formula, and applied inside attention as well.

Only these few parameters train, with the weights frozen, so OmniQuant fits on one GPU for large models and covers W4A16, W3A16, W4A4 and W6A6 in one framework. It is the bridge between formula-based PTQ (SmoothQuant, AWQ) and rotation (Chapter 27), which replaces the diagonal transform with a dense one.

<details class="walk" id="walk-omni" data-walk="llmq/omni"><summary>OmniQuant: learn the smoothing and the clip</summary></details>

## The common theme

| Method | Year | Target | Key idea | What it makes cheap | Choose this when |
|---|---|---|---|---|---|
| **ZeroQuant** | 2022 | W8A8, W4/8A16 | token-wise activations, layer-wise KD | per-token scales fused into kernels | Historical baseline |
| **ZeroQuant-V2** | 2023 | W4A16, W4A8 | low-rank error compensation | small dense correction | Structured weight error |
| **ZeroQuant-FP** | 2023 | W4A8 FP | FP4 weights, FP8 activations, power-of-two scales | FP4 → FP8 by shifting | FP8 hardware without FP4 |
| **Atom** | 2023 | W4A4 | outlier channels reordered into an INT8 group | mixed precision inside one GEMM | INT4 tensor cores |
| **OmniQuant** | 2023 | W4A16 … W4A4 | learned clipping + learned equivalent transform | better grids, no runtime cost | Accuracy-critical, one-GPU calibration |
| **QServe / QoQ** | 2024 | W4A8KV4 | progressive group quantization, protective range, SmoothAttention | INT4 → INT8 dequant in integers | High-throughput serving on A100/L40S-class GPUs |

The quantizers themselves are ordinary — round-to-nearest with a scale. The engineering is in **where the scales live** and **what arithmetic undoes them**.

<div class="rung" data-r="3" data-t="Progressive quantization, reordering and low-rank compensation, measured"></div>

## The experiment

The code builds a 1024 × 1024 layer with heavy-tailed weights and 20 outlier activation channels at 25×. **A** implements QServe's two-level weight quantization with and without the protective range, simulating INT8 wrap-around, and runs the W4A8 GEMM as a single INT8 product with both scales in the epilogue. **B** compares W4A4 per-token, W4A4 with groups of 128, and Atom's reordering. **C** tries ZeroQuant-V2's low-rank compensation against simply using groups.

<details class="code-fold" markdown="1">
<summary>QServe, Atom and LoRC from scratch (56 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
K, N, T, G = 1024, 1024, 256, 128
W = rng.laplace(size=(K, N)) * 0.02 * np.exp(0.3 * rng.standard_normal((1, N)))     # [in, out]
X = rng.standard_normal((T, K)); hot = rng.choice(K, 20, replace=False); X[:, hot] *= 25
Y = X @ W
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
def a8(X, b=8): s = np.abs(X).max(1, keepdims=True) / (2 ** (b - 1) - 1); return np.round(X / s), s   # per-token codes, scale

# A. QServe progressive group quantization: per-channel INT8 first, then per-group UINT4 with INTEGER scale and zero
def progressive(W, r8):
    s1 = np.abs(W).max(0) / r8                                      # level 1: per output channel, protective range r8
    q8 = np.round(W / s1)                                           # integers in [-r8, r8]
    g = q8.reshape(K // G, G, N); lo, hi = g.min(1, keepdims=True), g.max(1, keepdims=True)
    s2 = np.ceil((hi - lo) / 15); z = np.round(-lo / s2)             # level 2: integer scale s2 and zero z per group
    q4 = np.clip(np.round(g / s2) + z, 0, 15)
    deq8 = ((q4 - z) * s2).reshape(K, N)                             # done in INT8 inside the kernel: must fit [-128, 127]
    return deq8, s1
def one_level(W):                                                    # standard W4 g128 asymmetric with FP16 scales
    g = W.reshape(K // G, G, N); lo, hi = g.min(1, keepdims=True), g.max(1, keepdims=True)
    s = (hi - lo) / 15; z = np.round(-lo / s); return ((np.clip(np.round(g / s) + z, 0, 15) - z) * s).reshape(K, N)
xq, sx = a8(X)
for r8 in (127, 119):
    deq8, s1 = progressive(W, r8)
    over = ((deq8 > 127) | (deq8 < -128)).mean()
    wrapped = (deq8 + 128) % 256 - 128                               # INT8 registers wrap around on overflow
    y = (xq @ wrapped) * sx * s1                                     # one INT8 x INT8 GEMM; both scales in the epilogue
    print(f"progressive W4A8, level-1 range +/-{r8}: {over:.4%} of dequantized weights overflow INT8 | "
          f"weight SQNR {sqnr(W, deq8 * s1):5.2f} dB | output SQNR {sqnr(Y, y):5.2f} dB")
Wf = one_level(W)
print(f"one-level W4 g128 (FP16 group scales):   weight SQNR {sqnr(W, Wf):5.2f} dB | W4A8 output SQNR {sqnr(Y, (xq * sx) @ Wf):5.2f} dB"
      f"  -- but its group scales sit inside the K-sum")

# B. Atom: reorder the outlier channels into one group kept at INT8; everything else W4A4 in groups of 128
def q_tok_groups(X, b, g=G):                                         # per-token, per-group activation quantization
    Xg = X.reshape(len(X), -1, g); s = np.abs(Xg).max(-1, keepdims=True) / (2 ** (b - 1) - 1)
    return (np.round(Xg / s) * s).reshape(X.shape)
Wq4 = one_level(W)
perm = np.r_[np.setdiff1d(np.arange(K), hot), hot]                   # outlier channels moved to the end (fused offline)
Xp, Wp, n_hot = X[:, perm], Wq4[perm], len(hot)
body, tail = Xp[:, :K - n_hot], Xp[:, K - n_hot:]
pad = (-body.shape[1]) % G
body_q = q_tok_groups(np.pad(body, ((0, 0), (0, pad))), 4)[:, :body.shape[1]]
tail_q = (lambda s: np.round(tail / s) * s)(np.abs(tail).max(1, keepdims=True) / 127)
print(f"W4A4 per-token INT4: {sqnr(Y, ((lambda s: np.round(X / s) * s)(np.abs(X).max(1, keepdims=True) / 7)) @ Wq4):5.2f} dB | "
      f"W4A4 g128 INT4: {sqnr(Y, q_tok_groups(X, 4) @ Wq4):5.2f} dB | Atom (g128 INT4 + {n_hot} outlier channels in INT8): "
      f"{sqnr(Y, np.c_[body_q, tail_q] @ Wp):5.2f} dB")

# C. ZeroQuant-V2 low-rank compensation (LoRC): add a rank-r correction of the weight error
for bits, name in ((4, "W4 per-channel"), (3, "W3 per-channel")):
    s = np.abs(W).max(0) / (2 ** (bits - 1) - 1); Wq = np.clip(np.round(W / s), -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * s
    U, S, Vt = np.linalg.svd(W - Wq, full_matrices=False)
    row = [f"rank {r:2d} (+{16 * r * (K + N) / (K * N):.2f} b/w) {sqnr(Y, X @ (Wq + (U[:, :r] * S[:r]) @ Vt[:r])):5.2f}" for r in (8, 32, 128)]
    sg = np.abs(W.reshape(K // G, G, N)).max(1, keepdims=True) / (2 ** (bits - 1) - 1)
    Wg = (np.clip(np.round(W.reshape(K // G, G, N) / sg), -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * sg).reshape(K, N)
    print(f"{name}: RTN {sqnr(Y, X @ Wq):5.2f} dB | LoRC " + " | ".join(row) + f" dB | groups of 128 instead (+0.12 b/w) {sqnr(Y, X @ Wg):5.2f} dB")
```

```text
progressive W4A8, level-1 range +/-127: 0.0469% of dequantized weights overflow INT8 | weight SQNR 17.28 dB | output SQNR 12.28 dB
progressive W4A8, level-1 range +/-119: 0.0000% of dequantized weights overflow INT8 | weight SQNR 17.24 dB | output SQNR 16.89 dB
one-level W4 g128 (FP16 group scales):   weight SQNR 17.68 dB | W4A8 output SQNR 17.36 dB  -- but its group scales sit inside the K-sum
W4A4 per-token INT4: 10.04 dB | W4A4 g128 INT4: 11.27 dB | Atom (g128 INT4 + 20 outlier channels in INT8): 17.40 dB
W4 per-channel: RTN 13.15 dB | LoRC rank  8 (+0.25 b/w) 13.38 | rank 32 (+1.00 b/w) 13.91 | rank 128 (+4.00 b/w) 15.82 dB | groups of 128 instead (+0.12 b/w) 15.77 dB
W3 per-channel: RTN  6.46 dB | LoRC rank  8 (+0.25 b/w)  6.72 | rank 32 (+1.00 b/w)  7.24 | rank 128 (+4.00 b/w)  9.16 dB | groups of 128 instead (+0.12 b/w)  8.91 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>With a full ±127 first level, 0.047% of the reconstructed INT8 weights overflow; with wrap-around arithmetic, that tiny fraction drops the layer's output from 16.9 to 12.3 dB. The ±119 protective range removes every overflow at a cost of 0.04 dB in weight SQNR. Progressive W4A8 (16.9 dB) is within 0.5 dB of one-level W4 g128 with FP16 group scales (17.4 dB) — which cannot run as a single INT8 GEMM. At W4A4, per-token INT4 gives 10.0 dB, groups of 128 give 11.3 dB, and Atom's reordering of the 20 outlier channels into an INT8 group gives 17.4 dB. Low-rank compensation adds 0.2 dB at rank 8 (+0.25 bits/weight); spending 0.12 bits/weight on groups of 128 instead adds 2.6 dB.</div>

Three lessons:

1. **Overflow is rare and catastrophic.** Half a thousandth of a percent of weights wrapping around costs more than the whole difference between 4 and 8 bits. Integer-domain tricks need headroom by construction, not by luck.
2. **Isolating outliers beats spreading scales.** Groups along K help W4A4 only a little because every group still contains outlier-dominated tokens; moving the outlier channels into their own higher-precision group fixes the problem at its source — the same insight as LLM.int8() ([Chapter 23](./23_weight_only_baselines.md)), made kernel-friendly.
3. **Unstructured error isn't low-rank.** RTN error is close to white noise; a rank-$r$ correction captures only its top $r$ directions. Low-rank compensation pays off when the error has structure (clipped channels, systematic bias) — otherwise, granularity is the better use of bits.

### Why a protective range is needed at all

Level 2 reconstructs each INT8 value as $(Q_4 - z)\,s_2$ with an integer step $s_2$ and a rounded zero-point $z$. Rounding the zero-point shifts the whole group's grid by up to half a step, and the grid's top level $(15 - z)s_2$ can then sit above the largest INT8 value in the group — so a weight that was 127 can come back as 130. In floating point that would be harmless; in INT8 registers it wraps to −126. Shrinking level 1's range to $[-119, 119]$ leaves room for the worst case of QServe's rounding rules, which the paper derives; the measurement above (zero overflows at 119, some at 127) confirms it on this layer.

<div class="rung" data-r="4" data-t="Using full-stack schemes"></div>

## In practice

- **QServe** ships as its own serving system (OmniServe) with QoQ-quantized checkpoints; its kernels target INT8 tensor cores (A100, L40S-class).
- **vLLM** runs W8A8 (INT8 and FP8), W4A16 (GPTQ/AWQ/Marlin), W4A8 on Hopper via Machete/CUTLASS mixed-input kernels, FP8 KV cache, and NVFP4 W4A4 on Blackwell ([Chapter 40](./40_llm_serving_stacks.md)).
- **TensorRT-LLM** offers W4A8 (INT4 weights with FP8 activations on Hopper), FP8, NVFP4 and INT8/FP8 KV caches, configured through ModelOpt.

```python
# no-run — W4A8 (INT4 weights, FP8 activations) for TensorRT-LLM through ModelOpt
import modelopt.torch.quantization as mtq
model = mtq.quantize(model, mtq.W4A8_AWQ_BETA_CFG, forward_loop)   # AWQ-calibrated INT4 weights, FP8 activations
```

## Choosing a full-stack scheme

1. **Know your hardware's tensor cores**: INT8 only (A100, L40S) → W4A8 with integer dequant (QServe) or W8A8; FP8 (H100/H200) → W8A8 FP8 or W4A8 with FP8 activations; FP4 (B200/GB200) → NVFP4 W4A4.
2. **Know your batch** ([Chapter 22](./22_why_llms_differ.md)): at small batch W4A16 is enough; full-stack schemes pay off when GEMMs are compute-bound.
3. **Quantize the KV cache** whenever tokens in flight × KV bytes exceed the weights.
4. **Measure end-to-end throughput** at your load, not kernel microbenchmarks.

<div class="callout pitfall"><span class="ct">Full-stack pitfalls</span><ul><li><b>Group scales along K in a W4A8 kernel.</b> If the kernel converts per-group INT32 partial sums to float, the main loop slows down enough to erase the gain.</li><li><b>Integer tricks without headroom.</b> Any integer-domain dequantization must be proven overflow-free; wrap-around is silent.</li><li><b>Benchmarking W4A8 at batch 1.</b> It is a throughput scheme; at batch 1 it is not faster than W4A16.</li><li><b>Forgetting the KV cache.</b> W4A8 with a BF16 cache leaves the largest memory consumer at long context untouched.</li></ul></div>

<div class="rung" data-r="5" data-t="Where full-stack quantization is going"></div>

## Hardware is absorbing the tricks

Block-scaled FP4 and FP8 formats on Blackwell (NVFP4, MXFP4, MXFP8) apply per-16 or per-32 scales **along K inside the tensor core** — exactly the operation QServe and Atom worked around in software. On that hardware, much of this chapter's engineering becomes a format choice ([Chapter 29](./29_fp8_and_fp4.md)). The ideas persist elsewhere: integer-only NPUs and CPUs still need cheap integer dequantization, outlier isolation and learned equivalent transforms, and the KV cache still needs its own treatment.

<div class="callout frontier"><span class="ct">Open question</span>With hardware block scaling, is there still a reason to prefer W4A8 over W4A4? 8-bit activations are more robust and 4-bit activations are faster. Which wins on accuracy per watt at serving scale — and whether rotation (Chapter 27) closes the accuracy gap enough to make W4A4 the default — is being decided now, model family by model family.</div>

<div class="rung-end"></div>

## Key Takeaways

- Full-stack schemes quantize weights, activations and KV together: W4A8KV4 is the serving target QServe named.
- Scales along the output dimension factor out into the epilogue; scales along K (groups) must be applied in the main loop or folded into the weights first.
- QServe's progressive group quantization (per-channel INT8, then per-group UINT4 with integer scales) keeps dequantization in INT8 and the GEMM on INT8 tensor cores; the ±119 protective range prevents wrap-around.
- Atom reorders outlier channels into an INT8 group inside a W4A4 GEMM; ZeroQuant introduced token-wise activations and low-rank compensation; OmniQuant learns clipping and equivalent transformations.
- The interesting engineering is in making dequantization cheap — and new hardware is absorbing it.

## Check yourself

<details class="check"><summary>Why can a per-channel weight scale be applied in the epilogue, but a per-group scale along K cannot?</summary><p>A per-channel scale multiplies every term of output channel n's dot product equally, so it factors out of the sum. A per-group scale differs between groups of k, so it sits inside the sum: each group's partial sum must be scaled separately.</p></details>

<details class="check"><summary>What does QServe's protective range protect against?</summary><p>Overflow when the second-level 4-bit codes are expanded back to INT8 with integer arithmetic: the reconstructed value can exceed the original range, and INT8 wraps around instead of saturating. Restricting level 1 to ±119 leaves headroom.</p></details>

<details class="check"><summary>Why does Atom move outlier channels into a separate INT8 group instead of using smaller groups?</summary><p>Outliers live in specific channels across all tokens; every group containing one has its per-token scale set by it. Moving those channels into one dedicated higher-precision group removes them from every INT4 group at once.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving | Lin et al., 2024 | [arXiv:2405.04532](https://arxiv.org/abs/2405.04532) | Progressive group quantization, protective range, SmoothAttention, throughput |
| Atom: Low-bit Quantization for Efficient and Accurate LLM Serving | Zhao et al., 2023 | [arXiv:2310.19102](https://arxiv.org/abs/2310.19102) | Mixed-precision channel reordering for W4A4 |
| ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers | Yao et al., 2022 | [arXiv:2206.01861](https://arxiv.org/abs/2206.01861) | Token-wise activations, layer-wise distillation |
| ZeroQuant-V2: Exploring Post-training Quantization in LLMs from Comprehensive Study to Low Rank Compensation | Yao et al., 2023 | [arXiv:2303.08302](https://arxiv.org/abs/2303.08302) | LoRC |
| ZeroQuant-FP: A Leap Forward in LLMs Post-Training W4A8 Quantization Using Floating-Point Formats | Wu et al., 2023 | [arXiv:2307.09782](https://arxiv.org/abs/2307.09782) | FP4 weights, FP8 activations, power-of-two scale constraints |
| OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models | Shao et al., 2023 | [arXiv:2308.13137](https://arxiv.org/abs/2308.13137) | Learnable weight clipping and equivalent transformation |
| NVIDIA Model Optimizer | NVIDIA | [github.com/NVIDIA/TensorRT-Model-Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) | W4A8 and NVFP4 configurations |
