---
title: "Chapter 15 — The Outlier Problem"
description: "Why LLM quantization is hard: a few activation channels 10–100× larger than the rest in every token, massive activations at specific tokens, attention sinks and super weights — where they come from, the exact arithmetic of why they destroy per-tensor and per-token scales, the four families of fixes (clip, isolate, equalize, rotate) with their trade-offs, and why CNN outliers are a different phenomenon."
related:
  - { id: mo-outliers, why: "Outliers, rotations and W4A4 in the optimization atlas." }
  - { id: langmod-qtech, why: "Outlier-aware methods in the LLM quantization toolbox." }
  - { id: weight-analysis, why: "Per-channel weight and activation statistics for real models." }
---

[← Back to Table of Contents](./README.md)

# Chapter 15 — The Outlier Problem

> *"One channel in a thousand sets the scale for the other nine hundred and ninety-nine."*

<div class="rung" data-r="0" data-t="One giant in the class photo"></div>

## The giant in the class photo

A photographer has to fit a whole class into one picture. Everyone is about the same height — except one child who is standing on a ladder, ten times taller than the rest.

To get that child's head into the picture, the photographer has to zoom all the way out. Now the giant fits — but everyone else is tiny. Their faces are so small you can't tell who is who. Most of the picture is empty space above their heads.

That's exactly what happens inside large language models. Among thousands of numbers flowing through a layer, a handful are enormous — and they show up in the **same positions** every single time. If you choose one ruler for all the numbers, the ruler has to be long enough for the giants, and every ordinary number gets squashed into just one or two marks.

There are only four ways out: ignore the giant (crop the photo), take a separate picture of the giant, ask the giant to step down a few rungs and the others to stand on boxes, or rearrange everyone so no single person stands out. Those are the four families of fixes in this chapter.

<div class="rung" data-r="1" data-t="Columns that are always loud"></div>

## What the outliers look like

Draw an LLM layer's input activations as a grid — one row per token, one column per hidden channel — and colour each cell by its size. Most of the grid is a grey haze of similar values. A few **columns** blaze bright in every row: the outlier channels. Sometimes a few single **cells** — specific channels on specific tokens, usually the first token — are brighter still: massive activations.

<div class="lab" data-lab="outliers"><noscript>Interactive: a tokens × channels activation map with adjustable outlier channels and a massive activation on the first token, quantized per-tensor, per-token, per-channel or per-group, with the SQNR and code usage of ordinary channels.</noscript></div>

The geometry is the whole problem. Because the outliers are **columns**, a scale per **row** (per token) cannot isolate them: every row contains them. A scale per **column** (per channel) would isolate them perfectly — but an integer matrix multiplication cannot use per-channel activation scales, because the sum runs over channels ([Chapter 4](./04_granularity.md)). So the obvious fix is algebraically forbidden, and every method in Part IV is a way around that.

<div class="rung" data-r="2" data-t="The phenomena, their causes, and four fixes"></div>

## The phenomena

| Phenomenon | Where | Size | Consistency | Source |
|---|---|---|---|---|
| **Outlier features** | a handful of hidden dimensions, in most layers and tokens | ~10–100× typical | same channels across tokens and inputs | Dettmers et al., 2022 |
| **Massive activations** | a few dimensions at specific tokens (first token, delimiters) | orders of magnitude larger still | specific tokens | Sun et al., 2024 |
| **Attention sinks** | attention concentrates on the first token(s) | — | almost every head and layer | Xiao et al., 2023 |
| **Super weights** | a tiny number of individual weight entries | removing one can collapse the model | fixed in the weights | Yu et al., 2024 |

Dettmers et al. found that outlier features emerge abruptly with scale: in the OPT family they appear systematically in all layers from about 6.7 billion parameters, concentrated in a handful of hidden dimensions, and removing them collapses accuracy ([LLM.int8(), 2022](https://arxiv.org/abs/2208.07339)). They are not noise to be clipped; they carry function.

## Why they arise

Three mechanisms reinforce each other:

1. **Per-token normalization leaves per-channel freedom.** LayerNorm and RMSNorm normalize *across channels within a token*, then multiply by a learned per-channel gain $\gamma$. Nothing stops training from making a few $\gamma_j$ large, so the same channel is amplified in every token.
2. **The residual stream accumulates.** Every block adds its output to the residual stream. A channel that several blocks use as a constant "bias" direction grows layer by layer.
3. **Attention heads need a way to do nothing.** A head that has nothing useful to contribute for a token still has to put its softmax mass somewhere. Models learn to park it on low-information tokens (the first token, delimiters) whose value vectors are near zero, making the head's output a no-op. Producing that pattern requires very large activations in specific dimensions of those tokens — the massive activations and attention sinks — as Bondarenko et al. showed, proposing clipped softmax and gated attention to remove the need ([2023](https://arxiv.org/abs/2306.12929)).

## Why they are lethal: the arithmetic

Take one token with $d$ channels: most are roughly $\mathcal{N}(0, \sigma^2)$, and a few outlier channels have magnitude $M$. A per-token symmetric $b$-bit scale is set by the largest value, $s = M / q_{\max}$ with $q_{\max} = 2^{b-1} - 1$. Every ordinary channel is quantized with that step, so its noise power is $s^2/12$ and its SQNR is

$$\mathrm{SQNR}_{\text{ordinary}} = \frac{\sigma^2}{M^2 / (12\, q_{\max}^2)} \quad\Longrightarrow\quad 10.8 + 20\log_{10} q_{\max} - 20\log_{10}\frac{M}{\sigma}\ \text{dB}.$$

Every factor of 10 in the outlier's size costs the ordinary channels 20 dB — more than three bits. The fraction of ordinary values that round to exactly zero is the probability that $|x| < s/2$:

$$P(\text{zero}) = \operatorname{erf}\!\left(\frac{M}{2\,q_{\max}\,\sigma\sqrt{2}}\right).$$

<div class="callout check"><span class="ct">Numerical check</span>INT8 per-token, one outlier at $M = 60\sigma$: SQNR of ordinary channels $= 10.8 + 42.1 - 35.6 = 17.3$ dB (instead of ~42 dB without the outlier), and $\operatorname{erf}(60 / (254\sqrt{2})) = 18.7\%$ of ordinary values become exactly zero; they use only about 21 of 255 codes. At INT4 the same outlier rounds every ordinary value to zero. The simulation below reproduces both formulas to within 0.2 dB.</div>

## The four families of fixes

<div class="cards">
<div class="card c4"><span class="k">1 · clip</span><h4>Throw the outlier away</h4><p>Choose the range by percentile, MSE or KL so the outlier saturates. Free at run time. Loses whatever the outlier encoded — and in LLMs it encodes a lot.</p></div>
<div class="card c2"><span class="k">2 · isolate</span><h4>Compute it separately</h4><p>Keep outlier channels in FP16 on a second GEMM (LLM.int8()), or store outlier weights sparsely (SqueezeLLM, SpQR). Exact; needs a second kernel path.</p></div>
<div class="card c1"><span class="k">3 · equalize</span><h4>Move it into the weights</h4><p>Divide activation channel $j$ by $s_j$, multiply weight column $j$ by $s_j$ (SmoothQuant, CLE, OmniQuant's LET). Free when folded into the previous norm; makes the weights harder.</p></div>
<div class="card c6"><span class="k">4 · rotate</span><h4>Spread it over every channel</h4><p>Multiply activations by an orthogonal matrix and weights by its transpose (QuaRot, SpinQuant). An outlier of size $M$ becomes $d$ values of size $M/\sqrt{d}$. May need an online Hadamard.</p></div>
</div>

<div class="lab" data-lab="fixes"><noscript>Interactive: baseline, percentile clipping, LLM.int8()-style isolation, SmoothQuant equalization and randomized Hadamard rotation applied to one layer with outlier channels, at W8A8, W4A8 or W4A4, with output SQNR and cost.</noscript></div>

| Family | Exact in float? | Runtime cost | Works at W8A8 | Works at W4A4 | Main methods | Choose this when |
|---|---|---|---|---|---|---|
| **Clip** | no — loses information | none | sometimes (if outliers are noise) | no | percentile, MSE, KL calibration | CNNs; outliers that are noise |
| **Isolate** | yes | second (FP16) GEMM or sparse matmul | yes | yes (with a sparse path) | LLM.int8(), SqueezeLLM, SpQR, Atom | Accuracy first, speed second |
| **Equalize** | yes | none if folded into the preceding norm | yes | partially (weights become hard) | SmoothQuant, CLE, OmniQuant, AWQ | W8A8 serving |
| **Rotate** | yes | free where foldable; online Hadamard otherwise | yes | yes | QuaRot, SpinQuant, FlatQuant, DuQuant | Integer W4A4; MXFP4 |
| **(Format)** | — | native | yes | yes | NVFP4 / MXFP4 block scales | Blackwell-class hardware |

The last row is the 2025–26 development: block-scaled formats confine each outlier's damage to its own 16- or 32-element block, which solves much of the problem without any of the four transforms ([Chapter 29](./29_fp8_and_fp4.md)).

<details class="walk" id="walk-oclip" data-walk="calib/oclip"><summary>Outlier decomposition: a dense small part and a sparse exact part</summary></details>

<details class="walk" id="walk-ocs" data-walk="calib/ocs"><summary>Outlier channel splitting: halve the outlier, use it twice</summary></details>

## CNN outliers are a different phenomenon

Vision CNNs have large activations too, but they behave differently: they are **spatial and input-dependent** — a bright highlight, an edge, a specific object — rather than the same channel in every input. Two consequences. First, per-channel migration (SmoothQuant) has less to bite on: there is no stable per-channel scale to move into the weights. Second, the CNN toolbox emphasizes **calibration** (choosing a good static range) and **per-channel weights** (because CNN weight ranges differ per output channel after BatchNorm folding), not activation transforms. This difference is a large part of why LLM methods transfer to CNNs only partially ([Chapter 34](./34_cross_pollination.md)).

<div class="rung" data-r="3" data-t="The arithmetic, simulated"></div>

## Checking the formulas

The simulation places four outlier channels at $\pm M$ in every one of 512 tokens of width 4096, quantizes each token with its own (dynamic) scale, and measures the ordinary channels against the formulas above.

<details class="code-fold" markdown="1">
<summary>Outlier-induced SQNR loss: theory vs simulation (17 lines)</summary>

```python
import numpy as np
from math import erf, log10, sqrt
rng = np.random.default_rng(0)
d, T = 4096, 512                                   # hidden size, tokens
print(f"{'M/sigma':>8s} {'bits':>4s} | {'ordinary-channel SQNR':>22s} | {'rounded to zero':>17s} | {'codes used':>10s}")
for bits in (8, 4):
    q = 2 ** (bits - 1) - 1
    for M in (1, 10, 60, 300):
        X = rng.standard_normal((T, d))
        X[:, :4] = M * np.sign(rng.standard_normal((T, 4)))          # 4 outlier channels at +-M in every token
        s = np.abs(X).max(1, keepdims=True) / q                        # dynamic per-token scale
        Xq = np.clip(np.round(X / s), -q, q)
        ordinary = X[:, 4:]; err = ordinary - Xq[:, 4:] * s
        sim = 10 * np.log10((ordinary ** 2).mean() / (err ** 2).mean())
        theory = 10 * log10(12) + 20 * log10(q) - 20 * log10(max(M, 3.5))   # M=1: max set by the Gaussian tail
        zero = (Xq[:, 4:] == 0).mean(); zero_th = erf(max(M, 3.5) / (2 * q) / sqrt(2))
        print(f"{M:8d} {bits:4d} | sim {sim:6.2f} dB, theory {theory:6.2f} | sim {zero:6.1%}, th {zero_th:6.1%} | {len(np.unique(Xq[:, 4:])):>4d}/{2*q+1}")
```

```text
 M/sigma bits |  ordinary-channel SQNR |   rounded to zero | codes used
       1    8 | sim  41.22 dB, theory  41.99 | sim   1.2%, th   1.1% |  255/255
      10    8 | sim  32.86 dB, theory  32.87 | sim   3.1%, th   3.1% |  121/255
      60    8 | sim  17.31 dB, theory  17.30 | sim  18.7%, th  18.7% |   21/255
     300    8 | sim   3.48 dB, theory   3.33 | sim  76.3%, th  76.2% |    5/255
       1    4 | sim  16.08 dB, theory  16.81 | sim  21.4%, th  19.7% |   15/15
      10    4 | sim   7.70 dB, theory   7.69 | sim  52.5%, th  52.5% |    8/15
      60    4 | sim   0.00 dB, theory  -7.87 | sim 100.0%, th 100.0% |    3/15
     300    4 | sim   0.00 dB, theory -21.85 | sim 100.0%, th 100.0% |    1/15
```

</details>

Theory and simulation agree to within 0.2 dB and match the zero-fraction exactly; when every ordinary value rounds to zero, the measured SQNR floors at 0 dB (the error equals the signal) while the formula goes negative. The rows for $M = 1$ have no outlier: the maximum is set by the Gaussian tail itself, about $3.5\sigma$ over 4096 samples.

## Why rotation works, in one line

For an orthogonal $Q$, $Y = XW^\top = (XQ)(WQ)^\top$. If $Q$ is a normalized Hadamard matrix, every entry is $\pm 1/\sqrt{d}$, so each rotated coordinate $(xQ)_j = \frac{1}{\sqrt{d}}\sum_i \pm x_i$ is a signed average of all channels. A single outlier of size $M$ contributes $\pm M/\sqrt{d}$ to every coordinate; for $d = 4096$ that is $M/64$. The token's maximum drops from $M$ to roughly $\sqrt{(M^2 + d\sigma^2)/d}\cdot\sqrt{2\ln d}$, and the outlier's damage is shared equally instead of concentrated. [Chapter 27](./27_rotation_methods.md) derives the full method.

<div class="rung" data-r="4" data-t="Finding and handling outliers in a real model"></div>

## Finding outliers in your model

Before choosing a fix, measure. Hook every linear layer's input on a few hundred calibration sequences and record, per layer, the per-channel absolute maximum and the tensor's kurtosis.

```python
# no-run
import torch
stats = {}
def hook(name):
    def f(mod, inp, out):
        x = inp[0].detach().flatten(0, -2).float()                 # tokens x channels
        amax = x.abs().amax(0)
        s = stats.setdefault(name, {"amax": torch.zeros_like(amax), "k": []})
        s["amax"] = torch.maximum(s["amax"], amax)
        z = (x - x.mean()) / x.std(); s["k"].append((z ** 4).mean().item())
    return f
for name, m in model.named_modules():
    if isinstance(m, torch.nn.Linear): m.register_forward_hook(hook(name))
for batch in calib_batches: model(**batch)
for name, s in stats.items():
    top = s["amax"].topk(4)
    ratio = (top.values[0] / s["amax"].median()).item()
    print(f"{name:45s} max/median channel {ratio:8.1f}  top channels {top.indices.tolist()}  kurtosis {sum(s['k'])/len(s['k']):8.1f}")
```

In Llama-family models the largest ratios usually appear at the input of `down_proj` (the output of the SwiGLU product) and in the residual stream entering a few specific layers; attention projections are milder. Layers with max/median channel ratios above ~20 are where per-tensor or per-token W8A8 will hurt.

| What you found | What to do first | Chapter |
|---|---|---|
| **Max/median below ~10, kurtosis near 3** | plain W8A8 / FP8 with dynamic per-token scales | [9](./09_dynamic_vs_static.md) |
| **A few channels at 20–100×, consistent across inputs** | SmoothQuant ($\alpha \approx 0.5$) for W8A8; rotation for W4A4 | [26](./26_smoothquant.md), [27](./27_rotation_methods.md) |
| **Massive activations at the first token / delimiters** | dynamic per-token scales; keep those layers' inputs in higher precision | [9](./09_dynamic_vs_static.md) |
| **Weight outliers (super weights)** | keep them in FP16 (isolation) or use small groups / block scales | [23](./23_weight_only_baselines.md) |
| **Blackwell hardware available** | NVFP4 first; add rotations only if accuracy demands | [29](./29_fp8_and_fp4.md) |

<div class="callout pitfall"><span class="ct">Outlier pitfalls</span><ul><li><b>Clipping load-bearing outliers.</b> Percentile or KL calibration on LLM activations can look good on tensor SQNR and destroy the model; outlier channels encode function.</li><li><b>Calibrating without the first token.</b> Dropping BOS from calibration hides the massive activations that deployment will see.</li><li><b>Fixing activations, forgetting weights.</b> SmoothQuant at high $\alpha$ moves outliers into weight columns; at 4-bit weights those columns now need small groups or a rotation.</li></ul></div>

<div class="rung" data-r="5" data-t="Training models without outliers"></div>

## Removing outliers at the source

- **Architectural fixes.** Clipped softmax and gated attention let heads do nothing without massive activations ([Bondarenko et al., 2023](https://arxiv.org/abs/2306.12929)); learnable attention sinks — a per-head extra logit in the softmax denominator, used in some recent open models — give heads an explicit place to park probability.
- **Optimizer and normalization choices.** Outlier-Safe Pre-Training combines the Muon optimizer (which avoids privileged bases), a single-scale RMSNorm (no per-channel gain to amplify) and a learnable embedding projection. A 1.4B model trained on 1T tokens this way has near-zero excess kurtosis (0.04, against 1,818 for its Adam-trained counterpart) and keeps a 35.7 average across ten benchmarks under aggressive 4-bit quantization, against 26.5, for about 2% extra training cost ([Park et al., ACL 2025](https://arxiv.org/abs/2506.19697)). Muon alone was not enough.
- **Formats that tolerate them.** Block-scaled FP4 limits each outlier's reach to 16 or 32 values; whether that makes outlier-removing transforms unnecessary depends on the format and target ([arXiv:2608.25188](https://arxiv.org/abs/2608.25188)).

<div class="callout frontier"><span class="ct">Open question</span>Outliers carry function — attention no-ops, biases, perhaps more. Removing them at training time works for quantization, but what the model loses or gains when they are absent, and whether large models trained outlier-free match their peers in quality, is not settled.</div>

<div class="rung-end"></div>

## Key Takeaways

- LLM activations contain a few channels 10–100× larger than the rest in every token, plus massive activations at specific tokens; both carry function.
- They arise from per-channel norm gains, residual accumulation, and attention heads that need a way to do nothing.
- With an outlier of size $M$, per-token quantization gives ordinary channels $10.8 + 20\log_{10} q_{\max} - 20\log_{10}(M/\sigma)$ dB: each 10× costs 20 dB, and at INT4 a 60× outlier zeroes everything else.
- Per-token scales cannot isolate channel outliers, and per-channel activation scales cannot be used by an integer GEMM — the algebraic root of the problem.
- The fixes are clip (lossy), isolate (second path), equalize (free, burdens weights) and rotate (spreads energy, may need an online transform); block-scaled FP4 confines the damage natively.
- CNN outliers are spatial and input-dependent, so LLM-style per-channel fixes transfer only partially.

## Check yourself

<details class="check"><summary>An activation has an outlier channel at 30σ. What SQNR do ordinary channels get at INT8 per-token?</summary><p>$10.8 + 42.1 - 29.5 \approx 23.3$ dB, about 19 dB worse than without the outlier.</p></details>

<details class="check"><summary>Why does dynamic per-token quantization fix massive activations at the first token but not outlier channels?</summary><p>A massive activation at one token only inflates that token's scale; other tokens are unaffected. An outlier channel is present in every token, so every token's scale is inflated.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale | Dettmers et al., 2022 | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) | Emergent outlier features; mixed-precision decomposition |
| Massive Activations in Large Language Models | Sun et al., 2024 | [arXiv:2402.17762](https://arxiv.org/abs/2402.17762) | Massive activations at specific tokens and dimensions |
| Efficient Streaming Language Models with Attention Sinks | Xiao et al., 2023 | [arXiv:2309.17453](https://arxiv.org/abs/2309.17453) | Attention sinks |
| Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing | Bondarenko et al., 2023 | [arXiv:2306.12929](https://arxiv.org/abs/2306.12929) | Mechanism of outliers; clipped softmax, gated attention |
| The Super Weight in Large Language Models | Yu et al., 2024 | [arXiv:2411.07191](https://arxiv.org/abs/2411.07191) | Single weights whose removal collapses a model |
| SmoothQuant | Xiao et al., 2022 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | Channel-consistent outliers; equalization |
| QuaRot | Ashkboos et al., 2024 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) | Rotations remove outliers end to end |
| Outlier-Safe Pre-Training for Robust 4-Bit Quantization of Large Language Models | Park et al., ACL 2025 | [arXiv:2506.19697](https://arxiv.org/abs/2506.19697) | Muon + single-scale RMSNorm + embedding projection; kurtosis and 4-bit results |
| Transforms for LLM Quantization: the Great Inversion | 2026 | [arXiv:2608.25188](https://arxiv.org/abs/2608.25188) | Block-scaled formats vs transforms |
