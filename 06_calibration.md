---
title: "Chapter 6 — Calibration: Choosing the Range"
description: "Quantization is one formula; calibration is where the choices are. Min–max, EMA, mean-of-max, percentile, histogram methods, TensorRT's KL/entropy calibration derived and implemented with its subtleties, MSE, cosine and SQNR searches, output- and Hessian-weighted objectives, ACIQ — plus calibration-set design: how many samples, which domain, sequence length, chat templates, and how to detect a bad set."
related:
  - { id: mo-calib, why: "Calibration within the full optimization stack." }
  - { id: mo-ptq, why: "What to do when calibration alone is not enough." }
  - { id: evals, why: "Evaluating whether a calibration choice actually helped." }
---

[← Back to Table of Contents](./README.md)

# Chapter 6 — Calibration: Choosing the Range

> *"Quantization is one formula. Calibration is where the choices are."*

<div class="rung" data-r="0" data-t="Choosing a ruler before you meet the class"></div>

## How long should the ruler be?

You're about to measure every child in a school, and you have to choose the ruler's length **before you start** — and it can only have a few marks. So you visit a few classrooms first and look at how tall the children are. That visit is **calibration**.

There are different ways to decide.

You could make the ruler exactly as tall as the **tallest child you saw**. Simple — but if one of the classrooms had a basketball player in it, the ruler becomes huge, the marks spread out, and every ordinary child gets measured badly.

You could ignore the very tallest few: make it as tall as "taller than 999 out of every 1000 children". The basketball player won't fit, but everyone else will be measured well.

Or you could try lots of lengths and pick the one where the **total of all the mistakes** is smallest.

And there's a second puzzle: which classrooms do you visit? If you only visit the kindergarten, the ruler will be far too short for the big kids. The classrooms you look at have to be like the children you'll measure for real.

That's calibration: a rule for choosing the range, and a good sample to apply it to.

<div class="rung" data-r="1" data-t="A histogram and a line you must draw"></div>

## The picture: one line on a histogram

Run calibration data through the model and record a histogram of every tensor you want to quantize. Every calibrator does the same thing to that histogram: **draw a vertical line** at a clip threshold $c$ (or two lines, for asymmetric ranges). Values beyond the line are clipped; the range up to the line is divided into $2^b$ levels.

The calibrators differ only in *what they try to keep*:

<div class="mapping">
<div class="m-h"><span>Calibrator</span><span></span><span>What it protects</span></div>
<div><span class="m-s">min–max</span><span class="m-a">→</span><span class="m-t">every value, including the one extreme outlier</span></div>
<div><span class="m-s">percentile</span><span class="m-a">→</span><span class="m-t">all but a fixed fraction of the tail</span></div>
<div><span class="m-s">MSE search</span><span class="m-a">→</span><span class="m-t">the total squared error, wherever it comes from</span></div>
<div><span class="m-s">KL / entropy</span><span class="m-a">→</span><span class="m-t">the <em>shape</em> of the distribution</span></div>
<div><span class="m-s">ACIQ</span><span class="m-a">→</span><span class="m-t">the error under an assumed bell or Laplace shape</span></div>
<div><span class="m-s">output-weighted</span><span class="m-a">→</span><span class="m-t">the next layer's output, not the tensor itself</span></div>
</div>

<div class="lab" data-lab="calib"><noscript>Interactive: a histogram of Gaussian, Laplace, Student-t, outlier-laden, post-ReLU or post-GELU activations with the thresholds chosen by min–max, percentile, MSE, cosine, KL and ACIQ, and the SQNR each achieves.</noscript></div>

<div class="rung" data-r="2" data-t="Nine calibrators, each with its objective"></div>

## The calibrators, one by one

For each: the objective, the cost, when it wins, when it fails. All are implemented from scratch at the end of this rung.

### Min–max, and why one outlier batch destroys it

$c = \max_i |x_i|$ (or $[\min x, \max x]$ asymmetrically). It never clips, so it is perfect for bounded tensors (weights, sigmoid outputs, normalized inputs) and needs a single pass. It is fragile in two ways. One unusual batch with a large activation sets the range permanently. And for unbounded distributions the expected maximum **grows with the amount of calibration data** — for Gaussian data like $\sigma\sqrt{2\ln n}$ — so more calibration makes min–max *worse*. TensorRT nonetheless recommends its min–max calibrator for NLP models, because their outliers carry real information ([TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html)); see the KL failure below.

<details class="walk" id="walk-minmax" data-walk="calib/minmax"><summary>Min–max, per tensor: a conv weight from float32 to int8</summary></details>

### Moving-average (EMA) min–max

Track $c_t = (1 - \lambda)\,c_{t-1} + \lambda \max_i |x_i^{(t)}|$ across batches. PyTorch's `MovingAverageMinMaxObserver` (default $\lambda = 0.01$) is the standard activation observer for QAT, where ranges drift as weights train. A single extreme batch moves $c$ by only $\lambda$ of its excess. The range it converges to is an *average per-batch maximum*, which clips the rare largest values.

<details class="walk" id="walk-ema" data-walk="calib/ema"><summary>Min–max with a moving average: an activation range from calibration batches</summary></details>

### Mean of per-batch maxima

The same idea without the recency weighting: $c = \frac{1}{B}\sum_b \max_i |x_i^{(b)}|$. Robust to one bad batch, deterministic, and easy to reason about. It still depends on batch size, because a bigger batch has a bigger expected max.

### Percentile

$c$ = the $p$-th percentile of $|x|$, typically 99.9, 99.99 or 99.999. It ignores a fixed fraction $1 - p$ of the tail. The choice of $p$ matters more than the method: 99.9 clips ten times more mass than 99.99. Percentile is the right tool when the tail is noise (rare spikes that carry no information) and the wrong one when the tail is signal (LLM outlier channels, where clipping destroys accuracy — [Chapter 15](./15_outliers.md)).

<details class="walk" id="walk-pct" data-walk="calib/pct"><summary>Percentile clipping: give up the tail to resolve the bulk</summary></details>

### Histogram methods, and how the histogram is collected

Most range searches run on a histogram, not the raw data, so calibration costs memory proportional to bins, not samples. Two collection strategies:

- **Fixed range.** TensorRT's entropy calibrator records $|x|$ into 2048 bins up to the running maximum, rebinning when a new maximum arrives.
- **Growing range.** PyTorch's `HistogramObserver` keeps 2048 bins and, when the range expands, upsamples and merges the old histogram into the new range.

Both lose resolution near zero when a rare large value stretches the range — another way an outlier degrades calibration, even for methods designed to clip it.

### KL-divergence (entropy) calibration

TensorRT's INT8 calibrator, presented by Migacz at GTC 2017, chooses the threshold that makes the quantized distribution most similar, in information terms, to the original one. On a 2048-bin histogram $H$ of $|x|$, for each candidate threshold bin $i \ge 128$:

1. **Reference $P$:** the first $i$ bins of $H$, with the mass of all bins beyond $i$ **added to bin $i-1$**. Clipping doesn't delete values; it piles them up at the threshold.
2. **Candidate $Q$:** quantize the first $i$ bins of $H$ (*without* the folded tail) into 128 levels by merging consecutive groups of about $i/128$ bins, then **expand** each merged level back over its source bins, spreading its mass evenly across the source bins that were **non-empty**. Empty source bins stay empty.
3. Normalize both and compute $D_{\mathrm{KL}}(P \,\|\, Q) = \sum_j P_j \log(P_j / Q_j)$.
4. Pick the $i$ that minimizes it; $c$ is the upper edge of bin $i$.

<div class="lab" data-lab="klcal"><noscript>Interactive: the reference distribution P with its folded tail and the expanded quantized distribution Q for any candidate threshold, with the KL curve over all thresholds.</noscript></div>

Three details that the original slides gloss over, and that change the answer:

- **The asymmetry between $P$ and $Q$ is the mechanism.** Folding the tail into $P$ but not into $Q$ is what penalizes clipping: a low threshold makes $P$ spike at its last bin while $Q$ does not. Drop the asymmetry and KL always prefers the smallest threshold.
- **Zero handling.** Spreading merged mass only over non-empty bins keeps $Q_j > 0$ wherever $P_j > 0$ (otherwise KL is infinite). Implementations also exclude exact zeros from the histogram: post-ReLU tensors have a huge spike at 0 that otherwise dominates the divergence.
- **Bin merging when $i$ is not a multiple of 128.** Groups have unequal sizes; the last group absorbs the remainder. Small differences here move the threshold by a few bins — enough to break bit-exact agreement between two "KL calibrators".

KL protects the *shape* of the distribution, which is the right objective when what matters is the relative frequency of values (classification-like activations) and the wrong one when a few rare large values carry most of the signal. The numbers below show it: on Gaussian and Laplace data it is within a fraction of a dB of the best; on data with 0.1% large outliers at INT8 it clips to 30% of the max and loses 6 dB against min–max.

<details class="walk" id="walk-kl" data-walk="calib/kl"><summary>KL calibration: compare the histogram before and after</summary></details>

### MSE and L2 search

Grid-search $c$ to minimize $\frac{1}{n}\sum_i (x_i - \hat{x}_i(c))^2$. Direct, bit-width-aware (the optimum moves in as $b$ falls, exactly as the U-curve of [Chapter 3](./03_the_quantization_formula.md) predicts), and the most consistently good single-tensor objective. It is what PyTorch's `HistogramObserver` minimizes (an L2 search over histogram bins) and what most LLM toolkits use for weight clipping. Cost: one quantize-and-measure per candidate, cheap on a histogram.

<details class="walk" id="walk-mse" data-walk="calib/mse"><summary>MSE grid search: try many clips, keep the best</summary></details>

### Cosine similarity and SQNR objectives

Maximize $\cos(x, \hat{x})$ or SQNR instead of minimizing MSE. SQNR at fixed $x$ is a monotone function of MSE, so it picks the same threshold; cosine is scale-invariant, so it ignores a constant gain error and can choose a slightly different $c$. AIMET's "TF-Enhanced" scheme is an SQNR-driven histogram search.

### Hessian- and output-weighted objectives

All the objectives above treat every element of the tensor as equally important. The network doesn't: what matters is the error in the *next layer's output* or, ultimately, in the loss. Two refinements:

- **Output-weighted:** choose $c$ to minimize $\|W x - W \hat{x}\|^2$ (for activations) or $\|W X - \hat{W} X\|^2$ (for weights). This is the objective of AWQ's clip search ([Chapter 25](./25_awq.md)) and of reconstruction methods ([Chapter 11](./11_reconstruction_ptq.md)).
- **Hessian-weighted:** weight each element's squared error by the diagonal of the loss Hessian, $\sum_i H_{ii}\,(x_i - \hat{x}_i)^2$ — the second-order Taylor estimate of the loss increase. HAWQ-style sensitivity ([Chapter 14](./14_mixed_precision_search.md)) uses the same quantity to allocate bits.

<details class="walk" id="walk-seqmse" data-walk="ptq/seqmse"><summary>Sequential MSE: choose each scale by the layer output</summary></details>

<details class="walk" id="walk-adascale" data-walk="ptq/adascale"><summary>AdaScale: refine the range by gradient descent</summary></details>

### ACIQ: analytical clipping

Fit a Laplace (or Gaussian) to the tensor — one statistic, $\beta_L = \mathbb{E}|x - \mu|$ — and use the precomputed optimal ratio: $c = 9.90\,\beta_L$ at 8 bits, $5.03\,\beta_L$ at 4 ([Chapter 3](./03_the_quantization_formula.md)). No search, and excellent when the prior is right. When it is wrong it fails confidently: applied to Gaussian data at 8 bits, the Laplace prior sets $c$ at 1.67× the actual maximum.

<details class="walk" id="walk-aciq" data-walk="calib/aciq"><summary>ACIQ: the best clip from a formula</summary></details>

### The results, side by side

| Data | Bits | min–max | p99.99 | MSE | KL | ACIQ (Laplace) | Best | Choose this when |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|---|
| **Gaussian** | 8 | 39.38 | 40.47 | **40.48** | 39.82 | 34.93 | MSE ≈ p99.99 | Bounded, bell-shaped activations |
| **Laplace** | 8 | 34.53 | 35.36 | **35.59** | 35.54 | 35.58 | MSE ≈ ACIQ ≈ KL | Weight-like, peaky distributions |
| **post-ReLU** | 8 | 40.03 | 40.42 | **40.61** | 40.47 | 39.67 | MSE | CNN activations |
| **0.1% outliers (20σ)** | 8 | 18.68 | 19.89 | **20.78** | 12.09 | 7.92 | MSE; never KL | Outliers that carry signal |
| **Gaussian** | 4 | 14.20 | 15.88 | **18.88** | 16.61 | 15.63 | MSE | Low-bit activations or weights |
| **Laplace** | 4 | 9.70 | 11.70 | **15.58** | 14.69 | 15.56 | MSE ≈ ACIQ | Low-bit weights |

SQNR in dB, from the implementation below on 200,000 samples each. Two patterns are robust. At 8 bits most methods are within 1 dB on well-behaved data — calibration hardly matters — while on outlier-laden data the choice spans 13 dB. At 4 bits min–max is always worst, by up to 6 dB, because the optimal clip moves far inside the range.

<details class="code-fold" markdown="1">
<summary>Five calibrators from scratch, including TensorRT-style entropy calibration (55 lines)</summary>

```python
import numpy as np

def q_sym(x, c, b=8):                                   # symmetric fake-quant with clip c
    qm = 2 ** (b - 1) - 1
    s = c / qm
    return np.clip(np.round(x / s), -qm, qm) * s

def sqnr(x, xh): return 10 * np.log10((x ** 2).mean() / ((x - xh) ** 2).mean())

def minmax(x, b): return np.abs(x).max()

def percentile(x, b, p=99.99): return np.percentile(np.abs(x), p)

def mse_search(x, b, n=200):
    cands = np.abs(x).max() * np.linspace(0.01, 1, n)
    return cands[np.argmin([((x - q_sym(x, c, b)) ** 2).mean() for c in cands])]

def kl_entropy(x, b, nbins=2048):
    """TensorRT-style entropy calibration on |x| (Migacz, GTC 2017)."""
    a = np.abs(x[x != 0])                               # exact zeros excluded (post-ReLU spike)
    hist, edges = np.histogram(a, bins=nbins, range=(0, a.max()))
    nq = 2 ** (b - 1)                                   # 128 levels per side for 8 bits
    best, best_i = np.inf, nbins
    for i in range(nq, nbins + 1):
        p = hist[:i].astype(np.float64).copy()
        p[i - 1] += hist[i:].sum()                      # reference: clipped tail folded into the last bin
        q = np.zeros(i)
        for chunk in np.array_split(np.arange(i), nq):  # merge i bins into nq, then expand back
            src = hist[chunk]                           # candidate built from the UNfolded histogram
            nz = src > 0
            if nz.any(): q[chunk[nz]] = src[nz].sum() / nz.sum()
        p /= p.sum(); q /= max(q.sum(), 1e-12)
        m = p > 0
        kl = (p[m] * np.log(p[m] / np.maximum(q[m], 1e-12))).sum()
        if kl < best: best, best_i = kl, i
    return edges[best_i]

def aciq_laplace(x, b):
    ratio = {2: 2.83, 3: 3.90, 4: 5.03, 8: 9.90}[b]      # optimal clip / Laplace scale (Ch. 3)
    return ratio * np.abs(x - x.mean()).mean()

rng = np.random.default_rng(0)
dists = {"Gaussian": rng.standard_normal(200_000),
         "Laplace": rng.laplace(size=200_000),
         "post-ReLU": np.maximum(0, rng.standard_normal(200_000)),
         "outliers": np.where(rng.random(200_000) < 1e-3, 20, 1) * rng.standard_normal(200_000)}
for b in (8, 4):
    print(f"--- {b}-bit: SQNR (dB) with threshold / max in brackets")
    print(f"{'':11s}" + "".join(f"{m:>17s}" for m in ("min-max", "p99.99", "MSE", "KL", "ACIQ")))
    for name, x in dists.items():
        row = []
        for f in (minmax, percentile, mse_search, kl_entropy, aciq_laplace):
            c = f(x, b)
            row.append(f"{sqnr(x, q_sym(x, c, b)):6.2f} ({c / np.abs(x).max():.2f})")
        print(f"{name:11s}" + "".join(f"{r:>17s}" for r in row))
```

```text
--- 8-bit: SQNR (dB) with threshold / max in brackets
                     min-max           p99.99              MSE               KL             ACIQ
Gaussian        39.38 (1.00)     40.47 (0.82)     40.48 (0.85)     39.82 (0.95)     34.93 (1.67)
Laplace         34.53 (1.00)     35.36 (0.78)     35.59 (0.83)     35.54 (0.86)     35.58 (0.85)
post-ReLU       40.03 (1.00)     40.42 (0.86)     40.61 (0.89)     40.47 (0.94)     39.67 (1.04)
outliers        18.68 (1.00)     19.89 (0.60)     20.78 (0.71)     12.09 (0.30)      7.92 (0.13)
--- 4-bit: SQNR (dB) with threshold / max in brackets
                     min-max           p99.99              MSE               KL             ACIQ
Gaussian        14.20 (1.00)     15.88 (0.82)     18.88 (0.52)     16.61 (0.76)     15.63 (0.85)
Laplace          9.70 (1.00)     11.70 (0.78)     15.58 (0.41)     14.69 (0.53)     15.56 (0.43)
post-ReLU       14.86 (1.00)     16.18 (0.86)     18.90 (0.56)     17.13 (0.77)     18.75 (0.53)
outliers         1.59 (1.00)      1.70 (0.60)      6.32 (0.11)      5.94 (0.05)      6.11 (0.07)
```

</details>

<div class="callout ponder"><span class="ct">Is SQNR the right score?</span>The outlier row is scored by tensor SQNR, which the outliers dominate: clipping them costs a lot of squared error. Whether the <em>network</em> prefers keeping them depends on what they encode. In LLMs the outlier channels are load-bearing (clipping them collapses accuracy), so min–max or MSE is right; in some CNNs, rare activation spikes are noise and percentile wins on task accuracy despite losing SQNR. Calibrate against the metric you care about ([Chapter 48](./48_evaluating_quantized_models.md)).</div>

<div class="rung" data-r="3" data-t="Statistics of the estimates themselves"></div>

## Why min–max gets worse with more data

The calibration set is a sample; every calibrator is an estimator, and estimators have bias and variance. For min–max on i.i.d. Gaussian data, the expected maximum of $n$ samples of $|x|$ is approximately

$$\mathbb{E}\left[\max_{i \le n} |x_i|\right] \approx \sigma\sqrt{2\ln(2n)}.$$

With 10,000 values this is about $4.5\sigma$; with a million, about $5.4\sigma$; with a billion, $6.5\sigma$. The range — and therefore the step $s$ — keeps growing as you add calibration data, and the SQNR of the *non-extreme* values keeps falling. For heavier tails (Student-t, real activations) the growth is polynomial rather than logarithmic, and much faster. Min–max is not a consistent estimator of anything useful.

## How many samples a percentile needs

The sample $p$-quantile $\hat{q}_p$ of $n$ values from a density $f$ is asymptotically normal with variance

$$\operatorname{Var}(\hat{q}_p) \approx \frac{p(1 - p)}{n\,f(q_p)^2}.$$

For $|x|$ with $x \sim \mathcal{N}(0, 1)$ and $p = 0.9999$: $q_p = 3.89$, and the density of $|x|$ there is $f(q_p) = 2\varphi(3.89) \approx 4.1 \times 10^{-4}$. So

$$\operatorname{sd}(\hat{q}_p) \approx \frac{\sqrt{10^{-4}}}{\sqrt{n} \cdot 4.1 \times 10^{-4}} \approx \frac{24}{\sqrt{n}}.$$

<div class="callout check"><span class="ct">Numerical check</span>With $n = 10^4$ values the 99.99th percentile has a standard deviation of about 0.24 — 6% of its value, so two calibration runs can disagree by 10% on the range. With $n = 10^6$ it is 0.024, 0.6%. The rule: a percentile at $p$ needs many more than $1/(1-p)$ samples. A 128-sequence × 2048-token LLM calibration set has 262,144 token vectors per tensor — enough for p99.99 per tensor, not per channel.</div>

<div class="lab" data-lab="calibsize"><noscript>Interactive: held-out SQNR and its spread over 10 independent calibration draws against calibration-set size for min–max, percentile, MSE and mean-of-max estimators.</noscript></div>

## The KL objective, written out

With $P$ the folded reference distribution over $i$ bins and $Q^{(i)}$ the expanded quantized candidate, entropy calibration solves

$$i^* = \arg\min_{i \ge 2^{b-1}} \sum_{j < i} P^{(i)}_j \log\frac{P^{(i)}_j}{Q^{(i)}_j}, \qquad c = \frac{i^* \cdot x_{\max}}{N_{\text{bins}}}.$$

Two limiting cases explain the U-shape. At $i = N_{\text{bins}}$ nothing is folded, $P = H$, and $Q$ is a coarse 128-level smoothing of $H$: KL measures resolution loss. As $i$ falls toward 128, $Q$ approaches $H$ exactly bin-for-bin, but $P$'s last bin swells with the folded tail and $Q$ has no matching mass: KL measures clipping. The optimum balances the two — the information-theoretic cousin of the MSE U-curve.

<div class="rung" data-r="4" data-t="Designing the calibration set, and the tools"></div>

## Calibration-set design

Choosing the calibrator is the easy half. The data matters as much.

### How many samples

| Setting | Typical size | Evidence | Choose this when |
|---|---|---|---|
| **CNN INT8 PTQ** | 500–1,000 images | TensorRT and vendor guides; accuracy plateaus by a few hundred images in most reports | Image classification and detection |
| **LLM GPTQ/AWQ** | 128 × 2048 tokens | GPTQ paper (128 random C4 segments); widely reused | Weight-only 4-bit |
| **LLM W8A8 / FP8 static** | 256–512 sequences | llm-compressor and ModelOpt examples | Static activation scales |
| **Reconstruction (AdaRound, BRECQ)** | 1,024 images / 512+ sequences | method papers | Optimization-based PTQ; more data reduces overfitting |
| **QAD / QAT** | millions to billions of tokens | it is training | PTQ falls short |

The variance analysis above says the per-tensor range estimate stabilizes quickly — hundreds of samples is plenty — but per-channel statistics and Hessians need more: a GPTQ Hessian for a $d$-dimensional input is rank-deficient until it has seen at least $d$ token vectors, which matters for MoE experts that see few tokens ([Chapter 33](./33_moe_ssm_multimodal.md)).

### Domain match

Calibrating on data unlike deployment data is the most common silent failure in PTQ. Activation ranges shift with domain: code, math and multilingual text activate different channels from English prose. Williams and Aletras measured large swings in quantized and pruned LLM accuracy across calibration sources, with in-domain calibration helping most for the tasks that matched it ([arXiv:2311.09755](https://arxiv.org/abs/2311.09755)). For vision, calibrate on the deployment camera's images, not on ImageNet, if they differ in exposure, resolution or content.

### Sequence length and position

LLM activations depend on position. The first token(s) of a sequence often carry **massive activations** — attention-sink values hundreds of times larger than the rest ([Sun et al., 2024](https://arxiv.org/abs/2402.17762)). Calibrating on very short sequences over-weights those positions; calibrating on sequences shorter than deployment misses long-context behaviour. Match the deployment length distribution, and decide explicitly whether the BOS token's activations should set the range (they usually should not set *static* per-tensor ranges; dynamic per-token scales handle them automatically).

### Instruction formatting for instruct models

An instruction-tuned model sees chat templates, system prompts and special tokens at deployment. Calibrating it on raw web text calibrates the wrong activation distribution. Use samples rendered through the model's own chat template (e.g. `tokenizer.apply_chat_template`), ideally including the model's own responses.

### Data that is too clean

Curated calibration sets (Wikipedia, textbook prose) under-represent the noisy, rare inputs that set real activation extremes: unusual Unicode, long numbers, code, tables. Static ranges fitted to clean data clip on messy production inputs. Include a slice of realistic, ugly data.

### Detecting a bad calibration set

<div class="callout practice"><span class="ct">Diagnostics</span><ul><li><b>Clip rate on held-out data.</b> For each tensor, the fraction of held-out values beyond the calibrated range. A tensor clipping 1% of production values when it clipped 0.01% of calibration values has been under-calibrated for that domain.</li><li><b>Split-half stability.</b> Calibrate twice on disjoint halves; tensors whose scales differ by more than ~10% need more data or a more robust estimator.</li><li><b>Per-domain KL.</b> Measure the quantized model's KL to the float model separately on each deployment domain ([Chapter 48](./48_evaluating_quantized_models.md)). A domain whose KL is far above the others was missing from calibration.</li></ul></div>

## Calibration in the toolkits

```python
# no-run
# PyTorch observers (PT2E / FX): choose one per tensor in the quantization spec
from torch.ao.quantization.observer import (MinMaxObserver, MovingAverageMinMaxObserver,
                                            HistogramObserver, PerChannelMinMaxObserver)
act_obs = HistogramObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine)  # L2 search, 2048 bins
w_obs = PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric)

# NVIDIA ModelOpt: calibration is a forward loop over your data
import modelopt.torch.quantization as mtq
def forward_loop(model):
    for batch in calib_loader: model(batch)
model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

# llm-compressor: dataset, sample count and sequence length are explicit arguments
from llmcompressor import oneshot
oneshot(model=model, dataset="open_platypus", recipe=recipe,
        max_seq_length=2048, num_calibration_samples=512)
```

| Toolchain | Calibrators offered | Default | Choose this when |
|---|---|---|---|
| **TensorRT** | Entropy (v2), MinMax, Percentile (legacy) | Entropy for CNNs; MinMax recommended for NLP | Implicit INT8 builds |
| **ONNX Runtime** | MinMax, Entropy, Percentile, Distribution | MinMax | `quantize_static` |
| **PyTorch** | MinMax, MovingAverage, Histogram (L2), per-channel variants | HistogramObserver for activations in most configs | PT2E / FX flows |
| **AIMET** | `tf` (min–max), `tf_enhanced` (SQNR histogram), percentile | tf_enhanced | Qualcomm targets |
| **ModelOpt** | max, histogram/percentile, MSE, AWQ/SmoothQuant variants | max (amax) | NVIDIA LLM/vision |

<div class="callout pitfall"><span class="ct">Calibration pitfalls</span><ul><li><b>Calibrating in train mode.</b> Dropout and BatchNorm in training mode change activation statistics; always calibrate with <code>model.eval()</code>.</li><li><b>Calibrating before folding.</b> Ranges measured on pre-fold activations are wrong for the folded model when the fold changes intermediate tensors.</li><li><b>Padding tokens.</b> Padded positions in batched LLM calibration contribute meaningless activations; mask them or calibrate unpadded.</li></ul></div>

<div class="rung" data-r="5" data-t="Calibration for the models of 2026"></div>

## Open frontiers in calibration

- **Self-generated calibration data.** When the training distribution is unavailable or private, models can generate their own calibration text (LLM-QAT's data-free approach, [Chapter 13](./13_quantization_aware_distillation.md)). For reasoning models, calibrating on long self-generated chains of thought better matches deployment than any web corpus.
- **Calibration that matters less.** Block-scaled formats (NVFP4, MXFP4) and dynamic per-token activation scales compute ranges at run time, so only weights and a few static tensors depend on calibration data. Rotations make distributions closer to Gaussian, where every calibrator agrees. The trend is to engineer away the sensitivity rather than calibrate harder.
- **Routing-aware calibration for MoE.** With hundreds of experts and skewed routing, uniform text leaves rare experts nearly uncalibrated; sampling to cover experts is an active area ([Chapter 33](./33_moe_ssm_multimodal.md)).

<div class="callout frontier"><span class="ct">Open question</span>There is no principled way yet to choose a calibration set for a general-purpose model that will be used on unknown domains. Robust estimators handle outliers within a domain; nothing handles a domain the calibration set never saw, except computing ranges dynamically.</div>

<div class="rung-end"></div>

## Key Takeaways

- Every calibrator draws one line on a histogram; they differ in what the line protects: extremes (min–max), all but a tail fraction (percentile), squared error (MSE), shape (KL), an assumed prior (ACIQ), or the next layer's output.
- At 8 bits on well-behaved tensors calibrators agree within ~1 dB; at 4 bits or with outliers they differ by 5–13 dB, and min–max is worst at low bits.
- KL calibration protects the distribution's shape and can clip load-bearing outliers hard; TensorRT recommends min–max for NLP for this reason.
- Min–max range grows with calibration-set size on unbounded data; a $p$-percentile needs many more than $1/(1-p)$ samples (sd ≈ $24/\sqrt{n}$ at p99.99 for Gaussian).
- The calibration set matters as much as the calibrator: match domain, sequence length and chat template, include messy data, and check held-out clip rates and per-domain KL.

## Check yourself

<details class="check"><summary>Why does TensorRT's KL calibrator fold the clipped tail into P but not into Q?</summary><p>So that clipping is penalized: a low threshold makes P's last bin large while Q's corresponding bins are not, raising the divergence. Without the fold, KL would always prefer the smallest threshold.</p></details>

<details class="check"><summary>You double your calibration set and the min–max ranges grow by 5%. Is that a problem?</summary><p>It means the tails are unbounded and the min–max estimate has not converged — and will keep growing. Switch to a percentile or MSE estimator, or to dynamic scales.</p></details>

<details class="check"><summary>An instruct model quantized with static FP8 activation scales calibrated on Wikipedia loses accuracy only on chat-formatted inputs. What changed?</summary><p>The chat template, special tokens and assistant-style text activate different ranges than encyclopedia prose. Recalibrate on chat-formatted samples rendered through the model's own template.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| 8-bit Inference with TensorRT | Migacz (NVIDIA), GTC 2017 | [slides](https://on-demand.gputechconf.com/gtc/2017/presentation/s7310-8-bit-inference-with-tensorrt.pdf) | The entropy calibration algorithm |
| NVIDIA TensorRT Developer Guide: INT8 calibration | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) | Calibrator types; MinMax recommended for NLP |
| Post-training 4-bit quantization of convolution networks (ACIQ) | Banner, Nahshan, Soudry, 2019 | [arXiv:1810.05723](https://arxiv.org/abs/1810.05723) | Analytical optimal clipping |
| Integer Quantization for Deep Learning Inference | Wu et al. (NVIDIA), 2020 | [arXiv:2004.09602](https://arxiv.org/abs/2004.09602) | Empirical comparison of max, entropy, percentile, MSE calibration |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | Range-setting methods, MSE-based setting |
| On the Impact of Calibration Data in Post-training Quantization and Pruning | Williams & Aletras, 2024 | [arXiv:2311.09755](https://arxiv.org/abs/2311.09755) | Calibration source changes quantized LLM accuracy |
| Massive Activations in Large Language Models | Sun et al., 2024 | [arXiv:2402.17762](https://arxiv.org/abs/2402.17762) | Position-dependent massive activations |
| GPTQ | Frantar et al., 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | 128 × 2048-token C4 calibration standard |
| PyTorch observers | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/quantization.html) | MinMax, MovingAverage, Histogram observers |
| AIMET quantization schemes | Qualcomm | [quic.github.io/aimet-pages](https://quic.github.io/aimet-pages/index.html) | tf, tf_enhanced, percentile |
| TensorRT Model Optimizer | NVIDIA | [nvidia.github.io/Model-Optimizer](https://nvidia.github.io/Model-Optimizer/) | `mtq.quantize` with a forward loop |
| llm-compressor `oneshot` | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/projects/llm-compressor/en/stable/guides/entrypoints/oneshot/) | Calibration arguments |
