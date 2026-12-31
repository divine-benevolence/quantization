---
title: "Chapter 30 — 2-Bit and Below"
description: "Where uniform quantization stops working and codebooks take over: the rate–distortion ceiling, QuIP#'s Hadamard incoherence and E8 lattice codebook, AQLM's additive codebooks, PB-LLM's partial binarization, BitNet and BitNet b1.58 with absmean ternary weights and why they are trained from scratch, an honest reading of the scaling claims, OneBit, GGUF's TQ1_0/TQ2_0, and detecting collapse with KL-divergence rather than perplexity — all measured from scratch."
related:
  - { id: mo-bits, why: "Bit-width choices in the model-optimization guide." }
  - { id: mo-qat, why: "Training-time quantization, which sub-2-bit models need." }
  - { id: weight-analysis, why: "Weight distributions and what codebooks exploit." }
---

[← Back to Table of Contents](./README.md)

# Chapter 30 — 2-Bit and Below

> *"At four bits you quantize numbers. At two bits you quantize patterns."*

<div class="rung" data-r="0" data-t="Describing with very few words"></div>

## Twenty questions with two words

You're describing a friend's drawing over the phone, and you can only use two words per square of the drawing: "dark" or "light". That's terrible: a face, a tree and a cat all become blotches.

Now change the game. You and your friend agree, in advance, on a **picture dictionary** of 256 little patterns — "eye", "leaf edge", "whisker", "sky". For each small patch of the drawing you just say the number of the closest pattern. You're still saying very little per patch, but each word now carries a whole shape, and the drawing comes through.

That is the jump below 3 bits. Rounding each number on its own (scalar quantization) runs out of words. Grouping numbers into small vectors and picking the closest entry from a learned **codebook** — vector quantization — says much more with the same number of bits. And if you're allowed to retrain the artist so their drawings use only three shades to begin with (ternary networks), even fewer words are enough — but you have to teach them that way from the start.

<div class="rung" data-r="1" data-t="Three ways below 3 bits"></div>

## The options

<div class="cards">
<div class="card c1"><span class="k">post-training, codebooks</span><h4>QuIP#, AQLM, QTIP</h4><p>Quantize groups of 8 weights jointly against a codebook, after making the weights Gaussian-like. The best post-training 2-bit results.</p></div>
<div class="card c4"><span class="k">post-training, mixed</span><h4>PB-LLM, IQ1/IQ2 GGUF types</h4><p>Binarize or ternarize most weights, keep a few salient ones in higher precision, or use importance-weighted small codebooks.</p></div>
<div class="card c5"><span class="k">trained from scratch</span><h4>BitNet b1.58, OneBit</h4><p>Ternary or binary weights learned during (pre)training. Very efficient, but a training run, not a conversion.</p></div>
</div>

<div class="lab" data-lab="vq"><noscript>Interactive: k-means codewords vs a scalar grid at the same bits per weight in two dimensions, with Voronoi cells.</noscript></div>

<div class="rung" data-r="2" data-t="Why scalar grids fail, and what replaces them"></div>

## Where uniform quantization stops working

At $b$ bits a uniform scalar grid has $2^b$ levels per weight. Each bit removed costs about 6 dB of SQNR, but at the low end it costs more: with 4 levels (2 bits) the grid cannot both cover the tails and resolve the bulk, the scale overhead (0.25–0.5 bits per weight for groups of 64–128) becomes a large fraction of the budget, and outliers in a group take two of the four levels. Measured on real LLMs, 3-bit round-to-nearest with groups is usable after GPTQ; 2-bit RTN collapses. Information theory says how much room there is: for a Gaussian source the best achievable distortion at $R$ bits per sample is $D(R) = \sigma^2 2^{-2R}$ — 6.02 dB per bit, **12.04 dB at 2 bits** — and scalar quantizers fall short of it by about 1.5–4 dB at low rates, while vector quantizers in higher dimensions close most of that gap ([Chapter 16](./16_nonuniform_and_codebook.md)).

## QuIP#: incoherence plus a lattice codebook

QuIP# (Tseng et al., 2024) combines three things:

1. **Incoherence processing.** Randomized Hadamard transforms on both sides of each weight matrix ([Chapter 27](./27_rotation_methods.md)) make the weights approximately i.i.d. Gaussian, with no outliers.
2. **The E8P codebook.** Groups of 8 weights are quantized to points of the **E8 lattice** — the densest packing of spheres in 8 dimensions — using a compressed 2-bit-per-weight codebook built from 256 entries plus sign flips, so decoding is a table lookup that fits in fast on-chip memory.
3. **Hessian-aware rounding and fine-tuning.** The vectors are chosen with a GPTQ-style Hessian-weighted procedure (BlockLDLQ), and the model is then fine-tuned to recover the rest.

Incoherence is what makes a **fixed** lattice codebook work: the lattice is designed for Gaussian-like inputs, and Hadamard processing makes every layer's weights look like that.

<details class="walk" id="walk-quip" data-walk="llmq/quip"><summary>QuIP# and QTIP: mix the weights, then round them in groups</summary></details>

## AQLM: additive codebooks

AQLM (Egiazarian et al., 2024) represents each group of $d = 8$ weights as the **sum of $M$ codewords**, one from each of $M$ learned codebooks with $2^B$ entries: $w \approx c^{(1)}_{i_1} + \dots + c^{(M)}_{i_M}$. With one codebook of $2^{16}$ entries (or two of $2^8$), that is 16 bits per 8 weights — 2 bits per weight. The codes are chosen by beam search to minimize the layer's output error on calibration data, the codebooks are updated by gradient descent, and a final end-to-end fine-tuning pass adjusts codebooks and normalization layers. Learned codebooks adapt to whatever distribution the weights have, so AQLM does not need incoherence processing. Decoding needs codebook lookups and additions per weight group; kernels keep the codebooks in shared memory or cache.

<details class="walk" id="walk-aqlm" data-walk="llmq/aqlm"><summary>AQLM: a group of weights as a sum of code words</summary></details>

## PB-LLM: partial binarization

PB-LLM (Shang et al., 2023) binarizes most weights — sign times a per-row scale — and keeps a small fraction of **salient** weights (by magnitude or Hessian) in 8 bits, with GPTQ-style compensation of the binarization error. It shows that pure binarization of a pretrained model fails and that a few percent of salient weights carry much of the function. The catch is storage: the salient-weight mask costs about one bit per weight unless it is structured, so the effective bit-width is well above 1.

<details class="walk" id="walk-bnn" data-walk="qat/bnn"><summary>Binary networks: a dot product with XNOR and a bit count</summary></details>

## BitNet and BitNet b1.58: ternary weights trained from scratch

**BitNet** (Wang et al., 2023) replaces linear layers with `BitLinear`: 1-bit weights (sign, with a scale) and 8-bit activations, trained from scratch with straight-through gradients on latent full-precision weights. **BitNet b1.58** (Ma et al., 2024) uses **ternary** weights $\{-1, 0, +1\}$ — $\log_2 3 \approx 1.58$ bits — with **absmean** quantization:

$$\widetilde W = \operatorname{RoundClip}\Big(\frac{W}{\gamma + \epsilon},\, -1,\, 1\Big), \qquad \gamma = \frac{1}{nm}\sum_{ij} |W_{ij}|,$$

and per-token absmax 8-bit activations. The zero is what makes ternary better than binary: weights near zero become exactly zero (sparsity, and no forced ±1 noise), and matrix multiplication becomes additions and subtractions only.

**Why it must be trained from scratch.** Ternarizing a pretrained FP16 model throws away most of each weight's information (rung 3: 3.8 dB). The network has to *learn* weights that work as ternary values — the latent weights train under the quantizer from the first step, and the model's representations form around ternary arithmetic.

<details class="walk" id="walk-bitnet" data-walk="qat/bitnet"><summary>BitNet b1.58: weights of −1, 0 and +1</summary></details>

### An honest reading of the scaling claims

The b1.58 paper reported matching full-precision LLaMA-architecture baselines in perplexity and zero-shot accuracy from about 3B parameters, with large savings in memory, latency and energy, and argued the gap closes with scale. Read carefully:

- The comparisons were against **baselines the authors trained themselves** on the same data and token budget, up to a few billion parameters — not against strong public models trained far longer.
- Microsoft later released **BitNet b1.58 2B4T**, a 2B-parameter ternary model trained on 4 trillion tokens, reported as competitive with full-precision open models of similar size. That is the largest public evidence; parity at tens of billions of parameters has not been shown publicly.
- The efficiency gains are real but need **dedicated kernels** (bitnet.cpp, GGUF's TQ types); on GPUs built for FP8/FP4 tensor cores, ternary weights do not automatically run faster.
- Producing a BitNet model costs a **full pretraining run**. It is an architecture decision, not a quantization method you can apply to an existing checkpoint.

## OneBit

OneBit (Xu et al., 2024) targets 1-bit weights for *existing* models. Each weight matrix becomes a sign matrix with two full-precision vectors: $W \approx \operatorname{diag}(a)\, \operatorname{sign}(W)\, \operatorname{diag}(b)$, initialized by a sign–value-independent decomposition (SVID) of the original weights and then trained by knowledge distillation from the FP16 model. The value vectors add a little over one bit per weight in total. It recovers much more than post-training binarization, at the cost of a distillation run.

## GGUF's ternary and 1-bit types

llama.cpp ships **TQ1_0** (1.6875 bits per weight: five ternary digits packed into each byte, 3⁵ = 243 ≤ 256, plus a scale per 256 weights) and **TQ2_0** (2.0625 bits: 2 bits per ternary digit, faster to unpack) for BitNet-style models, and the importance-matrix-based **IQ1_S/IQ1_M** and **IQ2_XXS/IQ2_XS/IQ2_S** codebook types for post-training quantization of ordinary models near 1.5–2.5 bits ([Chapter 36](./36_gguf_part2.md)).

<div class="lab" data-lab="ternary"><noscript>Interactive: BitNet absmean vs TWN threshold ternarization — sparsity, scale and SQNR.</noscript></div>

## Where quality actually collapses

| Bits per weight | What works post-training | What needs training | Typical state | Choose this when |
|---|---|---|---|---|
| ~4 | RTN g128, GPTQ, AWQ | — | small loss | Default deployment |
| ~3 | GPTQ/AWQ with g32–64; IQ3 | — | noticeable loss on small models | Memory-constrained, evaluated carefully |
| ~2 | codebooks (QuIP#, AQLM, QTIP, IQ2) + fine-tuning | — | clear loss; best methods usable on large models | Very large models on small hardware |
| ~1.58 | — | BitNet b1.58 from scratch | competitive at its trained scale | New models designed for efficiency |
| ~1 | — | BitNet, OneBit (distillation) | large loss without training | Research |

### Detecting collapse

Perplexity is a poor detector of low-bit damage. It averages log-probability of the **reference** token, so small shifts elsewhere in the distribution barely register, and noise can even lower it. **KL-divergence** between the full-precision and quantized models' next-token distributions measures every shift, and **top-1 flip rate** counts how often the most likely token changes ([Chapter 48](./48_evaluating_quantized_models.md)). Rung 3 shows perplexity moving by 0.1% while flips and KL have already begun to climb.

<div class="rung" data-r="3" data-t="Scalar, vector, binary and ternary, measured"></div>

## The experiment

The code quantizes a 512 × 1024 layer of heavy-tailed weights with uniform RTN at 4, 3 and 2 bits; 2-bit RTN after Hadamard incoherence; 2-bit additive vector quantization (two 256-entry codebooks over 8-dimensional vectors) with and without incoherence; PB-LLM-style partial binarization; plain binarization; and post-training absmean ternarization. It then adds increasing noise to a synthetic language-model head and compares perplexity, KL-divergence and top-1 flips.

<details class="code-fold" markdown="1">
<summary>2-bit codebooks, binary, ternary, and how to detect collapse (60 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
K, N = 1024, 512
W = rng.standard_t(4, (N, K)) * 0.02                           # heavy-tailed, as trained LLM weights are
X = rng.standard_normal((512, K)); Y = X @ W.T
def fwht(x):                                                   # orthonormal fast Walsh-Hadamard along the last axis
    x = x.copy(); h, n = 1, x.shape[-1]
    while h < n:
        x = x.reshape(*x.shape[:-1], -1, 2, h); a, b = x[..., 0, :].copy(), x[..., 1, :].copy()
        x[..., 0, :], x[..., 1, :] = a + b, a - b; x = x.reshape(*x.shape[:-3], n); h *= 2
    return x / np.sqrt(n)
sg = rng.choice([-1.0, 1.0], K); inc = lambda M: fwht(M * sg); dec = lambda M: fwht(M) * sg   # incoherence and its inverse

def rtn(W, b, g=64):                                            # asymmetric uniform, groups of g
    Wg = W.reshape(-1, g); lo, hi = Wg.min(1, keepdims=True), Wg.max(1, keepdims=True); s = (hi - lo) / (2 ** b - 1)
    return (np.clip(np.round((Wg - lo) / s), 0, 2 ** b - 1) * s + lo).reshape(W.shape)
def kmeans(V, k, iters=15):
    C = V[rng.choice(len(V), k, replace=False)].copy()
    for _ in range(iters):
        a = ((V ** 2).sum(1)[:, None] - 2 * V @ C.T + (C ** 2).sum(1)).argmin(1)
        for j in range(k):
            if (a == j).any(): C[j] = V[a == j].mean(0)
    return C, a
def rvq(W, d=8, M=2, k=256):                                    # additive (residual) VQ: M codebooks of k entries, d-dim vectors
    V = W.reshape(-1, d); R = V.copy(); out = np.zeros_like(V)
    for _ in range(M): C, a = kmeans(R, k); out += C[a]; R = V - out
    return out.reshape(W.shape)

print(f"{'scheme':46s}{'bits/w':>7s}{'weight SQNR':>12s}{'output SQNR':>12s}")
def show(name, Wq, bits): print(f"{name:46s}{bits:7.2f}{sqnr(W, Wq):10.2f} dB{sqnr(Y, X @ Wq.T):10.2f} dB")
for b in (4, 3, 2):
    show(f"uniform INT{b} g64 (RTN)", rtn(W, b), b + 32 / 64)
show("uniform INT2 g64 after Hadamard incoherence", dec(rtn(inc(W), 2)), 2.5)
s = 0.02 * np.sqrt(2)                                          # scale for unit-variance 8-D vectors
show("VQ 2 x 256 codebooks, 8-dim (AQLM-style)", rvq(W / s) * s, 2 + 2 * 256 * 8 * 16 / W.size)
show("  ... after Hadamard incoherence (QuIP#-style)", dec(rvq(inc(W) / s) * s), 2 + 2 * 256 * 8 * 16 / W.size)
print(f"{'Gaussian rate-distortion limit, 2 bits':46s}{2.0:7.2f}{6.02 * 2:10.2f} dB   (the ceiling for Gaussian-like, incoherent weights)")

# PB-LLM: keep the most salient 10% of weights in INT8, binarize the rest with a per-row scale
mask = np.abs(W) >= np.quantile(np.abs(W), 0.9, axis=1, keepdims=True)
alpha = np.abs(np.where(mask, 0, W)).sum(1, keepdims=True) / (~mask).sum(1, keepdims=True)
Wpb = np.where(mask, rtn(W, 8, K), np.sign(W) * alpha)
show("PB-LLM: 10% INT8 + 90% binary", Wpb, 0.9 * 1 + 0.1 * 8 + 1)
show("binary only (sign x per-row mean|w|)", np.sign(W) * np.abs(W).mean(1, keepdims=True), 1)
# BitNet b1.58 absmean ternarization applied post-training to a model that was not trained for it
gamma = np.abs(W).mean(); Wt = np.clip(np.round(W / (gamma + 1e-8)), -1, 1) * gamma
show(f"ternary absmean, post-training ({(Wt == 0).mean():.0%} zeros)", Wt, np.log2(3))

# Detecting collapse: perplexity vs KL-divergence vs top-1 flips on a synthetic LM head as noise grows
V, P = 8000, 4000
logits = rng.standard_normal((P, V)) * 2.5; logits[np.arange(P), rng.integers(0, V, P)] += 14
def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
p = softmax(logits); tok = np.array([rng.choice(V, p=row) for row in p[:1000]])   # tokens sampled from the model
for sigma in (0.05, 0.2, 0.5, 1.0):
    q = softmax(logits + sigma * rng.standard_normal(logits.shape))
    ppl = lambda d: np.exp(-np.log(d[np.arange(1000), tok]).mean())
    kl = (p * (np.log(p) - np.log(q))).sum(1).mean()
    print(f"logit noise {sigma:4.2f}: perplexity {ppl(p):7.2f} -> {ppl(q):7.2f} ({ppl(q) / ppl(p) - 1:+6.1%}) | "
          f"KL {kl:.4f} nats | top-1 flips {(p.argmax(1) != q.argmax(1)).mean():5.1%}")
```

```text
scheme                                         bits/w weight SQNR output SQNR
uniform INT4 g64 (RTN)                           4.50     18.43 dB     18.44 dB
uniform INT3 g64 (RTN)                           3.50     11.94 dB     11.96 dB
uniform INT2 g64 (RTN)                           2.50      4.60 dB      4.59 dB
uniform INT2 g64 after Hadamard incoherence      2.50      7.01 dB      7.03 dB
VQ 2 x 256 codebooks, 8-dim (AQLM-style)         2.12      9.98 dB     10.01 dB
  ... after Hadamard incoherence (QuIP#-style)   2.12      9.96 dB      9.97 dB
Gaussian rate-distortion limit, 2 bits           2.00     12.04 dB   (the ceiling for Gaussian-like, incoherent weights)
PB-LLM: 10% INT8 + 90% binary                    2.70      8.92 dB      8.93 dB
binary only (sign x per-row mean|w|)             1.00      2.94 dB      2.96 dB
ternary absmean, post-training (36% zeros)       1.58      3.78 dB      3.80 dB
logit noise 0.05: perplexity    7.42 ->    7.43 ( +0.1%) | KL 0.0005 nats | top-1 flips  0.4%
logit noise 0.20: perplexity    7.42 ->    7.49 ( +1.0%) | KL 0.0076 nats | top-1 flips  1.3%
logit noise 0.50: perplexity    7.42 ->    7.71 ( +4.0%) | KL 0.0479 nats | top-1 flips  3.2%
logit noise 1.00: perplexity    7.42 ->    9.23 (+24.4%) | KL 0.2081 nats | top-1 flips  8.3%
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Uniform RTN falls from 18.4 dB at 4 bits to 11.9 dB at 3 and 4.6 dB at 2 (at 2.5 bits per weight including scales). Hadamard incoherence lifts 2-bit RTN to 7.0 dB; two 256-entry codebooks over 8-dimensional vectors reach 10.0 dB at 2.12 bits — within 2 dB of the 12.04 dB Gaussian limit and 5.4 dB above uniform 2-bit at fewer bits. PB-LLM-style partial binarization reaches 8.9 dB but costs 2.7 bits once the mask is counted; plain binarization gives 2.9 dB and post-training absmean ternarization 3.8 dB (36% zeros) — useless without training. On the LM head, perplexity moves by +0.1% and +1.0% at the two smallest noise levels while top-1 flips go from 0.4% to 1.3% and KL grows 15×.</div>

Learned codebooks and incoherence are two routes to the same goal: making the quantizer fit the weight distribution. A k-means codebook learns the heavy-tailed distribution directly, so incoherence changes nothing for it here; a fixed lattice codebook like QuIP#'s E8P cannot learn, so incoherence must make the weights Gaussian first. Both land within about 2 dB of the rate–distortion limit at 2 bits, where scalar grids are 5–7 dB away.

### Why vectors beat scalars at the same rate

A scalar quantizer's cells are intervals; tiling 8-dimensional space with them produces hypercubes. Vector quantizers can use cells closer to spheres (the E8 lattice's Voronoi cells are far rounder than cubes), which have less mean squared distance to their centre for the same volume — the **space-filling gain**, about 0.65 dB for E8 against at most 1.53 dB in infinite dimensions. They can also place cells only where the probability mass is (the **shape gain**), which matters even more for Gaussian-like weights at low rates. Together these close most of the scalar-to-bound gap ([Chapter 16](./16_nonuniform_and_codebook.md)).

<div class="rung" data-r="4" data-t="Running sub-3-bit models"></div>

## In practice

```python
# no-run — load and run published 2-bit checkpoints through transformers
from transformers import AutoModelForCausalLM
aqlm = AutoModelForCausalLM.from_pretrained("ISTA-DASLab/Meta-Llama-3-8B-AQLM-PV-2Bit-1x16", device_map="cuda")
```

```bash
# no-run — llama.cpp: an importance matrix, then a 2-bit I-quant; and a BitNet-style ternary model
./llama-imatrix -m model-f16.gguf -f calibration.txt -o imatrix.dat
./llama-quantize --imatrix imatrix.dat model-f16.gguf model-IQ2_XS.gguf IQ2_XS
./llama-quantize bitnet-f16.gguf bitnet-TQ1_0.gguf TQ1_0
```

## A sub-3-bit checklist

1. **Prefer a larger model at lower bits only after measuring.** A 70B model at 2 bits can beat an 8B model at 4 bits on some tasks and lose on others; compare at equal memory with KL-divergence and task benchmarks.
2. **Use codebook methods, not uniform grids**, below 3 bits post-training — and budget for their fine-tuning step.
3. **Check kernel support.** AQLM, QuIP#/QTIP, IQ-types and TQ-types each need specific kernels; throughput varies widely.
4. **Evaluate with KL-divergence and flip rates**, on long-form generation as well as short benchmarks.

<div class="callout pitfall"><span class="ct">Low-bit pitfalls</span><ul><li><b>Counting only payload bits.</b> Masks, scales and codebooks add up; PB-LLM's "1-bit" weights cost 2.7 bits here.</li><li><b>Ternarizing a pretrained model.</b> BitNet's quality comes from training under the quantizer; post-hoc absmean destroys a normal model.</li><li><b>Trusting perplexity.</b> It moves least exactly where low-bit damage starts.</li><li><b>Benchmarking speed without the right kernel.</b> A 2-bit model unpacked to FP16 at load time saves disk, not memory or time.</li></ul></div>

<div class="rung" data-r="5" data-t="Where the bottom is"></div>

## Open directions

- **Trellis and lattice codes.** QTIP (Tseng et al., 2024) replaces vector codebooks with trellis-coded quantization, decoding high-dimensional codes with tiny lookup tables, and pushes post-training 2-bit quality further.
- **Native low-bit pretraining.** BitNet-style ternary models and FP4/NVFP4 pretraining ([Chapter 29](./29_fp8_and_fp4.md)) attack the problem from the training side; whether ternary models stay competitive at tens of billions of parameters is the key open question.
- **Hardware for ternary.** Addition-only matrix multiplication is attractive for custom accelerators and CPUs; GPU tensor cores are not built for it.

<div class="callout frontier"><span class="ct">Open question</span>Is there a floor below which post-training quantization cannot go for a given model, independent of method? Rate–distortion theory bounds the weight error, but the model's tolerance to that error is what matters, and it depends on size and training. Scaling laws for quantized models suggest larger models tolerate fewer bits per weight, but where the "bits × parameters" optimum sits for a fixed memory budget is still contested.</div>

<div class="rung-end"></div>

## Key Takeaways

- Uniform scalar grids collapse around 2 bits: too few levels, too much scale overhead, outliers taking levels.
- Vector codebooks — QuIP#'s E8 lattice after Hadamard incoherence, AQLM's additive learned codebooks — reach within ~2 dB of the rate–distortion limit at 2 bits.
- PB-LLM shows a few salient weights carry much of the function, but mask overhead raises its real bit-width.
- BitNet b1.58 ternary models (absmean, 1.58 bits) must be trained from scratch; their efficiency is real, their parity with full precision is shown at a few billion parameters.
- GGUF's TQ1_0/TQ2_0 store ternary models; IQ1/IQ2 types are codebook PTQ for ordinary models.
- Detect low-bit collapse with KL-divergence and flip rates, not perplexity.

## Check yourself

<details class="check"><summary>Why does QuIP# need incoherence processing but AQLM does not?</summary><p>QuIP#'s E8P codebook is a fixed lattice designed for Gaussian-like inputs, so the weights must first be made Gaussian and outlier-free by Hadamard transforms. AQLM learns its codebooks from the weights, so they adapt to the actual distribution.</p></details>

<details class="check"><summary>Why does a ternary model compute matrix products with additions only?</summary><p>Every weight is −1, 0 or +1 (times one shared scale), so each product is the input, its negation or nothing; the dot product is a sum of selected inputs minus another sum, then one multiplication by the scale.</p></details>

<details class="check"><summary>Perplexity rises by 0.1% after quantization. Is the model essentially unchanged?</summary><p>Not necessarily. Perplexity only scores the reference token; KL-divergence and top-1 flips can already show measurable changes in the distribution, and those compound in long generations.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks | Tseng et al., 2024 | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) | Incoherence, E8P lattice codebook, BlockLDLQ |
| Extreme Compression of Large Language Models via Additive Quantization (AQLM) | Egiazarian et al., 2024 | [arXiv:2401.06118](https://arxiv.org/abs/2401.06118) | Additive codebooks, beam search, fine-tuning |
| QTIP: Quantization with Trellises and Incoherence Processing | Tseng et al., 2024 | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) | Trellis-coded quantization |
| PB-LLM: Partially Binarized Large Language Models | Shang et al., 2023 | [arXiv:2310.00034](https://arxiv.org/abs/2310.00034) | Salient weights kept, the rest binarized |
| BitNet: Scaling 1-bit Transformers for Large Language Models | Wang et al., 2023 | [arXiv:2310.11453](https://arxiv.org/abs/2310.11453) | BitLinear, 1-bit training from scratch |
| The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | Ma et al., 2024 | [arXiv:2402.17764](https://arxiv.org/abs/2402.17764) | Ternary weights, absmean quantization, scaling claims |
| BitNet b1.58 2B4T Technical Report | Microsoft, 2025 | [arXiv:2504.12285](https://arxiv.org/abs/2504.12285) | A 2B ternary model trained on 4T tokens |
| OneBit: Towards Extremely Low-bit Large Language Models | Xu et al., 2024 | [arXiv:2402.11295](https://arxiv.org/abs/2402.11295) | Sign matrix with value vectors, SVID, distillation |
| llama.cpp | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | TQ1_0, TQ2_0 and IQ types |
