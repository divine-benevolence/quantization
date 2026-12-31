---
title: "Chapter 18 — CNN PTQ Recipes"
description: "The canonical CNN configuration — per-channel symmetric INT8 weights, per-tensor asymmetric INT8 activations — and the integer algebra that makes it the default everywhere; how TFLite, TensorRT, ONNX Runtime, Qualcomm QNN and Ethos-U each bend it; calibration set size, composition and preprocessing; what accuracy to expect by architecture family; and the escalation ladder, measured rung by rung on a from-scratch network."
related:
  - { id: mo-ptq, why: "The PTQ chapter of the model-optimization guide, with CLE, bias correction and AdaRound." }
  - { id: mo-calib, why: "Calibration estimators and their costs." }
  - { id: mo-tools, why: "The toolchains named here, side by side." }
---

[← Back to Table of Contents](./README.md)

# Chapter 18 — CNN PTQ Recipes

> *"Per-channel symmetric weights, per-tensor asymmetric activations. Start here; earn every deviation."*

<div class="rung" data-r="0" data-t="Follow the recipe, then fix one thing at a time"></div>

## Grandma's cookie recipe

You are baking cookies for the school sale, and Grandma has a recipe card that has worked thousands of times. The smart thing is to **follow the card exactly** the first time. Most batches come out fine.

Sometimes they don't — the oven runs hot, the flour is different. Then you don't throw the card away and invent a new recipe. You change **one thing**, the cheapest thing first: a few minutes less in the oven. Taste. Still wrong? Change the next thing: a little less sugar. Taste again. Only if nothing simple works do you do the expensive thing and bake a whole new test batch from scratch.

Quantizing an image network after training works the same way. There is a **recipe card** that works for most networks — and there is a **ladder of fixes**, cheapest first, that you climb one rung at a time, measuring after each step and stopping as soon as the result is good enough. Re-training the network (QAT, the next chapter) is the brand-new test batch: it works, but it costs the most.

<div class="rung" data-r="1" data-t="The recipe card and the ladder"></div>

## The recipe card

<div class="cards">
<div class="card c1"><span class="k">weights</span><h4>INT8, symmetric, per output channel</h4><p>One scale per output channel, zero-point 0, codes in [−127, 127]. BatchNorm is folded in first.</p></div>
<div class="card c2"><span class="k">activations</span><h4>INT8, asymmetric, per tensor</h4><p>One scale and one zero-point per tensor, fixed at calibration time (static). Post-ReLU tensors use all 256 codes.</p></div>
<div class="card c4"><span class="k">bias &amp; accumulators</span><h4>INT32 at scale s<sub>x</sub>·s<sub>w</sub></h4><p>Bias is pre-quantized to the accumulator's scale; every multiply-accumulate is exact in 32 bits.</p></div>
<div class="card c5"><span class="k">calibration</span><h4>A few hundred real images</h4><p>Preprocessed exactly as in deployment. Min–max or MSE thresholds; percentile for long tails.</p></div>
<div class="card c6"><span class="k">edges</span><h4>Mind the first and last layer</h4><p>Quantize them, measure them, and keep them at higher precision if they are the worst layers.</p></div>
</div>

This configuration is not one vendor's preference. TFLite's quantization specification, ONNX Runtime's QDQ defaults, PyTorch's XNNPACK quantizer, NVIDIA's ModelOpt INT8 config and Qualcomm's tools all land on it or on a small variation of it, for reasons that come from the integer arithmetic (rung 2).

## The ladder

<div class="stack">
<div class="c1"><b>1 · Better calibrator</b><span>minutes · no training</span></div>
<div class="c2"><b>2 · Per-channel weights</b><span>free if the target supports it</span></div>
<div class="c3"><b>3 · CLE + bias correction</b><span>seconds · no labels</span></div>
<div class="c4"><b>4 · AdaRound / BRECQ</b><span>minutes–hours · unlabeled data</span></div>
<div class="c5"><b>5 · Partial float fallback</b><span>costs latency on the fallback layers</span></div>
<div class="c6"><b>6 · QAT</b><span>hours–days · labeled data and a training pipeline</span></div>
</div>

Each rung fixes a different cause. A better calibrator fixes **badly chosen activation ranges**. Per-channel weights fix **uneven weight ranges across channels**. CLE fixes the same thing on targets that only allow per-tensor weights, and bias correction removes the **systematic shift** rounding leaves in each layer's output. AdaRound and BRECQ fix the **rounding decisions** themselves. Fallback gives up on the worst layers. QAT lets the network **adapt its weights** to the grid.

<div class="rung" data-r="2" data-t="Why the recipe is what it is, and how each target bends it"></div>

## Why symmetric weights and asymmetric activations

Write a quantized dot product with weight zero-point $z_w$ and activation zero-point $z_x$, over $K$ products:

$$\sum_{k=1}^{K} (w_{q,k} - z_w)(x_{q,k} - z_x) = \underbrace{\sum_k w_{q,k}\,x_{q,k}}_{\text{the integer GEMM}} \;-\; \underbrace{z_x \sum_k w_{q,k}}_{\text{constant: fold into bias}} \;-\; \underbrace{z_w \sum_k x_{q,k}}_{\text{depends on the input}} \;+\; K z_w z_x.$$

The second term involves only weights, which are constants, so the compiler folds it into the INT32 bias once, offline. The third term involves the **input**: a nonzero weight zero-point forces the kernel to compute a running sum of every input patch at inference time. So the weight zero-point is set to 0 (symmetric weights), and the activation zero-point stays free because it costs nothing. The asymmetry is in the arithmetic, not the data ([Chapter 3](./03_the_quantization_formula.md)).

Why **asymmetric** activations? A CNN's activations are mostly post-ReLU and non-negative. A symmetric signed grid would spend half its 256 codes on negative values that never occur — one bit, about 6 dB of SQNR, thrown away. An asymmetric grid (or, equivalently, an unsigned one with zero-point 0) puts all 256 codes on $[0, \alpha]$.

Why **per output channel** for weights but **per tensor** for activations? A per-output-channel scale factors out of the dot product — row $c$ of the accumulator is multiplied by $s_w[c]\,s_x$ — so it becomes a per-channel requantization multiplier and costs nothing. A per-input-channel scale on activations sits **inside** the sum and cannot be factored out ([Chapter 4](./04_granularity.md)).

## Target-driven variations

| Target | Weights | Activations | Calibration it ships with | What to watch | Choose this when |
|---|---|---|---|---|---|
| **TFLite / LiteRT** (CPU, GPU delegate, Edge TPU) | INT8 symmetric, per-channel (zero-point 0, range ±127) | INT8 asymmetric, per tensor | min–max over a `representative_dataset` | set `TFLITE_BUILTINS_INT8` so unsupported ops fail instead of silently staying float; 16×8 mode (INT16 activations) for sensitive models | Android, microcontrollers, Edge TPU |
| **TensorRT** | INT8 symmetric, per-channel | INT8 **symmetric**, per tensor | entropy (implicit mode, deprecated), max/percentile via ModelOpt Q/DQ | symmetric activations cost post-ReLU tensors one bit; implicit quantization is deprecated in favour of explicit Q/DQ ONNX | NVIDIA GPUs and Jetson |
| **ONNX Runtime** (CPU EPs) | INT8 symmetric, per-channel | UINT8 asymmetric, per tensor | MinMax, Entropy, Percentile, Distribution | run `quant_pre_process` first; QDQ format, not QOperator | x86/ARM servers, cross-platform |
| **Qualcomm QNN / HTP** | INT8 (INT4 on recent HTP generations), per-channel | UINT8 asymmetric by default; 16-bit activations for sensitive layers | through AIMET or the QNN converter | A16W8 is the standard escalation for accuracy-sensitive layers; ops off the HTP fall back to CPU | Snapdragon phones and laptops |
| **Arm Ethos-U** (via Vela) | INT8 symmetric, per-channel | INT8 asymmetric, per tensor; 16×8 supported | the TFLite converter's | ops Vela cannot map run on the Cortex-M CPU, often far slower; check Vela's report | Microcontroller NPUs |
| **OpenVINO / NNCF** | INT8 symmetric, per-channel | INT8; symmetric ("performance" preset) or asymmetric ("mixed") | NNCF min–max with fast bias correction | the preset decides activation symmetry | Intel CPUs, GPUs and NPUs |

The variations are small. Two of them matter in practice: **symmetric activations** (TensorRT, NNCF's performance preset) and **16-bit activations** as an escalation step (TFLite's 16×8 mode, QNN's A16W8, Ethos-U). If your model is accuracy-sensitive and the target offers 16-bit activations, that is often a cheaper rung than reconstruction.

## Calibration for vision

**Size.** A few hundred images is the common range; the TFLite and ONNX Runtime documentation, and most vendor guides, land between 100 and 1000. The lab below shows why: the estimate's **spread** shrinks with $\sqrt{n}$ for stable estimators (MSE, percentile) but min–max keeps growing with $n$, because the largest value seen grows with the sample.

<div class="lab" data-lab="calibsize"><noscript>Interactive: held-out SQNR and its spread against calibration-set size for min–max, percentile, MSE and KL estimators.</noscript></div>

**Composition.** Calibration images should cover what the deployed model will see: every major class, the lighting, sensors and backgrounds of deployment. Training images are fine if they resemble deployment. Avoid training augmentations (random crops, colour jitter, mixup) — they produce activation ranges the deployed model never sees.

**Preprocessing must match deployment exactly**: resize method, crop, colour order (RGB vs BGR), normalization constants, layout (NCHW vs NHWC) and the BatchNorm mode (eval). This is the most common cause of a model that is fine in float and broken when quantized — and the measurement in rung 3 shows how badly it fails.

## What to expect, by architecture family

| Family | Recipe-card INT8 PTQ | What usually fixes the rest | Evidence | Choose this when |
|---|---|---|---|---|
| **ResNet, VGG, RegNet** | within noise to a few tenths of a point of FP32 | nothing | Krishnamoorthi 2018; Wu et al. 2020; Nagel et al. 2021 | Always try the card first |
| **MobileNetV1/V2** | within one to two points with per-channel weights; collapses with per-tensor | CLE + bias correction, AdaRound | per-tensor collapse to 0.1% top-1 reported by Krishnamoorthi 2018; DFQ, AdaRound papers | Mobile default |
| **MobileNetV3, EfficientNet** | drops beyond 1% common under calibration alone | 16-bit activations on SE/Hardswish; QAT; EfficientNet-Lite | Wu et al. 2020: MobileNets and EfficientNets were among the networks calibration alone did not bring within 1% | Expect to climb the ladder |
| **ConvNeXt, ViT hybrids** | moderate; LayerNorm and GELU are the issues | keep LayerNorm in FP16; see Chapter 21 | — | Modern backbones |
| **Detectors, segmenters** | classification-level numbers hide box and boundary damage | see Chapter 20 | — | Dense prediction |

NVIDIA's evaluation (Wu et al., 2020) found that its full 8-bit workflow — calibration, then partial quantization and QAT where needed — kept every network it studied within 1% of floating point, including the MobileNets and BERT-large. With calibration alone, the networks that missed that bar were the MobileNets and EfficientNets (and, outside vision, the Transformer and BERT models). That is the shape to expect: the card works for most networks, and for the hard ones the escalation ladder is part of the plan.

## The escalation ladder, step by step

<figure class="algo" data-intro="Step through the ladder. Each rung names the symptom it fixes, what it costs, and how to tell whether it worked. Measure after every rung and stop as soon as the model meets its accuracy target.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Escalating a CNN that fails INT8 PTQ</span><span class="algo-ctl"><button type="button" data-a="reset" aria-label="Reset">↺</button><button type="button" data-a="prev" aria-label="Previous step">‹</button><span class="algo-pos"></span><button type="button" data-a="next" aria-label="Next step">›</button><button type="button" data-a="play" aria-label="Play">▶</button></span></figcaption>
<div class="algo-body"><ol class="algo-lines">
<li data-note="Before anything else, find which side dominates: quantize only the weights (float activations), then only the activations. The larger loss is where the next rung goes. Then quantize one layer at a time to find the worst layers. These two measurements take minutes and decide every later step."><b>measure</b> weight-only error, activation-only error, per-layer error</li>
<li data-note="If activation-only error dominates and the worst layers have long-tailed activations, replace min–max with MSE or percentile thresholds (Chapter 6). If activation ranges are already well behaved, this rung does nothing — which is a result, not a failure."><b>calibrator</b>: min–max → MSE or percentile</li>
<li data-i="1" data-note="Recheck preprocessing and calibration-set composition at the same time: a mismatch looks exactly like a bad calibrator."><em>check preprocessing and calibration data</em></li>
<li data-note="If weight-only error dominates, check the weight scale tensor's shape. Per-channel scales fix uneven channel ranges at no runtime cost on every modern CNN target."><b>granularity</b>: per-tensor → per-channel weights</li>
<li data-note="On per-tensor-only targets, cross-layer equalization rebalances channel ranges through ReLUs with no data. Bias correction removes the mean output shift that rounding leaves in each layer; it helps most at low bit-widths (Chapter 10)."><b>CLE + bias correction</b></li>
<li data-note="AdaRound learns whether each weight rounds up or down to minimize each layer's output error on unlabeled data; BRECQ does the same per block. This is the strongest post-training rung and the standard route to INT4 weights (Chapter 11)."><b>AdaRound / BRECQ</b>: learn the rounding</li>
<li data-note="Keep the one to three worst layers at higher precision: 16-bit activations if the target supports A16W8 or 16x8, else float. Check that the target can run them without splitting the graph into many small pieces — each switch back to float costs a Q/DQ round trip."><b>fallback</b>: worst layers to 16-bit or float</li>
<li data-note="Quantization-aware training, with the target's constraints simulated exactly. It costs a training pipeline and labeled data, and recovers what no post-training method can (Chapter 19)."><b>QAT</b>, initialized from the best PTQ result</li>
</ol><div class="algo-note"><span class="an-k">This step</span><span class="an-t">Step through the ladder. Each rung names the symptom it fixes, what it costs, and how to tell whether it worked. Measure after every rung and stop as soon as the model meets its accuracy target.</span></div></div>
<div class="algo-foot">The rungs are ordered by cost, not by how much they help. A rung that fixes the wrong cause does nothing — measure first.</div>
</figure>

<details class="walk" id="walk-minmax" data-walk="calib/minmax"><summary>Min–max, per tensor: a conv weight from float32 to int8</summary></details>

<details class="walk" id="walk-bnfold" data-walk="net/bnfold"><summary>BatchNorm folding: the normalisation disappears into the weights</summary></details>

<details class="walk" id="walk-cle" data-walk="ptq/cle"><summary>Cross-layer equalization: move range from one layer to the next</summary></details>

<details class="walk" id="walk-bc" data-walk="ptq/bc"><summary>Bias correction: remove the average shift that rounding leaves</summary></details>

<details class="walk" id="walk-adaround" data-walk="ptq/adaround"><summary>AdaRound: learn which weights to round up</summary></details>

<div class="rung" data-r="3" data-t="The ladder, measured"></div>

## Climbing the ladder on a real network

The code builds a small "ConvNet" in 1×1-convolution form — three BatchNorm-folded layers with uneven channel gains, ReLUs and a 10-class head — and climbs the ladder at W8A8 and W4A8. It reports the SQNR of the logits and the fraction of test images whose top-1 class agrees with the float model. It then varies the calibration set's size and gets the preprocessing wrong on purpose.

<details class="code-fold" markdown="1">
<summary>The escalation ladder, from scratch (71 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(1)
def fq_w(W, b, per_channel):                          # symmetric weights: one scale per tensor or per output channel
    a = np.abs(W).max(1, keepdims=True) if per_channel else np.abs(W).max()
    s = a / (2 ** (b - 1) - 1); return np.clip(np.round(W / s), -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1) * s
def fq_a(x, lo, hi, b=8):                             # asymmetric activations: per-tensor scale and zero-point
    s = (hi - lo) / (2 ** b - 1); z = np.round(-lo / s)
    return (np.clip(np.round(x / s) + z, 0, 2 ** b - 1) - z) * s
def mse_range(x, b=8):                                # search the upper clip (lower end kept at the minimum)
    lo = x.min(); c = [lo + (x.max() - lo) * t for t in np.linspace(0.05, 1, 60)]
    return lo, c[int(np.argmin([((x - fq_a(x, lo, h, b)) ** 2).mean() for h in c]))]

# A small "ConvNet" in 1x1-conv form: BN-folded layers with uneven channel gains, ReLU, a 10-class head
dims = [48, 96, 96, 96, 10]; Ws, bs = [], []
for i in range(4):
    g = np.exp(0.9 * rng.standard_normal(dims[i + 1])) if i < 3 else np.ones(dims[i + 1])   # folded BN gains
    Ws.append(rng.standard_normal((dims[i + 1], dims[i])) * g[:, None] / np.sqrt(dims[i]))
    bs.append(0.1 * rng.standard_normal(dims[i + 1]) * g)
def pix(n):                                           # raw "pixels" in [0, 1], with per-image exposure variation
    return np.clip(rng.beta(2, 3, (dims[0], n)) * np.exp(0.35 * rng.standard_normal(n)), 0, 1)
norm = lambda p: (p - 0.4) / 0.25                     # the deployment preprocessing
def run(x, net, Wq=None, ranges=None, keep_fp=()):
    W, b = net; acts = []
    for i in range(4):
        if ranges is not None and i not in keep_fp: x = fq_a(x, *ranges[i])
        acts.append(x); x = (W[i] if Wq is None or i in keep_fp else Wq[i]) @ x + b[i][:, None]
        if i < 3: x = np.maximum(x, 0)
    return x, acts
X_test = norm(pix(4000)); Y = run(X_test, (Ws, bs))[0]
def score(net, Wq, ranges, keep_fp=()):
    Yq = run(X_test, net, Wq, ranges, keep_fp)[0]
    return 10 * np.log10((Y ** 2).mean() / ((Y - Yq) ** 2).mean()), (Yq.argmax(0) == Y.argmax(0)).mean()
def calibrate(X, net, how="mse"): return [(a.min(), a.max()) if how == "minmax" else mse_range(a) for a in run(X, net)[1]]
def cle(W, b, sweeps=4):                              # cross-layer equalization through each ReLU (Chapter 10)
    W, b = [w.copy() for w in W], [v.copy() for v in b]
    for _ in range(sweeps):
        for i in range(3):
            s = np.sqrt(np.abs(W[i]).max(1) / np.abs(W[i + 1]).max(0))
            W[i] /= s[:, None]; b[i] /= s; W[i + 1] *= s[None, :]
    return W, b
def bias_correct(net, Wq, ranges, X):                 # empirical bias correction, layer by layer
    W, b = net; b = [v.copy() for v in b]
    for i in range(4):
        _, af = run(X, net); _, aq = run(X, (W, b), Wq, ranges)
        b[i] += (W[i] @ af[i] - Wq[i] @ fq_a(aq[i], *ranges[i])).mean(1)
    return (W, b)

calib = norm(pix(256)); net = (Ws, bs); eq = cle(Ws, bs)
for wb in (8, 4):
    print(f"--- W{wb}A8: logit SQNR, top-1 agreement with the float model")
    pt, pc, pte = ([fq_w(W, wb, pcw) for W in Ws_] for Ws_, pcw in ((Ws, False), (Ws, True), (eq[0], False)))
    rows = [("per-tensor W, min-max A", net, pt, calibrate(calib, net, "minmax")),
            ("per-tensor W, MSE A", net, pt, calibrate(calib, net)),
            ("per-tensor W, MSE A, CLE", eq, pte, calibrate(calib, eq)),
            ("per-channel W, MSE A  (canonical)", net, pc, calibrate(calib, net))]
    rows.append(("canonical + bias correction", bias_correct(net, pc, rows[-1][3], calib), pc, rows[-1][3]))
    for name, n_, Wq, r in rows: print(f"  {name:36s} {score(n_, Wq, r)[0]:5.1f} dB  {score(n_, Wq, r)[1]:6.1%}")
    n_, Wq, r = rows[-1][1:]
    sens = [score(n_, Wq, r, keep_fp=tuple(j for j in range(4) if j != i))[0] for i in range(4)]
    worst = int(np.argmin(sens)); sq, ag = score(n_, Wq, r, keep_fp=(worst,))
    print(f"  {'+ layer ' + str(worst) + ' kept in float':36s} {sq:5.1f} dB  {ag:6.1%}   "
          f"(SQNR with one layer quantized: {', '.join(f'{s:.1f}' for s in sens)})")

print(f"--- activations alone (float weights), A8: min-max {score(net, Ws, calibrate(calib, net, 'minmax'))[0]:.1f} dB, "
      f"MSE {score(net, Ws, calibrate(calib, net))[0]:.1f} dB")
print("--- calibration set size and preprocessing, W8A8 canonical")
pc8 = [fq_w(W, 8, True) for W in Ws]
for n in (8, 32, 256, 1024):
    sq = [score(net, pc8, calibrate(norm(pix(n)), net))[0] for _ in range(5)]
    print(f"  {n:5d} images: {np.mean(sq):5.1f} dB  (spread over 5 draws {max(sq) - min(sq):4.1f} dB)")
print(f"  256 images, calibrated WITHOUT the mean/std normalization: {score(net, pc8, calibrate(pix(256), net))[0]:5.1f} dB")
```

```text
--- W8A8: logit SQNR, top-1 agreement with the float model
  per-tensor W, min-max A               25.0 dB   95.6%
  per-tensor W, MSE A                   24.9 dB   95.5%
  per-tensor W, MSE A, CLE              32.5 dB   98.0%
  per-channel W, MSE A  (canonical)     30.6 dB   97.6%
  canonical + bias correction           30.8 dB   97.7%
  + layer 2 kept in float               32.4 dB   97.6%   (SQNR with one layer quantized: 39.9, 34.1, 34.0, 36.1)
--- W4A8: logit SQNR, top-1 agreement with the float model
  per-tensor W, min-max A                3.5 dB   58.2%
  per-tensor W, MSE A                    3.5 dB   58.2%
  per-tensor W, MSE A, CLE               7.7 dB   72.7%
  per-channel W, MSE A  (canonical)     14.1 dB   87.5%
  canonical + bias correction           16.2 dB   87.8%
  + layer 0 kept in float               17.9 dB   90.6%   (SQNR with one layer quantized: 16.4, 17.2, 16.9, 19.4)
--- activations alone (float weights), A8: min-max 31.3 dB, MSE 31.1 dB
--- calibration set size and preprocessing, W8A8 canonical
      8 images:  17.1 dB  (spread over 5 draws  7.7 dB)
     32 images:  23.5 dB  (spread over 5 draws 11.7 dB)
    256 images:  30.6 dB  (spread over 5 draws  1.6 dB)
   1024 images:  31.3 dB  (spread over 5 draws  0.7 dB)
  256 images, calibrated WITHOUT the mean/std normalization:   4.7 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>At W8A8, per-tensor weights leave 95.6% top-1 agreement; per-channel weights lift it to 97.6% (25.0 → 30.6 dB), and CLE gets per-tensor weights to a similar place (32.5 dB). At W4A8 the rungs separate: per-tensor 58.2% → CLE 72.7% → per-channel 87.5% → bias correction 16.2 dB → one layer in float 90.6%. The better calibrator changes nothing, because neither side here is tail-dominated — activation-only error is 31 dB with either estimator. Eight calibration images cost 13 dB against 256 and vary by 8 dB between draws; calibrating without the deployment normalization costs 26 dB.</div>

Four things in these numbers generalize:

1. **A rung that targets the wrong cause does nothing.** The calibrator rung was a no-op here because the error was in the weights. Measuring weight-only and activation-only error first tells you which rung to start on.
2. **CLE and per-channel scales overlap.** CLE equalizes the same channel-range imbalance that per-channel scales absorb, so it is the per-tensor target's version of rung 2. At 8 bits it matched or beat per-channel; at 4 bits it recovered less than half the gap.
3. **Bias correction matters more as bits drop.** At 8 bits it added 0.2 dB; at 4 bits, 2.1 dB. Rounding error's mean shift is negligible at 8 bits and systematic at 4.
4. **Calibration errors are larger than method choices.** A small calibration set or wrong preprocessing costs more than any rung gains.

### Why min–max keeps moving as the set grows

For a Gaussian-tailed activation with standard deviation $\sigma$, the largest of $N$ samples grows like $\sigma\sqrt{2 \ln N}$. With $N$ = images × pixels per channel, doubling the calibration set raises the min–max range a little every time, so a min–max threshold never converges — it drifts toward the rare extreme. MSE and percentile thresholds estimate a property of the distribution's bulk and converge at the $1/\sqrt{n}$ rate. That is why the recipe card says "min–max or MSE": min–max is fine when the range is bounded (ReLU6) and when the target is 8 bits, and MSE is safer otherwise.

<div class="rung" data-r="4" data-t="The recipe, for each toolchain"></div>

## TFLite / LiteRT

```python
# no-run — full-integer conversion with a representative dataset
import tensorflow as tf
def representative_dataset():
    for img in calib_images.take(300):                    # deployment preprocessing, batch of one
        yield [preprocess(img)[None]]
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative_dataset
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]   # fail on ops with no INT8 kernel
conv.inference_input_type = tf.int8                       # or tf.uint8; or leave float and quantize inside
conv.inference_output_type = tf.int8
open("model_int8.tflite", "wb").write(conv.convert())
```

## ONNX Runtime

```python
# no-run — static QDQ quantization; run `python -m onnxruntime.quantization.preprocess` first
from onnxruntime.quantization import (quantize_static, CalibrationDataReader, QuantFormat,
                                      QuantType, CalibrationMethod)
class Reader(CalibrationDataReader):
    def __init__(self, batches): self.it = iter(batches)
    def get_next(self): return next(self.it, None)        # {"input": ndarray} or None when done
quantize_static("model_fp32_pre.onnx", "model_int8.onnx", Reader({"input": x} for x in calib_batches),
                quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax)  # or Entropy, Percentile, Distribution
```

## TensorRT through ModelOpt

```python
# no-run — explicit Q/DQ for TensorRT
import modelopt.torch.quantization as mtq
def forward_loop(m):
    for img, _ in calib_loader: m(img.cuda())
model = mtq.quantize(model, mtq.INT8_DEFAULT_CFG, forward_loop)   # per-channel weights, per-tensor activations
torch.onnx.export(model, x.cuda(), "model_qdq.onnx")              # build the engine from this Q/DQ graph
```

PyTorch's own path for mobile and CPU targets (PT2E with the XNNPACK quantizer) is in [Chapter 17](./17_cnn_quantization_anatomy.md) and, in depth, [Chapter 38](./38_pytorch_quantization.md).

## Checklist before you call it done

1. **Weight scale shape** — one scale per output channel ($C_\text{out}$ entries), not one.
2. **BatchNorm folded before quantization**, with the model in eval mode.
3. **Calibration preprocessing identical to deployment** — run the float model on a calibration batch through the deployment pipeline and compare logits.
4. **Every op ran in INT8** — read the converter's or compiler's report (TFLite's analyzer, Vela's summary, TensorRT's layer info, the QNN HTP log). A silent float fallback in the middle of the graph is a latency bug and sometimes an accuracy bug.
5. **The metric is the task metric**, on a held-out set: top-1 for classification, mAP for detection ([Chapter 20](./20_detection_and_dense_prediction.md)), measured against the float model, not against the published number.

<div class="callout pitfall"><span class="ct">CNN PTQ pitfalls</span><ul><li><b>Augmented calibration data.</b> Random crops and colour jitter produce ranges the deployed model never sees.</li><li><b>Calibrating in training mode.</b> BatchNorm uses batch statistics and the folded weights are wrong.</li><li><b>Comparing against the paper's accuracy.</b> Compare against <em>your</em> float model on <em>your</em> preprocessing; otherwise the quantization delta is mixed with a preprocessing delta.</li><li><b>Climbing past the cause.</b> QAT on a model whose real problem is a calibration-preprocessing mismatch fixes the symptom at great cost.</li></ul></div>

<div class="rung" data-r="5" data-t="Where CNN PTQ is going"></div>

## Beyond the recipe card

- **INT4 weights and 16-bit activations at the edge.** NPUs increasingly support W4A8 and W8A16; the recipe card becomes a per-layer allocation problem ([Chapter 14](./14_mixed_precision_search.md)), and reconstruction (rung 4) becomes the default rather than an escalation.
- **Automated escalation.** AIMET's AutoQuant and NNCF's accuracy-aware quantization climb the ladder themselves against an accuracy budget, trying CLE, bias correction, AdaRound and fallback in order.
- **Reconstruction borrowed back from LLMs.** GPTQ-style Hessian updates work on ordinary convolutions once they are written as GEMMs ([Chapter 34](./34_cross_pollination.md)).

<div class="callout frontier"><span class="ct">Open question</span>The recipe card was tuned for 8-bit ConvNets with ReLU. Whether a single default exists for W4A8 vision models — or whether every target needs its own per-layer search — is not settled; vendor toolchains currently answer it with automated search rather than a fixed recipe.</div>

<div class="rung-end"></div>

## Key Takeaways

- The canonical CNN configuration — per-channel symmetric INT8 weights, per-tensor asymmetric INT8 activations, INT32 bias and accumulators — follows from the integer GEMM: weight zero-points cost a runtime input sum, activation zero-points fold into the bias.
- Targets bend the card slightly: TensorRT uses symmetric activations (one bit lost on post-ReLU tensors); TFLite, QNN and Ethos-U offer 16-bit activations as a cheap escalation.
- Calibrate on a few hundred representative, unaugmented images preprocessed exactly as in deployment; preprocessing mismatches are the most common PTQ bug.
- Climb the ladder in cost order — calibrator, per-channel, CLE + bias correction, AdaRound/BRECQ, fallback, QAT — but measure first: a rung aimed at the wrong cause does nothing.
- ResNet-class models rarely need more than the card; MobileNetV3 and EfficientNet usually need the ladder.

## Check yourself

<details class="check"><summary>Why can activation zero-points be nonzero at no cost, but weight zero-points cannot?</summary><p>The activation zero-point's correction term is $z_x \sum_k w_{q,k}$, which depends only on constant weights and folds into the bias offline. The weight zero-point's term is $z_w \sum_k x_{q,k}$, which depends on the input and must be computed at inference time.</p></details>

<details class="check"><summary>Your INT8 model loses 4 points. Weight-only quantization loses 0.2; activation-only loses 3.8. Which rung first?</summary><p>The activation side dominates, so start with calibration: check preprocessing and the calibration set, then try MSE or percentile thresholds on the worst layers, then 16-bit activations for those layers if the target allows.</p></details>

<details class="check"><summary>Why does TensorRT's symmetric activation quantization cost a post-ReLU tensor about 6 dB?</summary><p>A symmetric signed grid spends half its codes on negative values. A non-negative tensor uses only codes 0…127, one bit fewer than an asymmetric grid, and each bit is worth about 6 dB of SQNR.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Quantizing deep convolutional networks for efficient inference: A whitepaper | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | The canonical configuration; per-tensor failure of MobileNets |
| Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation | Wu, Judd, Zhang, Isaev, Micikevicius, 2020 | [arXiv:2004.09602](https://arxiv.org/abs/2004.09602) | Calibrator comparison; which networks calibration alone cannot bring within 1%; the full workflow |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | The PTQ pipeline and debugging order |
| Data-Free Quantization Through Weight Equalization and Bias Correction | Nagel et al., 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | CLE and bias correction (rung 3) |
| Up or Down? Adaptive Rounding for Post-Training Quantization | Nagel et al., 2020 | [arXiv:2004.10568](https://arxiv.org/abs/2004.10568) | AdaRound (rung 4) |
| BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction | Li et al., 2021 | [arXiv:2102.05426](https://arxiv.org/abs/2102.05426) | Block reconstruction (rung 4) |
| TensorFlow Lite 8-bit quantization specification | Google | [ai.google.dev](https://ai.google.dev/edge/litert/models/quantization_spec) | Symmetric per-channel weights, asymmetric activations, 16×8 mode |
| Quantize ONNX models | Microsoft | [onnxruntime.ai](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | QDQ format, U8S8, calibration methods, preprocessing |
| TensorRT developer guide: working with quantized types | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) | Symmetric quantization; explicit vs implicit quantization |
| NVIDIA Model Optimizer | NVIDIA | [github.com/NVIDIA/TensorRT-Model-Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) | `mtq.quantize` and INT8 configs |
| AI Model Efficiency Toolkit (AIMET) | Qualcomm | [github.com/quic/aimet](https://github.com/quic/aimet) | CLE, bias correction, AdaRound and AutoQuant for QNN targets |
| Vela compiler | Arm | [review.mlplatform.org/ml/ethos-u/ethos-u-vela](https://review.mlplatform.org/plugins/gitiles/ml/ethos-u/ethos-u-vela) | Ethos-U compilation and CPU fallback |
