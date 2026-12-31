---
title: "Chapter 19 — CNN QAT Recipes"
description: "Quantization-aware training for ConvNets as a recipe: when to reach for it, epoch and learning-rate budgets, why BatchNorm is folded with running statistics and then frozen, when to freeze observers, baking the target's constraints (symmetric, restricted range, power-of-two scales) into the simulation, recovering MobileNetV3 at INT8, and what QAT cannot fix — with a from-scratch measurement of BatchNorm code jitter, power-of-two scale costs and the learning-rate schedule."
related:
  - { id: mo-qat, why: "QAT in the model-optimization guide: STE, LSQ, schedules." }
  - { id: mo-kd, why: "Distillation as the QAT loss." }
  - { id: pytorch, why: "PyTorch training details referenced by the recipe." }
---

[← Back to Table of Contents](./README.md)

# Chapter 19 — CNN QAT Recipes

> *"QAT is a short fine-tune with a strict rehearsal: train exactly the arithmetic you will ship."*

<div class="rung" data-r="0" data-t="Practising with the real instrument"></div>

## Practising with the real instrument

A violinist has been practising on a beautiful, full-size violin for years. On concert day she learns she must play a smaller, cheaper violin — the strings are a little closer together, and some notes come out slightly off.

She could just walk on stage and hope (that is post-training quantization). Or she could **practise for a week on the small violin**, so her fingers learn exactly where its notes are. She doesn't relearn music from scratch — she already knows the piece. She only adjusts. And she practises gently: a few hours a day, small corrections, not wild changes that would undo what she already knows.

That is quantization-aware training. The network already knows its task. For a short time, we let it **practise with the exact rounding it will meet on the chip**, and it adjusts its weights so the rounded version works. Three rules make the practice work: use the *real* small violin (simulate exactly what the chip does), practise gently (a small learning rate), and stop adjusting the tuning pegs partway through, so the fingers can settle (freeze the statistics and scales).

<div class="rung" data-r="1" data-t="When to reach for QAT, and its shape"></div>

## When QAT is the right rung

QAT is the top of the escalation ladder ([Chapter 18](./18_cnn_ptq_practice.md)). Reach for it when:

<div class="cards">
<div class="card c1"><span class="k">accuracy</span><h4>PTQ falls short after the ladder</h4><p>Per-channel weights, a good calibrator, CLE, bias correction and AdaRound still leave the model outside its accuracy budget.</p></div>
<div class="card c2"><span class="k">bits</span><h4>The target is below 8 bits</h4><p>INT4 weights, or 4-bit activations, on a CNN — PTQ alone rarely gets there for compact models.</p></div>
<div class="card c4"><span class="k">constraints</span><h4>The hardware's grid is awkward</h4><p>Power-of-two scales, symmetric-only activations, per-tensor-only weights: QAT lets the weights adapt to a grid PTQ can only approximate.</p></div>
<div class="card c5"><span class="k">resources</span><h4>You have the training pipeline</h4><p>Labelled data (or a teacher), the original augmentation and a few GPU-days at most. Without these, stay with PTQ.</p></div>
</div>

## The shape of a QAT run

<div class="flow v">
<div class="fn ca"><span class="k">start</span><b>Begin from the best PTQ model</b>Calibrated scales and, if available, AdaRound weights. QAT refines a good start; it does not need to discover one.</div>
<div class="fa">→</div>
<div class="fn c1"><span class="k">simulate</span><b>Insert fake-quant that matches the target exactly</b>Same granularity, symmetry, range, scale constraints and fused patterns as the deployed kernels.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">train</span><b>Fine-tune briefly at a small learning rate</b>A few epochs; 1–10% of the original learning rate, decayed to zero.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">settle</span><b>Freeze BatchNorm statistics, then observers</b>The last epochs train against the exact inference-time graph.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">verify</span><b>Convert, then compare integer vs fake-quant outputs</b>They should agree to within a code or two; a large gap means the simulation was wrong.</div>
</div>

<div class="lab" data-lab="ste"><noscript>Interactive: latent weights near a rounding boundary oscillating under the straight-through estimator, and two remedies.</noscript></div>

<div class="rung" data-r="2" data-t="The recipe, ingredient by ingredient"></div>

## Epoch budget

QAT is a fine-tune, not a retraining. Published CNN recipes use from a few epochs to roughly a tenth of the original schedule; the accuracy gain comes early, and long runs mostly add risk (oscillation, overfitting a small fine-tuning set). Start with a budget of a few epochs and extend only if the validation curve is still rising.

## Learning rate: 1–10% of the original

The network is already near a good solution, and the quantized loss surface is a staircase. A large step moves latent weights across many rounding boundaries at once, scrambles the codes and undoes the pretrained solution. Use **1–10% of the original peak learning rate**, with a **decay to zero** — cosine or step — so the final epochs make changes smaller than one quantization step. The measurement in rung 3 shows what the decay buys: the same run with a constant learning rate climbs, then falls back below where it started.

## BatchNorm: fold with running statistics, then freeze

At inference, BatchNorm is folded into the convolution ([Chapter 5](./05_graph_representation.md)). QAT must quantize the **folded** weights, because those are what will be rounded on the chip. The naive way — fold with the current batch's variance — changes the folded weights every step, and with a fixed quantization scale the integer codes jitter (rung 3 measures it: most codes change every step in a late layer at batch 8).

The standard solution (Jacob et al., 2018; Krishnamoorthi, 2018) folds with the **running** statistics, so the quantized weights see a stable grid, and corrects the output by the ratio of running to batch standard deviation, so the layer still trains like BatchNorm:

$$y = \frac{\sigma_\text{run}}{\sigma_B}\Big(\mathrm{FQ}\big(W\,\tfrac{\gamma}{\sigma_\text{run}}\big) * x\Big) + \Big(\beta - \tfrac{\gamma\,\mu_B}{\sigma_B}\Big).$$

After a few epochs the running statistics are **frozen**: $\sigma_B$ and $\mu_B$ are replaced by $\sigma_\text{run}$ and $\mu_\text{run}$, the correction factor becomes exactly 1, and training continues on precisely the graph that will be deployed. PyTorch's fused `ConvBn*` QAT modules implement this, and `freeze_bn_stats` performs the switch.

<details class="walk" id="walk-bnfold" data-walk="net/bnfold"><summary>BatchNorm folding: the normalisation disappears into the weights</summary></details>

## Observers: let them settle, then freeze

Fake-quant modules start with **observers** that keep updating the scale and zero-point from running min/max statistics. Early on this tracks the weights and activations as they move. Later it becomes a problem: every scale update moves the grid under the weights, and the network never gets to adapt to a fixed grid. Freeze observers after the first few epochs (or learn the scales with LSQ, [Chapter 12](./12_qat_foundations.md), which replaces the observer with a gradient).

## Order of operations

<figure class="algo" data-intro="A QAT schedule for a CNN, in order. Step through it; each line says what changes and why it is at that point in the schedule.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">A CNN QAT schedule</span><span class="algo-ctl"><button type="button" data-a="reset" aria-label="Reset">↺</button><button type="button" data-a="prev" aria-label="Previous step">‹</button><span class="algo-pos"></span><button type="button" data-a="next" aria-label="Next step">›</button><button type="button" data-a="play" aria-label="Play">▶</button></span></figcaption>
<div class="algo-body"><ol class="algo-lines">
<li data-note="Load the pretrained float model in eval mode and fuse conv–BN(–ReLU) patterns exactly as the target fuses them. Fusion decides where fake-quant goes: a quantizer between a conv and its ReLU that the target fuses away would train the wrong graph."><b>load</b> float model; fuse conv+BN+ReLU as the target does</li>
<li data-note="Use the target's quantizer configuration: per-channel symmetric weights, the activation symmetry and range the kernels use, power-of-two scales if required. Initialize the scales by calibration, exactly as for PTQ."><b>prepare</b> QAT with the target's quantizer config; calibrate</li>
<li data-note="Train with the original loss (optionally plus a distillation loss from the float model), the original augmentation and 1 to 10 percent of the original learning rate, decayed to zero over the run."><b>train</b>, epochs 0 … E: small LR, cosine decay</li>
<li data-i="1" data-note="BatchNorm statistics keep updating at first: the weights are changing and the running statistics must follow them. Folding uses running statistics with the batch-correction factor."><em>BN folded with running stats + correction</em></li>
<li data-note="Freeze BatchNorm running statistics. From here on the correction factor is 1 and the training graph is the inference graph."><b>freeze BN</b> after a few epochs</li>
<li data-note="Freeze observers one epoch later, so the scales stop moving and the weights adapt to a fixed grid. With LSQ, scales keep training by gradient instead."><b>freeze observers</b> one epoch later</li>
<li data-note="Convert to the integer model and run both on a validation batch. Integer and fake-quant outputs should agree to within a code or two per element; larger disagreement means the simulation did not match the kernels."><b>convert</b>; compare integer vs fake-quant outputs</li>
<li data-note="Evaluate on the full validation set, against the float model's accuracy under the same preprocessing. Keep the best checkpoint, not the last one."><b>evaluate</b>; keep the best checkpoint</li>
</ol><div class="algo-note"><span class="an-k">This step</span><span class="an-t">A QAT schedule for a CNN, in order. Step through it; each line says what changes and why it is at that point in the schedule.</span></div></div>
<div class="algo-foot">PyTorch's reference scripts freeze BN a few epochs in and observers about one epoch after that; the exact epoch matters less than the order.</div>
</figure>

<details class="walk" id="walk-qat" data-walk="qat/qat"><summary>Quantization-aware training: one step with fake quantization</summary></details>

## Baking in the deployment target's constraints

QAT can only adapt to the grid it is shown. If the simulation differs from the deployed arithmetic, the network learns to exploit a grid that will not exist.

| Constraint | Where it comes from | How to simulate it | What goes wrong if you don't | Choose this when |
|---|---|---|---|---|
| **Symmetric-only activations** | TensorRT; NNCF's performance preset | symmetric activation fake-quant, zero-point 0 | the network uses the negative codes you won't have; post-ReLU tensors lose a bit at deployment | Targeting NVIDIA GPUs |
| **Restricted range** [−127, 127] | TFLite weight spec, TensorRT | `quant_min=-127` for weights | code −128 learned in training is clipped at deployment | Any symmetric INT8 target |
| **Power-of-two scales** | fixed-point DSPs and NPUs that requantize by shifting | round $\log_2 s$ in the forward pass, straight-through in the backward | PTQ loses ~3 dB on average; nearest rounding can clip badly | Shift-only requantization |
| **Per-tensor weights** | older NPUs and DSPs | per-tensor weight fake-quant | per-channel-trained weights collapse on per-tensor hardware | Legacy accelerators |
| **Fused activations** | conv+ReLU / conv+ReLU6 fused kernels | no fake-quant between conv and its activation | the network learns to use pre-activation precision that doesn't exist | Every fusing backend |
| **16-bit activations on some layers** | QNN A16W8, TFLite 16×8 | per-layer qconfig | wasted effort training 8-bit where 16-bit will run | Sensitive SE / Hardswish layers |

## Case study: MobileNetV3 at INT8

MobileNetV3-Large is the hard case of [Chapter 17](./17_cnn_quantization_anatomy.md): depthwise convolutions, Hardswish, squeeze-and-excitation. PyTorch's torchvision ships a quantized MobileNetV3-Large produced by eager-mode QAT on top of its float weights; its documented ImageNet top-1 is **73.004%**, against **74.042%** for the float weights it started from — about one point, on a model where post-training INT8 typically does worse ([torchvision docs](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.quantization.mobilenet_v3_large.html)). The recipe that gets there is this chapter's: fused conv–BN–activation patterns, per-channel weights for the QNNPACK backend, a small learning rate, BN statistics frozen and observers disabled partway through.

The other route to an INT8 MobileNet-class model is to change the architecture instead of the training: EfficientNet-Lite and the "minimalistic" MobileNetV3 variants remove SE and Hardswish so that PTQ suffices.

## What QAT cannot fix

- **A simulation that does not match the kernels.** Mismatched rounding modes, ranges or fusions produce a model that is excellent in fake-quant and broken on device.
- **Unsupported operators.** If the target runs an op in float, QAT on that op is wasted, and the Q/DQ transitions around it remain.
- **Accumulator overflow** on narrow-accumulator hardware ([Chapter 1](./01_hardware_and_the_qdq_contract.md)) — a property of the kernel, not the weights.
- **Preprocessing and data mismatches** between training and deployment.
- **Architectural bottlenecks at very low bits.** A depthwise layer at 2 bits has too few weights per channel for any training to recover; the fix is mixed precision or a different block.

<div class="rung" data-r="3" data-t="Three recipe rules, measured"></div>

## Measuring the recipe

The code checks three ingredients from scratch. **A** folds BatchNorm with each batch's variance and counts how many INT8 weight codes change between consecutive steps when the scale is frozen. **B** measures what a power-of-two scale constraint costs after PTQ, rounding the scale to the nearest power of two or up. **C** runs QAT on a two-layer student at 4 bits for 300 and 1500 steps, with a constant and with a cosine-decayed learning rate.

<details class="code-fold" markdown="1">
<summary>BatchNorm jitter, power-of-two scales and the LR schedule (49 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)

# --- A. Folding BatchNorm during QAT: batch statistics make the weight codes jitter
C, K = 64, 576                                         # a 3x3 conv with 64 input channels
W = rng.standard_normal((C, K)) * 0.05
gamma, var = rng.uniform(0.5, 1.5, C), np.exp(rng.uniform(-2, 1, C))
def codes(Wf, s): return np.clip(np.round(Wf / s), -127, 127)
s_frozen = np.abs(W * (gamma / np.sqrt(var))[:, None]).max(1, keepdims=True) / 127   # observer frozen on running stats
for B, HW, where in ((8, 49, "late layer, 7x7"), (64, 49, "late layer, 7x7"), (8, 3136, "early layer, 56x56")):
    n = B * HW; flips = []
    prev = None
    for step in range(50):
        z = rng.standard_normal((C, n)) * np.sqrt(var)[:, None]                  # this batch's conv outputs
        q = codes(W * (gamma / np.sqrt(z.var(1) + 1e-5))[:, None], s_frozen)       # folded with BATCH variance
        if prev is not None: flips.append((q != prev).mean())
        prev = q
    print(f"batch {B:3d}, {where:18s}: 1/sqrt(var) jitters {1 / np.sqrt(2 * n):5.2%} per step -> "
          f"{np.mean(flips):5.1%} of INT8 codes change every step  (folding with running stats: 0%)")

# --- B. QAT on a two-layer student: power-of-two scales and the learning-rate schedule
D, Hd, O, N = 64, 128, 16, 2048
W1t, W2t = rng.standard_normal((Hd, D)) / np.sqrt(D), rng.standard_normal((O, Hd)) / np.sqrt(Hd)
X, Xte = rng.standard_normal((D, N)), rng.standard_normal((D, N))
f = lambda A, B_, X: B_ @ np.maximum(0, A @ X)
Yt, Yte = f(W1t, W2t, X), f(W1t, W2t, Xte)
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
def fq(w, s, b): Qp = 2 ** (b - 1) - 1; v = w / s; return np.clip(np.round(v), -Qp - 1, Qp) * s, (v > -Qp - 1) & (v < Qp)
def mse_scale(w, b):
    Qp = 2 ** (b - 1) - 1; cands = [np.abs(w).max(1, keepdims=True) * t / Qp for t in np.linspace(0.2, 1, 41)]
    errs = np.stack([((w - fq(w, sc, b)[0]) ** 2).sum(1) for sc in cands]); return np.stack(cands)[errs.argmin(0), np.arange(len(w))]
near2 = lambda s: 2.0 ** np.round(np.log2(s))            # nearest power of two: may shrink the range and clip
up2 = lambda s: 2.0 ** np.ceil(np.log2(s))               # next power of two up: never clips, coarser step
def qat(b, scale_fn, steps, lr=3e-5, cosine=False):
    Ws = [W1t.copy(), W2t.copy()]; S = [scale_fn(mse_scale(w, b)) for w in Ws]; M = [np.zeros_like(w) for w in Ws]
    for t in range(steps):
        lr_t = lr * 0.5 * (1 + np.cos(np.pi * t / steps)) if cosine else lr
        (A, m1), (B_, m2) = fq(Ws[0], S[0], b), fq(Ws[1], S[1], b)
        pre = A @ X; h = np.maximum(0, pre); gy = 2 * (B_ @ h - Yt) / N
        g = [((B_.T @ gy) * (pre > 0)) @ X.T * m1, gy @ h.T * m2]                  # straight-through estimator
        for i in range(2): M[i] = 0.9 * M[i] + g[i]; Ws[i] -= lr_t * M[i]
    return sqnr(Yte, f(fq(Ws[0], S[0], b)[0], fq(Ws[1], S[1], b)[0], Xte))
free = lambda s: s
for b in (8, 4):
    print(f"W{b} PTQ: free scale {qat(b, free, 0):5.2f} dB | power of two, nearest {qat(b, near2, 0):5.2f} dB"
          f" | power of two, rounded up {qat(b, up2, 0):5.2f} dB")
for name, fn in (("free scale", free), ("2^n, rounded up", up2)):
    print(f"W4 QAT, {name:16s}: 300 steps {qat(4, fn, 300):5.2f} dB | 1500 steps constant LR {qat(4, fn, 1500):5.2f} dB"
          f" | 1500 steps cosine-decayed LR {qat(4, fn, 1500, cosine=True):5.2f} dB")
```

```text
batch   8, late layer, 7x7   : 1/sqrt(var) jitters 3.57% per step -> 61.5% of INT8 codes change every step  (folding with running stats: 0%)
batch  64, late layer, 7x7   : 1/sqrt(var) jitters 1.26% per step -> 36.7% of INT8 codes change every step  (folding with running stats: 0%)
batch   8, early layer, 56x56: 1/sqrt(var) jitters 0.45% per step -> 15.4% of INT8 codes change every step  (folding with running stats: 0%)
W8 PTQ: free scale 41.11 dB | power of two, nearest 23.54 dB | power of two, rounded up 37.70 dB
W4 PTQ: free scale 16.31 dB | power of two, nearest 14.75 dB | power of two, rounded up 14.01 dB
W4 QAT, free scale      : 300 steps 18.21 dB | 1500 steps constant LR 17.49 dB | 1500 steps cosine-decayed LR 18.99 dB
W4 QAT, 2^n, rounded up : 300 steps 15.23 dB | 1500 steps constant LR 13.01 dB | 1500 steps cosine-decayed LR 16.02 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Folding with batch variance makes 1/σ jitter by 1/√(2n) per step — 3.6% at batch 8 in a 7×7 layer — and with a frozen scale 62% of INT8 codes change every step (15% even in a 56×56 layer). Folding with running statistics removes it entirely. Rounding scales up to a power of two cost 3.4 dB at W8; rounding to the nearest power of two cost 17.6 dB, because the range can shrink by up to 29% and clip. In QAT at W4, a constant learning rate peaks early and ends lower (free scale: 18.2 dB at 300 steps, 17.5 dB at 1500; power-of-two: 15.2 → 13.0 dB, below the PTQ start of 14.0); cosine decay keeps the gains (19.0 dB and 16.0 dB) and lets power-of-two QAT almost match free-scale PTQ.</div>

### The jitter law

For $n$ Gaussian samples the sample variance has relative standard deviation $\sqrt{2/(n-1)}$, so the folding factor $1/\hat\sigma$ fluctuates by about

$$\frac{\operatorname{sd}(1/\hat\sigma)}{1/\sigma} \approx \frac{1}{\sqrt{2n}}, \qquad n = B \cdot H \cdot W.$$

A weight with code $q$ moves by about $|q|/\sqrt{2n}$ codes per step. INT8 codes reach 127, so any $n$ below a few thousand moves the large codes every step. Late layers have small spatial size and small batches are common in fine-tuning, which is the worst combination — and exactly why folding uses running statistics.

### Power-of-two scales

Rounding a scale $s$ up to $2^{\lceil \log_2 s \rceil}$ multiplies it by $2^u$ with $u \in [0, 1)$. The rounding noise power grows by $4^u$, so the SQNR loss is $6.02\,u$ dB — **3 dB on average** if $u$ is uniformly distributed and 6 dB at worst. Rounding to the nearest power of two caps the step-size loss at 3 dB, but for $u < 0$ the range shrinks to as little as $2^{-1/2} \approx 0.71$ of what calibration chose, clipping the top of the distribution. At 8 bits, where the calibrated range is close to the maximum, that clipping dominates (17.6 dB lost above). At 4 bits, where the MSE-optimal range already clips, nearest rounding is the better choice. QAT recovers part of either loss by moving weights to the new grid.

<details class="walk" id="walk-apot" data-walk="qat/apot"><summary>Powers of two: multiply by shifting</summary></details>

<div class="rung" data-r="4" data-t="QAT in PyTorch, end to end"></div>

## PT2E QAT

```python
# no-run — PT2E QAT for a CNN on an XNNPACK / Arm CPU target
import torch
from torchao.quantization.pt2e.quantize_pt2e import prepare_qat_pt2e, convert_pt2e
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer, get_symmetric_quantization_config)

q = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True, is_qat=True))
m = torch.export.export(model, (example,)).module()
m = prepare_qat_pt2e(m, q)                              # fake-quant + fused conv-BN with running-stat folding
opt = torch.optim.SGD(m.parameters(), lr=0.01 * base_lr, momentum=0.9, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_loader))
for epoch in range(epochs):
    if epoch >= 2: m.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)     # BN statistics frozen
    if epoch >= 3: m.apply(torch.ao.quantization.disable_observer)         # scales frozen
    for x, y in train_loader:
        loss = criterion(m(x), y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
m = convert_pt2e(m)                                      # integer reference model, ready for lowering
```

The epoch numbers follow PyTorch's QAT tutorials; scale them to your budget, keeping the order.

## Verifying the conversion

After conversion, run the fake-quant model and the converted model on the same batch and compare outputs in units of the output scale. A correct conversion differs by at most a code or two per element (rounding-order differences in requantization). Anything larger means the QAT graph and the deployed graph differ: a missed fusion, a different activation range, a weight range of [−128, 127] trained but [−127, 127] deployed.

## A QAT checklist

1. The quantizer config is the **target's**, not a generic default.
2. Conv–BN–activation patterns are **fused** in training exactly as the target fuses them.
3. Learning rate is **1–10% of the original**, decayed to zero; momentum and weight decay as in the original recipe.
4. BN statistics frozen after a few epochs; observers frozen one epoch later (or scales learned with LSQ).
5. Distillation from the float model as an extra loss if labels are scarce ([Chapter 13](./13_quantization_aware_distillation.md)).
6. The **best** checkpoint is kept and the integer model is verified against the fake-quant one.

<div class="callout pitfall"><span class="ct">QAT pitfalls</span><ul><li><b>Starting from scratch.</b> QAT initialized from random weights is slower and worse than QAT from the pretrained (ideally PTQ-calibrated) model.</li><li><b>Freezing too early.</b> Observers frozen at epoch 0 lock in scales calibrated before the weights moved.</li><li><b>Never freezing.</b> Without freezing, the last epochs train with batch statistics and moving scales that inference will not have.</li><li><b>Evaluating the fake-quant model only.</b> The number that matters is the converted model's, on the device.</li></ul></div>

<div class="rung" data-r="5" data-t="Where CNN QAT is going"></div>

## Beyond the classic recipe

- **Learned step sizes as the default.** LSQ and its successors make observer freezing moot by training the scales; most low-bit CNN results now use them ([Chapter 12](./12_qat_foundations.md)).
- **Oscillation control.** At 4 bits and below, weights that oscillate around a rounding boundary late in training degrade the result; oscillation dampening and iterative freezing of oscillating weights (Nagel et al., 2022) address it directly.
- **Distillation-first QAT.** Using the float model as teacher (QAD, [Chapter 13](./13_quantization_aware_distillation.md)) removes the need for labels and usually trains faster.
- **QAT for the target, automatically.** Vendor toolchains (AIMET, NNCF, ModelOpt) generate the target-exact simulation, so the "simulate the real arithmetic" rule is enforced by tooling rather than by hand.

<div class="callout frontier"><span class="ct">Open question</span>How short can QAT be? Several results recover most of the PTQ gap in a fraction of an epoch with a teacher and learned scales, which blurs the line between QAT and reconstruction-based PTQ (Chapter 11). Where exactly the cheaper method stops being enough is model-specific and not well mapped for modern CNNs.</div>

<div class="rung-end"></div>

## Key Takeaways

- QAT is the last rung: use it when the PTQ ladder fails, when bits drop below 8, or when the hardware's grid is awkward — and only with a training pipeline in hand.
- Start from the best PTQ model; fine-tune for a few epochs at 1–10% of the original learning rate, decayed to zero.
- Fold BatchNorm with running statistics (with the batch correction), then freeze BN statistics; freeze observers one epoch later, or learn scales with LSQ.
- Simulate the target exactly: symmetry, restricted range, power-of-two scales, fusions, per-layer bit-widths.
- Verify the converted integer model against the fake-quant model and keep the best checkpoint.

## Check yourself

<details class="check"><summary>Why does folding BatchNorm with batch statistics make the integer weight codes jitter?</summary><p>The folded weight is $W\gamma/\hat\sigma_B$, and $\hat\sigma_B$ changes every batch by about $1/\sqrt{2n}$ relative. With a fixed scale, a code $q$ moves by roughly $|q|/\sqrt{2n}$ per step, so large codes change constantly when $n$ is small.</p></details>

<details class="check"><summary>What is the expected SQNR cost of rounding a scale up to the next power of two, and why?</summary><p>About 3 dB on average (6 dB worst): the scale grows by $2^u$ with $u$ uniform in $[0, 1)$, noise power by $4^u$, i.e. $6.02u$ dB.</p></details>

<details class="check"><summary>Your QAT model is excellent in fake-quant and poor on the device. Name three likely causes.</summary><p>Any of: a fusion that differs between training and deployment; a different activation symmetry or range; weights trained on [−128, 127] but deployed on [−127, 127]; an op that runs in float on the device; different preprocessing.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | Simulated quantization; BatchNorm folding with running statistics and batch correction |
| Quantizing deep convolutional networks for efficient inference: A whitepaper | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | QAT recipe: BN freezing, observer freezing, learning rates |
| Learned Step Size Quantization | Esser et al., 2020 | [arXiv:1902.08153](https://arxiv.org/abs/1902.08153) | Learning scales instead of freezing observers |
| Overcoming Oscillations in Quantization-Aware Training | Nagel et al., 2022 | [arXiv:2203.11086](https://arxiv.org/abs/2203.11086) | Oscillation dampening and iterative weight freezing |
| Searching for MobileNetV3 | Howard et al., 2019 | [arXiv:1905.02244](https://arxiv.org/abs/1905.02244) | The architecture of the case study |
| torchvision quantized MobileNetV3-Large | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.quantization.mobilenet_v3_large.html) | QAT-produced INT8 weights: 73.004% vs 74.042% float top-1 |
| PyTorch 2 Export Quantization-Aware Training | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/tutorials/prototype/pt2e_quant_qat.html) | `prepare_qat_pt2e`, BN and observer freezing |
