---
title: "Chapter 12 — Quantization-Aware Training"
description: "Training through the quantizer: the straight-through estimator and its bias, fake-quant modules, learned quantizers derived (LSQ and its gradient scale, LSQ+, PACT, DSQ, TQT), BatchNorm folding during QAT, initialization from PTQ, learning-rate recipes, and the failure modes — oscillation, dead codes, BN drift — with a from-scratch experiment."
related:
  - { id: mo-qat, why: "QAT among the training-aware compression methods." }
  - { id: mo-kd, why: "Distillation, the usual companion of QAT." }
  - { id: pytorch, why: "Autograd and custom functions used to implement the STE." }
---

[← Back to Table of Contents](./README.md)

# Chapter 12 — Quantization-Aware Training

> *"Rounding has no useful gradient. QAT pretends it does, and the pretence works — mostly."*

<div class="rung" data-r="0" data-t="Practising with the clumsy gloves on"></div>

## Practising in the gloves you'll play in

A piano player is told that at the concert she'll have to wear thick winter gloves. Her fingers won't land exactly where she means them to — they'll slip to the nearest key in a clumsy way.

She could practise all year with bare hands and only put the gloves on the night of the concert. She'd play badly: everything she practised assumed perfect fingers.

Or she could **practise in the gloves**. At first it sounds awful. But slowly her hands learn to aim a little differently — to press where the glove will land on the right key. By concert night she plays well *in the gloves*.

That's quantization-aware training. Instead of training a model with perfect numbers and rounding it at the end, you train it while it's already being rounded, so it learns to work around the rounding.

There's a catch: rounding is like a staircase, and a staircase is flat almost everywhere. If you ask "which way should I move to do better?", a flat step says "it doesn't matter". So QAT uses a trick — it pretends the staircase is a smooth ramp when it asks that question, while still using the real staircase when it plays.

<div class="rung" data-r="1" data-t="Fake quantization in the forward pass, a smooth lie in the backward"></div>

## The trick in one picture

During QAT, every weight (and usually every activation) passes through a **fake-quantize** node in the forward pass: it is quantized and immediately dequantized, so the network computes with exactly the values it will have after deployment, still in floating point. The network keeps a full-precision **latent** copy of each weight; the optimizer updates the latent copy.

The backward pass needs the derivative of rounding, which is zero almost everywhere and undefined at the jumps. The **straight-through estimator** (STE) replaces it with 1 — as if rounding were the identity — inside the clipping range, and 0 outside it. The latent weight moves smoothly; the quantized weight jumps whenever the latent one crosses a decision boundary.

<div class="lab" data-lab="ste"><noscript>Interactive: the STE's forward staircase and backward ramp, and a latent weight trained toward a target between two grid points, oscillating across the decision boundary, with freezing and dampening remedies.</noscript></div>

Two improvements matter more than anything else: **learn the scales** (LSQ, PACT) instead of fixing them, and **keep the learning rate small**, because large steps make weights near a boundary flip back and forth every iteration.

<div class="rung" data-r="2" data-t="STE, learned quantizers and BatchNorm"></div>

## The straight-through estimator

For a quantizer $\hat{x} = s \cdot \operatorname{clamp}(\lfloor x/s \rceil, -Q_N, Q_P)$, the STE defines

$$\frac{\partial \hat{x}}{\partial x} \approx \begin{cases} 1 & -Q_N < x/s < Q_P \\ 0 & \text{otherwise.} \end{cases}$$

Inside the range, gradients pass through unchanged; outside, they are blocked, which tells the optimizer that pushing a clipped value further out is pointless. Bengio, Léonard and Courville named and analysed the estimator ([2013](https://arxiv.org/abs/1308.3432)); it had been used since Hinton's lectures on binary networks.

**Its bias.** The STE gradient is not the gradient of anything: no function of $x$ has the quantized forward value and an identity derivative. It is biased relative to the true gradient of the expected loss. Yin et al. showed that the "coarse gradient" it produces still correlates positively with the population gradient for suitable activation choices, so descent along it decreases the loss on average ([2019](https://arxiv.org/abs/1903.05662)) — the reason it works anyway.

<details class="walk" id="walk-qat" data-walk="qat/qat"><summary>Quantization-aware training: one step with fake quantization</summary></details>

## Learned quantizers

### LSQ: learning the step size

| | |
|---|---|
| **Introduced** | Esser et al., 2020 (arXiv:1902.08153) |
| **Class** | Quantization-aware training, learned step size |
| **Quantizes** | Weights and activations |
| **Typical bits** | 2–8 |
| **Granularity** | Per-tensor (paper); per-channel in later implementations |
| **Calibration** | Full training data |
| **Cost to apply** | A training run (fine-tuning budget) |
| **Runtime support** | Any integer target — the learned $s$ is just a scale |
| **Known failure modes** | Unstable without the gradient scale; poor initialization slows convergence |

LSQ makes the step $s$ a trainable parameter. With the STE applied to the rounding inside $\hat{x} = s \cdot \operatorname{round}(\operatorname{clip}(x/s, -Q_N, Q_P))$:

$$\frac{\partial \hat{x}}{\partial s} = \begin{cases} -\dfrac{x}{s} + \operatorname{round}\!\left(\dfrac{x}{s}\right) & -Q_N < x/s < Q_P \\[2mm] -Q_N & x/s \le -Q_N \\ Q_P & x/s \ge Q_P. \end{cases}$$

Inside the range, the gradient is the signed distance to the nearest grid point: values near a decision boundary pull hardest. Clipped values push the step outward with weight $Q_P$. LSQ then multiplies the step's gradient by

$$g = \frac{1}{\sqrt{N\,Q_P}},$$

where $N$ is the number of weights in the layer (or features, for activations). Without it, the step's gradient is a sum over $N$ elements and would be $\sqrt{N}$ times out of proportion to the weights' gradients; the factor makes the relative update size of $s$ comparable to that of a weight. LSQ initializes $s = 2\,\mathbb{E}|x| / \sqrt{Q_P}$.

<div class="lab" data-lab="lsq"><noscript>Interactive: LSQ gradient descent on the step size for Gaussian, Laplace or Student-t data at 2–8 bits, with and without LSQ's gradient scale, against the MSE-optimal step.</noscript></div>

<details class="walk" id="walk-lsq" data-walk="qat/lsq"><summary>LSQ: learn the step size together with the weights</summary></details>

### LSQ+, PACT, DSQ and TQT

| Method | What is learned | Gradient trick | Best for | Choose this when |
|---|---|---|---|---|
| **LSQ** ([2020](https://arxiv.org/abs/1902.08153)) | step $s$ | STE + gradient scale $1/\sqrt{NQ_P}$ | weights and ReLU activations | The default learned quantizer |
| **LSQ+** ([2020](https://arxiv.org/abs/2004.09576)) | step and offset (zero-point) | as LSQ; MSE-based initialization | Swish/H-swish activations with negative tails | Asymmetric activations |
| **PACT** ([2018](https://arxiv.org/abs/1805.06085)) | activation clip $\alpha$ in $y = \operatorname{clip}(x, 0, \alpha)$ | $\partial y/\partial \alpha = \mathbb{1}[x \ge \alpha]$, L2 on $\alpha$ | post-ReLU activations at 2–4 bits | You want only the clip learned |
| **DSQ** ([2019](https://arxiv.org/abs/1908.05033)) | soft staircase shape | tanh-based differentiable quantizer, sharpened over training | very low bits | Avoiding STE bias early in training |
| **TQT** ([2020](https://arxiv.org/abs/1903.08066)) | $\log_2$ of the threshold | gradient on $\log_2 t$, scales restricted to powers of two | shift-only hardware | Requantization must be a shift |

<details class="walk" id="walk-pact" data-walk="qat/pact"><summary>PACT: learn where the ReLU should stop</summary></details>

## BatchNorm during QAT

BatchNorm must be folded into the preceding weights before deployment ([Chapter 5](./05_graph_representation.md)), so the weights that QAT quantizes should be the **folded** weights. But during training, BatchNorm uses batch statistics that change every step. The standard solution, from Jacob et al. ([2018](https://arxiv.org/abs/1712.05877)) and Krishnamoorthi ([2018](https://arxiv.org/abs/1806.08342)):

1. Run the convolution once in float to compute the batch mean and variance.
2. Fold BatchNorm into the weights using the **running** statistics, $w_{\text{fold}} = \gamma w / \sigma_{\text{run}}$, and fake-quantize the folded weights.
3. Rescale the output by $\sigma_{\text{run}} / \sigma_{B}$ during training so the effective normalization still uses batch statistics; drop the correction once statistics are frozen.
4. After a few epochs, **freeze** the BatchNorm statistics and use the running values from then on.

PyTorch's fused QAT modules (`ConvBnReLU2d` in `torch.ao.nn.intrinsic.qat`) implement this, with `freeze_bn_stats()` for step 4. Skipping the folding simulation trains weights that differ from the ones that will be quantized at deployment.

## Recipes that work

| Knob | CNN classification | LLM (QAT/QAD) | Why |
|---|---|---|---|
| **Initialization** | from the trained FP model, scales from PTQ | from the trained FP model, scales from PTQ (or PTQ-quantized weights) | QAT is a fine-tune; starting from PTQ halves the work |
| **Learning rate** | 1–10% of the original peak, cosine decay | ~$10^{-5}$–$10^{-6}$ | large steps cause oscillation across decision boundaries |
| **Duration** | a few epochs (often 1–10% of original training) | $10^8$–$10^{10}$ tokens | diminishing returns beyond |
| **Observers / scales** | learned (LSQ) or frozen after warm-up | learned or fixed from PTQ | EMA observers drift; freeze them before the end |
| **BatchNorm** | simulated folding, freeze stats after ~1–2 epochs | n/a (LayerNorm/RMSNorm) | prevents stat drift from quantized activations |
| **Loss** | task loss, optionally + KD from FP teacher | KL to the FP model (QAD) | distillation gives a richer target ([Chapter 13](./13_quantization_aware_distillation.md)) |

<div class="callout practice"><span class="ct">The cost model</span>QAT is a training run: budget GPU-hours, a data pipeline and hyperparameter tuning like any fine-tune. Reach for it only after calibration, transforms and reconstruction have been tried — and expect most of the gain in the first fraction of an epoch.</div>

<div class="rung" data-r="3" data-t="A from-scratch QAT experiment"></div>

## QAT from scratch, measured

The experiment below quantizes a two-layer MLP student, initialized from its float teacher, and trains it to match the teacher's outputs (a distillation-style target, so no labels are needed). It compares round-to-nearest PTQ with QAT using the STE alone and the STE plus LSQ-learned per-row scales, all with SGD at a small learning rate — and then repeats both QAT variants at a learning rate ten times larger.

<details class="code-fold" markdown="1">
<summary>STE and LSQ quantization-aware training from scratch (63 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
D, Hd, O, N = 64, 128, 16, 2048
W1t, W2t = rng.standard_normal((Hd, D)) / np.sqrt(D), rng.standard_normal((O, Hd)) / np.sqrt(Hd)
X = rng.standard_normal((D, N)); Xte = rng.standard_normal((D, N))
teacher = lambda X: W2t @ np.maximum(0, W1t @ X)
Yt, Yte = teacher(X), teacher(Xte)
def sqnr(a, ah): return 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())

def fq(W, s, b):                                   # per-row symmetric fake quant; returns W_hat and STE masks
    Qp = 2 ** (b - 1) - 1; Qn = Qp + 1
    v = W / s; q = np.clip(np.round(v), -Qn, Qp)
    inside = (v > -Qn) & (v < Qp)
    ds = np.where(inside, q - v, q)                # LSQ: d(W_hat)/ds = round(v) - v inside, the clip level outside
    return q * s, inside, ds, q

def mse_scale(w, b):                               # per-row grid search for the MSE-optimal clip
    Qp = 2 ** (b - 1) - 1; best = None
    for frac in np.linspace(0.2, 1.0, 41):
        sc = np.abs(w).max(1, keepdims=True) * frac / Qp
        err = ((w - np.clip(np.round(w / sc), -Qp - 1, Qp) * sc) ** 2).sum(1, keepdims=True)
        best = (err, sc) if best is None else (np.minimum(best[0], err), np.where(err < best[0], sc, best[1]))
    return best[1]

def run(b, steps, learn_s, lr=3e-5):
    W = [W1t.copy(), W2t.copy()]
    s = [mse_scale(w, b) for w in W]                                # per-row MSE-optimal initial step
    m = [np.zeros_like(p) for p in W + s]
    flips, prev = 0, None
    for t in range(steps + 1):
        (W1h, in1, ds1, q1), (W2h, in2, ds2, q2) = fq(W[0], s[0], b), fq(W[1], s[1], b)
        if t == steps: break
        pre = W1h @ X; h = np.maximum(0, pre); y = W2h @ h
        gy = 2 * (y - Yt) / N
        gW2h = gy @ h.T; gh = W2h.T @ gy; gpre = gh * (pre > 0); gW1h = gpre @ X.T
        grads = [gW1h * in1, gW2h * in2]                            # straight-through estimator
        if learn_s:
            for gWh, ds, w in ((gW1h, ds1, W[0]), (gW2h, ds2, W[1])):
                g = 1 / np.sqrt(w.shape[1] * (2 ** (b - 1) - 1))      # LSQ gradient scale
                grads.append((gWh * ds).sum(1, keepdims=True) * g)
        else:
            grads += [np.zeros_like(s[0]), np.zeros_like(s[1])]
        params = W + s
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + g                               # SGD with momentum
            p -= lr * m[i]
            if i >= 2: np.maximum(p, 1e-6, out=p)
        cur = np.concatenate([q1.ravel(), q2.ravel()])
        if prev is not None and t > steps // 2: flips += (cur != prev).sum()
        prev = cur
    Wq = [fq(W[0], s[0], b)[0], fq(W[1], s[1], b)[0]]
    out = Wq[1] @ np.maximum(0, Wq[0] @ Xte)
    n_w = W[0].size + W[1].size
    return sqnr(Yte, out), flips / n_w / max(1, steps // 2)

print(f"{'':6s}{'PTQ (RTN)':>12s}{'QAT, STE':>12s}{'QAT, +LSQ':>12s}{'STE, 10x LR':>13s}{'LSQ, 10x LR':>13s}")
for b in (4, 3, 2):
    ptq, _ = run(b, 0, False)
    ste, _ = run(b, 1500, False)
    lsq, _ = run(b, 1500, True)
    ste_hi, flips = run(b, 1500, False, lr=3e-4)
    lsq_hi, _ = run(b, 1500, True, lr=3e-4)
    print(f"{b}-bit {ptq:10.2f} dB{ste:9.2f} dB{lsq:9.2f} dB{ste_hi:10.2f} dB{lsq_hi:10.2f} dB   (code flips/weight/step at 10x LR: {flips:.3f})")
```

```text
         PTQ (RTN)    QAT, STE   QAT, +LSQ  STE, 10x LR  LSQ, 10x LR
4-bit      17.54 dB    17.15 dB    19.49 dB      9.98 dB     18.82 dB   (code flips/weight/step at 10x LR: 0.055)
3-bit      11.74 dB    11.85 dB    14.09 dB      8.00 dB     13.98 dB   (code flips/weight/step at 10x LR: 0.050)
2-bit       5.54 dB     8.42 dB     8.65 dB      4.35 dB      9.13 dB   (code flips/weight/step at 10x LR: 0.042)
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>At the small learning rate, STE training with fixed scales roughly preserves the PTQ starting point at 4 and 3 bits and gains about 3 dB at 2 bits; learning the scales with LSQ gains 2–3 dB at every width. Ten times the learning rate is where the failure mode shows: about 5% of all weights change their quantized code on every step late in training, and fixed-scale QAT ends <em>below</em> the PTQ model it started from, while LSQ holds most of its gain. Learning the scale makes QAT robust; a small step size makes it work at all.</div>

## Why weights oscillate

Consider one latent weight $w$ whose ideal value $w^*$ lies between grid points $q_1 < w^* < q_2$, closer to $q_1$ but with the boundary $m = (q_1 + q_2)/2$ not far away. With $\hat{w} = q_1$, the STE gradient of $(\hat{w} - w^*)^2$ is $2(q_1 - w^*) < 0$, so $w$ increases. Once $w$ crosses $m$, $\hat{w} = q_2$ and the gradient $2(q_2 - w^*) > 0$ pushes $w$ back. The latent weight is trapped in a band around $m$ of width set by the learning rate, and $\hat{w}$ flips between $q_1$ and $q_2$ every few steps. Its time-average sits between the two grid points — close to $w^*$ — but the deployed model takes a single snapshot of it, which is one of the two, chosen by when training happened to stop. Nagel et al. measured that a sizeable fraction of weights oscillate this way in low-bit QAT of efficient networks, and that the oscillations also corrupt BatchNorm statistics ([2022](https://arxiv.org/abs/2203.11086)). Two remedies:

- **Oscillation dampening:** add $\lambda \sum (w - \hat{w})^2$ to the loss, pulling latent weights toward their grid points and away from boundaries.
- **Iterative freezing:** track how often each weight's code flips; freeze weights whose flip frequency exceeds a threshold at their most frequent code.

<details class="walk" id="walk-dampen" data-walk="qat/dampen"><summary>Oscillation: a weight that cannot settle, and how to calm it</summary></details>

<div class="rung" data-r="4" data-t="QAT in PyTorch and TorchAO"></div>

## QAT in code

A fake-quantize node with the STE is a few lines of autograd; the libraries add learned scales, BatchNorm handling and conversion to a deployable model.

```python
# no-run
import torch

class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, qmin, qmax):
        q = torch.clamp(torch.round(x / s), qmin, qmax)
        ctx.save_for_backward(x, s); ctx.qmin, ctx.qmax = qmin, qmax
        return q * s
    @staticmethod
    def backward(ctx, g):
        x, s = ctx.saved_tensors
        inside = (x / s > ctx.qmin) & (x / s < ctx.qmax)
        return g * inside, None, None, None        # STE for x; s fixed (LSQ adds its gradient here)

# TorchAO: QAT for int8 dynamic activations x int4 weights, then convert for inference
from torchao.quantization.qat import Int8DynActInt4WeightQATQuantizer
qat = Int8DynActInt4WeightQATQuantizer(groupsize=32)
model = qat.prepare(model)           # inserts fake quantization
train(model)                         # your usual training loop, small LR
model = qat.convert(model)           # real quantized weights
```

TorchAO's newer `QATConfig` API wraps the same prepare/convert steps around any of its post-training configs; check the version you have. For CNNs on edge targets, the vendor toolkits (AIMET's `QuantizationSimModel`, TensorFlow Model Optimization's `quantize_model`, NNCF) provide QAT with the target's exact constraints baked in.

| Failure mode | Symptom | Diagnostic | Fix |
|---|---|---|---|
| **Oscillation** | validation accuracy noisy, depends on the exact stopping step | count code flips per weight per epoch | lower LR; dampening loss; iterative freezing |
| **Dead codes** | some grid levels never used; activations collapse | histogram of codes per layer | re-initialize scales (MSE/LSQ init); learn offsets (LSQ+) |
| **BatchNorm drift** | train accuracy fine, eval accuracy poor | compare BN running stats before/after QAT | simulated folding; freeze BN stats early |
| **Scale explosion** | loss spikes, $s$ grows without bound | log scales per layer | LSQ gradient scale; clamp $s$; lower LR on scales |
| **Overfitting a small fine-tune set** | train loss falls, held-out task drops | held-out eval each epoch | distill from the FP model on more data (QAD) |

<div class="rung" data-r="5" data-t="QAT at LLM scale"></div>

## QAT for large models

- **Distillation replaces the task loss.** For LLMs, matching the full-precision model's output distribution (QAD) recovers accuracy better than continued pretraining or SFT on a task loss, and does not erase post-training behaviour such as instruction following or RL-tuned reasoning ([Chapter 13](./13_quantization_aware_distillation.md)).
- **Train the scales, not the weights.** EfficientQAT's second stage trains only the step sizes end-to-end after a block-wise stage, cutting the memory of QAT for 70B models to a fraction ([Chapter 32](./32_quantized_finetuning.md)).
- **The low-bit frontier is QAT territory.** ParetoQ maps how 1–4-bit QAT scales with tokens and finds a transition between 2 and 3 bits in how much the weights change from their full-precision values ([Chapter 30](./30_extreme_low_bit.md)).

<div class="callout frontier"><span class="ct">Open question</span>The STE is a heuristic with a decades-old pedigree and no complete theory. Better gradient estimators — stochastic relaxations, proximal methods, learned surrogates — keep appearing, but none has displaced the STE plus learned scales in production QAT.</div>

<details class="walk" id="walk-llmqat" data-walk="qat/llmqat"><summary>QAT for language models: block by block, then the steps alone</summary></details>

<details class="walk" id="walk-paretoq" data-walk="qat/paretoq"><summary>ParetoQ: one budget, more weights or more bits?</summary></details>

<div class="rung-end"></div>

## Key Takeaways

- QAT computes the forward pass with fake-quantized values and updates full-precision latent weights; the STE passes gradients through rounding as if it were the identity inside the clip range.
- The STE is biased but correlates with the true descent direction, which is why it works.
- LSQ learns the step size with gradient $\operatorname{round}(x/s) - x/s$ inside the range and $\pm Q$ at the clip points, scaled by $1/\sqrt{N Q_P}$; learned scales are the single biggest improvement over fixed-scale QAT.
- BatchNorm must be folded with running statistics during QAT and its statistics frozen partway through.
- Start from PTQ, use 1–10% of the original learning rate, and expect weights near decision boundaries to oscillate if steps are large; dampening and freezing fix it.

## Check yourself

<details class="check"><summary>What does LSQ's step-size gradient do for a value exactly on a grid point?</summary><p>$\operatorname{round}(x/s) - x/s = 0$: it contributes nothing. Values midway between grid points contribute $\pm 0.5$, the most.</p></details>

<details class="check"><summary>Why does QAT with a high learning rate end below its PTQ starting point in the experiment?</summary><p>Large steps carry many latent weights across decision boundaries each iteration; the quantized weights flip between neighbouring codes, and the snapshot taken at the end is a noisy one. The STE's coarse gradient cannot see the jumps it causes.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Estimating or Propagating Gradients Through Stochastic Neurons | Bengio, Léonard, Courville, 2013 | [arXiv:1308.3432](https://arxiv.org/abs/1308.3432) | The straight-through estimator |
| Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets | Yin et al., 2019 | [arXiv:1903.05662](https://arxiv.org/abs/1903.05662) | Why the biased STE gradient still descends |
| Learned Step Size Quantization | Esser et al., 2020 | [arXiv:1902.08153](https://arxiv.org/abs/1902.08153) | LSQ gradient and gradient scale |
| LSQ+ | Bhalgat et al., 2020 | [arXiv:2004.09576](https://arxiv.org/abs/2004.09576) | Learned offsets, MSE initialization |
| PACT | Choi et al., 2018 | [arXiv:1805.06085](https://arxiv.org/abs/1805.06085) | Learned activation clipping |
| Differentiable Soft Quantization | Gong et al., 2019 | [arXiv:1908.05033](https://arxiv.org/abs/1908.05033) | Soft staircase quantizer |
| Trained Quantization Thresholds | Jain et al., 2020 | [arXiv:1903.08066](https://arxiv.org/abs/1903.08066) | Power-of-two thresholds trained in log space |
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | BatchNorm folding during QAT |
| Quantizing deep convolutional networks for efficient inference: A whitepaper | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | QAT recipes, BN freezing |
| Overcoming Oscillations in Quantization-Aware Training | Nagel et al., 2022 | [arXiv:2203.11086](https://arxiv.org/abs/2203.11086) | Oscillation analysis, dampening and freezing |
| TorchAO QAT | PyTorch | [docs.pytorch.org/ao](https://docs.pytorch.org/ao/stable/) | QAT prepare/convert APIs |
