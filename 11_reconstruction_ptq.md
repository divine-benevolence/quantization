---
title: "Chapter 11 — Layer-wise Reconstruction PTQ"
description: "Optimizing quantization against what a layer computes rather than what it stores: the reconstruction objective and why it beats round-to-nearest, AdaRound's learned rounding with the rectified sigmoid and annealed regularizer, AdaQuant, BRECQ's block-wise reconstruction, QDrop, and the Optimal Brain Surgeon lineage through OBQ to GPTQ."
related:
  - { id: mo-ptq, why: "AdaRound and BRECQ as stackable PTQ techniques." }
  - { id: mo-llm, why: "GPTQ, the reconstruction method that scaled to LLMs." }
  - { id: math, why: "Second-order Taylor expansions and Hessians." }
---

[← Back to Table of Contents](./README.md)

# Chapter 11 — Layer-wise Reconstruction PTQ

> *"Round-to-nearest minimizes the wrong error. Reconstruction minimizes the one the next layer sees."*

<div class="rung" data-r="0" data-t="Rounding the bill so the total comes out right"></div>

## Rounding the shopping bill

You buy five things: 1.40, 2.40, 3.40, 4.40 and 5.40. You're only allowed to write whole numbers on the receipt. If you round each price to the nearest whole number, you write 1, 2, 3, 4 and 5 — and the total comes to 15, when the real total was 17. Each rounding was as good as it could be, but they all went the **same way**, and together they add up to a big mistake.

A cleverer way: round **some** prices up and some down, so that the mistakes cancel. Write 1, 3, 3, 5, 5. Now some prices are further from the truth than before — 2.40 became 3 — but the total is 17, exactly right.

A layer in a neural network is a giant version of this receipt: it multiplies each weight by an input and adds everything up. What matters is not whether each weight is rounded as closely as possible, but whether the **sums** come out right. Reconstruction methods choose which way to round each weight so that the layer's output — the total — is as accurate as possible.

<div class="rung" data-r="1" data-t="Optimize the output, not the weights"></div>

## The picture: errors that cancel

Round-to-nearest treats every weight on its own: each one moves to its closest grid point, and the errors land wherever they land. But the layer adds up many weight-times-input products, and errors on weights that share correlated inputs either reinforce or cancel. Reconstruction methods measure the layer's **output error** on a few hundred real inputs and choose the quantized weights to make that error small.

<div class="mapping">
<div class="m-h"><span>Method</span><span></span><span>What it is allowed to change</span></div>
<div><span class="m-s">AdaRound</span><span class="m-a">→</span><span class="m-t">only whether each weight rounds up or down</span></div>
<div><span class="m-s">AdaQuant</span><span class="m-a">→</span><span class="m-t">the weights and quantization parameters, continuously</span></div>
<div><span class="m-s">BRECQ</span><span class="m-a">→</span><span class="m-t">rounding, but judged on a whole block's output</span></div>
<div><span class="m-s">QDrop</span><span class="m-a">→</span><span class="m-t">rounding, with activation quantization randomly switched off during the search</span></div>
<div><span class="m-s">OBQ / GPTQ</span><span class="m-a">→</span><span class="m-t">the remaining full-precision weights, updated to absorb each quantized weight's error</span></div>
</div>

The surprising and important result: the quantized weights end up **further** from the original weights than round-to-nearest's, while the layer's output ends up **closer** to the original output. The lab shows it live.

<div class="lab" data-lab="adaround"><noscript>Interactive: AdaRound optimizing up/down rounding decisions for a 16 × 32 layer on 192 calibration inputs, plotting output SQNR of nearest, soft and hard rounding over iterations and the distribution of the rounding variables.</noscript></div>

<div class="rung" data-r="2" data-t="AdaRound, AdaQuant, BRECQ, QDrop, OBQ"></div>

## The reconstruction objective

For a linear layer with weights $W$ and calibration inputs $X$ (columns are samples), the reconstruction objective is

$$\min_{\hat{W} \in \mathcal{G}}\; \left\|W X - \hat{W} X\right\|_F^2,$$

where $\mathcal{G}$ is the set of weight matrices representable on the quantization grid. [Chapter 8](./08_method_taxonomy.md) showed that this is the second-order Taylor estimate of the loss increase when the Hessian is approximated block-diagonally per layer. Writing $\Delta W = \hat{W} - W$, it equals $\operatorname{tr}(\Delta W\, XX^\top \Delta W^\top)$: round-to-nearest minimizes $\operatorname{tr}(\Delta W \Delta W^\top)$, which is the same thing only if $XX^\top$ is a multiple of the identity — uncorrelated inputs of equal variance. Real activations are neither.

## AdaRound: rounding as a learned binary decision

| | |
|---|---|
| **Introduced** | Nagel et al., 2020 (arXiv:2004.10568) |
| **Class** | Post-training, reconstruction-based |
| **Quantizes** | Weights (activations calibrated separately) |
| **Typical bits** | 4 (2–8) |
| **Granularity** | Per-channel scale, fixed before optimization |
| **Calibration** | ~1,024 unlabeled samples (images) |
| **Cost to apply** | Minutes to an hour for a ResNet on one GPU |
| **Runtime support** | Any — produces ordinary integer weights |
| **Known failure modes** | Overfits tiny calibration sets; ignores inter-layer error unless reconstructed sequentially |

AdaRound keeps the scale $s$ fixed (from min–max or MSE) and restricts each weight to the grid point just below or just above it:

$$\hat{W} = s \cdot \operatorname{clamp}\!\left(\left\lfloor \frac{W}{s} \right\rfloor + h(V),\; q_{\min},\; q_{\max}\right),$$

where $h(V) \in [0, 1]$ is a continuous relaxation of the up/down choice, parameterized by a free variable $V$ per weight. The relaxation is the **rectified sigmoid**

$$h(V) = \operatorname{clip}\!\left(\sigma(V)(\zeta - \gamma) + \gamma,\ 0,\ 1\right), \qquad \zeta = 1.1,\ \gamma = -0.1.$$

Stretching the sigmoid past $[0, 1]$ and clipping lets $h$ reach exactly 0 or 1 with finite $V$ and non-vanishing gradient nearby. To push every $h$ to a binary value by the end, AdaRound adds a regularizer

$$f_{\text{reg}}(V) = \sum_{i,j} \left(1 - \left|2h(V_{ij}) - 1\right|^{\beta}\right),$$

which is zero only when every $h$ is 0 or 1. The exponent $\beta$ is **annealed** from about 20 down to 2: at high $\beta$ the penalty is flat except near 0.5, so variables move freely; at low $\beta$ it pulls everything toward the ends. The full objective is $\|WX - \hat{W}X\|_F^2 + \lambda f_{\text{reg}}(V)$, optimized with Adam for on the order of $10^4$ iterations per layer.

<div class="callout practice"><span class="ct">Asymmetric reconstruction: use quantized inputs</span><p>Reconstructing each layer against the float output of a float input ignores the error that earlier quantized layers already introduced. AdaRound's "asymmetric" variant feeds the layer the <em>quantized</em> network's input $\hat{X}$ and targets the float output: $\min \|WX - \hat{W}\hat{X}\|^2$. Each layer then partly corrects its predecessors' errors. Every serious implementation does this sequentially, layer by layer.</p></div>

<details class="walk" id="walk-adaround" data-walk="ptq/adaround"><summary>AdaRound: learn which weights to round up</summary></details>

## AdaQuant

| | |
|---|---|
| **Introduced** | Hubara et al., 2021 (arXiv:2006.10518) |
| **Class** | Post-training, reconstruction-based |
| **Quantizes** | Weights and activations |
| **Typical bits** | 4–8 |
| **Granularity** | Per-channel |
| **Calibration** | ~1,000 samples |
| **Cost to apply** | Minutes per model |
| **Runtime support** | Any |
| **Known failure modes** | Free weight updates overfit small calibration sets more than AdaRound's binary choices |

AdaQuant drops AdaRound's restriction: it optimizes the weights themselves (and the quantization step sizes) continuously against the layer's output, with a straight-through estimator through the rounding. It then solves an integer program to choose per-layer bit-widths under a budget, and re-tunes BatchNorm statistics. More freedom fits better and overfits more.

<details class="walk" id="walk-adaquant" data-walk="ptq/adaquant"><summary>AdaQuant: let the weights move as well</summary></details>

## BRECQ: reconstruct blocks, not layers

| | |
|---|---|
| **Introduced** | Li et al., 2021 (arXiv:2102.05426) |
| **Class** | Post-training, reconstruction-based |
| **Quantizes** | Weights and activations |
| **Typical bits** | 2–4 weights, 4–8 activations |
| **Granularity** | Per-channel |
| **Calibration** | ~1,024 samples |
| **Cost to apply** | Under an hour for ResNet-scale models |
| **Runtime support** | Any |
| **Known failure modes** | Block boundaries must be chosen; cost grows with block size |

Layer-wise reconstruction assumes the loss Hessian is block-diagonal **per layer** — that errors in different layers do not interact. Within a residual block they do. BRECQ reconstructs the **output of a whole block** (a residual unit or a transformer block), keeping the intra-block interactions, and weights the output error by the diagonal of the Fisher information (squared gradients of the loss with respect to the block output), so output dimensions that matter to the loss count more. It is the reconstruction analogue of the hierarchy in [Chapter 8](./08_method_taxonomy.md): one step closer to the full loss. BRECQ made 2-bit-weight, 4-bit-activation ResNets viable without retraining.

## QDrop: randomly dropping activation quantization

| | |
|---|---|
| **Introduced** | Wei et al., 2022 (arXiv:2203.05740) |
| **Class** | Post-training, reconstruction-based |
| **Quantizes** | Weights and activations |
| **Typical bits** | W2–W4, A2–A4 |
| **Granularity** | Per-channel |
| **Calibration** | ~1,024 samples |
| **Cost to apply** | Same as BRECQ |
| **Runtime support** | Any |
| **Known failure modes** | Little benefit at 8 bits |

When weights are reconstructed with activations already quantized, the weights fit the specific activation noise seen during calibration. QDrop randomly replaces quantized activations with their float values (element-wise, with probability 0.5) during reconstruction, so the weights are tuned for a neighbourhood of activation perturbations — a flatter optimum that generalizes to unseen inputs. It is the reconstruction analogue of dropout, and it matters most at very low activation bit-widths.

<details class="walk" id="walk-brecq" data-walk="ptq/brecq"><summary>BRECQ and QDrop: judge a whole block, and train with half-quantized inputs</summary></details>

## The Optimal Brain Surgeon lineage

The second family of reconstruction methods does not learn anything. It solves the reconstruction objective greedily, in closed form, using the Hessian of the layer objective.

For one output row $w$ of the layer, the objective is the quadratic $\|wX - \hat{w}X\|^2 = (\hat{w} - w) H (\hat{w} - w)^\top / 2$ with $H = 2XX^\top$. **Optimal Brain Surgeon** (Hassibi and Stork, 1993) answered: if one weight $w_q$ must be set to a fixed value $v$ (for pruning, $v = 0$), how should all the *other* weights change to compensate, and what does it cost? Minimizing the quadratic subject to $\hat{w}_q = v$ gives

$$\delta w = -\frac{w_q - v}{[H^{-1}]_{qq}}\; H^{-1}_{:,q}, \qquad \Delta\mathcal{L} = \frac{(w_q - v)^2}{2\,[H^{-1}]_{qq}}.$$

**OBQ** (Frantar and Alistarh, 2022) applied this to quantization: repeatedly pick the not-yet-quantized weight whose quantization costs least, $\arg\min_q (\operatorname{quant}(w_q) - w_q)^2 / [H^{-1}]_{qq}$, set it to its grid value, update all remaining weights by $\delta w$, and remove its row and column from $H^{-1}$. It is exact in its greedy steps and very accurate, but $O(d_{\text{col}}^3)$ per row with a different order per row — too slow for LLM layers with $d = 8192$ columns and thousands of rows.

**GPTQ** made it scale with three changes: quantize columns in the **same order for every row** (so one $H^{-1}$ serves all rows), process them in **lazy batches** of 128 to make the updates GPU-friendly, and replace repeated inverse updates with a **Cholesky factorization** of $H^{-1}$ computed once. The full derivation is in [Chapter 24](./24_gptq.md).

| Method | What is optimized | How | Cost | Data | Choose this when |
|---|---|---|---|---|---|
| **AdaRound** | up/down decision per weight | gradient descent on a relaxation | ~minutes per layer | ~1k samples | CNNs, 4 bits, accuracy matters |
| **AdaQuant** | weights and step sizes | gradient descent | similar | ~1k samples | You also want bit allocation |
| **BRECQ** | rounding per block | gradient descent, Fisher-weighted | larger blocks, more cost | ~1k samples | 2–3-bit weights, low-bit activations |
| **QDrop** | rounding per block, randomized activations | gradient descent | as BRECQ | ~1k samples | Low-bit activations |
| **OBQ** | each weight's value, greedy | closed-form OBS updates | $O(d^3)$ per row | ~1k samples | Small layers, maximal accuracy |
| **GPTQ** | column-by-column, greedy | closed-form, Cholesky, lazy batches | minutes for a 7B LLM | ~128 sequences | LLMs and any large layer |

<details class="walk" id="walk-obq" data-walk="ptq/obq"><summary>Optimal Brain Quantizer: fix the cheapest weight, repair the rest, repeat</summary></details>

<div class="rung" data-r="3" data-t="AdaRound from scratch, and what it measures"></div>

## AdaRound, implemented and measured

The code below implements AdaRound exactly as described — fixed per-channel scale, rectified sigmoid, warm-up without the regularizer, $\beta$ annealed from 20 to 2, Adam — on a 32 × 64 layer with correlated, unequal-variance inputs, and compares it with round-to-nearest in both weight space and output space.

<details class="code-fold" markdown="1">
<summary>AdaRound from scratch in NumPy (39 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
O, K, N = 32, 64, 1024
f = rng.standard_normal(N)                                   # a shared factor makes inputs correlated
X = (0.7 * f + 0.71 * rng.standard_normal((K, N))) * np.exp(0.5 * rng.standard_normal((K, 1)))
W = rng.standard_normal((O, K)) * 0.05
Y = W @ X
def sqnr(a, ah): return 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())

def adaround(W, X, bits, iters=2000, lam=0.01, lr=1e-2, zeta=1.1, gamma=-0.1):
    qm = 2 ** (bits - 1) - 1
    s = np.abs(W).max(1, keepdims=True) / qm                  # per-channel scale, fixed (min-max)
    Wf = np.floor(W / s)
    rest = np.clip(W / s - Wf, 0.01, 0.99)
    V = -np.log((zeta - gamma) / (rest - gamma) - 1)        # init so that h(V) = fractional part
    m = v = np.zeros_like(V)
    sig = lambda V: 1 / (1 + np.exp(-V))
    h = lambda V: np.clip(sig(V) * (zeta - gamma) + gamma, 0, 1)
    for t in range(iters):
        beta = 20 - 18 * min(1, t / (0.8 * iters))            # anneal 20 -> 2
        What = s * np.clip(Wf + h(V), -qm - 1, qm)
        G = 2 * (What - W) @ X @ X.T / X.shape[1]              # d/dW_hat of ||(W_hat - W) X||^2 / N
        sv = sig(V); hv = sv * (zeta - gamma) + gamma
        dh = np.where((hv > 0) & (hv < 1), sv * (1 - sv) * (zeta - gamma), 0)
        grad = G * s * dh
        if t > 0.2 * iters:                                   # warm start without the regularizer
            u = 2 * np.clip(hv, 0, 1) - 1
            grad += lam * (-beta * np.abs(u) ** (beta - 1) * np.sign(u) * 2) * dh
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
        V -= lr * (m / (1 - 0.9 ** (t + 1))) / (np.sqrt(v / (1 - 0.999 ** (t + 1))) + 1e-8)
    hard = s * np.clip(Wf + (h(V) >= 0.5), -qm - 1, qm)
    nearest = s * np.clip(np.round(W / s), -qm - 1, qm)
    return nearest, hard, np.mean(np.abs(hard - nearest) > 1e-12), np.mean((h(V) > 0.01) & (h(V) < 0.99))

for bits in (4, 3, 2):
    nearest, hard, flipped, undecided = adaround(W, X, bits)
    print(f"{bits}-bit  nearest: weight SQNR {sqnr(W, nearest):5.2f} dB, output SQNR {sqnr(Y, nearest @ X):5.2f} dB"
          f"  |  AdaRound: weight {sqnr(W, hard):5.2f} dB, output {sqnr(Y, hard @ X):5.2f} dB"
          f"  |  {100 * flipped:4.1f}% rounded away from nearest, {100 * undecided:.1f}% undecided")
```

```text
4-bit  nearest: weight SQNR 19.19 dB, output SQNR 19.31 dB  |  AdaRound: weight 18.68 dB, output 22.39 dB  |   7.7% rounded away from nearest, 0.0% undecided
3-bit  nearest: weight SQNR 11.87 dB, output SQNR 12.55 dB  |  AdaRound: weight 11.44 dB, output 15.06 dB  |   6.7% rounded away from nearest, 0.0% undecided
2-bit  nearest: weight SQNR  2.92 dB, output SQNR  4.31 dB  |  AdaRound: weight  2.60 dB, output  5.93 dB  |   5.1% rounded away from nearest, 2.6% undecided
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>At every bit-width AdaRound makes the <em>weights</em> about half a decibel worse and the <em>outputs</em> 1.6–3.1 dB better than round-to-nearest. It does so by rounding only 5–8% of the weights away from their nearest grid point — the ones whose errors, given the input correlations, can be traded against each other. The regularizer drives every rounding variable to 0 or 1 except at 2 bits, where a few percent remain undecided at the end and are resolved by thresholding.</div>

## Why a fixed scale is enough

AdaRound optimizes only the rounding direction and never the scale. That looks like a severe restriction, but the expected-error argument says it is not: changing one weight from its nearest grid point to the other neighbour changes it by at most $s$, and with thousands of such binary choices per row, the reachable set of $\hat{W}$ is combinatorially large — $2^{K}$ per row — and dense near $W$. Choosing among them is a binary quadratic program in the rounding variables $r \in \{0, 1\}^{K}$:

$$\min_{r}\; (\lfloor W/s \rfloor + r - W/s)\, H\, (\lfloor W/s \rfloor + r - W/s)^\top,$$

NP-hard in general, which is why AdaRound relaxes and anneals, and why OBQ and GPTQ solve it greedily.

<div class="rung" data-r="4" data-t="Running reconstruction PTQ"></div>

## Reconstruction in the toolkits

```python
# no-run
# AIMET (Qualcomm): AdaRound for a PyTorch model
from aimet_torch.adaround.adaround_weight import Adaround, AdaroundParameters
params = AdaroundParameters(data_loader=calib_loader, num_batches=32, default_num_iterations=10000)
model = Adaround.apply_adaround(model, dummy_input, params, path="./ada", filename_prefix="model",
                                default_param_bw=4)

# llm-compressor: GPTQ, the reconstruction method used for LLMs
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
oneshot(model=model, dataset="open_platypus", num_calibration_samples=512, max_seq_length=2048,
        recipe=GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]))
```

| Setting | Method | Calibration | Expected outcome | Choose this when |
|---|---|---|---|---|
| **CNN, W8A8** | rarely needed; calibration + CLE suffices | 500–1,000 images | within ~1% of FP32 for most models | Default CNN INT8 |
| **CNN, W4A8** | AdaRound | ~1,000 images | large recovery over RTN at 4 bits | Weight memory is tight |
| **CNN, W2–3 / A4** | BRECQ or QDrop | ~1,000 images | the only PTQ that works here | Extreme compression without training |
| **LLM, W4A16** | GPTQ (or AWQ) | 128–512 sequences | close to FP16 on most models | Standard 4-bit LLM weights |
| **LLM, W4A4** | rotation + GPTQ, or OmniQuant | 128–800 sequences | near W4A16 with rotations | Integer W4A4 serving |

<div class="callout pitfall"><span class="ct">Reconstruction pitfalls</span><ul><li><b>Overfitting the calibration set.</b> Reconstruction methods optimize thousands of free variables per layer against a few hundred samples. Check output error on held-out data; AdaQuant and BRECQ are more prone than AdaRound.</li><li><b>Float inputs during reconstruction.</b> Reconstructing every layer against float inputs ignores accumulated error; use quantized inputs from the already-quantized prefix.</li><li><b>Activation quantization fitted after weight reconstruction.</b> The order matters: decide activation ranges before reconstructing weights, or reconstruct with activations quantized (QDrop).</li></ul></div>

<div class="rung" data-r="5" data-t="Reconstruction at LLM scale"></div>

## Where reconstruction is going

- **From layers to the whole model, cheaply.** Block reconstruction (BRECQ, OmniQuant, EfficientQAT's first stage) sits between layer-wise PTQ and full QAT. With LLMs, QAD against the float model is effectively "whole-model reconstruction" and has become affordable.
- **Better Hessians.** GPTQ's $H = 2XX^\top$ ignores how the layer's output error propagates to the loss. Variants weight the Hessian by output sensitivity or account for error from earlier quantized layers; the OBS framework accommodates both.
- **Reconstruction for vector codebooks.** AQLM, QuIP# and QTIP combine codebook quantization with reconstruction-style objectives: the grid becomes learned vectors, the objective stays $\|WX - \hat{W}X\|^2$.

<div class="callout frontier"><span class="ct">Open question</span>The layer-wise objective assumes errors in different layers do not interact. For very deep LLMs at 2–3 bits they do, and the gap between layer-wise and end-to-end reconstruction is large. How to capture inter-layer interactions at a cost between GPTQ (minutes) and QAD (GPU-days) is open.</div>

<div class="rung-end"></div>

## Key Takeaways

- Reconstruction minimizes $\|WX - \hat{W}X\|^2$, the layer's output error, which equals weight error only when inputs are uncorrelated with equal variance.
- AdaRound fixes the scale and learns only up/down decisions, through a rectified sigmoid and an annealed regularizer; it makes weights slightly worse and outputs measurably better.
- AdaQuant frees the weights entirely; BRECQ reconstructs block outputs with Fisher weighting; QDrop randomizes activation quantization for flatter solutions.
- OBS gives the closed-form compensation when one weight is fixed; OBQ applies it greedily to quantization; GPTQ makes it scale with a shared column order, lazy batches and a Cholesky factorization.
- Reconstruct sequentially with quantized inputs, and check held-out output error: these methods have many free variables and few samples.

## Check yourself

<details class="check"><summary>Why can AdaRound's quantized weights have lower SQNR than round-to-nearest's yet give a better model?</summary><p>It optimizes output error $\|(\hat{W} - W)X\|^2$, not weight error $\|\hat{W} - W\|^2$. With correlated inputs, some weight errors cancel in the output; AdaRound accepts larger weight errors that cancel in place of smaller ones that add up.</p></details>

<details class="check"><summary>In OBS, which weight is cheapest to quantize next?</summary><p>The one minimizing $(\operatorname{quant}(w_q) - w_q)^2 / [H^{-1}]_{qq}$: small rounding error, or a large diagonal of $H^{-1}$ — a direction the other weights can compensate for easily.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Up or Down? Adaptive Rounding for Post-Training Quantization | Nagel et al., 2020 | [arXiv:2004.10568](https://arxiv.org/abs/2004.10568) | AdaRound: relaxation, regularizer, annealing, asymmetric reconstruction |
| Improving Post Training Neural Quantization: Layer-wise Calibration and Integer Programming | Hubara et al., 2021 | [arXiv:2006.10518](https://arxiv.org/abs/2006.10518) | AdaQuant |
| BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction | Li et al., 2021 | [arXiv:2102.05426](https://arxiv.org/abs/2102.05426) | Block-wise reconstruction, Fisher weighting |
| QDrop: Randomly Dropping Quantization for Extremely Low-bit Post-Training Quantization | Wei et al., 2022 | [arXiv:2203.05740](https://arxiv.org/abs/2203.05740) | Random activation-quantization dropping |
| Second Order Derivatives for Network Pruning: Optimal Brain Surgeon | Hassibi & Stork, 1993 | [NeurIPS 1992](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html) | The OBS update and cost |
| Optimal Brain Compression | Frantar & Alistarh, 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) | OBQ |
| GPTQ | Frantar et al., 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | Scaling OBQ to LLMs |
| AIMET AdaRound API | Qualcomm | [quic.github.io/aimet-pages](https://quic.github.io/aimet-pages/index.html) | `Adaround.apply_adaround` |
