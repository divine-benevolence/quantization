---
title: "Chapter 10 — Data-Free and Zero-Shot Quantization"
description: "Quantizing with no data at all: cross-layer equalization derived from the positive homogeneity of ReLU, bias absorption, analytical bias correction from BatchNorm statistics, ZeroQ's distilled data, SQuant's data-free rounding, and HQQ's half-quadratic weight-only solver — with when data-free is the only option and what it costs."
related:
  - { id: mo-ptq, why: "Equalization and bias correction as stackable PTQ building blocks." }
  - { id: mo-llm, why: "HQQ among the LLM weight-only methods." }
---

[← Back to Table of Contents](./README.md)

# Chapter 10 — Data-Free and Zero-Shot Quantization

> *"When you cannot look at the data, look harder at the weights."*

<div class="rung" data-r="0" data-t="Packing without seeing what's inside"></div>

## Sharing the load fairly

Two friends carry a long box of toys between them, one at each end. One friend is very strong and the other is small, but the box is packed so that almost all the weight is at the small friend's end. The small friend struggles; the strong one is barely trying.

You don't need to open the box to fix this. You can **slide the toys** inside it toward the middle, so each friend carries a fair share. The box is just as heavy, and it still gets where it's going — but now nobody is overloaded.

That is the main trick of data-free quantization. Two layers in a row share the job of computing an answer. If one layer has a few channels with enormous weights and the next has tiny ones, the first layer is hard to quantize. You can move the "weight" from one layer to the next, channel by channel, without changing what the pair computes. You never need to see a single example of the data — only the weights.

<div class="rung" data-r="1" data-t="Moving range between neighbours"></div>

## Three things you can do without data

<div class="cards">
<div class="card c1"><span class="k">rebalance</span><h4>Equalize ranges across layers</h4><p>Divide a channel's weights in one layer and multiply the matching inputs of the next. The pair computes the same thing; both layers end up with similar ranges.</p></div>
<div class="card c2"><span class="k">correct</span><h4>Remove the bias quantization adds</h4><p>Quantization error is not always zero on average. Its average effect on each output can be predicted from statistics stored in the model and subtracted.</p></div>
<div class="card c4"><span class="k">imagine</span><h4>Invent calibration data</h4><p>BatchNorm layers remember the mean and variance of what they saw in training. Optimize random inputs until they reproduce those statistics, then calibrate on them.</p></div>
</div>

And for weight-only quantization, a fourth: **optimize the grid against the weights themselves** with a loss that is forgiving of a few large errors (HQQ). None of these needs a single real input.

<div class="lab" data-lab="cle"><noscript>Interactive: two layers separated by a ReLU, with per-channel weight ranges before and after cross-layer equalization and the per-tensor quantized output SQNR.</noscript></div>

<div class="rung" data-r="2" data-t="Equalization, bias correction, distilled data, HQQ"></div>

## Cross-layer equalization

For two layers separated by a ReLU, $y = W_2\,\mathrm{relu}(W_1 x + b_1) + b_2$, ReLU is **positively homogeneous**: $\mathrm{relu}(\lambda z) = \lambda\,\mathrm{relu}(z)$ for $\lambda > 0$. So for any positive diagonal $S = \operatorname{diag}(s_1, \ldots, s_C)$,

$$W_2\,\mathrm{relu}(W_1 x + b_1) = (W_2 S)\,\mathrm{relu}\!\left(S^{-1} W_1 x + S^{-1} b_1\right).$$

Channel $i$ of the first layer is divided by $s_i$; input $i$ of the second is multiplied by $s_i$; the network's function is unchanged. The freedom to choose $S$ is what equalization exploits. It also works through any piecewise-linear activation that is positively homogeneous (ReLU, leaky ReLU, PReLU with shared slope) and through BatchNorm once it is folded; it does **not** work cleanly through Swish, GELU or ReLU6 (the 6 is not scale-invariant — DFQ replaces ReLU6 with ReLU before equalizing).

The choice in Nagel et al.'s data-free quantization (DFQ, [2019](https://arxiv.org/abs/1906.04721)): let $r^{(1)}_i$ be the range of output channel $i$ of $W_1$ and $r^{(2)}_i$ the range of input channel $i$ of $W_2$. After scaling they become $r^{(1)}_i / s_i$ and $r^{(2)}_i s_i$. Set them equal:

$$\frac{r^{(1)}_i}{s_i} = r^{(2)}_i\, s_i \quad\Longrightarrow\quad s_i = \sqrt{\frac{r^{(1)}_i}{r^{(2)}_i}},$$

so both become $\sqrt{r^{(1)}_i r^{(2)}_i}$. For chains of more than two layers, equalize consecutive pairs and iterate until the scales stop changing. The paper shows this choice maximizes the total per-channel precision $\sum_i \tfrac{r_i}{R}$ of both layers under per-tensor quantization.

<details class="walk" id="walk-cle" data-walk="ptq/cle"><summary>Cross-layer equalization: move range from one layer to the next</summary></details>

### Absorbing high biases

Equalization can grow the first layer's biases, and with them the range of its activations. If a channel's pre-activation $z_i = W_{1,i} x + b_{1,i}$ is (almost) always above some $c_i \ge 0$, then $\mathrm{relu}(z_i) = \mathrm{relu}(z_i - c_i) + c_i$ there, and the constant $c_i$ can be moved into the next layer's bias: $b_1 \leftarrow b_1 - c$, $b_2 \leftarrow b_2 + W_2 c$. The activation range shrinks by $c_i$ at no cost. Without data, $c_i$ comes from the BatchNorm statistics: if the pre-activation is roughly $\mathcal{N}(\beta_i, \gamma_i^2)$, choosing $c_i = \max(0, \beta_i - 3\gamma_i)$ is exact for all but 0.15% of inputs.

### Analytical bias correction

Quantization error is often **biased**: $\mathbb{E}[\hat{W}x] \ne \mathbb{E}[Wx]$, especially per-tensor at low bits and in depthwise convolutions, where each output sums few terms. With $\epsilon = \hat{W} - W$,

$$\mathbb{E}[\hat{y} - y] = \epsilon\, \mathbb{E}[x].$$

Subtract $\epsilon\,\mathbb{E}[x]$ from the bias and the expected error is zero. The expectation $\mathbb{E}[x]$ can come from data — or, data-free, from the previous layer's BatchNorm: if the pre-activation is $\mathcal{N}(\beta, \gamma^2)$, the post-ReLU mean is the mean of a clipped normal,

$$\mathbb{E}[\mathrm{relu}(z)] = \gamma\,\varphi\!\left(\frac{\beta}{\gamma}\right) + \beta\,\Phi\!\left(\frac{\beta}{\gamma}\right),$$

with $\varphi$ and $\Phi$ the standard normal density and CDF.

<details class="walk" id="walk-dfq" data-walk="ptq/dfq"><summary>Data-free ranges: read them from BatchNorm</summary></details>

<details class="walk" id="walk-bc" data-walk="ptq/bc"><summary>Bias correction: remove the average shift that rounding leaves</summary></details>

### Distilled calibration data: ZeroQ

ZeroQ ([Cai et al., 2020](https://arxiv.org/abs/2001.00281)) synthesizes inputs instead of reasoning about statistics. Starting from random noise images, it optimizes the inputs so that the mean and variance at every BatchNorm layer match the stored running statistics:

$$\min_{x}\; \sum_{\ell} \left\|\mu_\ell(x) - \mu_\ell^{\text{BN}}\right\|_2^2 + \left\|\sigma_\ell(x) - \sigma_\ell^{\text{BN}}\right\|_2^2.$$

The resulting "distilled data" looks nothing like natural images but reproduces the activation ranges well enough to calibrate. ZeroQ also uses it to measure per-layer sensitivity for mixed precision. The idea needs BatchNorm; LLMs have none, and their data-free analogue is to let the model generate its own text (LLM-QAT, [Chapter 13](./13_quantization_aware_distillation.md)).

<details class="walk" id="walk-zsq" data-walk="ptq/zsq"><summary>Zero-shot data: make an input that BatchNorm believes in</summary></details>

### Data-free rounding: SQuant

SQuant ([Guo et al., 2022](https://arxiv.org/abs/2202.07471)) approximates the Hessian of the layer loss by its diagonal structure across kernels and channels, and turns that into a combinatorial rule: flip the rounding direction of a few weights so that the accumulated rounding error within each kernel and each output channel stays near zero. It needs no data and no back-propagation, runs in seconds, and recovers much of what AdaRound gets with data at 4–8 bits on CNNs.

### HQQ: half-quadratic quantization for weights

HQQ ([Badri & Shaji, 2023](https://mobiusml.github.io/hqq_blog/)) is the LLM-era data-free method. It keeps the min–max scale and optimizes the **zero-point** of each group to minimize a sparsity-promoting $\ell_p$ ($p < 1$) norm of the weight error — a loss that tolerates a few large errors in exchange for many small ones, which suits heavy-tailed weights. Half-quadratic splitting introduces an auxiliary error variable $W_e$ and alternates two closed-form steps:

$$W_e \leftarrow \operatorname{shrink}_{p}\!\left(W - \hat{W}(z),\ \beta\right), \qquad z \leftarrow \operatorname{mean}\!\left(W_q - \frac{W - W_e}{s}\right).$$

No data, no gradients through the model, and minutes for a 70B model — which makes it the fastest way to put a large LLM into 4, 3 or 2 bits for experimentation ([Chapter 23](./23_weight_only_baselines.md)).

<details class="walk" id="walk-hqq" data-walk="llmq/hqq"><summary>HQQ: a robust fit without calibration data</summary></details>

<div class="rung" data-r="3" data-t="Checking equalization and correction numerically"></div>

## The algebra, checked

The code builds a two-layer ReLU block whose first layer has channel ranges spanning over 300× (as a folded depthwise convolution can), equalizes it, verifies the float output is unchanged, and measures per-tensor INT8 output SQNR before and after. It then applies analytical bias correction to a 4-bit second layer and runs an HQQ-style zero-point optimization on Laplace weights.

<details class="code-fold" markdown="1">
<summary>CLE, bias correction and HQQ-style zero-point optimization, from scratch (52 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)

def q_tensor(W, b=8):                               # symmetric per-tensor
    s = np.abs(W).max() / (2 ** (b - 1) - 1)
    return np.clip(np.round(W / s), -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1) * s
def sqnr(a, ah): return 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())

# A two-layer ReLU block whose first layer has very uneven channel ranges (like a folded depthwise conv)
C, D, O, N = 32, 16, 24, 4096
W1 = rng.standard_normal((C, D)) * 0.2 * np.exp(1.5 * rng.standard_normal((C, 1)))
b1 = rng.standard_normal(C) * 0.1
W2 = rng.standard_normal((O, C)) * 0.2
X = rng.standard_normal((D, N))
f = lambda A1, c1, A2: A2 @ np.maximum(0, A1 @ X + c1[:, None])
Y = f(W1, b1, W2)

# Cross-layer equalization: s_i = sqrt(r1_i / r2_i), W1 <- W1 / s, b1 <- b1 / s, W2 <- W2 * s
r1, r2 = np.abs(W1).max(1), np.abs(W2).max(0)
s = np.sqrt(r1 / r2)
W1e, b1e, W2e = W1 / s[:, None], b1 / s, W2 * s[None, :]
print(f"float output unchanged by CLE: max diff {np.abs(f(W1e, b1e, W2e) - Y).max():.1e}")
print(f"layer-1 channel range max/min: {r1.max() / r1.min():8.1f}x before, {np.abs(W1e).max(1).max() / np.abs(W1e).max(1).min():5.1f}x after")
for name, (A1, c1, A2) in {"per-tensor INT8, no CLE": (W1, b1, W2), "per-tensor INT8, CLE": (W1e, b1e, W2e)}.items():
    print(f"{name:26s} output SQNR {sqnr(Y, f(q_tensor(A1), c1, q_tensor(A2))):5.1f} dB")

# Analytical bias correction for layer 2 at 4 bits: E[y_hat - y] = (W2_hat - W2) E[h]
H = np.maximum(0, W1e @ X + b1e[:, None])
W2q = q_tensor(W2e, 4)
bias_err = (W2q - W2e) @ H.mean(1)                   # expected output shift per channel
Yq = W2q @ H
print(f"4-bit layer 2: mean |output bias| {np.abs((Yq - W2e @ H).mean(1)).mean():.4f} -> "
      f"{np.abs((Yq - bias_err[:, None] - W2e @ H).mean(1)).mean():.4f} after correction; "
      f"SQNR {sqnr(W2e @ H, Yq):.2f} -> {sqnr(W2e @ H, Yq - bias_err[:, None]):.2f} dB")

# HQQ-style zero-point optimization (half-quadratic splitting with an l_p, p<1 error model), 4-bit, group 64
def rtn_asym(W, b=4, g=64):
    Wg = W.reshape(-1, g); lo, hi = Wg.min(1, keepdims=True), Wg.max(1, keepdims=True)
    sc = (hi - lo) / (2 ** b - 1); z = np.round(-lo / sc)
    return sc, z, Wg
def deq(Wg, sc, z, b=4): return (np.clip(np.round(Wg / sc + z), 0, 2 ** b - 1) - z) * sc
def hqq(W, b=4, g=64, p=0.7, beta=10.0, iters=20):
    sc, z, Wg = rtn_asym(W, b, g); z = z.astype(np.float64)
    for _ in range(iters):
        Wq = np.clip(np.round(Wg / sc + z), 0, 2 ** b - 1)
        err = Wg - (Wq - z) * sc
        We = np.sign(err) * np.maximum(np.abs(err) - (p / beta) * np.abs(err + 1e-8) ** (p - 1), 0)  # generalized shrinkage
        z = np.mean(Wq - (Wg - We) / sc, axis=1, keepdims=True)                                     # closed-form zero-point
        beta *= 1.01
    return deq(Wg, sc, z, b).reshape(W.shape)
Wt = rng.laplace(size=(256, 1024)) * 0.02
sc, z, Wg = rtn_asym(Wt)
print(f"4-bit g64 weights: RTN SQNR {sqnr(Wt, deq(Wg, sc, z).reshape(Wt.shape)):.2f} dB, HQQ-style {sqnr(Wt, hqq(Wt)):.2f} dB")
```

```text
float output unchanged by CLE: max diff 1.4e-14
layer-1 channel range max/min:    321.5x before,  19.8x after
per-tensor INT8, no CLE    output SQNR  36.3 dB
per-tensor INT8, CLE       output SQNR  41.3 dB
4-bit layer 2: mean |output bias| 0.2297 -> 0.0000 after correction; SQNR 18.96 -> 20.61 dB
4-bit g64 weights: RTN SQNR 18.98 dB, HQQ-style 19.35 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Equalization leaves the float output identical to $10^{-14}$, shrinks the first layer's channel-range spread from about 320× to 20×, and lifts per-tensor INT8 output SQNR by 5 dB. Bias correction removes the systematic output shift of a 4-bit layer entirely and gains 1.65 dB. The HQQ-style zero-point search gains a modest 0.4 dB in weight-space SQNR here; its larger reported benefits come at 2–3 bits and in output-space metrics.</div>

<div class="callout history"><span class="ct">The problem DFQ solved</span>MobileNetV2 was the model that made per-tensor INT8 PTQ look broken: Krishnamoorthi (2018) reported its top-1 accuracy falling to about 0.1% under naive per-layer quantization, because folded depthwise channels span orders of magnitude. Cross-layer equalization brings per-tensor quantization back to within about 2% of FP32 on it, close to what per-channel scales achieve ([Nagel et al., 2021](https://arxiv.org/abs/2106.08295)) — with no data at all.</div>

<div class="rung" data-r="4" data-t="When to reach for data-free methods"></div>

## When data-free is the right choice

| Situation | Method | Why | Choose this when |
|---|---|---|---|
| **No access to training or user data** (privacy, regulation, a model bought from a vendor) | CLE + bias absorption + bias correction (CNN); HQQ or RTN (LLM) | nothing else is possible | Data is contractually or legally unavailable |
| **Per-tensor-only hardware** | CLE before anything else | recovers most of the per-channel benefit | Older NPUs, some FPGA overlays |
| **Fast experimentation on a big LLM** | HQQ, RTN | minutes, no calibration pipeline | Exploring bit-widths before committing to GPTQ/AWQ |
| **A step before data-driven PTQ** | CLE, then calibrate / AdaRound | equalization composes with everything | Any CNN with depthwise or uneven channels |
| **CNN with BatchNorm, no data** | ZeroQ distilled data, or SQuant | calibration without real images | Need activation ranges, have only the model |

```python
# no-run
# AIMET (Qualcomm): CLE and bias correction on a PyTorch model
from aimet_torch.cross_layer_equalization import equalize_model
equalize_model(model, input_shapes=(1, 3, 224, 224))         # folds BN, replaces ReLU6, equalizes, absorbs biases

# HQQ for an LLM, no calibration data
from transformers import AutoModelForCausalLM, HqqConfig
cfg = HqqConfig(nbits=4, group_size=64)
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", quantization_config=cfg, device_map="cuda")
```

<div class="callout pitfall"><span class="ct">Data-free pitfalls</span><ul><li><b>Equalizing through a non-homogeneous activation.</b> CLE through Swish, GELU or an un-replaced ReLU6 changes the function. Check the float output after equalization.</li><li><b>Equalizing what per-channel already fixed.</b> With per-channel weight scales, CLE mostly helps the activations between the two layers; its weight benefit largely disappears.</li><li><b>Bias correction from stale statistics.</b> BatchNorm running statistics describe the training distribution; if deployment differs, the corrected bias is wrong for it.</li></ul></div>

<div class="rung" data-r="5" data-t="Data-free in the LLM era"></div>

## Where data-free methods stand

- **Weight-only LLM quantization is often nearly data-free.** At 8 bits and at 4 bits with small groups, RTN and HQQ come close to calibration-based methods on many models; the gap opens at 3 bits and below, where GPTQ, AWQ and codebooks pull ahead ([Chapter 23](./23_weight_only_baselines.md)).
- **Rotations are data-free transforms.** QuaRot's random Hadamard rotations ([Chapter 27](./27_rotation_methods.md)) need no data, like CLE: both are equivalence transforms chosen from the weights' structure, and both are applied before the data-driven step.
- **Self-generated data** replaces BatchNorm-matching for LLMs: the model's own samples are a plausible proxy for its training distribution.

<div class="callout frontier"><span class="ct">Open question</span>How much of a model's training distribution can be recovered from its weights alone? For calibration, ranges suffice; for reconstruction methods that need the input covariance, data-free estimates of $XX^\top$ — from weights, normalization statistics or self-generated text — are still much worse than a few hundred real samples.</div>

<div class="rung-end"></div>

## Key Takeaways

- Positive homogeneity of ReLU lets you rescale channel $i$ of one layer by $1/s_i$ and the next layer's input $i$ by $s_i$ without changing the function; $s_i = \sqrt{r^{(1)}_i / r^{(2)}_i}$ equalizes both ranges.
- Equalization does not commute with Swish, GELU or ReLU6; DFQ replaces ReLU6 with ReLU first.
- Quantization error can be biased; subtracting $(\hat{W} - W)\,\mathbb{E}[x]$ from the bias removes it, and $\mathbb{E}[x]$ can come from BatchNorm statistics.
- ZeroQ synthesizes calibration inputs that match BatchNorm statistics; SQuant chooses roundings data-free; HQQ optimizes weight zero-points with a robust loss in minutes.
- Data-free methods are the only option when data is unavailable and a useful first step otherwise; they compose with every data-driven method that follows.

## Check yourself

<details class="check"><summary>Layer 1's channel 5 has range 4.0; layer 2's input 5 has range 0.25. What scale does CLE choose, and what are the new ranges?</summary><p>$s_5 = \sqrt{4.0/0.25} = 4$. Layer 1's channel becomes $4.0/4 = 1.0$; layer 2's input becomes $0.25 \times 4 = 1.0$.</p></details>

<details class="check"><summary>Why can't CLE be applied across a Swish activation?</summary><p>$\mathrm{swish}(z) = z\,\sigma(z)$ is not positively homogeneous: $\mathrm{swish}(z/s) \ne \mathrm{swish}(z)/s$, so rescaling the channel changes the function.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Data-Free Quantization Through Weight Equalization and Bias Correction | Nagel et al., 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | CLE, bias absorption, analytical bias correction |
| Quantizing deep convolutional networks for efficient inference: A whitepaper | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | MobileNetV2 failure under per-layer INT8 |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | CLE recovering MobileNetV2 to within ~2% of FP32 |
| ZeroQ | Cai et al., 2020 | [arXiv:2001.00281](https://arxiv.org/abs/2001.00281) | Distilled data from BatchNorm statistics |
| SQuant | Guo et al., 2022 | [arXiv:2202.07471](https://arxiv.org/abs/2202.07471) | Data-free rounding via diagonal Hessian structure |
| Half-Quadratic Quantization of Large Machine Learning Models | Badri & Shaji (Mobius Labs), 2023 | [mobiusml.github.io](https://mobiusml.github.io/hqq_blog/) | HQQ's zero-point optimization |
| AIMET documentation | Qualcomm | [quic.github.io/aimet-pages](https://quic.github.io/aimet-pages/index.html) | CLE and bias-correction APIs |
| transformers HQQ integration | Hugging Face | [huggingface.co/docs](https://huggingface.co/docs/transformers/en/quantization/hqq) | `HqqConfig` |
