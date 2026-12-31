---
title: "Chapter 26 — SmoothQuant and Activation–Weight Balancing"
description: "SmoothQuant derived: Y = (X diag(s)⁻¹)(diag(s) W), the per-channel rule s_j = max|X_j|^α / max|W_j|^(1−α), what α means and why its optimum moves with the bit-widths, folding the scale into the preceding LayerNorm or RMSNorm and what to do when there is none, W8A8 kernels and their real speed-up, and the explicit lineage from cross-layer equalization — measured from scratch."
related:
  - { id: mo-outliers, why: "Activation outliers and the family of fixes SmoothQuant belongs to." }
  - { id: mo-ptq, why: "SmoothQuant and CLE in the model-optimization guide." }
  - { id: langmod-qtech, why: "W8A8 for language models." }
---

[← Back to Table of Contents](./README.md)

# Chapter 26 — SmoothQuant and Activation–Weight Balancing

> *"Activations are hard to quantize and weights are easy. So move some of the difficulty across — the product doesn't care where it lives."*

<div class="rung" data-r="0" data-t="Sharing the heavy bag"></div>

## Two backpacks

Two friends are walking home. One carries a backpack so heavy he can barely move; the other's is almost empty. The total weight is fixed — it's their shopping. But nothing says it has to be split so unevenly. Move a few heavy things from the full backpack to the empty one and **both** can walk comfortably.

Inside a language model, every layer multiplies two things: the activations (the numbers flowing in) and the weights (the numbers the layer learned). For quantization, activations are the heavy backpack — a few of their channels have huge values that make them very hard to squeeze into 8 bits. Weights are the light one — they are calm and easy to quantize.

SmoothQuant moves the heaviness across. It divides each troublesome activation channel by some number and multiplies the matching weights by the same number. The product is exactly the same, but now both sides are moderately hard instead of one being impossible — and both fit in 8 bits.

<div class="rung" data-r="1" data-t="Migrating difficulty, in one picture"></div>

## Activations hard, weights easy

LLM activations entering the QKV and MLP projections have a few **channels** with magnitudes tens to hundreds of times the rest, systematically across tokens ([Chapter 15](./15_outliers.md)). Per-tensor or per-token activation scales are set by those channels and crush the others; per-channel activation scales would fix it but cannot be factored out of an integer GEMM. Weights, meanwhile, are well behaved and get per-output-channel scales for free.

SmoothQuant scales activation channel $j$ down by $s_j$ and the matching weight row up by $s_j$. The activation outliers shrink; the weights absorb them; the GEMM computes the same product.

<div class="lab" data-lab="smooth"><noscript>Interactive: per-channel activation and weight ranges and W8A8 SQNR as the migration strength α moves.</noscript></div>

<div class="cards">
<div class="card c1"><span class="k">α = 0</span><h4>Plain W8A8</h4><p>All difficulty in the activations: outlier channels set the activation scale.</p></div>
<div class="card c2"><span class="k">α = 0.5</span><h4>Balanced</h4><p>Each channel's activation range and weight range become equal — the cross-layer-equalization rule.</p></div>
<div class="card c5"><span class="k">α = 1</span><h4>All difficulty in the weights</h4><p>Activation channels flattened completely; weight rows now carry the outliers.</p></div>
</div>

<div class="rung" data-r="2" data-t="The transformation, folding and kernels"></div>

## The transformation

For a linear layer $Y = XW$ with $X \in \mathbb{R}^{T \times K}$ (tokens × input channels) and $W \in \mathbb{R}^{K \times N}$, and any positive vector $s \in \mathbb{R}^K$,

$$Y = \big(X \operatorname{diag}(s)^{-1}\big)\big(\operatorname{diag}(s)\, W\big) = \hat X \hat W.$$

SmoothQuant picks

$$s_j = \frac{\max_t |X_{tj}|^{\alpha}}{\max_n |W_{jn}|^{1 - \alpha}},$$

with the activation maxima taken over a calibration set. After smoothing, channel $j$'s activation range is $\max|X_j|^{1-\alpha} \max|W_j|^{1-\alpha}$ and its weight range is $\max|X_j|^{\alpha} \max|W_j|^{\alpha}$: the **migration strength** $\alpha$ decides what share of each channel's difficulty ends up on each side. At $\alpha = 0.5$ the two are equal:

$$\max|\hat X_j| = \max|\hat W_j| = \sqrt{\max|X_j| \cdot \max|W_j|}.$$

<details class="walk" id="walk-smooth" data-walk="llmq/smooth"><summary>SmoothQuant: move the difficulty from activations to weights</summary></details>

## Folding the scale away

$\hat X = X \operatorname{diag}(s)^{-1}$ must not cost a runtime operation. SmoothQuant folds it into whatever produces $X$:

| Input of | Produced by | Fold $1/s$ into | Choose this when |
|---|---|---|---|
| `q/k/v_proj` | attention LayerNorm / RMSNorm | the norm's $\gamma$ (and $\beta$) | Always — the original SmoothQuant placement |
| `gate/up_proj` (FC1) | MLP LayerNorm / RMSNorm | the norm's $\gamma$ (and $\beta$) | Always |
| `down_proj` (FC2) | $\operatorname{act}(\text{gate}) \odot \text{up}$ | `up_proj`'s output rows | Gated MLPs |
| `o_proj` | attention output | `v_proj`'s output rows, if shapes match | MHA; not across GQA groups |
| anything else | a nonlinearity, or a residual add | nowhere: an explicit per-channel multiply | Accept the cost, or leave the layer in higher precision |

For a norm, the fold is exact because the norm's last step is a per-channel affine map: $\operatorname{RMSNorm}(h)\odot\gamma / s = \operatorname{RMSNorm}(h) \odot (\gamma / s)$. When there is **no preceding linear map to fold into** — after a non-gated activation function (GELU), or on a residual stream used by several consumers — smoothing needs an explicit elementwise multiply at runtime. It is cheap compared with the GEMM but must be fused to stay free, and some deployments simply don't smooth those layers. The original paper smoothed the QKV and FC1 inputs, which always follow a LayerNorm.

## What α means, and why its best value moves

Moving difficulty from activations to weights helps until the weights become the harder side. The optimum is where the two errors balance — so it depends on how many bits each side has. With 8-bit weights and 8-bit activations, $\alpha \approx 0.5$ is often best. Give the weights fewer bits and the optimum falls (move less difficulty onto them); give the activations fewer bits and it rises. The SmoothQuant paper used $\alpha = 0.5$ for OPT and BLOOM and a larger value (0.75) for GLM-130B, whose activation outliers are more severe; tools such as llm-compressor default to a strength around 0.8 for recent model families. Rung 3 measures the shift directly.

## W8A8 kernels and the real speed-up

After smoothing, both operands are INT8: per-output-channel weight scales and per-tensor (static) or per-token (dynamic) activation scales, both factoring out of the INT32 accumulation into the GEMM epilogue ([Chapter 23](./23_weight_only_baselines.md)). The INT8 tensor-core peak is twice BF16's, and weights are half the bytes, so W8A8 speeds up **both** prefill (compute) and decode (memory). The SmoothQuant paper reported up to 1.56× end-to-end speed-up and 2× memory reduction over FP16 in its FasterTransformer integration. On Hopper and Blackwell, W8A8 **FP8** gives the same speed-up with far less sensitivity to outliers — FP8's exponent handles wide ranges natively — so SmoothQuant matters most for INT8 hardware (Ampere-class GPUs, CPUs, NPUs).

## This is cross-layer equalization

[Chapter 10](./10_data_free_quantization.md)'s cross-layer equalization rebalances two consecutive CNN layers through a ReLU with $s_i = \sqrt{r^{(1)}_i / r^{(2)}_i}$, making each channel's range equal in both weight tensors. SmoothQuant at $\alpha = 0.5$ is the **same formula**, with the first layer's weight range replaced by the activation range:

| | Cross-layer equalization (2019) | SmoothQuant (2022) |
|---|---|---|
| What gets balanced | weight ranges of two consecutive layers | activation range vs. weight range of one layer |
| Why it's exact | ReLU is positively homogeneous: $\operatorname{ReLU}(x/s) = \operatorname{ReLU}(x)/s$ | the norm's affine $\gamma$ absorbs $1/s$ |
| Data | none | calibration activations (for $\max|X_j|$) |
| Exponent | fixed at 1/2 | $\alpha$, tunable |
| Problem solved | depthwise-conv weight ranges in MobileNets | activation outlier channels in LLMs |

Same idea, different era, different architecture: a diagonal similarity transform that leaves the float function unchanged and redistributes range to suit the quantizer. AWQ ([Chapter 25](./25_awq.md)) uses it for weight-only protection; rotation methods ([Chapter 27](./27_rotation_methods.md)) replace the diagonal with an orthogonal matrix.

<details class="walk" id="walk-cle" data-walk="ptq/cle"><summary>Cross-layer equalization: move range from one layer to the next</summary></details>

<div class="rung" data-r="3" data-t="Smoothing, measured"></div>

## The experiment

The code builds RMSNorm outputs with 10 of 1024 channels amplified 20× or 100× by the norm's γ — the systematic outlier channels of real LLMs — feeding a 1024 × 1024 layer. It smooths with α from 0 to 1, folds $1/s$ into γ, and measures W8A8 output SQNR with per-tensor static and per-token dynamic activation scales. It then finds the best α as the bit-widths change, and checks that the fold is exact and that α = 0.5 equalizes the ranges.

<details class="code-fold" markdown="1">
<summary>SmoothQuant from scratch (44 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
K, N, T = 1024, 1024, 512
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
def q(x, scale, b=8): m = 2 ** (b - 1) - 1; return np.clip(np.round(x / scale), -m, m) * scale

def layer(outlier_mag):                                         # RMSNorm output with systematic outlier channels
    h = rng.standard_normal((T, K)) * np.exp(0.3 * rng.standard_normal((T, 1)))   # pre-norm hidden states
    gamma = rng.uniform(0.6, 1.4, K); hot = rng.choice(K, 10, replace=False); gamma[hot] *= outlier_mag
    W = rng.laplace(size=(K, N)) * 0.03 * np.exp(0.4 * rng.standard_normal((K, 1)))  # rows = input channels
    return h, gamma, W
def rmsnorm(h, gamma): return h / np.sqrt((h ** 2).mean(1, keepdims=True)) * gamma

def w8a8(X, W, act, Xcal, wb=8, ab=8):                          # per-output-channel weights; per-tensor or per-token activations
    Wq = q(W, np.abs(W).max(0, keepdims=True) / (2 ** (wb - 1) - 1), wb)
    sx = (np.abs(Xcal).max() if act == "static" else np.abs(X).max(1, keepdims=True)) / (2 ** (ab - 1) - 1)
    return q(X, sx, ab) @ Wq, sqnr(W, Wq)

for mag in (20, 100):
    h, gamma, W = layer(mag); X = rmsnorm(h, gamma); Y = X @ W
    Xcal = rmsnorm(rng.standard_normal((256, K)) * np.exp(0.3 * rng.standard_normal((256, 1))), gamma)
    print(f"--- outlier channels {mag}x: activation channel ranges span {np.abs(X).max(0).max() / np.abs(X).max(0).min():.0f}x")
    for a in (0.0, 0.25, 0.5, 0.75, 0.85, 1.0):
        s = np.abs(Xcal).max(0) ** a / np.abs(W).max(1) ** (1 - a)      # s_j = max|X_j|^a / max|W_j|^(1-a)
        g2 = gamma / s                                                   # fold 1/s into the RMSNorm weight
        Xs, Ws = rmsnorm(h, g2), W * s[:, None]                          # ...and s into the weight rows
        row = [w8a8(Xs, Ws, act, rmsnorm(rng.standard_normal((256, K)), g2)) for act in ("static", "dynamic")]
        print(f"alpha {a:4.2f}: W8A8 output SQNR  per-tensor static {sqnr(Y, row[0][0]):5.1f} dB | "
              f"per-token dynamic {sqnr(Y, row[1][0]):5.1f} dB | weight SQNR {row[0][1]:5.1f} dB")

# Where the optimum goes when one side gets harder (per-token dynamic activations, outliers 20x)
h, gamma, W = layer(20); X = rmsnorm(h, gamma); Y = X @ W
for wb, ab in ((8, 8), (4, 8), (8, 6)):
    res = [(sqnr(Y, w8a8(rmsnorm(h, gamma / sj), W * sj[:, None], "dynamic", None, wb, ab)[0]), a)
           for a in np.arange(0, 1.01, 0.05) for sj in [np.abs(X).max(0) ** a / np.abs(W).max(1) ** (1 - a)]]
    print(f"W{wb}A{ab}: best alpha {max(res)[1]:.2f} ({max(res)[0]:.1f} dB; alpha 0.5 gives {res[10][0]:.1f} dB)")

# Folding is exact, and alpha = 0.5 equalizes the two ranges (the cross-layer-equalization rule)
h, gamma, W = layer(20); X = rmsnorm(h, gamma)
s = np.sqrt(np.abs(X).max(0) / np.abs(W).max(1))
print(f"fold check: max |RMSNorm(h; gamma/s) - X/s| = {np.abs(rmsnorm(h, gamma / s) - X / s).max():.1e}; "
      f"max |(X/s)(sW) - XW| = {np.abs((X / s) @ (W * s[:, None]) - X @ W).max():.1e}")
print(f"alpha = 0.5: per-channel activation range / weight range after smoothing, min {(np.abs(X / s).max(0) / np.abs(W * s[:, None]).max(1)).min():.3f}"
      f", max {(np.abs(X / s).max(0) / np.abs(W * s[:, None]).max(1)).max():.3f} (CLE: s = sqrt(r1 / r2) makes them equal)")
```

```text
--- outlier channels 20x: activation channel ranges span 47x
alpha 0.00: W8A8 output SQNR  per-tensor static  18.6 dB | per-token dynamic  27.2 dB | weight SQNR  39.0 dB
alpha 0.25: W8A8 output SQNR  per-tensor static  26.4 dB | per-token dynamic  33.5 dB | weight SQNR  37.8 dB
alpha 0.50: W8A8 output SQNR  per-tensor static  32.6 dB | per-token dynamic  36.5 dB | weight SQNR  34.0 dB
alpha 0.75: W8A8 output SQNR  per-tensor static  31.5 dB | per-token dynamic  32.9 dB | weight SQNR  29.7 dB
alpha 0.85: W8A8 output SQNR  per-tensor static  30.3 dB | per-token dynamic  30.5 dB | weight SQNR  28.4 dB
alpha 1.00: W8A8 output SQNR  per-tensor static  26.5 dB | per-token dynamic  26.7 dB | weight SQNR  27.0 dB
--- outlier channels 100x: activation channel ranges span 298x
alpha 0.00: W8A8 output SQNR  per-tensor static  21.4 dB | per-token dynamic  25.7 dB | weight SQNR  38.9 dB
alpha 0.25: W8A8 output SQNR  per-tensor static  27.1 dB | per-token dynamic  35.4 dB | weight SQNR  35.7 dB
alpha 0.50: W8A8 output SQNR  per-tensor static  33.1 dB | per-token dynamic  41.2 dB | weight SQNR  28.2 dB
alpha 0.75: W8A8 output SQNR  per-tensor static  31.0 dB | per-token dynamic  35.4 dB | weight SQNR  25.8 dB
alpha 0.85: W8A8 output SQNR  per-tensor static  30.2 dB | per-token dynamic  31.8 dB | weight SQNR  26.1 dB
alpha 1.00: W8A8 output SQNR  per-tensor static  26.8 dB | per-token dynamic  26.9 dB | weight SQNR  27.7 dB
W8A8: best alpha 0.50 (36.9 dB; alpha 0.5 gives 36.9 dB)
W4A8: best alpha 0.25 (17.0 dB; alpha 0.5 gives 14.9 dB)
W8A6: best alpha 0.70 (30.2 dB; alpha 0.5 gives 27.9 dB)
fold check: max |RMSNorm(h; gamma/s) - X/s| = 8.9e-16; max |(X/s)(sW) - XW| = 7.1e-15
alpha = 0.5: per-channel activation range / weight range after smoothing, min 1.000, max 1.000 (CLE: s = sqrt(r1 / r2) makes them equal)
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>With 20× outlier channels, plain W8A8 gives 18.6 dB (static) and 27.2 dB (per-token); α = 0.5 lifts them to 32.6 and 36.5 dB while weight SQNR falls from 39 to 34 dB; α = 1 overshoots (26.5 dB). With 100× outliers the gains are larger — per-token from 25.7 to 41.2 dB. The optimal α moves with the bit-widths: 0.50 at W8A8, 0.25 at W4A8 (2.1 dB better than 0.5), 0.70 at W8A6 (2.3 dB better). Folding into the RMSNorm weight is exact to 1e−15, and α = 0.5 makes every channel's activation and weight ranges exactly equal.</div>

### Why the optimum sits where it does

Write each side's quantization noise as proportional to its range divided by its number of levels. With $a_j = \max|X_j|$ and $w_j = \max|W_j|$, smoothing gives channel $j$ an activation range $a_j/s_j = (a_j w_j)^{1-\alpha}$ and a weight range $w_j s_j = (a_j w_j)^{\alpha}$. The outlier channels have the largest $a_j w_j$. Increasing $\alpha$ shrinks the activation ranges of the outlier channels — which set the per-tensor or per-token scale — and grows the weight rows that absorb them, which set the per-output-channel weight scales. The output error is roughly the sum of the two noise terms, each divided by $2^{2b}$ for its own bit-width $b$. Taking one side's bits away multiplies its noise by 4 per bit, so the balance point moves away from it: toward smaller $\alpha$ when weights have fewer bits, toward larger $\alpha$ when activations do — exactly the measured shift.

<div class="rung" data-r="4" data-t="Applying SmoothQuant"></div>

## llm-compressor: SmoothQuant + GPTQ for W8A8 INT8

```python
# no-run — the standard INT8 W8A8 recipe: smooth, then GPTQ the weights; per-token dynamic activations
from llmcompressor import oneshot
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
from llmcompressor.modifiers.quantization import GPTQModifier
recipe = [SmoothQuantModifier(smoothing_strength=0.8),
          GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"])]
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", dataset="open_platypus", recipe=recipe,
        max_seq_length=2048, num_calibration_samples=512, output_dir="Llama-3.1-8B-Instruct-W8A8-INT8")
```

```bash
# no-run — vLLM runs compressed-tensors W8A8 INT8 checkpoints with CUTLASS INT8 kernels
vllm serve ./Llama-3.1-8B-Instruct-W8A8-INT8
```

## Choosing α in practice

1. Start at the tool's default (0.5 for classic OPT-style models, ~0.8 for recent LLM families).
2. Sweep α in steps of 0.05–0.1 on a small evaluation (KL-divergence to the BF16 model on a few hundred sequences, [Chapter 48](./48_evaluating_quantized_models.md)). The curve is usually flat near the optimum and falls on both sides.
3. Re-sweep when the bit-widths change: W4A8 wants less migration than W8A8; W8A4 or W8A6 wants more.
4. If no α gives acceptable quality at W8A8 INT8, use FP8 (if the hardware has it), per-token dynamic scales, or rotation.

<div class="callout pitfall"><span class="ct">SmoothQuant pitfalls</span><ul><li><b>Smoothing layers with nowhere to fold.</b> An unfused per-channel multiply erases part of the speed-up; check the exported graph.</li><li><b>Static per-tensor scales on today's LLMs.</b> Massive activations vary by token; per-token dynamic scales are cheap and far more robust.</li><li><b>One α for all bit-widths.</b> The optimum moves; re-tune when moving to W4A8 or lower activation bits.</li><li><b>SmoothQuant before rotation.</b> Rotation flattens channels anyway; stacking both can over-migrate difficulty into the weights.</li></ul></div>

<div class="rung" data-r="5" data-t="After SmoothQuant"></div>

## What replaced and extended it

- **Learned smoothing.** OmniQuant learns the smoothing scales (and weight clipping) by gradient descent on block outputs ([Chapter 28](./28_w4a8_and_fullstack.md)); SmoothAttention in QServe applies the same idea to keys for KV-cache quantization.
- **Rotation.** QuaRot, SpinQuant and FlatQuant replace the diagonal $s$ with an orthogonal (or general invertible) matrix that spreads each outlier across all channels instead of shrinking it, enabling W4A4 ([Chapter 27](./27_rotation_methods.md)).
- **FP8 and FP4 hardware.** Floating-point activation formats make W8A8 outlier handling largely unnecessary; at 4-bit activations, block-scaled formats (NVFP4) plus rotation take over ([Chapter 29](./29_fp8_and_fp4.md)).

<div class="callout frontier"><span class="ct">Open question</span>With FP8 on every new datacenter GPU, is there still a place for INT8 W8A8 with smoothing? On CPUs and NPUs, yes — and there the question is whether a per-layer α search, learned scales, or a cheap rotation gives the best accuracy per unit of calibration effort. Systematic comparisons on current model families are sparse.</div>

<div class="rung-end"></div>

## Key Takeaways

- $Y = (X\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)W)$ is exact; SmoothQuant uses it to move outlier difficulty from activations into weights.
- $s_j = \max|X_j|^\alpha / \max|W_j|^{1-\alpha}$; at α = 0.5 each channel's activation and weight ranges become equal — the CLE rule.
- The scale folds into the preceding LayerNorm/RMSNorm (or up_proj / v_proj) at no runtime cost; elsewhere it needs an explicit, fused multiply.
- The optimal α balances the two quantization errors and moves with the bit-widths: lower for fewer weight bits, higher for fewer activation bits.
- W8A8 speeds up prefill and decode; on FP8-capable GPUs, FP8 largely replaces INT8 + smoothing.

## Check yourself

<details class="check"><summary>Show that at α = 0.5 the smoothed activation range and weight range of a channel are equal.</summary><p>With $s_j = \sqrt{a_j / w_j}$, the activation range becomes $a_j/s_j = \sqrt{a_j w_j}$ and the weight range $w_j s_j = \sqrt{a_j w_j}$.</p></details>

<details class="check"><summary>Why can the 1/s for q_proj be folded for free, but not the 1/s for a layer whose input comes straight from a GELU?</summary><p>q_proj's input is the output of a norm whose last step is a per-channel multiply by γ, which absorbs 1/s exactly. GELU is not positively homogeneous, so GELU(x)/s cannot be produced by changing anything before it; an explicit multiply is needed.</p></details>

<details class="check"><summary>You move from W8A8 to W4A8. Should α go up or down, and why?</summary><p>Down. The weights now have 4 fewer bits, so their noise per unit range is 256 times larger; moving difficulty onto them is now expensive, and the balance point shifts toward leaving more in the activations.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models | Xiao et al., 2022 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | The transformation, the α rule, folding, W8A8 speed-up |
| Data-Free Quantization Through Weight Equalization and Bias Correction | Nagel et al., 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | Cross-layer equalization, the ancestor |
| LLM.int8() | Dettmers et al., 2022 | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) | Systematic outlier features |
| OmniQuant | Shao et al., 2023 | [arXiv:2308.13137](https://arxiv.org/abs/2308.13137) | Learnable equivalent transformation |
| llm-compressor | vLLM project | [github.com/vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | `SmoothQuantModifier` + GPTQ W8A8 recipe |
