---
title: "Chapter 21 — Quantizing Vision Transformers"
description: "The four distributions that make ViTs harder than CNNs — LayerNorm's inter-channel variation, softmax probabilities spanning many decades, GELU's asymmetric tails and a residual stream that cannot be folded — and the methods built for them: PTQ4ViT's twin uniform quantization and Hessian-guided search, FQ-ViT's power-of-two factors and log2 softmax, RepQ-ViT's scale reparameterization. Measured from scratch, and placed between CNNs and LLMs."
related:
  - { id: vision, why: "Vision transformer architectures in depth." }
  - { id: mo-outliers, why: "Activation outliers, the problem ViTs share with LLMs." }
  - { id: langmod-qtech, why: "The LLM techniques ViT quantization borrows." }
---

[← Back to Table of Contents](./README.md)

# Chapter 21 — Quantizing Vision Transformers

> *"A ViT is a CNN's input pipeline wrapped around an LLM's arithmetic — and it inherits problems from both."*

<div class="rung" data-r="0" data-t="Where is everybody looking?"></div>

## The spotlight

In a school play, a spotlight follows whoever the audience is watching. Sometimes everyone watches one child — the spotlight is bright and narrow. Sometimes the whole class is singing together, and everyone's attention is spread across thirty children — each one gets just a little.

Now imagine you must describe the audience's attention using only four words: "all", "most", "some", "none". When everyone watches one child, that works: one child gets "most", the rest get "none". But when attention is spread thin, every child gets "none" — and your description says nobody is watching anything, which is wrong.

A vision transformer does this "watching" inside every layer: each little patch of the image decides how much attention to pay to every other patch, and these attention amounts are tiny fractions that add up to one. Quantizing them with a few evenly spaced levels is like having only four words — the thin, spread-out attention disappears. Fixing it means choosing levels that can say "a little" many different ways.

<div class="rung" data-r="1" data-t="The four trouble spots in a ViT block"></div>

## A transformer block, by difficulty

<div class="cards">
<div class="card c4"><span class="k">LayerNorm</span><h4>Inter-channel variation</h4><p>LayerNorm's per-channel γ and β give a few channels ranges tens of times larger than the rest — and unlike BatchNorm, LayerNorm cannot be folded into the next weights.</p></div>
<div class="card c5"><span class="k">softmax</span><h4>Probabilities over many decades</h4><p>Attention rows hold a few large values and a long tail of tiny ones; a uniform grid rounds most of them to zero.</p></div>
<div class="card c1"><span class="k">GELU</span><h4>An asymmetric distribution</h4><p>A small negative tail down to −0.17 and a long positive tail: symmetric codes waste half the grid, min–max wastes the rest.</p></div>
<div class="card c2"><span class="k">matmuls</span><h4>Two activation × activation products</h4><p>QKᵀ and PV multiply two quantized activations, so neither side has a fixed calibration-time weight.</p></div>
</div>

The linear layers themselves — QKV, the output projection, the two MLP layers — quantize like any other weights. The difficulty is in the activations flowing between them.

<div class="lab" data-lab="softmax"><noscript>Interactive: uniform vs log₂ quantization of a softmax attention row, with the fraction of probabilities rounded to zero and the output SQNR.</noscript></div>

<div class="rung" data-r="2" data-t="Each distribution and the method built for it"></div>

## Post-LayerNorm: inter-channel variation

LayerNorm normalizes each token over its channels and then applies a learned per-channel affine map, $y_c = \gamma_c \hat x_c + \beta_c$. Training drives a few channels' $\gamma_c$ and $\beta_c$ far from the rest, so the post-LN activations — the inputs to QKV and FC1 — have a few channels with tens of times the range of the others. Per-tensor activation scales are set by those channels and crush the rest; per-channel activation scales would fix it but cannot be factored out of the GEMM ([Chapter 4](./04_granularity.md)).

Two published answers:

- **FQ-ViT's Power-of-Two Factor (PTF)** gives each channel a scale $s \cdot 2^{\alpha_c}$, $\alpha_c \in \{0, 1, 2, 3\}$: one shared base scale and zero-point, plus a per-channel shift. FQ-ViT applies it to the LayerNorm's *input* (the residual stream), where integer LayerNorm can align channels with bit shifts before computing means and variances.
- **RepQ-ViT's scale reparameterization** quantizes post-LN activations per channel during calibration, then **folds** the per-channel factors into LayerNorm's $\gamma, \beta$ and the next layer's weights, leaving a per-tensor quantizer at inference. Rung 3 derives why that is exact.

## Post-softmax: uniform, log₂ and twin uniform

Attention probabilities are non-negative, sum to one over $N$ keys (197 for ViT-B/16 at 224 px), and have **mean $1/N$**. A uniform $b$-bit grid on $[0, 1]$ has a step of $1/(2^b - 1)$, so anything below half a step rounds to zero. Whether that matters depends on the head:

| Grid | Levels | Peaked heads (one dominant key) | Diffuse heads (attention spread out) | Integer arithmetic | Choose this when |
|---|---|---|---|---|---|
| **Uniform** | $k/(2^b-1)$ | good: the large values carry the output | fails: almost every probability rounds to zero | standard INT8 PV matmul | 8 bits, mostly peaked heads |
| **Log₂** (FQ-ViT's Log-Int-Softmax) | $2^{-k}$ | coarse for large values: up to √2 relative error | good: relative error is the same at every magnitude | PV by bit shifts: $v \cdot 2^{-k}$ is `v >> k` | 4 bits, integer-only targets |
| **Twin uniform** (PTQ4ViT) | fine step on $[0, 2^{-k})$, coarse on $[0, 1]$ | best: large values get the coarse grid, the tail the fine one | good at 6 bits, weaker than log₂ at 4 | two scales, both powers of two apart | General PTQ at 6–8 bits |
| **FP16 / FP8 softmax** | float | exact enough | exact enough | needs a float or FP8 PV path | GPUs (Hopper and later) |

<details class="walk" id="walk-vitptq" data-walk="ptq/vitptq"><summary>Attention maps in a vision transformer: two step sizes, or a logarithm</summary></details>

## Post-GELU: asymmetry and a long tail

GELU's output lies in $[-0.17, \infty)$: a small negative lobe and an unbounded positive tail. Symmetric quantization wastes half its codes on negatives that never go below −0.17; min–max asymmetric quantization spends almost all its codes on a positive tail set by rare outliers. PTQ4ViT applies its twin-uniform idea here too — one range for the negative lobe, another for the positives — and pairs it with a Hessian-guided search of both scales. Rung 3 shows that, measured on the next layer's output, most of the benefit comes from **clipping the positive tail**; the negative lobe carries little of the output's energy.

## PTQ4ViT's Hessian-guided search

PTQ4ViT chooses scales not by the MSE of each tensor but by a second-order approximation of the **task loss**: the error in a layer's output weighted by the gradient of the loss with respect to that output (a diagonal Fisher approximation of the Hessian). It searches each layer's weight and activation scales alternately to minimize that weighted error. This is the same move BRECQ makes for CNNs ([Chapter 11](./11_reconstruction_ptq.md)): measure error where it matters, not where it is easy.

## Where ViTs sit between CNNs and LLMs

| Axis | CNN | ViT | LLM | Choose this when |
|---|---|---|---|---|
| **Normalization** | BatchNorm, folded away | LayerNorm, stays at runtime | RMSNorm/LayerNorm, stays | — |
| **Activation outliers** | rare; per-channel weight issues instead | moderate, systematic post-LN channels | severe, a few channels at 100× (Ch. 15) | — |
| **Nonlinearity** | ReLU/ReLU6 | GELU | SwiGLU / GELU | — |
| **Attention** | none | softmax over ~200 tokens | softmax over thousands; KV cache | — |
| **Bottleneck at inference** | compute | compute (batch) | memory bandwidth (decode) | — |
| **Standard PTQ** | INT8 W8A8, static | W8A8 with LN/softmax/GELU in FP16, or FP8 | W4A16 weight-only, W8A8 with smoothing, FP8 | — |
| **Methods that transfer** | CLE, AdaRound, BRECQ → ViT | — | SmoothQuant, rotation, GPTQ → ViT | Chapter 34 |

ViTs sit in the middle on every axis, which is why methods move through them in both directions: reconstruction methods from CNNs, outlier-smoothing and rotation methods from LLMs. [Chapter 34](./34_cross_pollination.md) builds that argument in full.

<div class="rung" data-r="3" data-t="Measuring the three distributions"></div>

## The experiment

The code builds the three distributions of a ViT-B block and quantizes each. **1:** post-LN activations of 197 tokens × 768 channels, where 12 channels have LayerNorm gains of 8–20 and offsets of several units, feeding a QKV-sized linear layer with 8-bit weights. **2:** attention probabilities for a peaked head (one dominant key per query) and a diffuse one, multiplied by a value matrix. **3:** post-GELU activations with rare large pre-activations, feeding FC2. Each line reports SQNR at the *output* of the following operation.

<details class="code-fold" markdown="1">
<summary>Post-LN, softmax and post-GELU under four quantizers each (55 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
T, C = 197, 768                                            # ViT-B/16 tokens and width
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
def fq(x, lo, hi, b):                                      # asymmetric uniform; lo/hi may be per-channel arrays
    s = (hi - lo) / (2 ** b - 1); return np.clip(np.round((x - lo) / s), 0, 2 ** b - 1) * s + lo
def fqw(W, b): s = np.abs(W).max(1, keepdims=True) / (2 ** (b - 1) - 1); return np.clip(np.round(W / s), 1 - 2 ** (b - 1), 2 ** (b - 1) - 1) * s

# 1. Post-LayerNorm activations: LN's per-channel gamma/beta create a few systematic outlier channels
z = rng.standard_normal((T, C)); z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
g, bt = rng.uniform(0.5, 1.5, C), 0.3 * rng.standard_normal(C)
o = rng.choice(C, 12, replace=False); g[o], bt[o] = rng.uniform(8, 20, 12), 5 * rng.standard_normal(12)
X = z * g + bt; W = rng.standard_normal((C, C)) / np.sqrt(C); Y = X @ W.T
lo, hi = X.min(0), X.max(0)
print(f"post-LN channel ranges span {(hi - lo).max() / (hi - lo).min():.0f}x")
def ptf(X, b, K=3):                                        # FQ-ViT power-of-two factor: channel scale = s * 2^alpha_c
    s = (X.max() - X.min()) / (2 ** b - 1) / 2 ** K; zp = np.round(-X.min() / (s * 2 ** K)); out = np.empty_like(X)
    for c in range(X.shape[1]):
        cands = [(np.clip(np.round(X[:, c] / (s * 2 ** a)) + zp, 0, 2 ** b - 1) - zp) * s * 2 ** a for a in range(K + 1)]
        out[:, c] = min(cands, key=lambda q: ((X[:, c] - q) ** 2).sum())
    return out
m, r = (lo + hi) / 2, (hi - lo) / (hi - lo).mean()        # RepQ-style reparameterization: X' = (X - m)/r, W' = W r, b' = W m
Xr, Wr, br = (X - m) / r, W * r, W @ m
for b in (8, 6, 4):
    pt = fq(X, X.min(), X.max(), b); pc = fq(X, lo, hi, b); Xp = fq(Xr, Xr.min(), Xr.max(), b)
    print(f"A{b}/W8 QKV output SQNR: per-tensor {sqnr(Y, pt @ fqw(W, 8).T):5.1f} dB | per-channel (not deployable) "
          f"{sqnr(Y, pc @ fqw(W, 8).T):5.1f} | power-of-two factor {sqnr(Y, ptf(X, b) @ fqw(W, 8).T):5.1f} | "
          f"reparameterized, per-tensor {sqnr(Y, Xp @ fqw(Wr, 8).T + br):5.1f}")

# 2. Post-softmax attention probabilities: uniform, log2 (FQ-ViT) and twin uniform (PTQ4ViT), peaked and diffuse heads
def log2q(p, b): e = np.round(-np.log2(np.maximum(p, 1e-30))); return np.where(e <= 2 ** b - 1, 2.0 ** -e, 0)
def twin(p, b, k):                                         # [0, 2^-k) with a fine step, [0, 1] with step 2^-(b-1)
    d1, d2 = 2.0 ** -k / 2 ** (b - 1), 1 / 2 ** (b - 1)
    return np.where(p < 2.0 ** -k, np.minimum(np.round(p / d1), 2 ** (b - 1) - 1) * d1, np.round(p / d2) * d2)
V = rng.standard_normal((T, 64))
for head, sc, pk in (("peaked", 2.5, 6), ("diffuse", 1.0, 0)):
    Sc = rng.standard_normal((T, T)) * sc; Sc[np.arange(T), rng.integers(0, T, T)] += pk
    P = np.exp(Sc - Sc.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); O = P @ V
    for b in (6, 4):
        u = np.round(P * (2 ** b - 1)) / (2 ** b - 1); tw = max((sqnr(O, twin(P, b, k) @ V), k) for k in range(1, 12))
        print(f"softmax, {head:7s} head (mean max prob {P.max(1).mean():.2f}), {b}-bit: uniform {sqnr(O, u @ V):5.1f} dB "
              f"({(u == 0).mean():5.1%} zeros) | log2 {sqnr(O, log2q(P, b) @ V):5.1f} dB | twin uniform {tw[0]:5.1f} dB")

# 3. Post-GELU into FC2: a small negative tail and a long positive one
pre = rng.standard_normal((256, 3072)) * 1.5; pre[rng.random(pre.shape) < 1e-3] *= 6
G = 0.5 * pre * (1 + np.tanh(0.79788456 * (pre + 0.044715 * pre ** 3)))
W2 = rng.standard_normal((768, 3072)) / np.sqrt(3072); Y2 = G @ W2.T
def twin_g(h, b):                                          # half the codes for [min, 0), half for [0, h]
    t = G.copy(); n = G < 0; t[n] = fq(G[n], G.min(), 0, b - 1); t[~n] = fq(G[~n], 0, h, b - 1); return t
for b in (8, 4):
    hs = np.linspace(0.1, 1, 40) * G.max(); m = np.abs(G).max()
    r = [sqnr(Y2, fq(G, -m, m, b) @ W2.T), sqnr(Y2, fq(G, G.min(), G.max(), b) @ W2.T),
         max(sqnr(Y2, fq(G, G.min(), h, b) @ W2.T) for h in hs), max(sqnr(Y2, twin_g(h, b) @ W2.T) for h in hs)]
    print(f"post-GELU {b}-bit, FC2 output SQNR: symmetric {r[0]:5.1f} dB | asymmetric min-max {r[1]:5.1f} | "
          f"asymmetric, MSE-clipped {r[2]:5.1f} | twin (neg/pos), MSE-clipped {r[3]:5.1f}")
```

```text
post-LN channel ranges span 49x
A8/W8 QKV output SQNR: per-tensor  23.4 dB | per-channel (not deployable)  40.3 | power-of-two factor  37.1 | reparameterized, per-tensor  29.0
A6/W8 QKV output SQNR: per-tensor  11.3 dB | per-channel (not deployable)  32.0 | power-of-two factor  26.8 | reparameterized, per-tensor  27.5
A4/W8 QKV output SQNR: per-tensor  -2.2 dB | per-channel (not deployable)  19.8 | power-of-two factor  15.2 | reparameterized, per-tensor  19.4
softmax, peaked  head (mean max prob 0.38), 6-bit: uniform  24.5 dB (91.8% zeros) | log2  14.3 dB | twin uniform  30.2 dB
softmax, peaked  head (mean max prob 0.38), 4-bit: uniform  16.0 dB (97.4% zeros) | log2  14.3 dB | twin uniform  19.7 dB
softmax, diffuse head (mean max prob 0.05), 6-bit: uniform   6.7 dB (82.5% zeros) | log2  13.9 dB | twin uniform  22.3 dB
softmax, diffuse head (mean max prob 0.05), 4-bit: uniform   1.2 dB (99.2% zeros) | log2  13.9 dB | twin uniform  10.0 dB
post-GELU 8-bit, FC2 output SQNR: symmetric  25.2 dB | asymmetric min-max  31.3 | asymmetric, MSE-clipped  32.8 | twin (neg/pos), MSE-clipped  29.9
post-GELU 4-bit, FC2 output SQNR: symmetric  -2.3 dB | asymmetric min-max   9.2 | asymmetric, MSE-clipped  16.6 | twin (neg/pos), MSE-clipped  15.1
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Post-LN channel ranges span 49×. Per-tensor activations give 23.4 dB at A8 and collapse below A6; per-channel would give 40.3 dB; power-of-two factors recover 37.1 dB; the reparameterized per-tensor quantizer gives 29.0 dB at A8 but 19.4 dB at A4, almost exactly the per-channel 19.8. Softmax: on a peaked head, twin uniform beats uniform (30.2 vs 24.5 dB at 6 bits); on a diffuse head, uniform collapses (6.7 dB at 6 bits, 1.2 dB at 4 bits, 99% zeros) while log₂ holds 13.9 dB and twin uniform 22.3 dB at 6 bits. Post-GELU: symmetric codes lose 6 dB at 8 bits and everything at 4; MSE clipping of the positive tail lifts 4-bit from 9.2 to 16.6 dB; the twin scheme does not beat it here.</div>

Three conclusions follow, and each is more general than the experiment:

1. **Reparameterization moves the problem into the weights.** At A8, the reparameterized layer trails per-channel activations by 11 dB because the next layer's weight columns were multiplied by channel ranges up to several times the mean, and 8-bit per-output-channel weight scales absorb that badly. At A4 the activation error dominates and reparameterization matches per-channel. This is SmoothQuant's trade-off exactly ([Chapter 26](./26_smoothquant.md)).
2. **No single softmax grid wins.** Peaked heads want the large values precise; diffuse heads want the small values representable. Twin uniform covers both at 6 bits; log₂ is the most robust at 4.
3. **Judge a quantizer on the next layer's output.** The twin scheme improves the negative GELU lobe by tens of dB but loses one bit on the positive side, which carries almost all of FC2's output energy.

### Why reparameterization is exact

Let the post-LN activation be $X = \gamma \odot \hat x + \beta$ and the next layer $Y = W X + b$. Pick per-channel factors $r_c > 0$ and offsets $m_c$, and define

$$X' = \frac{X - m}{r} = \frac{\gamma}{r} \odot \hat x + \frac{\beta - m}{r}, \qquad W' = W \operatorname{diag}(r), \qquad b' = b + W m.$$

Then $W' X' + b' = W(X - m) + Wm + b = WX + b$ exactly. The first expression shows $X'$ is just LayerNorm with new affine parameters $\gamma/r$ and $(\beta - m)/r$ — so the transformation costs nothing at runtime. Choosing $r_c$ proportional to channel $c$'s range and $m_c$ at its centre makes all channels' ranges equal, and a per-tensor quantizer fits them all. The price is paid in $W'$, whose columns are scaled by $r$.

### Why uniform quantization fails on diffuse attention

With $N$ keys the average probability is $1/N$. A uniform $b$-bit grid rounds $p$ to zero when $p < 1/(2(2^b - 1))$. For $N = 197$ and $b = 4$ that threshold is 0.033 — six times the average probability — so in a head whose largest probability is 0.05, nearly every entry becomes zero and the attention output vanishes. A log₂ grid has relative error at most $\sqrt 2$ at every magnitude down to $2^{-(2^b - 1)}$, so it represents the whole row with bounded relative error. Its weakness is the other end: a probability of 0.7 rounds to 0.5 or 1.

<div class="rung" data-r="4" data-t="Quantizing a ViT in practice"></div>

## The practical recipe

| Component | GPU (TensorRT, ModelOpt) | NPU / mobile | Choose this when |
|---|---|---|---|
| QKV, projection, FC1, FC2 | INT8 per-channel or FP8 | INT8 per-channel | Always quantize |
| Post-LN activations | INT8 per-tensor with smoothing/reparameterization, or FP8 | INT8 with reparameterization; INT16 if supported | Accuracy loss traced to QKV/FC1 inputs |
| LayerNorm itself | FP16 | FP16 or INT16 | Keep high precision |
| QKᵀ and PV matmuls | FP8 (E4M3) or FP16 | INT8 with a log₂ or twin softmax output, or INT16 | Long sequences make them significant |
| Softmax | FP16/FP32 | FP16, or integer-only with a log₂ output | Keep high precision unless integer-only |
| GELU | FP16, fused into FC1's epilogue | LUT or FP16 | Keep high precision |

On Hopper-class and newer GPUs, **FP8 E4M3** handles post-LN and post-GELU distributions far better than INT8 (it has relative, not absolute, precision) and is the simplest route to a fast ViT. On integer-only NPUs, the methods in this chapter are the route.

```python
# no-run — FP8 or INT8 ViT for TensorRT through ModelOpt, LayerNorm and softmax left in FP16
import timm, torch
import modelopt.torch.quantization as mtq
model = timm.create_model("vit_base_patch16_224", pretrained=True).cuda().eval()
def forward_loop(m):
    for img, _ in calib_loader: m(img.cuda())               # 256–1024 images, deployment preprocessing
model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)  # or mtq.INT8_DEFAULT_CFG with smoothing
torch.onnx.export(model, torch.randn(1, 3, 224, 224).cuda(), "vit_q.onnx")
```

<div class="callout pitfall"><span class="ct">ViT pitfalls</span><ul><li><b>Quantizing LayerNorm's output per tensor with no smoothing.</b> A handful of channels set the scale; this is the most common source of large ViT PTQ drops.</li><li><b>A uniform INT8 softmax on long sequences.</b> At high resolution (thousands of tokens) the average probability falls below the INT8 step and diffuse heads vanish.</li><li><b>Symmetric GELU outputs.</b> Half the codes are wasted on values that cannot occur.</li><li><b>Calibrating on 32 images.</b> Post-LN outlier channels are systematic, but their exact ranges need a few hundred images to settle.</li></ul></div>

<div class="rung" data-r="5" data-t="Where ViT quantization is going"></div>

## Low-bit ViTs and vision encoders

- **W4A4 ViTs.** Rotation and smoothing methods from LLMs ([Chapter 27](./27_rotation_methods.md)) apply to ViT linear layers directly; noise-injection methods such as NoisyQuant (CVPR 2023) flatten activation distributions before quantization. 4-bit activations remain the hard frontier.
- **Vision encoders inside multimodal LLMs.** CLIP, SigLIP and similar encoders in multimodal models are often left in BF16 while the language model is quantized; quantizing them is part of [Chapter 33](./33_moe_ssm_multimodal.md).
- **Hybrid architectures.** Models that mix convolutions and attention (ConvNeXt-style stems, efficient hybrids for mobile) combine Chapter 17's and this chapter's problems and are usually quantized layer type by layer type.

<div class="callout frontier"><span class="ct">Open question</span>Is there a softmax quantizer that is right for every head? Peaked and diffuse heads want different grids, and the mix changes with resolution and depth. Per-head quantizer choice, or keeping softmax in FP8 where hardware allows, are the current answers; an integer grid that is robust to both remains open.</div>

<div class="rung-end"></div>

## Key Takeaways

- ViT linear layers quantize like CNN layers; the trouble is post-LayerNorm activations, softmax probabilities and post-GELU activations.
- Post-LN inter-channel variation is handled by per-channel power-of-two factors (FQ-ViT) or by per-channel quantization reparameterized into LayerNorm and the next weights (RepQ-ViT) — exact in float, but it moves difficulty into the weights.
- Uniform grids fail on diffuse attention; log₂ grids are robust and shift-friendly; twin uniform grids serve peaked and diffuse heads at 6–8 bits.
- For post-GELU, clip the positive tail and use asymmetric codes; judge every quantizer on the next layer's output.
- On modern GPUs, FP8 sidesteps most of these problems; on integer NPUs, these methods are the route.

## Check yourself

<details class="check"><summary>Why can't LayerNorm's per-channel scaling be folded away the way BatchNorm's is?</summary><p>BatchNorm uses fixed running statistics at inference, so it is an affine map that folds into the preceding conv. LayerNorm normalizes each token by its own mean and variance computed at runtime; only its final affine part (γ, β) is fixed, and that is exactly what reparameterization methods fold into the next layer.</p></details>

<details class="check"><summary>For N = 197 keys at 4 bits, below which probability does a uniform grid on [0, 1] round to zero, and why does that matter?</summary><p>Below 1/(2·15) ≈ 0.033. The average probability is 1/197 ≈ 0.005, so in diffuse heads nearly every probability is below the threshold and the attention output disappears.</p></details>

<details class="check"><summary>Reparameterization makes post-LN activations per-tensor-friendly. What does it cost?</summary><p>The next layer's weight columns are multiplied by the channel factors, so weight quantization becomes harder; at high activation precision this can cost more than it saves.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| An Image is Worth 16x16 Words (ViT) | Dosovitskiy et al., 2020 | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) | The architecture |
| Training data-efficient image transformers (DeiT) | Touvron et al., 2020 | [arXiv:2012.12877](https://arxiv.org/abs/2012.12877) | The models most ViT quantization papers evaluate |
| Post-Training Quantization for Vision Transformer | Liu et al., 2021 | [arXiv:2106.14156](https://arxiv.org/abs/2106.14156) | Early ViT PTQ with ranking-aware objectives |
| PTQ4ViT: Post-Training Quantization Framework for Vision Transformers with Twin Uniform Quantization | Yuan et al., 2021 | [arXiv:2111.12293](https://arxiv.org/abs/2111.12293) | Twin uniform quantization; Hessian-guided scale search |
| FQ-ViT: Post-Training Quantization for Fully Quantized Vision Transformer | Lin et al., 2021 | [arXiv:2111.13824](https://arxiv.org/abs/2111.13824) | Power-of-two factors; Log-Int-Softmax |
| RepQ-ViT: Scale Reparameterization for Post-Training Quantization of Vision Transformers | Li et al., 2022 | [arXiv:2212.08254](https://arxiv.org/abs/2212.08254) | Per-channel to per-tensor reparameterization of post-LN activations |
| NVIDIA Model Optimizer | NVIDIA | [github.com/NVIDIA/TensorRT-Model-Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) | FP8 and INT8 configurations for ViTs |
