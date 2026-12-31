---
title: "Chapter 34 — Do LLM Methods Work on CNNs?"
description: "An argument in five parts: the lineage (the famous LLM quantization methods descend from CNN-era work), what transfers mechanically (convolution as GEMM via im2col, Hessians accumulated over spatial positions, groups along C_in·k·k, equalization needing a scale-equivariant path, rotation needing a consistent channel basis), what does not (depthwise grouping, spatial outliers, missing grouped-INT4 conv kernels, BatchNorm interplay), a concrete recipe, and a decision table — with every mechanical claim measured from scratch."
related:
  - { id: mo-ptq, why: "PTQ methods for CNNs and LLMs side by side." }
  - { id: vision, why: "The CNN and ViT architectures the transfer targets." }
  - { id: mo-atlas, why: "The atlas of compression methods across model families." }
---

[← Back to Table of Contents](./README.md)

# Chapter 34 — Do LLM Methods Work on CNNs?

> *"These were never 'LLM techniques'. They are linear-layer techniques that became famous on LLMs."*

<div class="rung" data-r="0" data-t="A recipe that came home"></div>

## The recipe that came home

A grandmother invents a soup recipe in her village. Her grandson moves to a big city, cooks it in a restaurant with huge pots, and it becomes famous — people call it "the city soup". Years later, someone in the village asks: "Can we make the famous city soup here, in our small kitchens?"

The answer is: **of course — it was ours to begin with.** But not every step comes back unchanged. The city version uses a giant pot that the village kitchens don't have. One spice grows only in the city's market. So you take the recipe home and check each step: this one works as it is, this one needs a smaller pot, this one needs a different spice, and this one simply can't be done in a village kitchen.

The quantization methods that became famous on large language models — GPTQ, SmoothQuant, AWQ, rotations — mostly grew from ideas first developed for image networks. This chapter takes them back to ConvNets and checks each step.

<div class="rung" data-r="1" data-t="Part 1 — the lineage"></div>

## Part 1 — The lineage

The direction of travel was originally CNN → LLM.

<div class="timeline">
<div class="tl c1"><span class="y">1989</span><b>Optimal Brain Damage</b> — second-order saliency, demonstrated on a handwritten-digit recognition network.</div>
<div class="tl c1"><span class="y">1993</span><b>Optimal Brain Surgeon</b> — inverse-Hessian compensation of the remaining weights.</div>
<div class="tl c2"><span class="y">2018</span><b>Per-channel weight scales</b> become the CNN standard (Krishnamoorthi's whitepaper; MobileNets).</div>
<div class="tl c2"><span class="y">2019</span><b>Cross-layer equalization + bias correction</b> (DFQ) — per-channel rescaling through ReLUs, evaluated on MobileNetV2. <b>HAWQ</b> — Hessian-aware sensitivity on ResNets and Inception.</div>
<div class="tl c2"><span class="y">2020–21</span><b>AdaRound, BRECQ</b> — layer- and block-wise reconstruction with calibration data, built and evaluated on ResNets, MobileNets, RegNets.</div>
<div class="tl c4"><span class="y">2022</span><b>OBC/OBQ</b> — exact layer-wise OBS for quantization, evaluated on <b>ResNet-18/50 and YOLOv5</b> as well as BERT.</div>
<div class="tl c5"><span class="y">2022</span><b>GPTQ</b> = OBQ made fast for LLMs. <b>SmoothQuant</b> = cross-layer equalization's per-channel rescaling, applied between activations and weights.</div>
<div class="tl c5"><span class="y">2023</span><b>AWQ</b> = sensitivity-weighted rescaling, with salience measured by activations. <b>QuIP</b> = incoherence processing, a classical decorrelation idea.</div>
<div class="tl c6"><span class="y">2024</span><b>QuaRot, SpinQuant</b> = rotations of a residual stream, the one genuinely transformer-specific structural idea.</div>
</div>

The conclusion is the chapter's thesis: **these are linear-layer techniques.** What changed between eras is the layer's shape, the activation statistics and the hardware — and those are exactly what decide whether each method transfers back.

<div class="rung" data-r="2" data-t="Parts 2 and 3 — what transfers, and what does not"></div>

## Part 2 — What transfers, mechanically

### A convolution is a GEMM

`im2col` (PyTorch's `nn.Unfold`) turns every $k_h \times k_w$ input patch at every output position into a row, so a convolution becomes

$$Y_{[N H W,\; C_\text{out}]} = X_{\text{unf}\,[N H W,\; C_\text{in} k_h k_w]} \; W^\top_{[C_\text{in} k_h k_w,\; C_\text{out}]}.$$

The GEMM's input dimension is $K = C_\text{in} k_h k_w$, flattened in $(c, k_h, k_w)$ order — **exactly the axis GPTQ updates along and AWQ/GPTQ groups are formed along.** A 3 × 3 conv with 256 input channels has $K = 2304$: eighteen groups of 128 per output channel.

<div class="lab" data-lab="convgemm"><noscript>Interactive: im2col for 1×1, 3×3 and 7×7 convolutions and depthwise convolutions, showing the GEMM input dimension and where groups of 32–128 land.</noscript></div>

### What each method requires of a layer, and whether a conv provides it

| Method | Requirement | Standard conv | Depthwise conv | Choose this when |
|---|---|---|---|---|
| **GPTQ / OBQ** | a GEMM and a Hessian $H = XX^\top$ over the input dimension | yes: unfold; $H$ accumulates over batch **and spatial positions** — more samples per image | yes, but $H$ is 9 × 9 per channel | Weight-only or low-bit weights |
| **Group quantization** | many weights per row along K | yes: $C_\text{in} k^2$ is large | **no**: 9 weights per row — one group | Grouped formats |
| **AWQ scaling** | channel salience from activations; somewhere to fold $1/s$ | yes, through BN/ReLU into the previous conv | per channel only | Weight-only with salient channels |
| **SmoothQuant / CLE** | a scale-equivariant path to fold into | Conv → BN → ReLU → Conv: yes (that is CLE) | yes (CLE was built for it) | Per-tensor targets |
| | | Conv → SiLU/GELU → Conv: not cleanly | not cleanly | — |
| **Rotation** | a consistent channel basis on both sides | within a stage, across 1×1 convs: possible | no | Rarely worth it for CNNs |
| **AdaRound / BRECQ** | per-layer or per-block reconstruction | yes: built for it | yes | The CNN default for low bits |

The spatial dimension **helps** Hessian-based methods: one 224 × 224 image at a 56 × 56 feature map contributes 3136 rows to $X_\text{unf}$, so a few dozen images fill a Hessian that an LLM needs hundreds of thousands of tokens for.

## Part 3 — What does not transfer

**Depthwise convolutions.** Each filter has $k^2 = 9$ weights. GPTQ's per-channel machinery still runs — and rung 4 shows it helping on spatially smooth inputs — but **group quantization** has nothing to group, the per-channel scale is the only scale, and the channel-range spread that makes depthwise layers hard ([Chapter 17](./17_cnn_quantization_anatomy.md)) is between rows, which no within-row method touches.

**Spatial, input-dependent outliers.** LLM activation outliers are **channel-consistent**: the same few channels, every token ([Chapter 15](./15_outliers.md)). That is what SmoothQuant's per-channel migration exploits. CNN activation outliers are more often **spatial** — a bright highlight, an object edge — large across many channels at a few positions, and they move with the input. A per-channel scale has much less to bite on (rung 4: 1.7 dB of gain against 12.6 dB for channel-consistent outliers).

**Kernels.** CNN runtimes — TFLite/LiteRT, QNN, Ethos-U, TensorRT's conv path — execute per-channel INT8 (and some INT4 per-channel) convolutions. Almost none execute **grouped INT4 convolutions**. You can compute a GPTQ g128 solution for a ResNet and have no hardware that runs it as such: the win is **compression** (download size, storage), not latency, unless you re-quantize to the target's per-channel format.

**BatchNorm.** GPTQ, AWQ and their relatives modify weights. If BN is folded *after* quantization, the folded weights are off-grid; if it is folded before, the BN statistics used for calibration must be the deployed ones. Fold first, quantize the folded weights, and never re-estimate BN afterwards ([Chapter 5](./05_graph_representation.md)).

<div class="rung" data-r="3" data-t="Each mechanical claim, measured"></div>

## Measuring the transfer

The code checks the claims: im2col reproduces a direct 3 × 3 convolution; 8 images give 2048 patches for a 576 × 576 Hessian; GPTQ against RTN on an unfolded 3 × 3 conv at INT4/INT3 with several group sizes; GPTQ on depthwise 3 × 3 filters; and SmoothQuant on channel-consistent versus spatial activation outliers.

<details class="code-fold" markdown="1">
<summary>Convolution as GEMM, GPTQ on convs, SmoothQuant on spatial outliers (57 lines)</summary>

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
rng = np.random.default_rng(0)
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
def smooth(x, k=3):                                             # spatially correlated "image-like" feature maps
    for ax in (2, 3): x = sum(np.roll(x, s, ax) for s in range(-k, k + 1)) / (2 * k + 1)
    return x
def feats(n, C, H=16): return np.maximum(smooth(rng.standard_normal((n, C, H, H))) * 3 + 0.2, 0)   # post-ReLU
def unfold(x, k=3):                                             # im2col: (N, C, H, W) -> (N*H*W, C*k*k), PyTorch's (c, kh, kw) order
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1))); p = windows(xp, (k, k), axis=(2, 3))   # N, C, H, W, k, k
    return p.transpose(0, 2, 3, 1, 4, 5).reshape(-1, x.shape[1] * k * k)
def conv_direct(x, Wc):                                         # reference 3x3 convolution, stride 1, padding 1
    p = windows(np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1))), (3, 3), axis=(2, 3))
    return np.einsum("nchwij,ocij->nohw", p, Wc)

Cin, Cout = 64, 64
Wc = rng.standard_normal((Cout, Cin, 3, 3)) * 0.05
x = feats(2, Cin); W = Wc.reshape(Cout, -1)                     # the conv weight as a GEMM weight: [C_out, C_in*9]
y_gemm = (unfold(x) @ W.T).reshape(2, 16, 16, Cout).transpose(0, 3, 1, 2)
print(f"conv as GEMM: K = C_in*3*3 = {W.shape[1]}; max |im2col GEMM - direct conv| = {np.abs(y_gemm - conv_direct(x, Wc)).max():.1e}")

def rtn(W, b, g):
    Wg = W.reshape(W.shape[0], -1, g); lo, hi = Wg.min(-1, keepdims=True), Wg.max(-1, keepdims=True); s = (hi - lo) / (2 ** b - 1)
    return (np.round((Wg - lo) / s) * s + lo).reshape(W.shape)
def gptq(W, X, b, g, damp=0.01):                                # compact GPTQ (Chapter 24), H accumulated over every patch
    d = W.shape[1]; W = W.copy(); H = X.T @ X / len(X); H += damp * np.mean(np.diag(H)) * np.eye(d)
    U = np.linalg.cholesky(np.linalg.inv(H)).T; Q = np.zeros_like(W)
    for i in range(d):
        if i % g == 0: lo, hi = W[:, i:i + g].min(1), W[:, i:i + g].max(1); s = np.maximum(hi - lo, 1e-12) / (2 ** b - 1)
        Q[:, i] = np.round((W[:, i] - lo) / s) * s + lo; W[:, i:] -= np.outer((W[:, i] - Q[:, i]) / U[i, i], U[i, i:])
    return Q
Xcal, Xte = unfold(feats(8, Cin)), unfold(feats(16, Cin))       # 8 calibration images = 8 * 256 = 2048 patches
print(f"calibration: 8 images give {len(Xcal)} patches for a {W.shape[1]}x{W.shape[1]} Hessian")
for b, g in ((4, 576), (4, 64), (3, 64), (3, 32)):
    print(f"3x3 conv, INT{b} {'per-channel' if g == 576 else f'g{g}':11s}: RTN {sqnr(Xte @ W.T, Xte @ rtn(W, b, g).T):5.2f} dB,"
          f" GPTQ {sqnr(Xte @ W.T, Xte @ gptq(W, Xcal, b, g).T):5.2f} dB")

# Depthwise 3x3: each output channel sees only its own input channel -> a 9-weight row with its own 9x9 Hessian
Wd = rng.standard_normal((Cin, 9)) * 0.3 * np.exp(rng.standard_normal((Cin, 1)))
xc, xt = feats(8, Cin), feats(16, Cin)
ref = np.stack([unfold(xt[:, c:c + 1]) @ Wd[c] for c in range(Cin)])
for b in (4, 3):
    r = np.stack([unfold(xt[:, c:c + 1]) @ rtn(Wd[c:c + 1], b, 9)[0] for c in range(Cin)])
    gq = np.stack([unfold(xt[:, c:c + 1]) @ gptq(Wd[c:c + 1], unfold(xc[:, c:c + 1]), b, 9)[0] for c in range(Cin)])
    print(f"depthwise 3x3, INT{b} per-channel (9 weights, one group): RTN {sqnr(ref, r):5.2f} dB, GPTQ {sqnr(ref, gq):5.2f} dB")

# SmoothQuant needs channel-consistent outliers; CNN activation outliers are often spatial
def w8a8(X, W):
    sx = np.abs(X).max() / 127; sw = np.abs(W).max(1, keepdims=True) / 127
    return (np.round(X / sx) * sx) @ (np.round(W / sw) * sw).T
Wl = rng.standard_normal((256, 256)) * 0.05
for kind in ("channel-consistent (LLM-like)", "spatial (bright pixels, CNN-like)"):
    X = rng.standard_normal((4096, 256))
    if kind.startswith("channel"): X[:, rng.choice(256, 4, replace=False)] *= 30
    else: X[rng.choice(4096, 40, replace=False)] *= 30
    s = np.sqrt(np.abs(X).max(0) / np.abs(Wl).max(0))           # SmoothQuant alpha = 0.5
    print(f"{kind:34s}: W8A8 per-tensor {sqnr(X @ Wl.T, w8a8(X, Wl)):5.2f} dB -> smoothed {sqnr(X @ Wl.T, w8a8(X / s, Wl * s)):5.2f} dB")
```

```text
conv as GEMM: K = C_in*3*3 = 576; max |im2col GEMM - direct conv| = 2.9e-15
calibration: 8 images give 2048 patches for a 576x576 Hessian
3x3 conv, INT4 per-channel: RTN 18.40 dB, GPTQ 23.93 dB
3x3 conv, INT4 g64        : RTN 21.37 dB, GPTQ 26.43 dB
3x3 conv, INT3 g64        : RTN 15.02 dB, GPTQ 19.75 dB
3x3 conv, INT3 g32        : RTN 15.32 dB, GPTQ 20.92 dB
depthwise 3x3, INT4 per-channel (9 weights, one group): RTN 26.62 dB, GPTQ 31.86 dB
depthwise 3x3, INT3 per-channel (9 weights, one group): RTN 14.96 dB, GPTQ 23.34 dB
channel-consistent (LLM-like)     : W8A8 per-tensor 23.17 dB -> smoothed 35.74 dB
spatial (bright pixels, CNN-like) : W8A8 per-tensor 20.84 dB -> smoothed 22.51 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>The im2col GEMM matches a direct convolution to 3e−15. Eight 16 × 16 feature maps give 2048 patches for the 576-dimensional Hessian. GPTQ improves the 3 × 3 conv by 5–6 dB at every setting (INT4 per-channel 18.4 → 23.9 dB; INT3 g32 15.3 → 20.9 dB). On depthwise filters, whose 9 × 9 Hessians come from spatially smooth inputs, GPTQ improves INT4 from 26.6 to 31.9 dB and INT3 from 15.0 to 23.3 dB — but with one group per filter. SmoothQuant lifts W8A8 by 12.6 dB when outliers are channel-consistent and by 1.7 dB when they are spatial.</div>

The measurements sharpen the argument in one place. Depthwise convolutions are not where GPTQ's **mechanism** breaks — a 9 × 9 Hessian over correlated patches gives it plenty to work with. They are where **grouping** and the **grouped-INT4 kernel story** break, and where the real problem (ranges that differ by hundreds of times between channels) lies outside any within-row method's reach.

<div class="rung" data-r="4" data-t="Part 4 — the recipe"></div>

## Part 4 — The recipe

For a ResNet's convolutions (and a ViT's linear layers, which need no unfolding):

1. **Fold BatchNorm** into each conv; put the model in eval mode.
2. **Register a forward hook** on each conv that unfolds its input with the conv's own kernel size, stride, padding and dilation, and accumulates $H \mathrel{+}= X_\text{unf}^\top X_\text{unf}$ over every output position of every calibration image.
3. **Reshape the weight** to $[C_\text{out},\, C_\text{in} k_h k_w]$ — PyTorch's `weight.flatten(1)`, which matches `nn.Unfold`'s $(c, k_h, k_w)$ order.
4. **Run GPTQ** with groups along that axis (or per channel, if the target runtime is per-channel), act-order optional.
5. **Process layers in order**, feeding each layer the outputs of the already-quantized layers before it.
6. **Reshape back** and export — per-channel INT8/INT4 for a CNN runtime; grouped formats only if a kernel exists.

```python
# no-run — Hessian accumulation for a Conv2d, as in GPTQ's reference implementation
import torch, torch.nn as nn
class ConvHessian:
    def __init__(self, conv):
        self.conv, self.H, self.n = conv, 0, 0
        self.unfold = nn.Unfold(conv.kernel_size, dilation=conv.dilation, padding=conv.padding, stride=conv.stride)
    def __call__(self, module, inp, out):
        x = self.unfold(inp[0].float())                          # [B, C_in*kh*kw, positions]
        x = x.permute(1, 0, 2).flatten(1)                        # [C_in*kh*kw, B*positions]: one column per patch
        self.H = self.H * (self.n / (self.n + x.shape[1])) + 2 * (x @ x.T) / (self.n + x.shape[1]); self.n += x.shape[1]
hooks = {name: ConvHessian(m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d) and m.groups == 1}
handles = [m.register_forward_hook(hooks[n]) for n, m in model.named_modules() if n in hooks]
for img, _ in calib_loader: model(img)                           # 32–128 images usually suffice
# then, per layer: W = conv.weight.flatten(1); Q = gptq(W, hooks[name].H, bits=4, group=...); conv.weight.data = Q.view_as(conv.weight)
```

The GPTQ reference implementation includes exactly this unfolding for `Conv2d` layers, because its predecessor (OBC) was evaluated on ResNets and YOLO. Published evidence beyond that is thin: OBC reported strong ResNet and YOLOv5 results for its exact OBS quantizer; ViT PTQ work borrows Hessian- and reconstruction-based ideas routinely ([Chapter 21](./21_vision_transformers.md)); and the AWQ authors argue for its generality chiefly through multimodal and instruction-tuned language models. **Systematic head-to-head comparisons of GPTQ or AWQ against AdaRound/BRECQ on modern CNNs are scarce** — treat the measurements above as mechanism checks, not benchmark results.

### What to expect

- **INT8 per-channel:** RTN with good calibration is already near-lossless for most CNNs; GPTQ has little to add.
- **INT4 weights:** GPTQ's gain is large when the layer's input patches are correlated (natural images are); comparable to AdaRound in mechanism (both minimize layer output error), cheaper per layer, without AdaRound's learned rounding.
- **Depthwise layers:** GPTQ helps within each 9-weight row, but leave them at 8 bits unless measured otherwise — they are a tiny fraction of parameters.
- **Activations:** SmoothQuant and rotation transfer poorly; calibration and per-channel weights (Chapter 18) remain the CNN tools.

<div class="rung" data-r="5" data-t="Part 5 — the decision table"></div>

## Part 5 — The decision table

| Method | CNN | Depthwise CNN | ViT | LLM |
|---|---|---|---|---|
| **GPTQ** | ✅ transfers cleanly — unfold, accumulate H over positions | 🟡 with modification — per-channel only, tiny H, no groups | ✅ transfers cleanly — linear layers | ✅ native |
| **AWQ** | 🟡 with modification — fold 1/s through BN/ReLU; outliers less channel-consistent | ❌ does not transfer — no input channels to scale across | ✅ transfers — post-LN channels are salient | ✅ native |
| **SmoothQuant** | 🟡 with modification — CLE is the CNN form; spatial outliers limit it | 🟡 CLE form only | ✅ transfers — fold into LayerNorm | ✅ native |
| **Rotation (QuaRot/SpinQuant)** | ❌ mostly not — no residual stream with one basis across stages | ❌ does not transfer | 🟡 with modification — residual stream exists; patch-embedding and LN folding needed | ✅ native |
| **AdaRound / BRECQ** | ✅ native | ✅ native | ✅ transfers | 🟡 with modification — expensive at LLM scale |
| **Cross-layer equalization** | ✅ native (ReLU paths) | ✅ native | 🟡 via LayerNorm folding (that is SmoothQuant) | 🟡 same |
| **Group-wise INT4 weights** | 🟡 compression only — few runtimes run grouped INT4 convs | ❌ nothing to group | ✅ with GPU kernels | ✅ native |
| **LLM.int8()-style decomposition** | ❌ outliers are spatial, not feature-consistent | ❌ | 🟡 partial — some post-LN channels | ✅ native |

<div class="callout practice"><span class="ct">In practice</span>For a CNN on an NPU: per-channel INT8 with good calibration, then CLE/bias correction, then AdaRound or a GPTQ pass on the unfolded weights if INT4 weights are needed and the runtime supports per-channel INT4. For a ViT on a GPU: treat it as a small LLM — FP8, or SmoothQuant/rotation with GPTQ — with the ViT-specific softmax and LayerNorm care of Chapter 21.</div>

<div class="callout frontier"><span class="ct">Open question</span>The methods flowed CNN → LLM and are now flowing back, but the benchmarks have not followed: most LLM-era methods are rarely evaluated on CNNs, and most CNN-era methods rarely on LLMs. A shared evaluation across architectures — same bits, same budget, same metric — would settle several of the 🟡 entries above.</div>

<div class="rung-end"></div>

## Key Takeaways

- GPTQ, SmoothQuant and AWQ descend from CNN-era work (OBS/OBQ, cross-layer equalization, sensitivity weighting); they are linear-layer techniques.
- A convolution is a GEMM after im2col, with $K = C_\text{in}k_hk_w$ — the axis GPTQ updates along and groups are formed along. Spatial positions give Hessians many samples per image.
- GPTQ transfers cleanly to standard convs and works within depthwise filters; grouping does not transfer to depthwise layers.
- SmoothQuant needs channel-consistent outliers; CNN outliers are more often spatial, so per-channel migration helps much less.
- Rotations need a residual stream with one channel basis; CNNs with downsampling stages don't have one.
- Few CNN runtimes run grouped INT4 convolutions: the benefit there is compression, not latency.

## Check yourself

<details class="check"><summary>For a 3 × 3 conv with 128 input channels, what is the GEMM's input dimension, and how many groups of 128 does each output channel have?</summary><p>K = 128 × 9 = 1152, so nine groups of 128.</p></details>

<details class="check"><summary>Why does one calibration image give a CNN layer far more Hessian samples than one sentence gives an LLM layer?</summary><p>Every output position contributes one unfolded patch: a 56 × 56 feature map gives 3136 rows per image, while a sentence gives one row per token.</p></details>

<details class="check"><summary>Why does SmoothQuant help LLMs much more than CNNs?</summary><p>It rescales channels. LLM outliers live in the same few channels for every token; CNN outliers are often a few spatial positions across many channels, which a per-channel scale cannot isolate.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Optimal Brain Damage | LeCun, Denker, Solla, 1989 | [NeurIPS 1989](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html) | The second-order lineage |
| Second order derivatives for network pruning: Optimal Brain Surgeon | Hassibi & Stork, 1993 | [NeurIPS 1992](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html) | Inverse-Hessian compensation |
| Data-Free Quantization Through Weight Equalization and Bias Correction | Nagel et al., 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | Cross-layer equalization on MobileNets |
| HAWQ: Hessian AWare Quantization | Dong et al., 2019 | [arXiv:1905.03696](https://arxiv.org/abs/1905.03696) | Hessian sensitivity on CNNs |
| Up or Down? Adaptive Rounding for Post-Training Quantization | Nagel et al., 2020 | [arXiv:2004.10568](https://arxiv.org/abs/2004.10568) | Layer-wise reconstruction on CNNs |
| BRECQ | Li et al., 2021 | [arXiv:2102.05426](https://arxiv.org/abs/2102.05426) | Block reconstruction on CNNs |
| Optimal Brain Compression | Frantar & Alistarh, 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) | OBQ on ResNets and YOLOv5 |
| GPTQ | Frantar et al., 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | OBQ at LLM scale; Conv2d support in the reference code |
| SmoothQuant | Xiao et al., 2022 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | Per-channel migration for transformers |
| AWQ | Lin et al., 2023 | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) | Activation-aware scaling; generality claims |
| QuaRot | Ashkboos et al., 2024 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) | Residual-stream rotation |
