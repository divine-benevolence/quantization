---
title: "Chapter 17 — What Breaks in a ConvNet"
description: "The anatomy of CNN quantization failures: depthwise convolutions whose folded channel ranges span hundreds of times, MobileNet and EfficientNet as the canonical hard cases, squeeze-and-excitation, residual adds and concatenations forcing shared scales, ReLU6 vs ReLU vs Swish/Hardswish ranges, first- and last-layer policy, and a catalogue from architecture to what breaks to the fix."
related:
  - { id: vision, why: "The architectures discussed here, in depth." }
  - { id: mo-ptq, why: "CLE, bias correction and AdaRound for CNNs." }
---

[← Back to Table of Contents](./README.md)

# Chapter 17 — What Breaks in a ConvNet

> *"ResNets quantize themselves. MobileNets have to be talked into it."*

<div class="rung" data-r="0" data-t="Some kids whisper, some kids shout"></div>

## A choir with whisperers and shouters

A choir is being recorded with one microphone, and the sound engineer has to set one volume knob for everybody. Most of the children sing at a normal volume. A few shout. A few whisper.

If the engineer turns the knob down so the shouters don't distort, the whisperers disappear into the hiss. If he turns it up for the whisperers, the shouters crackle. One knob can't serve a choir where some voices are a hundred times louder than others.

Some image networks are built like that choir. In particular, a layer called a **depthwise convolution** has many little filters — one per channel — and after training some of them are hundreds of times "louder" (bigger numbers) than others. One volume knob per layer (per-tensor quantization) loses the quiet ones entirely. The fix is the obvious one: give **each voice its own knob** — per-channel quantization.

<div class="rung" data-r="1" data-t="Where ConvNets hide their range problems"></div>

## Five places to look

<div class="cards">
<div class="card c5"><span class="k">weights</span><h4>Depthwise convolutions</h4><p>One small filter per channel, 9 weights each. After BatchNorm folding, filters differ in scale by orders of magnitude.</p></div>
<div class="card c4"><span class="k">activations</span><h4>Unbounded activations</h4><p>ReLU6 caps activations at 6. ReLU, Swish and GELU do not, so a rare large activation sets the range.</p></div>
<div class="card c1"><span class="k">topology</span><h4>Adds and concatenations</h4><p>Residual adds and concatenations combine tensors with different ranges, and many runtimes force them to share one scale.</p></div>
<div class="card c6"><span class="k">gating</span><h4>Squeeze-and-excitation</h4><p>A sigmoid gate multiplies a whole feature map: a product of two quantized tensors and a requantization in the middle.</p></div>
<div class="card c2"><span class="k">edges</span><h4>First and last layers</h4><p>The first conv sees raw pixels with only 3 channels; the classifier writes logits directly. Small in FLOPs, large in influence.</p></div>
</div>

<div class="lab" data-lab="dwconv"><noscript>Interactive: per-channel SQNR of a depthwise convolution whose channel ranges span up to several hundred times, under per-tensor and per-channel weight scales.</noscript></div>

<div class="rung" data-r="2" data-t="Each failure, with its fix"></div>

## Depthwise separable convolutions

A depthwise convolution applies one $k \times k$ filter per channel — only 9 weights per output channel for a 3×3 kernel. It is followed by BatchNorm, which, once folded ([Chapter 5](./05_graph_representation.md)), multiplies each filter by $\gamma_c / \sqrt{\sigma_c^2 + \epsilon}$. Channels whose running variance is tiny — channels the network has effectively switched off — get enormous factors. The folded filters' ranges then span hundreds of times, and one per-tensor scale is set by the loudest. Krishnamoorthi's whitepaper reported MobileNetV2's top-1 accuracy collapsing to about 0.1% under per-layer INT8 weights for exactly this reason ([2018](https://arxiv.org/abs/1806.08342)).

The fixes, in order of preference:

1. **Per-channel weight scales** — supported by every modern CNN runtime and free in the integer GEMM ([Chapter 4](./04_granularity.md)).
2. **Cross-layer equalization** when the target is per-tensor only ([Chapter 10](./10_data_free_quantization.md)).
3. **Keeping depthwise layers at 8 bits** when the rest goes to 4: they are a tiny fraction of parameters.

<details class="walk" id="walk-granularity" data-walk="calib/granularity"><summary>Per tensor, per channel, per group: how many scales one weight gets</summary></details>

### MobileNetV2 and V3

**MobileNetV2** adds inverted residuals with **linear bottlenecks**: the projection layer after the depthwise conv has no activation, so its output is signed and wide-ranged, and it feeds a residual add. **MobileNetV3** adds **Hardswish** (a negative tail down to −0.375) and **squeeze-and-excitation** blocks. Each is a known stress point, and together they make MobileNetV3 one of the hardest CNNs to quantize post-training.

### EfficientNet and EfficientNet-Lite

EfficientNet combines depthwise convolutions, SE blocks and **Swish** (SiLU) activations. Its quantization was poor enough that Google released **EfficientNet-Lite** for mobile: SE blocks removed, Swish replaced by ReLU6, and the stem and head fixed in size — changes made specifically so the model quantizes well. It is the clearest example of architecture design for quantization.

## Activation functions and their ranges

| Activation | Output range | Effect on quantization | Fix | Choose this when |
|---|---|---|---|---|
| **ReLU6** | $[0, 6]$ | bounded: calibration is easy; uses unsigned codes | none needed | Designing for INT8 (MobileNet, EfficientNet-Lite) |
| **ReLU** | $[0, \infty)$ | unbounded right tail sets the range | percentile or MSE calibration | General CNNs |
| **Swish / SiLU** | $[-0.278, \infty)$ | small negative tail forces asymmetric or signed codes; unbounded right tail | asymmetric activations; LUT on NPUs | Accuracy matters more than INT8 ease |
| **Hardswish** | $[-0.375, \infty)$ | as Swish, cheaper to compute | asymmetric activations | MobileNetV3 |
| **GELU** | $[-0.17, \infty)$ | as Swish | asymmetric; LUT | ConvNeXt, ViTs |
| **Sigmoid** (SE gates) | $(0, 1)$ | bounded but the gate multiplies a feature map | requantize the product; keep in 16-bit on some NPUs | SE blocks |

ReLU6 deserves its reputation: its range is fixed by construction, so calibration has nothing to estimate, and 6 is close enough to typical activation scales that little resolution is wasted.

## Residual adds and concatenations

A residual add combines a block's output with its input. If the two have different scales, the add needs two requantization multipliers or a shared scale ([Chapter 5](./05_graph_representation.md)); concatenations implemented as memory copies need a shared scale. A shared scale costs the smaller-range branch $\log_2 r$ bits for a range ratio $r$. In U-Nets and FPN/PAN detection necks — where encoder features of one scale are concatenated with decoder features of another — this is often the dominant post-training error.

## First and last layers

The **first convolution** sees raw pixels, has only 3 input channels (so $K = 27$ for a 3 × 3 kernel), and accounts for a tiny fraction of FLOPs; its errors propagate through the whole network. The **final classifier** writes logits directly. Common policy: keep both at 8 bits when the body goes lower, or in FP16 on hardware that allows mixing. Many NPU toolchains do this by default.

## The catalogue

| Architecture | What breaks | Fix | INT8 PTQ outlook | Choose this when |
|---|---|---|---|---|
| **ResNet-18/50** | little; residual-add scales, first conv | per-channel weights, decent calibration | within noise of FP32 in published reports | Baseline CNN |
| **VGG** | large FC layers' ranges | per-channel; percentile calibration | robust | Legacy |
| **MobileNetV1** | depthwise ranges | per-channel or CLE | good with per-channel | Simple mobile model |
| **MobileNetV2** | depthwise ranges, linear bottlenecks, residual adds | per-channel + CLE/bias correction; QAT if needed | good with per-channel, poor per-tensor | Mobile default |
| **MobileNetV3** | Hardswish, SE gating, depthwise | per-channel, asymmetric activations, 16-bit SE on some NPUs; QAT often | hardest; QAT commonly needed | Best mobile accuracy |
| **EfficientNet-B0…** | Swish, SE, depthwise | prefer EfficientNet-Lite; else QAT | poor PTQ; Lite is fine | Use Lite for INT8 |
| **ConvNeXt** | LayerNorm, GELU, 7 × 7 depthwise | per-channel, keep LayerNorm FP16 on NPUs | moderate | Modern CNN |
| **RegNet** | depthwise-free group convs | per-channel | robust | Designed-for-quantization alternative |
| **YOLO-family / U-Net** | concats, SiLU, detection heads | see [Chapter 20](./20_detection_and_dense_prediction.md) | moderate | Dense prediction |

<div class="rung" data-r="3" data-t="The depthwise problem, measured"></div>

## Measuring it

The code below builds the 144-channel depthwise layer of a MobileNetV2 expansion block, folds BatchNorm with running variances spanning four decades, and quantizes it per-tensor and per-channel. It then compares the activation ranges of ReLU6, ReLU and SiLU on the same pre-activations.

<details class="code-fold" markdown="1">
<summary>Folded depthwise weights and activation ranges (26 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
def sqnr(a, ah): return 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
def q(W, b, axis=None):                               # symmetric; per-tensor if axis is None else per-row
    a = np.abs(W).max() if axis is None else np.abs(W).max(axis=axis, keepdims=True)
    s = a / (2 ** (b - 1) - 1); return np.clip(np.round(W / s), -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1) * s

C = 144                                               # a MobileNetV2 expansion layer's depthwise 3x3 conv
W = rng.standard_normal((C, 9)) * 0.3
gamma = rng.uniform(0.2, 2.0, C); var = np.exp(rng.uniform(np.log(1e-4), np.log(1.0), C))  # BN stats span 4 decades
Wf = W * (gamma / np.sqrt(var + 1e-5))[:, None]        # BatchNorm folded into the depthwise kernels
r = np.abs(Wf).max(1)
print(f"folded depthwise channel ranges span {r.max() / r.min():,.0f}x")
for b in (8, 4):
    pt, pc = q(Wf, b), q(Wf, b, axis=1)
    dead = np.mean(np.all(pt == 0, axis=1))
    per_ch_pt = [sqnr(Wf[c], pt[c]) if np.any(pt[c]) else 0.0 for c in range(C)]
    print(f"INT{b}: per-tensor SQNR {sqnr(Wf, pt):5.1f} dB overall, median channel {np.median(per_ch_pt):5.1f} dB, "
          f"{dead:5.1%} of channels all-zero | per-channel {sqnr(Wf, pc):5.1f} dB")

# Activation ranges: ReLU6 bounds the range, plain ReLU and SiLU after a large-gain channel do not
pre = rng.standard_normal(200_000) * 3
for name, act in (("ReLU6", np.clip(pre, 0, 6)), ("ReLU", np.maximum(pre, 0)), ("SiLU", pre / (1 + np.exp(-pre)))):
    lo, hi = act.min(), act.max()
    print(f"{name:6s} range [{lo:6.2f}, {hi:6.2f}]  p99.99 {np.percentile(act, 99.99):5.2f}  "
          f"INT8 min-max SQNR {sqnr(act, (np.round((act - lo) / ((hi - lo) / 255)) * ((hi - lo) / 255) + lo)):5.1f} dB")
```

```text
folded depthwise channel ranges span 566x
INT8: per-tensor SQNR  35.7 dB overall, median channel  21.5 dB,  6.2% of channels all-zero | per-channel  47.9 dB
INT4: per-tensor SQNR  13.4 dB overall, median channel   0.0 dB, 60.4% of channels all-zero | per-channel  22.9 dB
ReLU6  range [  0.00,   6.00]  p99.99  6.00  INT8 min-max SQNR  52.8 dB
ReLU   range [  0.00,  14.20]  p99.99 11.30  INT8 min-max SQNR  45.4 dB
SiLU   range [ -0.28,  14.20]  p99.99 11.30  INT8 min-max SQNR  42.2 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>After folding, channel ranges span over 500×. Per-tensor INT8 looks tolerable overall (dominated by the loud channels) but leaves the median channel at about 21 dB and zeroes about 6% of channels entirely; at INT4, 60% of channels become all-zero. Per-channel scales lift the layer to about 48 dB at INT8. On the activation side, ReLU6's fixed range gives 7 dB more INT8 SQNR than plain ReLU on the same data, and SiLU's negative tail costs another 3 dB under min–max.</div>

The overall-SQNR trap in the first line is worth remembering: a tensor-level metric is dominated by the largest values and can look fine while most channels are destroyed. Per-channel or per-layer metrics are the ones to watch ([Chapter 47](./47_debugging_playbook.md)).

<div class="rung" data-r="4" data-t="Fixing a CNN that will not quantize"></div>

## Diagnosing a ConvNet

1. **Fold BatchNorm, then look at per-channel weight ranges** of every conv. A max/min channel range ratio above ~50 means per-tensor weights will fail on that layer.
2. **Record activation histograms** per layer on a few hundred images. Unbounded activations with long tails need percentile or MSE calibration.
3. **Find multi-input ops** — adds, concats, multiplies — and check whether the runtime forces shared scales.
4. **Measure per-layer SQNR** of the quantized network against the float one, with only that layer quantized, to find the worst layers.

```python
# no-run — the canonical PyTorch PT2E recipe for a CNN on an XNNPACK/ARM CPU target
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer, get_symmetric_quantization_config)
q = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))  # per-channel weights
m = prepare_pt2e(torch.export.export(model.eval(), (x,)).module(), q)
for img, _ in calib_loader: m(img)
m = convert_pt2e(m)
```

<div class="callout pitfall"><span class="ct">ConvNet pitfalls</span><ul><li><b>Per-tensor weights by default.</b> Some exporters and older toolchains default to per-tensor; always check the weight scale tensor's shape.</li><li><b>Folding order.</b> Quantizing conv weights before BatchNorm folding — or folding into already-quantized weights — gives off-grid weights.</li><li><b>Hardswish without asymmetric activations.</b> Symmetric-only hardware wastes half the grid on Hardswish outputs or clips their negative tail.</li></ul></div>

<div class="rung" data-r="5" data-t="Designing CNNs to quantize"></div>

## Where CNN quantization stands

- **Architecture for quantization.** EfficientNet-Lite, RegNet and the MobileNet "Lite" variants show that removing SE blocks, swapping Swish for ReLU6 and avoiding depthwise extremes can make PTQ just work. Hardware-aware NAS now includes quantization error in its search objective.
- **INT4 and mixed precision at the edge.** NPUs increasingly support INT4 weights (and some INT4 activations), making per-layer allocation (Chapter 14) and reconstruction (Chapter 11) the standard tools.
- **Borrowing from LLMs.** GPTQ-style reconstruction works on convolutions unfolded into GEMMs — even on depthwise layers, whose per-channel Hessian is only 9 × 9 — but group quantization has nothing to group in a depthwise filter, and few CNN runtimes execute grouped INT4 convolutions ([Chapter 34](./34_cross_pollination.md)).

<div class="callout frontier"><span class="ct">Open question</span>Depthwise convolutions are cheap in FLOPs but expensive in quantization error and memory bandwidth on many NPUs. Whether efficient-architecture design should drop them in favour of dense or grouped convolutions that quantize cleanly — trading FLOPs for INT4-friendliness — is being argued case by case.</div>

<div class="rung-end"></div>

## Key Takeaways

- Folded depthwise filters can span hundreds of times in range; per-tensor weights destroy the quiet channels, per-channel weights fix it.
- MobileNetV2/V3 and EfficientNet are the canonical hard cases (depthwise, linear bottlenecks, Hardswish/Swish, SE); EfficientNet-Lite was redesigned to quantize well.
- ReLU6's bounded range makes calibration trivial; ReLU, Swish and GELU need percentile/MSE calibration and, for negative tails, asymmetric codes.
- Residual adds and concatenations can force shared scales that cost the smaller branch $\log_2 r$ bits.
- First and last layers are cheap to keep at higher precision and usually worth it.
- Tensor-level SQNR hides channel-level destruction; inspect per channel and per layer.

## Check yourself

<details class="check"><summary>Why does BatchNorm folding make depthwise convolutions harder to quantize than before folding?</summary><p>Folding multiplies each channel's filter by $\gamma_c/\sqrt{\sigma_c^2+\epsilon}$; channels with tiny running variance get huge factors, widening the spread of channel ranges.</p></details>

<details class="check"><summary>What did EfficientNet-Lite change, and why?</summary><p>It removed squeeze-and-excitation blocks and replaced Swish with ReLU6 (and fixed stem/head sizes), removing gating products and unbounded, negative-tailed activations that quantize poorly.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Quantizing deep convolutional networks for efficient inference: A whitepaper | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | Per-channel weights; MobileNet failures under per-layer INT8 |
| MobileNetV2: Inverted Residuals and Linear Bottlenecks | Sandler et al., 2018 | [arXiv:1801.04381](https://arxiv.org/abs/1801.04381) | Depthwise convs, linear bottlenecks, ReLU6 |
| Searching for MobileNetV3 | Howard et al., 2019 | [arXiv:1905.02244](https://arxiv.org/abs/1905.02244) | Hardswish, SE blocks |
| EfficientNet | Tan & Le, 2019 | [arXiv:1905.11946](https://arxiv.org/abs/1905.11946) | Swish, SE, depthwise |
| EfficientNet-Lite | Google / TensorFlow, 2020 | [blog.tensorflow.org](https://blog.tensorflow.org/2020/03/higher-accuracy-on-vision-models-with-efficientnet-lite.html) | Architecture changes for quantization |
| Data-Free Quantization | Nagel et al., 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | CLE for per-tensor targets |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | CNN PTQ pipeline and debugging |
