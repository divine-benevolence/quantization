---
title: "Chapter 5 — Q/DQ in the Graph"
description: "How a quantized model is written down: fake vs real quantization, observers and qconfigs, ONNX QDQ vs QOperator formats with axis and block_size, BatchNorm folding derived, int32 bias, operator fusion and where requantization lands, why residual adds and concats force scale sharing, and one model in PT2E, ONNX, TFLite and TensorRT."
related:
  - { id: mo-graph, why: "Graph optimization and the compilers that lower Q/DQ." }
  - { id: mo-tools, why: "The toolkits that produce these graphs." }
  - { id: pytorch, why: "PyTorch fundamentals used in the code." }
---

[← Back to Table of Contents](./README.md)

# Chapter 5 — Q/DQ in the Graph

> *"The graph is the contract's paperwork. Most deployment bugs are clerical."*

<div class="rung" data-r="0" data-t="Sticky notes on a recipe"></div>

## Sticky notes on a recipe

A recipe is a list of steps: mix, bake, slice, decorate. Imagine someone goes through it and puts **sticky notes** on some steps: "you may use the little kitchen scale for this one — it only weighs in whole grams". The sticky notes don't change the recipe. They tell the cook where it's safe to be a bit less precise.

Now imagine three different cooks reading the same recipe.

The first cook ignores the little scale completely but reads every note out loud and pretends: "this would have been 12 grams, not 12.3". It takes them longer than usual, but at the end they know how the cake would taste if made the cheap way.

The second cook has a kitchen full of little scales. They see a run of steps that are all marked, and do the whole run with little scales in one go. Fast.

The third cook only has a little scale for *some* steps. For the others they have to convert back to the big scale, do the step, and convert again. Sometimes all that converting takes longer than just using the big scale.

That is a quantized model file. The steps are the layers. The sticky notes are **Q/DQ nodes**. The cooks are the runtimes — and which cook you get decides whether anything goes faster.

<div class="rung" data-r="1" data-t="Same model, four ways of writing it down"></div>

## Annotations, kernels and boundaries

There are two ways to write a quantized layer into a graph.

- **Annotate** a normal floating-point graph with Q/DQ pairs around tensors (the **QDQ** representation). The ops themselves stay float; the annotations say where integers are allowed. ONNX's QDQ format, TensorRT's explicit quantization and PyTorch's PT2E all work this way.
- **Replace** float ops with dedicated integer ops that carry their scales as inputs (the **QOperator** representation): `QLinearConv`, `QLinearMatMul`, TFLite's int8 `CONV_2D`. The graph *is* the integer program.

QDQ is the more portable of the two: it keeps the original graph intact, any runtime can execute it (slowly) as fake quantization, and a capable runtime can fuse it into whatever integer kernels it has. QOperator is closer to the metal but ties the file to a specific operator set. Since around 2021 ONNX Runtime and TensorRT both recommend QDQ.

<div class="lab" data-lab="qdq"><noscript>Interactive: a Conv → ReLU → Add graph with its Q/DQ pairs shown simulated, folded into INT8 kernels, or surviving as real conversions.</noscript></div>

<div class="rung" data-r="2" data-t="Observers, formats, folding and fusion"></div>

## Fake quantization and real quantization

**Fake quantization** computes $\hat{x} = s(\operatorname{clamp}(\lfloor x/s \rceil + z) - z)$ in floating point and passes $\hat{x}$ on. It is how quantization is simulated during calibration, QAT and accuracy evaluation. PyTorch exposes it as `torch.fake_quantize_per_tensor_affine` and the `FakeQuantize` module, which wraps an **observer** (collects statistics and computes $s, z$) and applies the straight-through estimator in the backward pass.

**Real quantization** stores codes $x_q$ in an integer dtype together with $(s, z)$, and feeds them to integer kernels. In PyTorch's legacy eager mode these were `torch.quint8` tensors; in PT2E and TorchAO, quantized weights are ordinary integer tensors or tensor subclasses whose kernels know how to consume them ([Chapter 38](./38_pytorch_quantization.md)).

### Observers, quantizers and qconfigs

The objects every framework uses map one-to-one onto the formula:

| Concept | What it decides | PyTorch name | ONNX Runtime | TensorRT |
|---|---|---|---|---|
| **Observer** | how to compute $(s, z)$ from data | `MinMaxObserver`, `HistogramObserver`, `PerChannelMinMaxObserver` | `CalibrationMethod.MinMax/Entropy/Percentile` | IInt8 calibrators |
| **Quantization spec** | dtype, range, symmetry, axis | `QuantizationSpec` (PT2E), `qscheme` | `QuantType`, `per_channel` | explicit Q/DQ scales |
| **Quantizer / qconfig** | which tensors get which spec | `Quantizer` (PT2E), `QConfigMapping` (FX) | node include/exclude lists | layer precision constraints |
| **Fake-quant** | simulation during training | `FakeQuantize` | n/a | `pytorch-quantization` (legacy), ModelOpt |

## ONNX: the QDQ format and the QOperator format

ONNX defines `QuantizeLinear` and `DequantizeLinear` with optional attributes that express granularity:

- `axis`: per-axis (per-channel) scales along that axis; a 1-D scale tensor.
- `block_size` (opset 21+): per-block scales along `axis` — the scale tensor has the same rank as the input, with the blocked dimension divided by `block_size`. This is how blocked INT4 weights are written in plain ONNX.
- Low-bit and float types: `INT4`/`UINT4` (opset 21), FP8 types (opset 19), FP4 E2M1 (ONNX 1.18).

A per-channel INT8 convolution in the two formats:

<div class="compare">
<div><h4>QDQ format</h4><ul><li><code>x_q</code> → <code>DequantizeLinear(s_x, z_x)</code> → float x̂</li><li><code>w_q</code> (int8 initializer) → <code>DequantizeLinear(s_w[C_out], axis=0)</code> → float ŵ</li><li><code>Conv(x̂, ŵ, b)</code> (a normal float op)</li><li>→ <code>QuantizeLinear(s_y, z_y)</code> → <code>y_q</code></li><li>Runtime fuses DQ→Conv→Q into one INT8 kernel</li></ul></div>
<div><h4>QOperator format</h4><ul><li><code>QLinearConv(x_q, s_x, z_x, w_q, s_w, z_w, s_y, z_y, b_int32)</code></li><li>One node, eight quantization inputs</li><li>Bias pre-quantized to int32 at scale $s_x s_w$</li><li>Runtime must implement <code>QLinearConv</code> directly</li><li>Legacy; harder to transform after the fact</li></ul></div>
</div>

<div class="callout practice"><span class="ct">In practice</span>Export QDQ. It survives graph optimizers, can be partially fused when a backend lacks some integer ops, and is what TensorRT's explicit-quantization mode and ONNX Runtime's execution providers expect. Use QOperator only for a runtime that requires it.</div>

## BatchNorm folding

A convolution followed by BatchNorm at inference time computes

$$y = \gamma\,\frac{(W * x + b) - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta,$$

with per-channel running mean $\mu$, variance $\sigma^2$, scale $\gamma$ and shift $\beta$. Every term is per output channel, so it folds into the convolution's weights and bias:

$$W' = \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}\,W, \qquad b' = \frac{\gamma\,(b - \mu)}{\sqrt{\sigma^2 + \epsilon}} + \beta.$$

Folding is mandatory before integer inference — there is no integer BatchNorm kernel worth having — and it must happen **before** weight quantization, because the folded weights are what get quantized. It also rescales each output channel by $\gamma/\sqrt{\sigma^2 + \epsilon}$, which can be large for a channel with a tiny running variance: a channel that BatchNorm was effectively switching off gets a huge weight range after folding, and per-tensor weight scales fail.

<div class="lab" data-lab="bnfold"><noscript>Interactive: BatchNorm folded into a 4-channel layer; adjust one channel's running variance and γ to see its folded weight range explode and per-tensor INT8 SQNR collapse, while per-channel scales absorb it.</noscript></div>

## Bias in INT32, with no scale of its own

The integer accumulator of a quantized linear layer is in units of $s_x s_w$ ([Chapter 3](./03_the_quantization_formula.md)). Adding a bias inside the accumulator therefore requires the bias in the same units:

$$b_q = \left\lfloor \frac{b}{s_x\,s_w} \right\rceil, \qquad s_b = s_x\,s_w,\ z_b = 0,\ \text{dtype int32}.$$

The bias needs no calibration and no scale of its own — its scale is *derived*. With per-channel weights, $s_b$ is per channel too. At 32 bits its rounding error ($\le s_x s_w / 2$) is negligible next to the output's, which is why every integer runtime stores biases this way.

## Fusion, and where requantization lands

Requantization happens wherever the backend's integer kernel ends. A conv with BatchNorm (folded), ReLU and requantization fused together writes int8 once; the same three ops unfused would requantize after the conv, dequantize for the ReLU, and requantize again. Typical fusion patterns:

| Pattern | Fused into | What it removes | Choose this when |
|---|---|---|---|
| **Conv + BN + ReLU/ReLU6** | one INT8 conv with clamped requant | BN entirely; a Q/DQ pair | Always (CNNs) |
| **Linear + bias + activation** | one INT8/FP8 GEMM epilogue | a round trip for the activation | The activation has an epilogue implementation |
| **Add (residual) + ReLU** | INT8 elementwise kernel with two multipliers | a DQ/Q pair per input | The backend has an integer Add |
| **MatMul + dequant (weight-only)** | dequant fused into the GEMM mainloop | a full FP16 weight write | W4A16/W8A16 LLM kernels |

ReLU and ReLU6 fuse for free because clamping to $[0, 6]$ in the output's code domain is just a narrower clamp in requantization. Swish, GELU and Hardswish do not; they need a lookup table or a float epilogue.

## Residual adds and concatenations force scale sharing

Two operations look trivial and are not.

**Residual add.** $y = a + b$ with $a$, $b$, $y$ each quantized with their own scales:

$$s_y(y_q - z_y) = s_a(a_q - z_a) + s_b(b_q - z_b) \;\Longrightarrow\; y_q = z_y + \frac{s_a}{s_y}(a_q - z_a) + \frac{s_b}{s_y}(b_q - z_b).$$

An integer add with *different* input scales needs two requantization multipliers — fine on CPUs and GPUs, missing on some NPUs, which then either force $s_a = s_b$ or fall back to float for the add.

**Concatenation** cannot rescale at all if it is implemented as a memory copy: the output is literally the inputs side by side, so all inputs and the output must share one $(s, z)$. TFLite's int8 specification imposes exactly this restriction on `CONCATENATION`. The toolchain then sets the shared range to cover *all* inputs, and a branch whose range is $r$ times smaller than the largest loses $\log_2 r$ bits — $6.02\log_2 r$ dB.

<div class="callout pitfall"><span class="ct">The concat tax</span>An inception- or FPN-style concat of a branch spanning ±40 with a branch spanning ±2.5 forces a shared scale of 40/127 on both. The small branch now uses about 16 of 256 codes: four bits gone. If a CNN loses accuracy only after export, check concats and multi-input ops first.</div>

<div class="rung" data-r="3" data-t="Folding and shared scales, checked"></div>

## Checking the algebra

The code below folds a BatchNorm into a convolution expressed as a matrix, verifies the outputs match, then quantizes a residual add with different input scales two ways — with per-input multipliers, and with a forced shared scale — and measures what sharing costs.

<details class="code-fold">
<summary>BatchNorm folding and residual-add requantization, checked numerically (41 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(1)

# --- BatchNorm folding: y = gamma * (W x + b - mu) / sqrt(var + eps) + beta
C, K, eps = 8, 27, 1e-5                       # 8 output channels, 3x3x3 kernel unfolded
W, b = rng.standard_normal((C, K)) * 0.2, rng.standard_normal(C) * 0.1
gamma, beta = rng.uniform(0.5, 1.5, C), rng.standard_normal(C) * 0.1
mu, var = rng.standard_normal(C) * 0.2, rng.uniform(0.05, 1.0, C)
var[3] = 1e-4                                 # a nearly dead channel
k = gamma / np.sqrt(var + eps)
Wf, bf = W * k[:, None], (b - mu) * k + beta
x = rng.standard_normal((K, 64))
y_bn = gamma[:, None] * (W @ x + b[:, None] - mu[:, None]) / np.sqrt(var + eps)[:, None] + beta[:, None]
print("max |BN(conv) - folded conv| =", f"{np.abs(y_bn - (Wf @ x + bf[:, None])).max():.2e}")
print("max |W| per channel before:", np.round(np.abs(W).max(1), 2))
print("max |W| per channel after: ", np.round(np.abs(Wf).max(1), 2))

def sqnr(a, ah): return 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
def q8(a, s): return np.clip(np.round(a / s), -127, 127) * s
Wt = q8(Wf, np.abs(Wf).max() / 127); rest = np.arange(C) != 3
print(f"per-tensor INT8 SQNR of folded W: {sqnr(Wf, Wt):.1f} dB overall, {sqnr(Wf[rest], Wt[rest]):.1f} dB on the other 7 channels")
s_ch = np.abs(Wf).max(1, keepdims=True) / 127
print(f"per-channel INT8 SQNR of folded W: {sqnr(Wf, q8(Wf, s_ch)):.1f} dB")

# --- Residual add y = a + b, a in [-2.5, 2.5], b in [-40, 40]
a, bb = rng.uniform(-2.5, 2.5, 10_000), rng.uniform(-40, 40, 10_000)
sa, sb = 2.5 / 127, 40 / 127
y = a + bb; sy = np.abs(y).max() / 127
own = q8(q8(a, sa) + q8(bb, sb), sy)          # each input keeps its own scale
shared = q8(q8(a, sb) + q8(bb, sb), sy)       # both inputs forced to the larger scale
print(f"branch a SQNR, own scale: {sqnr(a, q8(a, sa)):.1f} dB   shared scale: {sqnr(a, q8(a, sb)):.1f} dB")
print(f"codes used by branch a under the shared scale: {len(np.unique(np.round(a / sb)))} of 255")
```

```text
max |BN(conv) - folded conv| = 1.14e-13
max |W| per channel before: [0.54 0.42 0.33 0.45 0.51 0.43 0.57 0.54]
max |W| per channel after:  [ 0.44  0.34  0.51 44.51  1.85  1.74  1.65  1.06]
per-tensor INT8 SQNR of folded W: 36.6 dB overall, 14.7 dB on the other 7 channels
per-channel INT8 SQNR of folded W: 44.4 dB
branch a SQNR, own scale: 48.1 dB   shared scale: 24.1 dB
codes used by branch a under the shared scale: 17 of 255
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>The folded convolution matches BN(conv) to floating-point precision. Channel 3, with running variance $10^{-4}$, is scaled by roughly 100 after folding (max weight 0.45 → 44.5). Per-tensor INT8 looks acceptable overall only because channel 3 dominates the energy; on the other seven channels it collapses, while per-channel scales keep every channel near 44 dB. Forcing branch $a$ (±2.5) onto branch $b$'s scale (±40) costs $20\log_{10}16 = 24$ dB on that branch — four bits.</div>

<div class="rung" data-r="4" data-t="One model, four representations"></div>

## The same model in four toolchains

A Conv–BN–ReLU block followed by a residual add, quantized for INT8, looks like this in each representation:

| Representation | How quantization appears | Where scales live | Inspect it with | Choose this when |
|---|---|---|---|---|
| **PyTorch PT2E** | `quantize_per_tensor` / `dequantize_per_tensor` (decomposed) ops in an exported FX graph, inserted by a backend `Quantizer` | as constant args of those ops | `print(gm.graph)`, `gm.print_readable()` | Targeting ExecuTorch (XNNPACK, QNN), Inductor x86/GPU |
| **ONNX (QDQ)** | `QuantizeLinear` / `DequantizeLinear` nodes | `scale` / `zero_point` initializers; `axis`, `block_size` attributes | Netron; `onnx.load` and count node types | ONNX Runtime, TensorRT, OpenVINO, QNN |
| **TFLite** | int8 tensors; ops are integer kernels | per-tensor or per-axis `quantization` params in the flatbuffer | `tf.lite.Interpreter.get_tensor_details()`, Netron | Android, MCUs (TFLM), Ethos-U via Vela |
| **TensorRT engine** | fused INT8/FP8 layers chosen at build time | baked into the engine | `trtexec --dumpLayerInfo`, engine inspector | NVIDIA GPUs, Jetson |

### PT2E in brief

```python
# no-run
import torch
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
# A backend-specific Quantizer decides what gets quantized and how (e.g. XNNPACK for ExecuTorch,
# X86InductorQuantizer for CPU Inductor). Import paths have moved between releases; check the TorchAO docs.
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer, get_symmetric_quantization_config)

exported = torch.export.export(model.eval(), (example,)).module()
quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
prepared = prepare_pt2e(exported, quantizer)      # inserts observers
for batch in calib_loader: prepared(batch)        # calibration
converted = convert_pt2e(prepared)                # observers -> quantize/dequantize ops (QDQ form)
converted.print_readable()
```

PT2E quantization now lives in TorchAO (`torchao.quantization.pt2e`); the older `torch.ao.quantization` entry points are deprecated in its favour ([PyTorch docs](https://docs.pytorch.org/docs/main/quantization.html)).

### ONNX Runtime static quantization, QDQ format

```python
# no-run
from onnxruntime.quantization import (quantize_static, QuantFormat, QuantType,
                                      CalibrationMethod, CalibrationDataReader)

class Reader(CalibrationDataReader):
    def __init__(self, batches): self.it = iter([{"input": b} for b in batches])
    def get_next(self): return next(self.it, None)

quantize_static("model_fp32.onnx", "model_int8_qdq.onnx", Reader(calib_batches),
                quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.Entropy)
```

Then count what survives: in a healthy INT8 export, every `Conv` is wrapped by DQ inputs and a Q output, and an execution provider's optimizer fuses them. [Chapter 43](./43_handson_export_and_deploy.md) shows how to prove the fusion happened.

<div class="callout pitfall"><span class="ct">Representation bugs</span><ul><li><b>Folding after quantization.</b> Quantizing conv weights and then folding BN into them re-scales already-rounded weights; the result is off-grid. Fold first.</li><li><b>Double requantization.</b> A Q→DQ→Q→DQ chain (two consecutive annotations with different scales) is legal and lossy; optimizers do not always collapse it.</li><li><b>Unfused ops between Q/DQ.</b> A <code>Reshape</code>, <code>Transpose</code> or <code>Pad</code> between DQ and Conv can block pattern matching in some runtimes, leaving lifecycle A (simulated) for the whole conv.</li><li><b>Mismatched zero-point dtypes.</b> ONNX infers the quantized dtype from the zero-point's dtype; a uint8 zero-point on an int8 tensor silently changes semantics.</li></ul></div>

<div class="rung" data-r="5" data-t="Beyond Q/DQ nodes"></div>

## Where representation is heading

- **Quantized tensors instead of quantize ops.** TorchAO represents a quantized weight as a tensor subclass that carries its codes, scales and layout and dispatches to the right kernel (`AffineQuantizedTensor` and its successors). The graph stays a plain float graph; quantization lives in the data. Checkpoint formats such as compressed-tensors take the same view ([Chapter 37](./37_other_formats.md)).
- **Block scales in the IR.** ONNX's `block_size`, MLIR's quantized types and the MX/NVFP4 tensor-core APIs all push block scaling into the representation itself, so exporters no longer have to encode it as reshapes around per-channel Q/DQ.
- **Compiler-owned quantization.** Compilers such as TensorRT, XLA and Inductor increasingly choose precision per layer themselves (TensorRT-LLM/ModelOpt AutoQuantize, [Chapter 14](./14_mixed_precision_search.md)), treating the user's annotations as permissions rather than instructions.

<div class="callout frontier"><span class="ct">Open question</span>There is still no single representation that round-trips a quantized LLM — grouped INT4 weights, FP8 dynamic activations, an FP8 KV cache, rotation matrices — losslessly between PyTorch, ONNX, TensorRT-LLM, vLLM and llama.cpp. Each ecosystem has its own checkpoint schema; converters are lossy in metadata if not in values.</div>

<div class="rung-end"></div>

## Key Takeaways

- QDQ annotates a float graph; QOperator replaces ops with integer ones. Export QDQ: it is portable, partially fusable and what modern runtimes expect.
- ONNX `DequantizeLinear` expresses per-tensor, per-axis (`axis`) and per-block (`block_size`, opset 21) granularity, plus INT4 and FP8/FP4 types.
- BatchNorm folds exactly into the preceding weights and bias, and must be folded before weights are quantized; folding can blow up the range of low-variance channels.
- Bias is int32 at scale $s_x s_w$ with no scale of its own.
- Residual adds with different input scales need two multipliers; concatenations implemented as copies need one shared scale, costing $\log_2 r$ bits on the smaller branch.
- The same model has four different-looking quantized forms (PT2E, ONNX QDQ, TFLite, TensorRT); only profiling proves which kernels run.

## Check yourself

<details class="check"><summary>Why does BatchNorm folding sometimes make per-tensor weight quantization fail when the unfolded model was fine?</summary><p>Folding multiplies each output channel by $\gamma/\sqrt{\sigma^2+\epsilon}$. A channel with very small running variance gets a large factor, so its weights dominate the tensor's range and every other channel is quantized coarsely.</p></details>

<details class="check"><summary>A layer has $s_x = 0.05$ and per-channel $s_w = [0.002, 0.004]$. What are the bias scales?</summary><p>$s_b = s_x s_w = [10^{-4}, 2 \times 10^{-4}]$, zero-point 0, int32.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| ONNX QuantizeLinear / DequantizeLinear | ONNX | [onnx.ai](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) | QDQ semantics, axis, block_size, low-bit types |
| ONNX Runtime quantization guide | Microsoft | [onnxruntime.ai](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | QDQ vs QOperator, `quantize_static` API |
| LiteRT (TFLite) 8-bit quantization specification | Google | [ai.google.dev](https://ai.google.dev/edge/litert/models/quantization_spec) | int32 bias, CONCATENATION scale restriction |
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | BatchNorm folding, int32 bias at $s_x s_w$ |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | Simulated quantization, folding order, fusion |
| PyTorch quantization overview | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/main/quantization.html) | Migration of PT2E to TorchAO |
| TorchAO PT2E quantization | PyTorch | [docs.pytorch.org/ao](https://docs.pytorch.org/ao/stable/pt2e_quantization/index.html) | `prepare_pt2e` / `convert_pt2e` flow |
| NVIDIA TensorRT Developer Guide: Working with Quantized Types | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) | Explicit vs implicit quantization, Q/DQ fusion rules |

---

**Next:** [Chapter 6 — Calibration](./06_calibration.md) — where the scales in all these graphs actually come from.
