---
title: "Chapter 38 — PyTorch Quantization"
description: "PyTorch's three generations of quantization, honestly labelled — eager mode (legacy), FX graph mode (maintenance) and PT2E with torch.export and backend Quantizers (current, now in TorchAO) — plus TorchAO's quantize_ API and its affine-quantized tensor subclasses. Observers and qschemes mapped onto Chapter 6's calibrators, QConfigMapping, writing a custom observer, QAT modules, and what each path can express and export to — with PyTorch's qparam arithmetic reimplemented and checked."
related:
  - { id: pytorch, why: "PyTorch internals referenced throughout." }
  - { id: mo-tools, why: "PyTorch among the quantization toolchains." }
  - { id: mo-graph, why: "Graph capture and transformation, which PT2E builds on." }
---

[← Back to Table of Contents](./README.md)

# Chapter 38 — PyTorch Quantization

> *"PyTorch has three quantization APIs because it learned, twice, that quantization is a graph problem and a hardware problem before it is a module problem."*

<div class="rung" data-r="0" data-t="Three generations of the same toolbox"></div>

## Three toolboxes

Imagine a family that has fixed bicycles for three generations. Grandpa's toolbox has a wrench for each bolt — you have to know exactly which bolt is where and do everything by hand. Mum's toolbox has a machine that looks at the whole bicycle and finds the bolts itself — much faster, but it gets confused by unusual bikes. The newest toolbox starts by taking a perfect photograph of the bike, and then hands that photograph to a specialist for each kind of bike — the road-bike specialist knows exactly which bolts a road bike has.

PyTorch's quantization has the same three generations. **Eager mode** is grandpa's: you mark by hand where numbers get rounded. **FX mode** traces the model to find the places automatically. **PT2E** first captures an exact picture of the model with `torch.export`, then lets a **Quantizer** written for each kind of hardware decide what to round and how. And alongside them sits **TorchAO**, a newer toolbox that swaps a model's weights for special "quantized tensors" that know how to multiply themselves quickly.

<div class="rung" data-r="1" data-t="Which API to use"></div>

## The map

| Path | Status | You describe quantization by | Output | Export target | Choose this when |
|---|---|---|---|---|---|
| **Eager mode** (`torch.ao.quantization`) | legacy | `QuantStub`/`DeQuantStub` in `forward`, `qconfig` attributes, manual fusion | modules with `torch.qint8` tensors | fbgemm/qnnpack CPU kernels (TorchScript era) | Maintaining old code only |
| **FX graph mode** (`prepare_fx`/`convert_fx`) | maintenance | `QConfigMapping` over a traced `GraphModule` | reference quantized graph | same CPU backends | Existing FX pipelines |
| **PT2E** (`torch.export` + `Quantizer`) | current (now in TorchAO) | a backend's `Quantizer` annotating the exported graph | exported program with Q/DQ ops | ExecuTorch (XNNPACK, Arm, Qualcomm…), Inductor (`torch.compile`) | New CNN/edge or CPU work |
| **TorchAO `quantize_`** | current | a config object applied to modules | modules whose weights are quantized tensor subclasses | `torch.compile`, serving (vLLM, SGLang), ExecuTorch | LLM weight/activation quantization on GPU and CPU |

<div class="flow v">
<div class="fn c1"><span class="k">1 · capture</span><b>torch.export</b>An ATen-level graph of the model, independent of Python control flow.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">2 · annotate</span><b>prepare_pt2e(model, quantizer)</b>The backend's Quantizer marks which tensors are quantized and how; observers are inserted.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">3 · calibrate</span><b>Run representative data</b>Observers record ranges (or fake-quant modules train, for QAT).</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">4 · convert</span><b>convert_pt2e</b>A reference graph: dequantize → float op → quantize patterns with fixed qparams.</div>
<div class="fa">→</div>
<div class="fn c6"><span class="k">5 · lower</span><b>ExecuTorch or Inductor</b>The backend pattern-matches Q/DQ islands into integer kernels.</div>
</div>

<div class="lab" data-lab="calib"><noscript>Interactive: min–max, percentile, MSE, cosine, KL and ACIQ thresholds on six distributions.</noscript></div>

<div class="rung" data-r="2" data-t="Observers, qconfigs, Quantizers and tensor subclasses"></div>

## Observers and qschemes

An **observer** watches a tensor during calibration and turns what it saw into a scale and zero-point. PyTorch's built-ins map onto [Chapter 6](./06_calibration.md)'s calibrators:

| Observer | Statistic | Chapter 6 equivalent | Choose this when |
|---|---|---|---|
| `MinMaxObserver` | running min and max | min–max | Bounded activations (ReLU6), weights |
| `MovingAverageMinMaxObserver` | exponential moving average of per-batch min/max (constant 0.01) | min–max, outlier-damped | Activations in QAT and noisy calibration |
| `HistogramObserver` | 2048-bin histogram, then a search for the range minimizing L2 error | MSE | Static activation calibration |
| `PerChannelMinMaxObserver` | min/max per `ch_axis` | per-channel min–max | Weights |
| `MovingAveragePerChannelMinMaxObserver` | as above, averaged | — | Per-channel weights in QAT |
| `PlaceholderObserver` | nothing (dtype only) | dynamic quantization | Dynamic activations |

The **qscheme** fixes the arithmetic: `per_tensor_affine`, `per_tensor_symmetric`, `per_channel_affine`, `per_channel_symmetric`, `per_channel_affine_float_qparams` (float zero-points, for embeddings). With `dtype` (`quint8`, `qint8`, `qint32`…), `quant_min`/`quant_max` and `reduce_range`, the observer computes

$$\text{affine:}\quad s = \frac{\max - \min}{q_\max - q_\min}, \quad z = q_\min - \operatorname{round}(\min / s); \qquad \text{symmetric:}\quad s = \frac{\max(|\min|, |\max|)}{(q_\max - q_\min)/2}.$$

Two details matter in practice. The range is always extended to include 0, so zero is exactly representable. And `reduce_range=True` drops activations to 7 bits — a workaround for overflow in x86's `vpmaddubsw` instruction on older fbgemm kernels, which costs about 6 dB (rung 3).

## QConfig and QConfigMapping

A **QConfig** pairs an activation observer factory with a weight observer factory. A **QConfigMapping** (FX mode) assigns QConfigs to the graph: globally, by module type, by module name, by regex, or `None` to leave a module in float.

```python
# no-run — FX graph mode with a QConfigMapping
import torch
from torch.ao.quantization import QConfig, QConfigMapping, HistogramObserver, PerChannelMinMaxObserver
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
qconfig = QConfig(activation=HistogramObserver.with_args(dtype=torch.quint8, reduce_range=False),
                  weight=PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric))
qmap = QConfigMapping().set_global(qconfig).set_module_name("classifier", None)   # keep the head in float
prepared = prepare_fx(model.eval(), qmap, example_inputs=(x,))
for img, _ in calib_loader: prepared(img)
quantized = convert_fx(prepared)
```

## PT2E: the Quantizer API

In PT2E the configuration moves out of the model and into a **Quantizer**, written once per backend, which walks the exported graph and annotates nodes with `QuantizationSpec`s (dtype, range, qscheme, channel axis, observer or fake-quant constructor) — including which tensors must **share** qparams (concatenations, residual adds) and which ops the backend fuses. The backend knows its kernels; the Quantizer encodes that knowledge, so the quantized graph matches what will run. Backends ship their own: `XNNPACKQuantizer` (ARM/x86 CPUs via ExecuTorch), `X86InductorQuantizer` (`torch.compile` on x86), and quantizers for Arm Ethos-U, Qualcomm and other ExecuTorch delegates. PT2E quantization now lives in **TorchAO** (`torchao.quantization.pt2e`); the `torch.ao.quantization` modules are deprecated.

```python
# no-run — PT2E static quantization for x86 CPUs through torch.compile
import torch
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
    X86InductorQuantizer, get_default_x86_inductor_quantization_config)
quantizer = X86InductorQuantizer().set_global(get_default_x86_inductor_quantization_config())
m = torch.export.export(model.eval(), (x,)).module()
m = prepare_pt2e(m, quantizer)
for img, _ in calib_loader: m(img)
m = convert_pt2e(m)
compiled = torch.compile(m)          # Inductor pattern-matches the Q/DQ islands into INT8 kernels
```

## Writing a custom observer

```python
# no-run — a percentile observer for static activations (sampling keeps torch.quantile within its size limit)
import torch
from torch.ao.quantization.observer import UniformQuantizationObserverBase
class PercentileObserver(UniformQuantizationObserverBase):
    def __init__(self, percentile=99.99, max_samples=1_000_000, **kwargs):
        super().__init__(**kwargs)
        self.p, self.n = percentile / 100, max_samples
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
    def forward(self, x):
        v = x.detach().float().flatten()
        if v.numel() > self.n: v = v[torch.randint(0, v.numel(), (self.n,), device=v.device)]
        lo, hi = torch.quantile(v, 1 - self.p), torch.quantile(v, self.p)
        self.min_val, self.max_val = torch.minimum(self.min_val, lo), torch.maximum(self.max_val, hi)
        return x
    def calculate_qparams(self):
        return self._calculate_qparams(self.min_val, self.max_val)
```

Use it anywhere an observer constructor is accepted: in a `QConfig`, or in a PT2E `QuantizationSpec`'s `observer_or_fake_quant_ctr`.

## QAT modules

Eager and FX QAT swap modules for `torch.ao.nn.qat` versions (`Linear`, `Conv2d`) and fused intrinsic ones (`ConvBn2d`, `ConvBnReLU2d`) with fake-quant on weights and outputs; PT2E QAT uses `prepare_qat_pt2e`, which inserts fake-quant and the running-statistics BatchNorm folding of [Chapter 19](./19_cnn_qat_practice.md); `freeze_bn_stats` and `disable_observer` control the schedule. TorchAO adds QAT for LLMs: fake-quantized linear layers matching its inference configs (for example INT8 dynamic activations with INT4 grouped weights), converted to real quantized tensors after training.

## TorchAO: quantize_ and quantized tensor subclasses

TorchAO quantizes by **replacing weights with tensor subclasses**. `quantize_(model, config)` walks the model and swaps each targeted `nn.Linear`'s weight for a tensor that stores packed codes, scales and zero-points in a kernel-specific **layout**, and that intercepts `F.linear` to call the right kernel. No graph rewrite, no special module class: the model code is unchanged, and `torch.compile` sees through the subclass to fuse the surrounding ops.

The original design, **`AffineQuantizedTensor`**, expresses granularity as a **block size** — the shape of the region sharing a scale: the full shape for per-tensor, `(1, K)` for per-output-channel, `(1, 128)` for groups of 128 — plus `quant_min`/`quant_max`, a zero-point domain (integer, or float as in tinygemm) and a layout (`PlainLayout`, `TensorCoreTiledLayout`, Marlin, …). Newer TorchAO versions are splitting this into per-format subclasses (INT4, FP8, …) with the same idea.

```python
# no-run — TorchAO inference configs and QAT (the QAT API has changed across releases: check your version)
import torch
from torchao.quantization import (quantize_, Int4WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig,
                                  Float8DynamicActivationFloat8WeightConfig)
quantize_(model, Int4WeightOnlyConfig(group_size=128))                  # W4A16, tinygemm layout on CUDA
# quantize_(model, Int8DynamicActivationInt8WeightConfig())            # W8A8, per-token dynamic activations
# quantize_(model, Float8DynamicActivationFloat8WeightConfig())        # W8A8 FP8 on Hopper+
model = torch.compile(model, mode="max-autotune")

from torchao.quantization.qat import QATConfig
base = Int8DynamicActivationInt8WeightConfig()
quantize_(model, QATConfig(base, step="prepare"))                      # fake-quant for training
# ... fine-tune ...
quantize_(model, QATConfig(base, step="convert"))                      # real quantized tensors
```

## What each path can and cannot express

| Capability | Eager | FX | PT2E | TorchAO `quantize_` |
|---|---|---|---|---|
| Static INT8 activations | ✅ | ✅ | ✅ | ✅ (some configs) |
| Dynamic per-token activations | ✅ (`quantize_dynamic`) | ✅ | ✅ | ✅ |
| Per-channel weights | ✅ | ✅ | ✅ | ✅ |
| Group-wise INT4 weights (LLM style) | ❌ | ❌ | ⚠️ backend-dependent | ✅ |
| FP8 / MX formats | ❌ | ❌ | ⚠️ limited | ✅ |
| Shared qparams across ops (cat, add) | manual | automatic | declared by the Quantizer | n/a (weights) |
| Backend-specific constraints | no | partly (backend config) | yes, by design | per-config kernels |
| QAT | ✅ | ✅ | ✅ (`prepare_qat_pt2e`) | ✅ (LLM-oriented) |
| Target | TorchScript CPU | TorchScript CPU | ExecuTorch, Inductor | `torch.compile`, serving engines |

<div class="rung" data-r="3" data-t="PyTorch's qparam arithmetic, reimplemented"></div>

## The arithmetic behind the observers

The code reimplements `_calculate_qparams` and `fake_quantize_per_tensor_affine` exactly as PyTorch defines them, then runs the observer types over 64 batches of post-ReLU activations — two of which contain rare values of 40 — with and without `reduce_range`, and compares per-tensor and per-channel symmetric weights.

<details class="code-fold" markdown="1">
<summary>Observers and qparams in NumPy (48 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
EPS = np.finfo(np.float32).eps
RANGES = {"quint8": (0, 255), "qint8": (-128, 127), "quint8_reduce": (0, 127)}   # reduce_range halves the activation range

def calculate_qparams(mn, mx, dtype, symmetric):               # PyTorch's UniformQuantizationObserverBase._calculate_qparams
    qmin, qmax = RANGES[dtype]
    mn, mx = np.minimum(mn, 0.0), np.maximum(mx, 0.0)          # the range always includes zero
    if symmetric:
        amax = np.maximum(-mn, mx)
        scale = np.maximum(amax / ((qmax - qmin) / 2), EPS)     # note: divides by 127.5 for qint8, not 127
        zp = np.full_like(scale, 128 if dtype.startswith("quint8") else 0, dtype=np.int64)
    else:
        scale = np.maximum((mx - mn) / (qmax - qmin), EPS)
        zp = np.clip(qmin - np.round(mn / scale), qmin, qmax).astype(np.int64)
    return scale, zp
def fake_quant(x, scale, zp, dtype):                            # torch.fake_quantize_per_tensor_affine
    qmin, qmax = RANGES[dtype]; return (np.clip(np.round(x / scale) + zp, qmin, qmax) - zp) * scale
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())

# The symmetric qint8 detail: amax maps to 127.5 -> rounds to 128 -> clamps to 127; -amax maps to -128
s, z = calculate_qparams(np.float32(-1.0), np.float32(1.0), "qint8", True)
print(f"symmetric qint8 for [-1, 1]: scale = 1/{1 / s:.1f}; +1.0 -> code {int(np.clip(np.round(1 / s), -128, 127))}, "
      f"-1.0 -> code {int(np.clip(np.round(-1 / s), -128, 127))}")

# Observers on a stream of post-ReLU activation batches with occasional outliers
batches = [np.maximum(rng.standard_normal(4096) * (1 + 0.2 * rng.standard_normal()), 0) for _ in range(64)]
for i in (13, 41): batches[i][:3] = 40.0                         # two batches with rare large values
test = np.concatenate([np.maximum(rng.standard_normal(4096), 0) for _ in range(32)])
mn, mx = min(b.min() for b in batches), max(b.max() for b in batches)                  # MinMaxObserver
ma_mn, ma_mx = batches[0].min(), batches[0].max()                                       # MovingAverageMinMaxObserver
for b in batches[1:]: ma_mn += 0.01 * (b.min() - ma_mn); ma_mx += 0.01 * (b.max() - ma_mx)
allv = np.concatenate(batches); hist, edges = np.histogram(allv, bins=2048, range=(0, mx))   # HistogramObserver-style
centers = (edges[:-1] + edges[1:]) / 2
def l2(hi):                                                     # quantization error of the histogram for range [0, hi]
    s_ = hi / 255; q = np.clip(np.round(centers / s_), 0, 255) * s_; return np.sum(hist * (centers - q) ** 2)
h_hi = min(np.linspace(mx * 0.02, mx, 400), key=l2)
for name, lo, hi in (("MinMaxObserver", mn, mx), ("MovingAverageMinMaxObserver", ma_mn, ma_mx), ("HistogramObserver (L2 search)", 0.0, h_hi)):
    for dt in ("quint8", "quint8_reduce"):
        sc, zp = calculate_qparams(lo, hi, dt, False)
        print(f"{name:29s} {dt:13s}: range [{lo:.2f}, {hi:6.2f}], scale {sc:.5f}, zero_point {zp:3d} -> test SQNR {sqnr(test, fake_quant(test, sc, zp, dt)):5.2f} dB")

# Per-channel weights (PerChannelMinMaxObserver, per_channel_symmetric, ch_axis=0) vs per-tensor
W = rng.standard_normal((64, 256)) * 0.02 * np.exp(rng.standard_normal((64, 1)))
sc_t, _ = calculate_qparams(W.min(), W.max(), "qint8", True)
sc_c, _ = calculate_qparams(W.min(1, keepdims=True), W.max(1, keepdims=True), "qint8", True)
print(f"weights: per_tensor_symmetric {sqnr(W, fake_quant(W, sc_t, 0, 'qint8')):.2f} dB | "
      f"per_channel_symmetric {sqnr(W, fake_quant(W, sc_c, 0, 'qint8')):.2f} dB")
```

```text
symmetric qint8 for [-1, 1]: scale = 1/127.5; +1.0 -> code 127, -1.0 -> code -127
MinMaxObserver                quint8       : range [0.00,  40.00], scale 0.15686, zero_point   0 -> test SQNR 26.89 dB
MinMaxObserver                quint8_reduce: range [0.00,  40.00], scale 0.31496, zero_point   0 -> test SQNR 20.86 dB
MovingAverageMinMaxObserver   quint8       : range [0.00,   3.22], scale 0.01262, zero_point   0 -> test SQNR 37.52 dB
MovingAverageMinMaxObserver   quint8_reduce: range [0.00,   3.22], scale 0.02533, zero_point   0 -> test SQNR 36.63 dB
HistogramObserver (L2 search) quint8       : range [0.00,  38.62], scale 0.15147, zero_point   0 -> test SQNR 27.23 dB
HistogramObserver (L2 search) quint8_reduce: range [0.00,  38.62], scale 0.30413, zero_point   0 -> test SQNR 21.16 dB
weights: per_tensor_symmetric 33.25 dB | per_channel_symmetric 42.97 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Symmetric qint8 divides by 127.5, not 127: ±1.0 lands half a code outside ±127 and is clipped by a fraction of a step. MinMaxObserver keeps the two outlier batches' range of 40 and gives 26.9 dB on outlier-free test data; the moving average (constant 0.01) barely registers the spikes and gives 37.5 dB; the histogram L2 search keeps almost the full range (38.6), because with only six extreme values among 262,144 their clipping error still outweighs the bulk's rounding error in a total-L2 objective. <code>reduce_range</code> costs 6 dB under MinMax and about 1 dB under the moving average. Per-channel symmetric weights give 43.0 dB against 33.3 dB per-tensor.</div>

The observer results make a point that is easy to miss: **observers encode a policy about outliers.** MinMax keeps them, the moving average forgets them, the histogram L2 search keeps them whenever they carry enough squared error. None is right in general; the right one depends on whether deployment data contains the outliers ([Chapter 6](./06_calibration.md)).

<div class="rung" data-r="4" data-t="Recipes and migration"></div>

## Recipes

- **A CNN for a phone or microcontroller:** PT2E with the target's Quantizer (XNNPACK, Arm, Qualcomm), lowered through ExecuTorch ([Chapters 17–19](./17_cnn_quantization_anatomy.md)).
- **A CNN or transformer on x86 servers:** PT2E with `X86InductorQuantizer` and `torch.compile`.
- **An LLM on GPU:** TorchAO `quantize_` (INT4 weight-only, INT8 or FP8 dynamic) with `torch.compile`, or llm-compressor/GPTQModel checkpoints served by vLLM ([Chapter 40](./40_llm_serving_stacks.md)).
- **An LLM on device:** TorchAO configs exported through ExecuTorch.

## Migrating old code

| You have | Move to | Notes |
|---|---|---|
| Eager `prepare`/`convert` with `QuantStub`s | PT2E with your backend's Quantizer | Drop stubs and manual fusion; the Quantizer handles both |
| FX `prepare_fx` with a `QConfigMapping` | PT2E; express module-level exceptions in the Quantizer's config | Shared-qparam ops are declared by the Quantizer |
| `torch.quantization.quantize_dynamic` for LLM Linear layers | TorchAO `Int8DynamicActivationInt8WeightConfig` | Uses `torch.compile`-fused kernels |
| TorchScript-serialized quantized models | `torch.export` + ExecuTorch, or TorchAO + `torch.compile` | TorchScript is in maintenance |

<div class="callout pitfall"><span class="ct">PyTorch pitfalls</span><ul><li><b>Calibrating in train mode.</b> BatchNorm and dropout behave differently; call <code>model.eval()</code> before PT2E capture and calibration.</li><li><b><code>reduce_range</code> left on.</b> A legacy x86 workaround that costs a bit of activation precision on hardware that doesn't need it.</li><li><b>Mismatched Quantizer and backend.</b> A graph annotated for XNNPACK and lowered elsewhere may silently fall back to float.</li><li><b>Assuming the reference graph is fast.</b> <code>convert_pt2e</code> produces Q/DQ reference patterns; speed comes only after lowering (ExecuTorch, Inductor).</li><li><b>API drift.</b> PT2E moved from <code>torch.ao</code> to TorchAO, and TorchAO's configs have been renamed across releases; pin versions.</li></ul></div>

<div class="rung" data-r="5" data-t="Where PyTorch quantization is going"></div>

## Consolidation in TorchAO

PyTorch's quantization is consolidating in **TorchAO**: PT2E for graph-level static quantization of edge models, tensor subclasses for LLMs, low-precision training (FP8, MX formats) and sparsity in the same library. The trend mirrors the rest of this book: quantization configuration belongs to the **backend** (Quantizers, kernel layouts), not to the model author.

<div class="callout frontier"><span class="ct">Open question</span>Will graph-level static quantization (PT2E) and tensor-subclass quantization (TorchAO configs) converge into one mechanism? Edge targets need whole-graph integer islands; GPU LLM serving needs per-weight kernels and dynamic activations. Today they are two mechanisms in one library.</div>

<div class="rung-end"></div>

## Key Takeaways

- Eager mode is legacy, FX is in maintenance, PT2E (now in TorchAO) is the current graph-level path, and TorchAO's `quantize_` is the current LLM path.
- Observers implement calibration policies: MinMax keeps outliers, moving averages forget them, the histogram observer minimizes L2 error.
- Affine scale = (max − min)/(q_max − q_min); symmetric divides max |·| by (q_max − q_min)/2 — 127.5 for qint8; ranges always include zero; `reduce_range` costs one bit.
- PT2E moves quantization decisions into backend Quantizers that annotate an exported graph; lowering (ExecuTorch, Inductor) produces the integer kernels.
- TorchAO swaps weights for quantized tensor subclasses whose layout selects the kernel.

## Check yourself

<details class="check"><summary>Why does PT2E put the quantization configuration in a backend Quantizer rather than in the model?</summary><p>Which ops can be fused, which tensors must share qparams, and which dtypes and granularities run fast are properties of the backend's kernels. Encoding them once per backend makes the quantized graph match what will actually execute.</p></details>

<details class="check"><summary>Compute the quint8 affine scale and zero-point for an observed range [−0.5, 3.5].</summary><p>s = 4.0/255 ≈ 0.01569; z = 0 − round(−0.5/0.01569) = 32.</p></details>

<details class="check"><summary>What does TorchAO's block size express?</summary><p>Granularity: the shape of the region that shares one scale (and zero-point) — the full tensor, a row (per channel), or a row segment (per group).</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| PyTorch 2 Export Post Training Quantization | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/tutorials/prototype/pt2e_quant_ptq.html) | PT2E flow |
| How to write a Quantizer for PyTorch 2 Export Quantization | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/tutorials/prototype/pt2e_quantizer.html) | Quantizer annotations, shared qparams |
| torch.ao.quantization observers | PyTorch | [github.com/pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/observer.py) | `_calculate_qparams`, observer types |
| TorchAO | PyTorch | [github.com/pytorch/ao](https://github.com/pytorch/ao) | `quantize_`, configs, PT2E, QAT, tensor subclasses |
| ExecuTorch | PyTorch | [github.com/pytorch/executorch](https://github.com/pytorch/executorch) | Edge lowering of PT2E graphs |
| Quantizing deep convolutional networks for efficient inference: A whitepaper | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | The design of PyTorch's original quantization |
