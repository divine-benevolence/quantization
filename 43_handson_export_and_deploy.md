---
title: "Chapter 43 — Hands-On: Export and Deploy"
description: "From a quantized PyTorch model to integer kernels that provably run: QDQ ONNX through ONNX Runtime, Model Optimizer through TensorRT, and PT2E through ExecuTorch and XNNPACK — with the evidence for each claim (the graph exported, the Q/DQ pairs fused, the integer kernels executed). And, runnable anywhere, an integer-only runtime for Chapter 42's MobileNetV2 miniature — uint8 codes, int32 accumulators, Q31 requantization, TFLite's integer ADD — checked op by op against the Q/DQ simulation, plus the fusion rule that leaves a residual add in float when one Q/DQ pair is missing."
related:
  - { id: mo-graph, why: "Graph optimization and the fusion passes that turn Q/DQ islands into integer kernels." }
  - { id: mo-tools, why: "The deployment toolchains, from the workflow side." }
  - { id: pytorch, why: "torch.export and the PyTorch side of export." }
  - { id: nvidia, why: "TensorRT and its build-time tooling." }
---

[← Back to Table of Contents](./README.md)

# Chapter 43 — Hands-On: Export and Deploy

> *"'It exported' and 'it runs in INT8' are different claims. Only one of them makes anything faster."*

<div class="rung" data-r="0" data-t="The label on the box"></div>

## What's really inside the box

You send a parcel labelled "small and light". At the depot, a worker who doesn't know how to handle small parcels opens it, repacks everything into a big box, and sends that on. The parcel arrives. Nothing is broken. It just wasn't small and light for any of the journey.

A quantized model can travel the same way. You export it with "8-bit" written all over it; the runtime that loads it doesn't know how to run one of its pieces in 8 bits, so it quietly unpacks that piece back into full-size numbers, runs it the slow way, and packs the result again. The answers come out right. Nothing tells you. This chapter is about opening the box at the other end and checking.

<div class="rung" data-r="1" data-t="Three paths, three claims"></div>

## Export paths

<div class="flow">
<div class="fn c1"><span class="k">A · ONNX Runtime</span><b>FP32 ONNX → quantize_static</b>A QDQ graph; each execution provider fuses the Q/DQ patterns it has kernels for.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">B · TensorRT</span><b>ModelOpt → QDQ ONNX → trtexec</b>Explicit quantization; the builder fuses Q/DQ into INT8 kernels.</div>
<div class="fa">→</div>
<div class="fn c3"><span class="k">C · ExecuTorch</span><b>PT2E → XNNPACK delegate</b>The XNNPACK Quantizer's Q/DQ islands are claimed by the delegate.</div>
</div>

Each path invites three claims, and each claim needs its own evidence:

| Claim | What it means | Evidence |
|---|---|---|
| **Exported** | The file contains quantization parameters | Netron; count `QuantizeLinear`/`DequantizeLinear` nodes; scales and zero-points on the right tensors |
| **Fused** | The runtime replaced DQ → op → Q patterns with integer ops | ORT's optimized-graph dump (`QLinearConv`, `QLinearAdd`); TensorRT layer info; ExecuTorch delegation summary |
| **Executed in integer** | Integer kernels actually ran, and are fast | Profiler op names (ORT profiling JSON, Nsight Systems kernel names), measured latency against FP32/FP16 |

<div class="lab" data-lab="qdq"><noscript>Interactive: the three lives of a Q/DQ pair — simulated, folded into integer kernels, or surviving as real conversions.</noscript></div>

<div class="rung" data-r="2" data-t="Track A: the real toolchains, with proof"></div>

## Path A: QDQ ONNX on ONNX Runtime

Export the FP32 model, quantize it with ONNX Runtime ([Chapter 39](./39_deployment_toolchains.md)), then **ask the runtime what it built**: with `optimized_model_filepath` set, ORT writes the graph after its fusion passes — QDQ patterns it could fuse appear as `QLinearConv`, `QLinearAdd` and friends; anything left as `DequantizeLinear → Conv → QuantizeLinear` runs in float. The profiling trace then lists every kernel that executed.

<details class="code-fold" markdown="1">
<summary>Export, quantize, and prove it on ONNX Runtime</summary>

```python
# no-run — MobileNetV2 to QDQ ONNX, then evidence of fusion and integer execution on the CPU EP
import collections, json, time, numpy as np, onnx, onnxruntime as ort, torch, torchvision as tv
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process
model = tv.models.mobilenet_v2(weights="DEFAULT").eval(); x = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, x, "mnv2.onnx", input_names=["input"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"input": {0: "N"}, "logits": {0: "N"}})
quant_pre_process("mnv2.onnx", "mnv2.pre.onnx")
class Reader(CalibrationDataReader):                      # calib_batches: a few hundred preprocessed images, N x 3 x 224 x 224
    def __init__(self): self.it = iter({"input": b} for b in calib_batches)
    def get_next(self): return next(self.it, None)
quantize_static("mnv2.pre.onnx", "mnv2.qdq.onnx", Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.Entropy)

# Claim 1, exported: Q/DQ nodes in the file
ops = collections.Counter(n.op_type for n in onnx.load("mnv2.qdq.onnx").graph.node)
print("exported:", {k: ops[k] for k in ("QuantizeLinear", "DequantizeLinear", "Conv", "Add")})
# Claim 2, fused: what ORT turned the graph into
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.optimized_model_filepath = "mnv2.ort_optimized.onnx"; so.enable_profiling = True
sess = ort.InferenceSession("mnv2.qdq.onnx", so, providers=["CPUExecutionProvider"])
print("fused:", collections.Counter(n.op_type for n in onnx.load("mnv2.ort_optimized.onnx").graph.node).most_common(8))
# Claim 3, executed: kernel time by op type from the profiling trace, and latency against FP32
xb = np.random.rand(1, 3, 224, 224).astype(np.float32)
for _ in range(50): sess.run(None, {"input": xb})
trace = json.load(open(sess.end_profiling())); t = collections.Counter()
for e in trace:
    if e.get("cat") == "Node" and "op_name" in e.get("args", {}): t[e["args"]["op_name"]] += e["dur"]
print("time by op:", t.most_common(6))
def latency(path):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); [s.run(None, {"input": xb}) for _ in range(10)]
    t0 = time.perf_counter(); [s.run(None, {"input": xb}) for _ in range(100)]; return (time.perf_counter() - t0) * 10
print(f"latency FP32 {latency('mnv2.onnx'):.2f} ms, INT8 {latency('mnv2.qdq.onnx'):.2f} ms")
```

</details>

## Path B: Model Optimizer and TensorRT

<details class="code-fold" markdown="1">
<summary>ModelOpt INT8, a TensorRT build, and the layer report</summary>

```python
# no-run — needs an NVIDIA GPU, TensorRT and nvidia-modelopt
import json, subprocess, torch, torchvision as tv, modelopt.torch.quantization as mtq
model = tv.models.mobilenet_v2(weights="DEFAULT").cuda().eval()
model = mtq.quantize(model, mtq.INT8_DEFAULT_CFG, lambda m: [m(x.cuda()) for x, _ in calib_loader])
torch.onnx.export(model, torch.randn(1, 3, 224, 224, device="cuda"), "mnv2.trt_qdq.onnx", opset_version=17)
subprocess.run(["trtexec", "--onnx=mnv2.trt_qdq.onnx", "--fp16", "--int8", "--saveEngine=mnv2.plan",
                "--profilingVerbosity=detailed", "--exportLayerInfo=layers.json", "--exportProfile=profile.json"], check=True)
info = json.load(open("layers.json"))
layers = info["Layers"] if isinstance(info, dict) else info
not_int8 = [l.get("Name", "?") for l in layers if "Int8" not in json.dumps(l)]
print(f"{len(layers)} engine layers; without any INT8 tensor: {not_int8[:10]}")
# Kernel names in profile.json (or an Nsight Systems trace) of INT8 convolutions contain "i8" / "int8".
```

</details>

## Path C: PT2E and ExecuTorch

<details class="code-fold" markdown="1">
<summary>PT2E with the XNNPACK Quantizer, lowered to ExecuTorch</summary>

```python
# no-run — import paths have moved between ExecuTorch and TorchAO releases; check your versions
import torch, torchvision as tv
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer, get_symmetric_quantization_config
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from executorch.devtools.backend_debug import get_delegation_info
model = tv.models.mobilenet_v2(weights="DEFAULT").eval(); x = (torch.randn(1, 3, 224, 224),)
quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
m = prepare_pt2e(torch.export.export(model, x).module(), quantizer)
for xb, _ in calib_loader: m(xb)
m = convert_pt2e(m)
edge = to_edge_transform_and_lower(torch.export.export(m, x), partitioner=[XnnpackPartitioner()])
print(get_delegation_info(edge.exported_program().graph_module).get_summary())   # ops delegated vs left to the portable runtime
open("mnv2_xnnpack_q8.pte", "wb").write(edge.to_executorch().buffer)
```

</details>

<div class="callout practice"><span class="ct">Checkpoints for Track A</span><ul><li><b>Exported</b>: one Q/DQ pair per quantized tensor, per-channel scales on the weights (one scale per output channel).</li><li><b>Fused</b>: in ORT's optimized graph every convolution should be a <code>QLinearConv</code> (or an EP-specific fused node); a surviving <code>DequantizeLinear → Conv</code> is a float island. In the TensorRT layer report, convolutions should consume and produce INT8 tensors. In ExecuTorch, the delegation summary should show the convolutions inside the XNNPACK delegate.</li><li><b>Executed</b>: the profile's time should sit in integer ops, and latency should drop — on CPUs with VNNI or dot-product instructions typically by around 2× or more for a CNN like MobileNetV2; check on your hardware rather than trusting a number.</li></ul></div>

<div class="rung" data-r="3" data-t="Track B: an integer-only runtime, checked op by op"></div>

## What an INT8 runtime actually computes

A fake-quant simulation is a promise about what the integer runtime will do. The code makes the promise checkable: it takes Chapter 42's miniature (retrained in the same 20 seconds), places a quantization point after every tensor an INT8 runtime materializes — the stem, both depthwise convs and the pointwise ones with ReLU6 fused, the average pool (same scale in and out, as LiteRT requires), the residual add — and then executes the same network with **integers only**:

- uint8 activation codes with zero-points, int8 per-channel weights, **int32 biases** at scale s<sub>x</sub>·s<sub>w</sub>;
- convolutions accumulated in integers, with zero-padding done by inserting the **zero-point code**, not 0;
- **requantization** of each accumulator by a per-channel Q31 multiplier and a rounding right shift — gemmlowp's `SaturatingRoundingDoublingHighMul` and `RoundingDivideByPOT` ([Chapter 1](./01_hardware_and_the_qdq_contract.md));
- ReLU6 as a **clamp** on output codes; average pooling as an integer sum and a rounded division;
- LiteRT's integer **ADD**: both inputs shifted left by 20 bits, rescaled to a shared scale, summed, and rescaled to the output.

Then it feeds each integer op the simulation's own input codes and compares output codes, and finally runs both networks end to end.

<details class="code-fold" markdown="1">
<summary>Track B: an integer-only runtime against the Q/DQ simulation (232 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)

# ---- a synthetic 8-class "shapes" dataset: 16x16 grayscale, random position, size, thickness, contrast and noise
def shapes(n, seed):
    r = np.random.default_rng(seed); yy, xx = np.mgrid[0:16, 0:16].astype(np.float32)
    X = np.zeros((n, 16, 16, 1), np.float32); y = r.integers(0, 8, n)
    for i in range(n):
        cy, cx, s, t = r.uniform(5, 11), r.uniform(5, 11), r.uniform(3, 5.5), r.uniform(0.7, 1.6)
        dy, dx = yy - cy, xx - cx
        m = [np.abs(dy) < t,                                                     # horizontal bar
             np.abs(dx) < t,                                                     # vertical bar
             np.abs(dy - dx) < t * 1.3,                                          # diagonal
             np.abs(np.hypot(dy, dx) - s) < t,                                   # ring
             (np.abs(np.maximum(np.abs(dy), np.abs(dx)) - s) < t),               # square outline
             (np.abs(dy) < t) | (np.abs(dx) < t),                                # cross
             np.abs(dy + dx) < t * 1.3,                                          # anti-diagonal
             (np.abs(dy - dx) < t * 1.3) | (np.abs(dy + dx) < t * 1.3)][y[i]]    # X
        m = m & (np.hypot(dy, dx) < s + 2.5)
        X[i, :, :, 0] = m * r.uniform(0.5, 1.5) + r.normal(0, 0.45, (16, 16)) + r.uniform(-0.5, 0.5) * (xx / 15)
    return X, y
Xtr, ytr = shapes(4000, 1); Xte, yte = shapes(1000, 2)

# ---- layers (NHWC). Each has forward(x, train) and backward(g); params in .p, grads in .g
def pad1(x): return np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
class Conv:                                                    # dense 3x3 (stem) or 1x1 (pointwise)
    def __init__(s, cin, cout, k): s.k = k; s.p = {"w": rng.normal(0, np.sqrt(2 / (k * k * cin)), (k * k * cin, cout)).astype(np.float32)}
    def cols(s, x): return np.lib.stride_tricks.sliding_window_view(pad1(x), (3, 3), (1, 2)).reshape(*x.shape[:3], -1) if s.k == 3 else x
    def forward(s, x, train): s.x = x; return s.cols(x) @ s.p["w"]
    def backward(s, g):
        c = s.cols(s.x); s.g = {"w": c.reshape(-1, c.shape[-1]).T @ g.reshape(-1, g.shape[-1])}
        gc = g @ s.p["w"].T
        if s.k == 1: return gc
        N, H, W, C = s.x.shape; gc = gc.reshape(N, H, W, C, 3, 3); gx = np.zeros((N, H + 2, W + 2, C), np.float32)
        for i in range(3):
            for j in range(3): gx[:, i:i + H, j:j + W] += gc[..., i, j]
        return gx[:, 1:-1, 1:-1]
class DW:                                                      # depthwise 3x3
    def __init__(s, c): s.p = {"w": rng.normal(0, np.sqrt(2 / 9), (3, 3, c)).astype(np.float32)}
    def forward(s, x, train):
        s.xp = pad1(x); H, W = x.shape[1:3]
        return sum(s.xp[:, i:i + H, j:j + W] * s.p["w"][i, j] for i in range(3) for j in range(3))
    def backward(s, g):
        H, W = g.shape[1:3]; gx = np.zeros_like(s.xp); gw = np.zeros_like(s.p["w"])
        for i in range(3):
            for j in range(3): gw[i, j] = (s.xp[:, i:i + H, j:j + W] * g).sum((0, 1, 2)); gx[:, i:i + H, j:j + W] += g * s.p["w"][i, j]
        s.g = {"w": gw}; return gx[:, 1:-1, 1:-1]
class BN:
    def __init__(s, c): s.p = {"g": np.ones(c, np.float32), "b": np.zeros(c, np.float32)}; s.rm, s.rv = np.zeros(c, np.float32), np.ones(c, np.float32)
    def forward(s, x, train):
        if train:
            m, v = x.mean((0, 1, 2)), x.var((0, 1, 2)); s.rm += 0.1 * (m - s.rm); s.rv += 0.1 * (v - s.rv)
        else: m, v = s.rm, s.rv
        s.inv = 1 / np.sqrt(v + 1e-5); s.xh = (x - m) * s.inv; return s.xh * s.p["g"] + s.p["b"]
    def backward(s, g):
        s.g = {"g": (g * s.xh).sum((0, 1, 2)), "b": g.sum((0, 1, 2))}; n = g.shape[0] * g.shape[1] * g.shape[2]; gh = g * s.p["g"]
        return s.inv / n * (n * gh - gh.sum((0, 1, 2)) - s.xh * (gh * s.xh).sum((0, 1, 2)))
class ReLU6:
    p = {}
    def forward(s, x, train): s.m = (x > 0) & (x < 6); return np.clip(x, 0, 6)
    def backward(s, g): return g * s.m
class Pool:                                                    # 2x2 average pool
    p = {}
    def forward(s, x, train): N, H, W, C = x.shape; return x.reshape(N, H // 2, 2, W // 2, 2, C).mean((2, 4))
    def backward(s, g): return np.repeat(np.repeat(g, 2, 1), 2, 2) / 4
class Head:                                                    # global average pool + linear classifier
    def __init__(s, c, k): s.p = {"w": rng.normal(0, np.sqrt(1 / c), (c, k)).astype(np.float32), "b": np.zeros(k, np.float32)}
    def forward(s, x, train): s.shape = x.shape; s.f = x.mean((1, 2)); return s.f @ s.p["w"] + s.p["b"]
    def backward(s, g):
        s.g = {"w": s.f.T @ g, "b": g.sum(0)}; N, H, W, C = s.shape
        return np.broadcast_to((g @ s.p["w"].T)[:, None, None, :] / (H * W), s.shape)
class Residual:                                                # y = x + body(x)
    def __init__(s, body): s.body = body
    def forward(s, x, train):
        h = x
        for l in s.body: h = l.forward(h, train)
        return x + h
    def backward(s, g):
        h = g
        for l in reversed(s.body): h = l.backward(h)
        return g + h

# MobileNetV2 in miniature: stem, a depthwise-separable block, an inverted-residual block with a linear bottleneck
net = [Conv(1, 16, 3), BN(16), ReLU6(),
       DW(16), BN(16), ReLU6(), Conv(16, 24, 1), BN(24), Pool(),
       Residual([Conv(24, 64, 1), BN(64), ReLU6(), DW(64), BN(64), ReLU6(), Conv(64, 24, 1), BN(24)]),
       Head(24, 8)]
def layers(n):
    for l in n:
        if isinstance(l, Residual): yield from layers(l.body)
        else: yield l
def forward(x, train=False):
    for l in net: x = l.forward(x, train)
    return x

# ---- train with Adam, a little weight decay and a cosine learning rate
opt = {}; EP = 6; step = 0; steps = EP * -(-len(Xtr) // 64)
for ep in range(EP):
    perm = rng.permutation(len(Xtr))
    for b in range(0, len(Xtr), 64):
        idx = perm[b:b + 64]; z = forward(Xtr[idx], True); z = z - z.max(1, keepdims=True)
        pr = np.exp(z); pr /= pr.sum(1, keepdims=True); g = pr; g[np.arange(len(idx)), ytr[idx]] -= 1; g /= len(idx)
        for l in reversed(net): g = l.backward(g)
        step += 1
        for li, l in enumerate(layers(net)):
            for k, v in l.p.items():
                m, s2 = opt.setdefault((li, k), (np.zeros_like(v), np.zeros_like(v)))
                gr = l.g[k] + (1e-4 * v if k == "w" else 0); m[:] = 0.9 * m + 0.1 * gr; s2[:] = 0.999 * s2 + 0.001 * gr ** 2
                v -= 3e-3 * 0.5 * (1 + np.cos(np.pi * step / steps)) * m / (np.sqrt(s2) + 1e-8)
print(f"trained {EP} epochs: float test top-1 {(forward(Xte).argmax(1) == yte).mean():.1%}")

# ---- deployment graph: fold every BatchNorm into the conv before it (Chapter 5)
def fold_net():
    L = list(layers(net)); ops = []; i = 0
    while i < len(L):
        l = L[i]
        if isinstance(l, (Conv, DW)):
            bn = L[i + 1]; a = bn.p["g"] / np.sqrt(bn.rv + 1e-5)
            ops.append(["dw" if isinstance(l, DW) else "conv%d" % l.k, l.p["w"] * a, bn.p["b"] - bn.rm * a]); i += 2; continue
        if isinstance(l, ReLU6): ops.append(["relu6"])
        if isinstance(l, Pool): ops.append(["pool"])
        if isinstance(l, Head): ops.append(["head", l.p["w"], l.p["b"]])
        i += 1
    ops.insert(6, ["save"]); ops.insert(len(ops) - 1, ["add"])      # the inverted residual's skip connection
    return ops
def fq(x, lo, hi, bits=8):                                        # asymmetric fake-quant to [lo, hi]
    lo, hi = min(lo, 0.0), max(hi, 0.0); s = (hi - lo) / (2 ** bits - 1); z = np.round(-lo / s)
    return (np.clip(np.round(x / s) + z, 0, 2 ** bits - 1) - z) * s
def wquant(w, gran, bits=8):                                      # symmetric weights, per-tensor or per-output-channel
    qm = 2 ** (bits - 1) - 1; a = np.abs(w).reshape(-1, w.shape[-1]).max(0) if gran == "channel" else np.abs(w).max()
    s = np.maximum(a, 1e-12) / qm; return np.clip(np.round(w / s), -qm, qm) * s
ops = fold_net()
CONV = [o for o in ops if o[0] in ("conv3", "conv1", "dw", "head")]   # stem, dw16, pw16-24, expand, dw64, project, head
def conv_f(k, x, w, b):                                            # float conv for layer k (weights already folded)
    kind = CONV[k][0]
    if kind == "conv3": return np.lib.stride_tricks.sliding_window_view(pad1(x), (3, 3), (1, 2)).reshape(*x.shape[:3], -1) @ w.reshape(-1, w.shape[-1]) + b
    if kind == "conv1": return x @ w + b
    if kind == "dw": xp = pad1(x); H, W_ = x.shape[1:3]; return sum(xp[:, i:i + H, j:j + W_] * w[i, j] for i in range(3) for j in range(3)) + b
    return x.mean((1, 2)) @ w + b
pool = lambda x: x.reshape(x.shape[0], x.shape[1] // 2, 2, x.shape[2] // 2, 2, x.shape[3]).mean((2, 4))
relu6 = lambda x: np.clip(x, 0, 6)

# ---- the graph the runtime executes, with a quantized tensor after every op it materializes (t0 ... t8)
def graph(x, q=None, w=lambda k: CONV[k][1]):
    T = [None] * 9; Q = (lambda i, v: q(i, v)) if q else (lambda i, v: v)
    T[0] = Q(0, x)
    T[1] = Q(1, relu6(conv_f(0, T[0], w(0), CONV[0][2])))          # stem + ReLU6 (fused)
    T[2] = Q(2, relu6(conv_f(1, T[1], w(1), CONV[1][2])))          # depthwise + ReLU6
    T[3] = Q(3, conv_f(2, T[2], w(2), CONV[2][2]))                 # pointwise, linear
    T[4] = Q(4, pool(T[3]))                                        # average pool: same scale in and out
    T[5] = Q(5, relu6(conv_f(3, T[4], w(3), CONV[3][2])))          # expand + ReLU6
    T[6] = Q(6, relu6(conv_f(4, T[5], w(4), CONV[4][2])))          # depthwise + ReLU6
    T[7] = Q(7, conv_f(5, T[6], w(5), CONV[5][2]))                 # project, linear
    T[8] = Q(8, T[4] + T[7])                                       # residual add
    return T, conv_f(6, T[8], w(6), CONV[6][2])                    # head: global average pool + classifier
ref_T, ref = graph(Xte); top1 = lambda z: (z.argmax(1) == yte).mean()
cT, _ = graph(Xtr[:256]); RNG = [(min(t.min(), 0.0), max(t.max(), 0.0)) for t in cT]; RNG[4] = RNG[3]   # min-max; pool keeps its input's range
QP = []
for lo, hi in RNG: s = (hi - lo) / 255; QP.append((s, int(np.round(-lo / s))))
wq = [wquant(o[1], "channel") for o in CONV]
def fqi(i, v): s, z = QP[i]; return (np.clip(np.round(v / s) + z, 0, 255) - z) * s
sim_T, sim = graph(Xte, fqi, lambda k: wq[k])
print(f"float top-1 {top1(ref):.1%} | Q/DQ simulation (per-channel W8, A8 at every runtime tensor) top-1 {top1(sim):.1%}")

# ---- the integer-only runtime: uint8 activations, int8 weights, int32 bias and accumulators, Q31 requantization
def qmul(M):                                                       # real multiplier -> (Q31 int, right shift), as gemmlowp/TFLite
    M = np.atleast_1d(np.asarray(M, np.float64)); m, e = np.frexp(M); m0 = np.round(m * 2 ** 31).astype(np.int64)
    e = np.where(m0 == 2 ** 31, e + 1, e); m0 = np.where(m0 == 2 ** 31, 2 ** 30, m0); return m0, -e
def srdhm(a, b):                                                   # SaturatingRoundingDoublingHighMul
    ab = a * b; nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30)); t = ab + nudge
    return np.where(t >= 0, t >> 31, -((-t) >> 31))
def rdbpot(x, e):                                                  # RoundingDivideByPOT
    mask = (np.int64(1) << e) - 1; rem = x & mask; thr = (mask >> 1) + (x < 0); return (x >> e) + (rem > thr)
def requant(acc, M): m0, sh = qmul(M); return rdbpot(srdhm(acc, m0), sh)
w_int = []
for k, o in enumerate(CONV):
    w = o[1]; a = np.abs(w).reshape(-1, w.shape[-1]).max(0); s = a / 127; w_int.append((np.clip(np.round(w / s), -127, 127).astype(np.int64), s))
def conv_i(k, q, i_in, i_out, relu):                               # uint8 codes in, uint8 codes out
    (wi, sw), (sx, zx) = w_int[k], QP[i_in]
    x = q - zx                                                       # zero padding now inserts the real zero
    b = np.round(CONV[k][2] / (sx * sw)).astype(np.int64)            # int32 bias at scale s_x * s_w
    acc = conv_f(k, x, wi, b)                                        # integer arithmetic, int64 here (int32 in a kernel)
    so, zo = QP[i_out]; y = requant(acc, sx * sw / so) + zo          # per-channel Q31 multiplier and shift
    lo, hi = (max(0, zo), min(255, zo + int(np.round(6 / so)))) if relu else (0, 255)   # fused ReLU6 is just a clamp
    return np.clip(y, lo, hi)
def add_i(qa, qb, ia, ib, io):                                     # TFLite's integer ADD: both inputs rescaled to a shared scale
    (sa, za), (sb, zb), (so, zo) = QP[ia], QP[ib], QP[io]; tw = 2 * max(sa, sb); ls = 20
    a = requant((qa - za) << ls, sa / tw); b = requant((qb - zb) << ls, sb / tw)
    return np.clip(requant(a + b, tw / ((1 << ls) * so)) + zo, 0, 255)
def run_int(x):
    s0, z0 = QP[0]; t = [np.clip(np.round(x / s0) + z0, 0, 255).astype(np.int64)]
    t.append(conv_i(0, t[0], 0, 1, True)); t.append(conv_i(1, t[1], 1, 2, True)); t.append(conv_i(2, t[2], 2, 3, False))
    N, H, W_, C = t[3].shape; t.append((t[3].reshape(N, H // 2, 2, W_ // 2, 2, C).sum((2, 4)) + 2) // 4)   # integer average pool
    t.append(conv_i(3, t[4], 4, 5, True)); t.append(conv_i(4, t[5], 5, 6, True)); t.append(conv_i(5, t[6], 6, 7, False))
    t.append(add_i(t[4], t[7], 4, 7, 8))
    (wi, sw), (s8, z8) = w_int[6], QP[8]; HW = t[8].shape[1] * t[8].shape[2]
    acc = (t[8] - z8).sum((1, 2)) @ wi                               # global pool and classifier: one integer GEMM
    return t, acc * (s8 * sw / HW) + CONV[6][2]                      # dequantized logits
int_T, logits = run_int(Xte)
print(f"integer-only runtime top-1 {top1(logits):.1%}; same prediction as the Q/DQ simulation on {np.mean(logits.argmax(1) == sim.argmax(1)):.1%} "
      f"of images; max logit difference {np.abs(logits - sim).max():.3f} (logits span ±{np.abs(sim).max():.1f})")
# op by op: feed each integer op the simulation's own input codes and compare its output codes with the simulation's
C = [np.round(v / s + z).astype(np.int64) for v, (s, z) in zip(sim_T, QP)]
N, H, W_, Ch = C[3].shape
checks = [("stem conv + ReLU6", conv_i(0, C[0], 0, 1, True), C[1]), ("depthwise + ReLU6", conv_i(1, C[1], 1, 2, True), C[2]),
          ("pointwise (linear)", conv_i(2, C[2], 2, 3, False), C[3]), ("average pool", (C[3].reshape(N, H // 2, 2, W_ // 2, 2, Ch).sum((2, 4)) + 2) // 4, C[4]),
          ("expand + ReLU6", conv_i(3, C[4], 4, 5, True), C[5]), ("depthwise + ReLU6", conv_i(4, C[5], 5, 6, True), C[6]),
          ("project (linear)", conv_i(5, C[6], 6, 7, False), C[7]), ("residual add", add_i(C[4], C[7], 4, 7, 8), C[8])]
for name, a, b in checks:
    d = np.abs(a - b); print(f"  {name:19s} codes identical {np.mean(d == 0):7.2%}, off by one {np.mean(d == 1):6.2%}, worst {int(d.max())}")
# ---- what an exported QDQ graph looks like, and how a runtime decides what runs in integer
def fuse(nodes):                                                   # ORT-style rule: DQ -> op -> Q becomes one QLinear op
    q_out = {n["in"][0] for n in nodes if n["op"] == "Q"}; dq_out = {n["out"] for n in nodes if n["op"] == "DQ"}
    fused, flt = [], []
    for n in nodes:
        if n["op"] in ("Conv", "Add", "AveragePool", "Gemm"):
            ok = all(i in dq_out for i in n["in"]) and n["out"] in q_out
            (fused if ok else flt).append(n["name"])
    return fused, flt
def qdq_graph(skip_has_qdq):
    g = [{"op": "Q", "in": ["x"], "out": "x_q"}, {"op": "DQ", "in": ["x_q"], "out": "x_dq"}]; prev = "x_dq"
    for name, op in [("stem", "Conv"), ("dw16", "Conv"), ("pw24", "Conv"), ("pool", "AveragePool"), ("expand", "Conv"), ("dw64", "Conv"), ("project", "Conv")]:
        g += [{"op": op, "name": name, "in": [prev], "out": name}, {"op": "Q", "in": [name], "out": name + "_q"}, {"op": "DQ", "in": [name + "_q"], "out": name + "_dq"}]
        prev = name + "_dq"
    skip = "pool_dq" if skip_has_qdq else "pool"                    # the bug: the skip branch taken before its Q/DQ pair
    g += [{"op": "Add", "name": "add", "in": [skip, "project_dq"], "out": "add"}, {"op": "Q", "in": ["add"], "out": "add_q"},
          {"op": "DQ", "in": ["add_q"], "out": "add_dq"}, {"op": "Gemm", "name": "head", "in": ["add_dq"], "out": "head"},
          {"op": "Q", "in": ["head"], "out": "head_q"}, {"op": "DQ", "in": ["head_q"], "out": "logits"}]
    return g
for ok in (True, False):
    fz, fl = fuse(qdq_graph(ok))
    print(f"QDQ export, skip branch {'through' if ok else 'bypassing'} its Q/DQ: integer ops {fz} | left in float {fl}")
```

```text
trained 6 epochs: float test top-1 94.0%
float top-1 94.0% | Q/DQ simulation (per-channel W8, A8 at every runtime tensor) top-1 94.3%
integer-only runtime top-1 93.9%; same prediction as the Q/DQ simulation on 99.2% of images; max logit difference 0.436 (logits span ±21.5)
  stem conv + ReLU6   codes identical  99.76%, off by one  0.24%, worst 1
  depthwise + ReLU6   codes identical  99.73%, off by one  0.27%, worst 1
  pointwise (linear)  codes identical  99.84%, off by one  0.16%, worst 1
  average pool        codes identical  87.49%, off by one 12.51%, worst 1
  expand + ReLU6      codes identical  99.46%, off by one  0.54%, worst 1
  depthwise + ReLU6   codes identical  99.77%, off by one  0.23%, worst 1
  project (linear)    codes identical  99.87%, off by one  0.13%, worst 1
  residual add        codes identical 100.00%, off by one  0.00%, worst 0
QDQ export, skip branch through its Q/DQ: integer ops ['stem', 'dw16', 'pw24', 'pool', 'expand', 'dw64', 'project', 'add', 'head'] | left in float []
QDQ export, skip branch bypassing its Q/DQ: integer ops ['stem', 'dw16', 'pw24', 'pool', 'expand', 'dw64', 'project', 'head'] | left in float ['add']
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Every convolution reproduces the simulation's output codes on at least 99.46% of elements and is never more than one code off; the residual add matches on 100%. The average pool differs by one code on 12.51% of outputs — all of them ties, which the simulation rounds half to even and the integer pool rounds half up. End to end, the integer runtime scores 93.9% against the simulation's 94.3%, predicts the same class for 99.2% of images, and its logits differ by at most 0.436 on a range of ±21.5. In the QDQ export, a skip branch that bypasses its Q/DQ pair leaves the residual add in float; with the pair in place all nine ops fuse.</div>

## Why the runtime and the simulation differ, and by how much

**Requantization is approximate.** The real multiplier M = s<sub>x</sub>s<sub>w</sub>/s<sub>y</sub> is stored as M<sub>0</sub>·2<sup>−n</sup> with M<sub>0</sub> a 31-bit integer, so its relative error is below 2<sup>−31</sup> — negligible — but the result is rounded twice (once in the high multiply, once in the shift), and the int32 bias is rounded to the accumulator's scale. Each can flip a value sitting within a hair of a rounding boundary by one code. That is the 0.13–0.54% off-by-one rate of the convolutions.

**Ties are a convention.** An average of four codes lands exactly on .5 a quarter of the time; half of those round differently under half-up and half-to-even. 1/4 × 1/2 = 12.5% — the measured 12.51%. Neither is wrong; a simulator that wants bit-exactness must copy the runtime's convention.

**Small differences stay small.** One-code flips are below the quantization noise every tensor already carries, so they move the logits by at most 2% of their range and the predicted class on 0.8% of images — the images whose top two logits were nearly tied anyway.

**Fusion is a pattern match.** A runtime fuses DQ → op → Q into one integer op only when **every** input of the op comes through a DequantizeLinear and its output goes into a QuantizeLinear. A residual add whose skip branch was taken before its Q/DQ pair — a common export bug — fails the match and runs in float, with conversions on both sides ([Chapter 39](./39_deployment_toolchains.md)).

<div class="rung" data-r="4" data-t="A deployment checklist"></div>

## Before you call it deployed

| Check | How | Red flag |
|---|---|---|
| Accuracy matches the simulation | Same images through the fake-quant model and the deployed one | More than a fraction of a point apart: different quant points, rounding or a fallback |
| Every heavy op fused | Optimized-graph dump, layer report, delegation summary | `DequantizeLinear → Conv`, FP32/FP16 layers, undelegated ops |
| Integer kernels executed | Profiler op and kernel names | Time in `Conv`, `MatMul`, FP16 kernels |
| It is faster | Latency after warm-up, fixed threads, batch as deployed | INT8 no faster than FP32/FP16: a fallback, or the model is not compute- or bandwidth-bound |
| Inputs are handled as intended | Input/output dtypes and the first Q node | Float inputs quantized on a CPU before an NPU that wanted integer inputs |

<div class="callout pitfall"><span class="ct">Deployment pitfalls</span><ul><li><b>Measuring latency without warm-up</b> or with different thread counts for FP32 and INT8.</li><li><b>Trusting a single top-1</b> on a few hundred images: the INT8–FP32 difference is often inside the noise; compare predictions image by image.</li><li><b>Different preprocessing</b> between calibration and deployment (resize, normalization, color order): the ranges no longer fit.</li><li><b>Assuming CPUs are all alike</b>: INT8 speed-ups need VNNI, AMX, or Arm dot-product instructions; without them a runtime may even be slower in INT8.</li></ul></div>

<div class="rung" data-r="5" data-t="Where export is going"></div>

## Bit-exact by design

ONNX has grown to carry more of the quantization story — INT4 and UINT4 types and block-wise QuantizeLinear/DequantizeLinear (opset 21), FP8 types — and PT2E's reference graphs make the quantized semantics explicit before lowering. What remains is **conformance**: runtimes still differ in tie rounding, requantization and fused-op numerics, so "the same quantized model" gives slightly different codes on different backends.

<div class="callout frontier"><span class="ct">Open question</span>Should quantized operators come with a bit-exact reference semantics — rounding mode, requantization arithmetic, accumulator width — that every runtime must match, as video codecs do? It would make the Q/DQ simulation a contract instead of an approximation.</div>

<div class="rung-end"></div>

## Key Takeaways

- Exported, fused and executed-in-integer are three claims; prove each with the graph file, the runtime's optimized graph or layer report, and the profiler.
- A runtime fuses DQ → op → Q only when every input is dequantized and the output quantized; one missing pair leaves a float island.
- An integer-only runtime reproduces a correctly placed Q/DQ simulation to within one code per op; differences come from requantization rounding and tie conventions.
- Place simulated quantization points where the runtime materializes tensors (after fused activations, pools and adds), not just at conv inputs.
- Speed-ups need hardware support (VNNI, AMX, dot-product instructions, tensor cores) and fused kernels — measure them.

## Check yourself

<details class="check"><summary>How do you prove ONNX Runtime ran a convolution in INT8 rather than in float?</summary><p>Save the optimized model (<code>optimized_model_filepath</code>) and check the convolution became a <code>QLinearConv</code> (or another fused integer op), then enable profiling and check the time is spent in that op type.</p></details>

<details class="check"><summary>Why must zero-padding in an integer convolution insert the zero-point code rather than 0?</summary><p>The code that represents the real value 0 is the zero-point z. Padding with code 0 would pad with the real value −z·s, a non-zero constant that changes every border output.</p></details>

<details class="check"><summary>An average of four uint8 codes is computed as (sum + 2) // 4. How often does it differ from round-half-to-even of the exact average, for uniformly distributed sums?</summary><p>The exact average ends in .5 for one sum in four; half of those round differently, so 12.5% of outputs differ by one code.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | Integer-only inference, int32 bias, fixed-point requantization |
| gemmlowp | Google | [github.com/google/gemmlowp](https://github.com/google/gemmlowp) | `SaturatingRoundingDoublingHighMul`, `RoundingDivideByPOT` |
| LiteRT 8-bit quantization specification | Google | [developers.google.com](https://developers.google.com/edge/litert/performance/quantization_spec) | Shared pool scales, ADD rescaling, integer op constraints |
| Quantize ONNX Models | ONNX Runtime | [onnxruntime.ai](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | QDQ format, `quantize_static`, fusion into QLinear ops |
| ONNX Operators: QuantizeLinear / DequantizeLinear | ONNX | [onnx.ai](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) | Q/DQ semantics, INT4 and blocked quantization (opset 21) |
| TensorRT: Working with Quantized Types | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) | Explicit quantization, Q/DQ fusion rules |
| ExecuTorch XNNPACK backend | PyTorch | [docs.pytorch.org/executorch](https://docs.pytorch.org/executorch/stable/backends-xnnpack.html) | PT2E quantization and delegation |
| Netron | Lutz Roeder | [netron.app](https://netron.app) | Inspecting exported graphs |
