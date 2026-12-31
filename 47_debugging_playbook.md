---
title: "Chapter 47 — The Debugging Playbook"
description: "Symptom-driven debugging for quantized models. For each symptom — accuracy at chance, a small but unacceptable drop, breakage after export, good on calibration data but bad in production, only some inputs failing, quantized but not faster — the likely causes ranked, the diagnostic that tells them apart, and the fix. The tools: local and cumulative per-layer SQNR and cosine, quantize–dequantize round trips, clip rates, activation histograms, prefix bisection and cross-runtime comparison. And a bug zoo on Chapter 42's miniature that shows each symptom and each diagnostic singling out its cause."
related:
  - { id: mo-eval, why: "Evaluating and debugging compressed models from the workflow side." }
  - { id: mo-ptq, why: "The PTQ repairs this playbook points to." }
  - { id: weight-analysis, why: "Per-channel weight distribution analysis, a diagnostic used here." }
---

[← Back to Table of Contents](./README.md)

# Chapter 47 — The Debugging Playbook

> *"If the quantized model scores at chance, you have a bug. Quantization noise never looks like that."*

<div class="rung" data-r="0" data-t="Start from the symptom"></div>

## A mechanic's questions

When a car won't start, a good mechanic doesn't take the engine apart first. She asks: does the starter turn? Are the lights on? Is there fuel? Each question rules out half the possibilities, and three or four questions usually find the problem. The questions depend on the symptom — a car that won't start and a car that starts but shudders on hills need different questions.

Quantized models fail in a handful of recognizable ways, and each has its own short list of questions. This chapter is that list: what you see, what usually causes it, the one measurement that tells the causes apart, and what to do.

<div class="rung" data-r="1" data-t="The symptom map"></div>

## Six symptoms

<div class="mapping">
<div class="m-h"><span>You see</span><span></span><span>Suspect first — and the test that decides</span></div>
<div><span class="m-s">Accuracy at or near chance</span><span class="m-a">→</span><span class="m-t">A bug: zero-point sign, dtype, layout, axis. Local per-layer SQNR finds the layer; round trips find the path.</span></div>
<div><span class="m-s">A small but unacceptable drop</span><span class="m-a">→</span><span class="m-t">Accumulated noise and a few sensitive layers. Sensitivity sweep, then selective fallback.</span></div>
<div><span class="m-s">Good in the framework, bad after export</span><span class="m-a">→</span><span class="m-t">Operator semantics or quantization points differ. Compare runtimes tensor by tensor; bisect.</span></div>
<div><span class="m-s">Good on calibration data, bad in production</span><span class="m-a">→</span><span class="m-t">Calibration domain mismatch. Clip rates on production data.</span></div>
<div><span class="m-s">Only some inputs fail</span><span class="m-a">→</span><span class="m-t">Outliers clipped by ranges that never saw them. Per-input clip rate and peak activation.</span></div>
<div><span class="m-s">Quantized, but not faster</span><span class="m-a">→</span><span class="m-t">No fused integer kernel, or not the bound that quantization relieves. Profiler.</span></div>
</div>

Two measurements carry most of the weight. **Local SQNR** quantizes one layer at a time and feeds it the float model's own inputs: a layer that is broken or fragile stands out, independent of everything before it. **Cumulative SQNR** compares the quantized and float networks layer by layer: it shows where the damage enters and how it propagates. A bug shows a cliff in both at the same layer; ordinary noise shows a gentle slope in cumulative SQNR and no cliff in local.

<div class="lab" data-lab="bisect"><noscript>Interactive: bisection debugging — find the layer that breaks the model in log₂ L probes.</noscript></div>

<div class="rung" data-r="2" data-t="Symptom by symptom, with the tools"></div>

## 1 · Accuracy collapses to chance

**Causes, most likely first:** zero-point added instead of subtracted, or applied to the wrong tensor; signed codes read as unsigned (or the reverse); per-channel scales broadcast along the wrong axis or for transposed weights; a scale stored as its reciprocal; activations quantized with weight parameters. Rarely, a genuine per-tensor collapse such as MobileNetV2's dead channels ([Chapter 42](./42_handson_cnn_ptq.md)).

**Decide:** local SQNR finds the layer (a negative or near-zero value among values around 40 dB). Then **round-trip** that layer's weights and its calibration activations separately through quantize → dequantize: whichever path comes back wrong holds the bug.

**Fix:** the bug. Then rerun the whole harness — bugs travel in pairs.

## 2 · A small but unacceptable drop

**Causes:** noise accumulating over many layers; a few sensitive layers (first, last, depthwise, attention projections, layers feeding residual adds); a poor calibrator for one tensor type.

**Decide:** a **sensitivity sweep** — local SQNR (or end-to-end metric) with one layer quantized at a time — ranks the layers. Cumulative SQNR shows whether the drop is spread out or concentrated.

**Fix:** keep the least robust layers at higher precision ([Chapter 14](./14_mixed_precision_search.md)); change their calibrator; then reconstruction ([Chapter 11](./11_reconstruction_ptq.md)) or QAT ([Chapter 44](./44_handson_qat.md)).

## 3 · Works in the framework, breaks after export

**Causes:** the runtime quantizes at different points than the simulation (after a fused activation, around pooling and adds); different rounding (half-even vs half-up) or requantization; an op the runtime doesn't support in integer runs in float with extra conversions; layout differences (NCHW vs NHWC, packed weights); a fused op with different semantics (hard-swish, GELU approximation, LayerNorm epsilon).

**Decide:** compare **tensor by tensor** across runtimes on one input: mark intermediate tensors as graph outputs in ONNX, or use NVIDIA's Polygraphy to run ONNX Runtime and TensorRT side by side. Small (one-code) differences are conventions ([Chapter 43](./43_handson_export_and_deploy.md)); a large difference at one node is the bug. Bisect the graph if needed.

**Fix:** match the simulation to the runtime (quantization points, rounding), or replace the mismatched op.

## 4 · Good on calibration data, bad in production

**Causes:** calibration data unlike deployment data — another camera, lighting, language, prompt template, input normalization — so production activations fall outside the calibrated ranges.

**Decide:** **clip rates**: the share of each layer's activations outside its calibrated range, on calibration data and on production data. Near zero on the former and several percent on the latter is the signature.

**Fix:** recalibrate on a few hundred production samples; widen ranges with a percentile calibrator; use dynamic activation quantization where the hardware allows it ([Chapter 9](./09_dynamic_vs_static.md)).

## 5 · Only some inputs fail

**Causes:** rare large activations — saturated pixels, unusual tokens, very long contexts — clipped by ranges calibrated without them; for LLMs, outlier channels and attention sinks ([Chapter 15](./15_outliers.md)).

**Decide:** split the evaluation set by error and compare **per-input peak activations and clip rates**: the failing inputs exceed the calibrated range; the rest don't.

**Fix:** include such inputs in calibration; per-token dynamic activations; SmoothQuant or rotations for channel outliers; 16-bit activations for the affected tensors.

## 6 · Quantized, but not faster

**Causes:** no fused integer kernel for some op (float islands, [Chapter 43](./43_handson_export_and_deploy.md)); a fallback kernel for the shape, group size or GPU ([Chapters 40](./40_llm_serving_stacks.md)–[41](./41_quantized_kernels.md)); the workload is compute-bound and the format only saves bytes (W4A16 at large batch); CPU without VNNI/dot-product instructions; preprocessing or data loading dominates.

**Decide:** the profiler: kernel or op names and their time share; the runtime's optimized graph or layer report; latency against batch size.

**Fix:** a format with native math at your batch (W8A8, FP8, FP4), a supported shape or group size, or a different runtime.

## The harness in PyTorch

<details class="code-fold" markdown="1">
<summary>Local and cumulative SQNR, round trips, clip rates, histograms, bisection, cross-runtime comparison</summary>

```python
# no-run — works with any model whose quantized copy keeps the float model's module names (Chapter 42's quantize())
import numpy as np, onnx, onnxruntime as ort, torch
targets = lambda m: [(n, x) for n, x in m.named_modules() if isinstance(x, (torch.nn.Conv2d, torch.nn.Linear))]
sqnr = lambda a, b: (10 * torch.log10(a.pow(2).mean() / (a - b).pow(2).mean().clamp_min(1e-30))).item()
cosine = lambda a, b: torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()

@torch.no_grad()
def record(model, x, what="out"):                     # every target layer's input or output on a batch
    rec, hs = {}, []
    for n, m in targets(model):
        hs.append(m.register_forward_hook(lambda m, i, o, n=n: rec.__setitem__(n, (i[0] if what == "in" else o).float().clone())))
    model(x); [h.remove() for h in hs]; return rec

@torch.no_grad()
def cumulative(fp, q, x):                             # quantized network vs float network, layer by layer
    a, b = record(fp, x), record(q, x); return {n: (sqnr(a[n], b[n]), cosine(a[n], b[n])) for n in a}

@torch.no_grad()
def local(fp, q, x):                                  # each quantized layer fed the FLOAT model's input to that layer
    ins, outs = record(fp, x, "in"), record(fp, x); qm = dict(targets(q))
    return {n: sqnr(outs[n], qm[n](ins[n])) for n in ins}

def clip_rates(model, x, ranges):                     # share of each layer's inputs outside its calibrated range
    ins = record(model, x, "in"); return {n: ((v < ranges[n][0]) | (v > ranges[n][1])).float().mean().item() for n, v in ins.items()}

def dump_histograms(model, x, path, bins=512):        # for eyeballing ranges, spikes and tails
    ins = record(model, x, "in")
    np.savez(path, **{n: np.histogram(v.cpu().numpy(), bins)[0] for n, v in ins.items()},
             **{n + ".range": np.array([v.min().item(), v.max().item()]) for n, v in ins.items()})

def bisect(fp, quantize_prefix, n_layers, x, metric, ok):   # quantize_prefix(k): copy with only the first k layers quantized
    lo, hi = 0, n_layers
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(metric(fp, quantize_prefix(mid), x)): lo = mid
        else: hi = mid
    return lo                                         # index of the first layer whose quantization breaks the metric

def onnx_intermediates(path, feed, ops=("Conv", "Gemm", "MatMul", "Add")):   # every op output as a graph output, for comparison
    m = onnx.load(path); names = [n.output[0] for n in m.graph.node if n.op_type in ops]
    for nm in names: m.graph.output.append(onnx.helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, None))
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return dict(zip(names, sess.run(names, feed)))
# Across ONNX Runtime and TensorRT in one command:
#   polygraphy run model.qdq.onnx --onnxrt --trt --int8 --onnx-outputs mark all --trt-outputs mark all --atol 0.05 --rtol 0.05
```

</details>

<div class="rung" data-r="3" data-t="A bug zoo, diagnosed"></div>

## Five failures on the miniature

The code retrains Chapter 42's MobileNetV2 miniature and builds a correct W8A8 version (per-channel weights, min–max activations). Then it introduces, one at a time, two bugs that both send accuracy to chance — a zero-point sign error in the activations of one layer and int8 weight codes read back as uint8 in another — a calibration set from a much dimmer camera, a bright glint in one image in ten, and W4A4 everywhere. For each, it shows the symptom and runs the diagnostic that identifies the cause.

<details class="code-fold" markdown="1">
<summary>The bug zoo and the harness (226 lines)</summary>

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
ops = fold_net()
LAYERS = [i for i, o in enumerate(ops) if o[0] in ("conv3", "conv1", "dw", "head")]
NAMES = ["stem", "dw16", "pw24", "expand", "dw64", "project", "head"]
def conv(op, x, w):
    if op[0] == "conv3": return np.lib.stride_tricks.sliding_window_view(pad1(x), (3, 3), (1, 2)).reshape(*x.shape[:3], -1) @ w.reshape(-1, w.shape[-1]) + op[2]
    if op[0] == "conv1": return x @ w + op[2]
    if op[0] == "dw": xp = pad1(x); H, W_ = x.shape[1:3]; return sum(xp[:, i:i + H, j:j + W_] * w[i, j] for i in range(3) for j in range(3)) + op[2]
    return x.mean((1, 2)) @ w + op[2]
def run(x, cfg=None, record=None):                               # cfg[k] = (act_fn, weight_fn) for layer k, or None = float
    k = 0; skip = None
    for op in ops:
        if op[0] in ("conv3", "conv1", "dw", "head"):
            if record is not None: record.append(x)
            c = cfg[k] if cfg else None; xi = c[0](x) if c else x; w = c[1](op[1]) if c else op[1]
            x = conv(op, xi, w); k += 1
            if record is not None and k == len(LAYERS): record.append(x)
        elif op[0] == "relu6": x = np.clip(x, 0, 6)
        elif op[0] == "pool": N, H, W_, C = x.shape; x = x.reshape(N, H // 2, 2, W_ // 2, 2, C).mean((2, 4))
        elif op[0] == "save": skip = x
        elif op[0] == "add": x = x + skip
    return x
# the correct quantizers, and the classic bugs
def aq(lo, hi, bits=8, zp_sign=1):
    lo, hi = min(lo, 0.0), max(hi, 0.0); s = (hi - lo) / (2 ** bits - 1); z = np.round(-lo / s)
    return lambda x: (np.clip(np.round(x / s) + z, 0, 2 ** bits - 1) - zp_sign * z) * s
def wq(bits=8, as_uint8=False):                                    # per-output-channel symmetric weights
    qm = 2 ** (bits - 1) - 1
    def f(w):
        w2 = w.reshape(-1, w.shape[-1]); s = np.maximum(np.abs(w2).max(0, keepdims=True), 1e-12) / qm
        q = np.clip(np.round(w2 / s), -qm, qm).astype(np.int8)
        if as_uint8: q = q.view(np.uint8)                              # the bug: int8 codes read back as uint8
        return (q.astype(np.float64) * s).reshape(w.shape)
    return f
calib = []; run(Xtr[:256], record=calib); R = [(a.min(), a.max()) for a in calib[:-1]]
good = [(aq(*R[k]), wq()) for k in range(7)]
ref = run(Xte); top1 = lambda z: (z.argmax(1) == yte).mean()
sq = lambda a, b: 10 * np.log10((a ** 2).mean() / max(((a - b) ** 2).mean(), 1e-30))
cos = lambda a, b: float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

# ---- the diagnostic harness
def local(cfg):                                                   # each layer quantized ALONE, fed the float model's inputs
    fl = []; run(Xte[:300], record=fl); out = []
    for k in range(7):
        op = ops[LAYERS[k]]; out.append(sq(conv(op, fl[k], op[1]), conv(op, cfg[k][0](fl[k]), cfg[k][1](op[1]))))
    return out
def cumulative(cfg):                                              # the quantized network vs the float one, layer by layer
    fl, ql = [], []; run(Xte[:300], record=fl); run(Xte[:300], cfg, record=ql)
    return [sq(f, q) for f, q in zip(fl[1:], ql[1:])]
def bisect(cfg, thr=30):                                          # smallest prefix of quantized layers that breaks the logits
    lo, hi, probes = 0, 7, 0
    while hi - lo > 1:
        mid = (lo + hi) // 2; probes += 1
        c = [cfg[k] if k < mid else None for k in range(7)]
        c = [x if x else (lambda v: v, lambda w: w) for x in c]
        if sq(ref, run(Xte, c)) >= thr: lo = mid
        else: hi = mid
    return NAMES[lo], probes
def clip_rate(cfg, X):                                            # share of activations outside the calibrated range, per layer
    rec = []; run(X, record=rec); return [float(np.mean((a < R[k][0] - 1e-6) | (a > R[k][1] + 1e-6))) for k, a in enumerate(rec[:-1])]
fmt = lambda v: " ".join(f"{x:6.1f}" for x in v)
print(f"float top-1 {top1(ref):.1%}; correct W8A8 top-1 {top1(run(Xte, good)):.1%}")
print(f"{'':28s}" + " ".join(f"{n:>6s}" for n in NAMES))
print(f"{'correct W8A8, local SQNR':28s}{fmt(local(good))}")

def roundtrip(k, cfg):                                            # quantize-dequantize this layer's own weights and calibration inputs
    w = ops[LAYERS[k]][1]; return sq(w, cfg[k][1](w)), sq(calib[k], cfg[k][0](calib[k]))

# ---- symptom 1: accuracy at chance -> a bug, not quantization noise. Two different bugs, the same symptom
bug_a = list(good); bug_a[3] = (aq(*R[3], zp_sign=-1), wq())           # zero-point added instead of subtracted
bug_w = list(good); bug_w[2] = (aq(*R[2]), wq(as_uint8=True))          # int8 weight codes read as uint8
for name, cfg, k in (("zero-point sign bug in 'expand'", bug_a, 3), ("int8 weights read as uint8 in 'pw24'", bug_w, 2)):
    print(f"\n1. {name}: top-1 {top1(run(Xte, cfg)):.1%}")
    print(f"{'   local SQNR':28s}{fmt(local(cfg))}")
    print(f"{'   cumulative SQNR':28s}{fmt(cumulative(cfg))}")
    b = bisect(cfg); ws, as_ = roundtrip(b[0] and NAMES.index(b[0]), cfg)
    print(f"   bisection: first bad layer '{b[0]}' in {b[1]} probes; its round trips: weights {ws:.1f} dB, activations {as_:.1f} dB")

# ---- symptom 2: fine on the calibration set, bad in production -> calibration domain mismatch
dim = 0.3                                                          # calibration images came from a much dimmer camera
cd = []; run(Xtr[:256] * dim, record=cd); Rd = [(a.min(), a.max()) for a in cd[:-1]]
cal_dim = [(aq(*Rd[k]), wq()) for k in range(7)]
agree = lambda X, cfg: np.mean(run(X, cfg).argmax(1) == run(X).argmax(1))
print(f"\n2. calibrated on dim images, deployed on normal ones: agreement with float on production images {agree(Xte, cal_dim):.1%} (top-1 {top1(run(Xte, cal_dim)):.1%})")
cr = lambda X, RR: [float(np.mean((a < RR[k][0] - 1e-6) | (a > RR[k][1] + 1e-6))) * 100 for k, a in enumerate((lambda r: (run(X, record=r), r)[1])([])[:-1])]
print(f"{'   clip rate, dim images %':28s}{fmt(cr(Xte * dim, Rd))}")
print(f"{'   clip rate, production %':28s}{fmt(cr(Xte, Rd))}")
print(f"   recalibrated on 256 production images: agreement {agree(Xte, good):.1%}, top-1 {top1(run(Xte, good)):.1%}")

# ---- symptom 3: only some inputs break -> outliers clipped by a range that never saw them
Xo = Xte.copy(); hot = np.arange(0, 1000, 10); rest = np.setdiff1d(np.arange(1000), hot); Xo[hot, 2:5, 2:5, 0] += 12   # a saturated glint
zf, zq = run(Xo), run(Xo, good); wrong = zf.argmax(1) != zq.argmax(1)
print(f"\n3. a bright glint in 10% of images: quantized disagrees with float on {wrong[hot].mean():.0%} of glint images, {wrong[rest].mean():.1%} of the rest")
print(f"   input peak on glint images {Xo[hot].max((1, 2, 3)).mean():.1f} vs calibrated input max {R[0][1]:.1f}; input clip rate {np.mean(Xo[hot] > R[0][1]):.2%} vs {np.mean(Xo[rest] > R[0][1]):.3%}")
# ---- symptom 4: a small but unacceptable drop -> sensitivity sweep, then fall back the worst layers
w4 = [(aq(*R[k], bits=4), wq(bits=4)) for k in range(7)]
print(f"\n4. W4A4 everywhere: top-1 {top1(run(Xte, w4)):.1%}")
sens = local(w4); print(f"{'   local SQNR at W4A4':28s}{fmt(sens)}")
order = np.argsort(sens)
for n in (1, 2, 3):
    mix = [good[k] if k in order[:n] else w4[k] for k in range(7)]
    print(f"   keep the {n} least robust layer(s) at W8A8 ({', '.join(NAMES[k] for k in order[:n])}): top-1 {top1(run(Xte, mix)):.1%}")
```

```text
trained 6 epochs: float test top-1 94.0%
float top-1 94.0%; correct W8A8 top-1 93.8%
                              stem   dw16   pw24 expand   dw64 project   head
correct W8A8, local SQNR      40.8   40.4   40.5   35.5   42.1   39.6   50.4

1. zero-point sign bug in 'expand': top-1 12.0%
   local SQNR                 40.8   40.4   40.5  -23.7   42.1   39.6   50.4
   cumulative SQNR            41.7   37.6   36.3  -10.5   -7.2   -8.2  -11.3
   bisection: first bad layer 'expand' in 3 probes; its round trips: weights 45.6 dB, activations -25.7 dB

1. int8 weights read as uint8 in 'pw24': top-1 12.1%
   local SQNR                 40.8   40.4  -16.6   35.5   42.1   39.6   50.4
   cumulative SQNR            41.7   37.6  -18.4   -9.1   -6.3  -12.8  -14.0
   bisection: first bad layer 'pw24' in 3 probes; its round trips: weights -10.0 dB, activations 43.7 dB

2. calibrated on dim images, deployed on normal ones: agreement with float on production images 90.4% (top-1 88.5%)
   clip rate, dim images %     0.0    0.0    0.0    0.0    0.0    0.0    0.0
   clip rate, production %    21.1    4.8    1.8    3.4    0.5    0.2    2.1
   recalibrated on 256 production images: agreement 99.6%, top-1 93.8%

3. a bright glint in 10% of images: quantized disagrees with float on 20% of glint images, 0.4% of the rest
   input peak on glint images 12.9 vs calibrated input max 3.1; input clip rate 3.52% vs 0.001%

4. W4A4 everywhere: top-1 86.6%
   local SQNR at W4A4         15.9   15.5   15.3   11.0   17.4   15.0   26.7
   keep the 1 least robust layer(s) at W8A8 (expand): top-1 88.5%
   keep the 2 least robust layer(s) at W8A8 (expand, project): top-1 90.2%
   keep the 3 least robust layer(s) at W8A8 (expand, project, pw24): top-1 92.8%
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Correct W8A8 scores 93.8% against 94.0% float, with local SQNR between 35.5 and 50.4 dB. Both bugs score chance (12.0% and 12.1% for eight classes); local SQNR is −23.7 dB at the layer with the zero-point bug and −16.6 dB at the one with the dtype bug, normal everywhere else; bisection finds each in 3 probes; and the round trips split them — activations −25.7 dB with weights 45.6 dB for the first, weights −10.0 dB with activations 43.7 dB for the second. Dim-camera calibration leaves 21.1% of production inputs clipped and agreement with float at 90.4%; recalibrating on production images restores 99.6%. Glint images disagree with float 20% of the time against 0.4% for the rest, their input peak at 12.9 against a calibrated maximum of 3.1. W4A4 everywhere scores 86.6%; keeping the one, two and three layers with the lowest local SQNR at W8A8 gives 88.5%, 90.2% and 92.8%.</div>

## What the zoo teaches

**Chance accuracy is never noise.** Quantization noise at 8 bits sits 35–50 dB below the signal; a bug puts it at or above the signal. When local SQNR goes negative at one layer and stays around 40 dB everywhere else, stop tuning calibrators and read that layer's code.

**Two measurements locate a bug.** Local SQNR says *where*; the round trips say *which path* — weights or activations. Together they cut the search to a few lines of code.

**Clip rates are the domain-mismatch detector.** Calibration-time checks were clean (0% clipping); production inputs clipped at 21% at the first layer and a few percent deeper in. No accuracy metric on calibration-like data would have shown it.

**Per-input statistics catch the rare failures.** The glint images were 10% of the set and drove almost all the disagreements; their peak input was four times the calibrated maximum. Averages over the whole set hide exactly these inputs.

**The sensitivity sweep spends precision well.** Three layers back at 8 bits recovered 6.2 of W4A4's 7.4 lost points — the local SQNR ranking picked them without any search over combinations ([Chapter 14](./14_mixed_precision_search.md)).

<div class="rung" data-r="4" data-t="The first fifteen minutes"></div>

## A routine for any broken quantized model

<div class="flow v">
<div class="fn c1"><span class="k">1</span><b>Compare predictions, not scores</b>Agreement with the float model on the same inputs, and per-class or per-bucket breakdowns.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">2</span><b>Local and cumulative SQNR</b>A cliff means a bug or a broken layer; a slope means accumulated noise.</div>
<div class="fa">→</div>
<div class="fn c3"><span class="k">3</span><b>Round trips at the worst layer</b>Weights and activations separately; check dtypes, axes, zero-points, scale shapes.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">4</span><b>Clip rates on deployment data</b>Calibration-time vs deployment-time, per layer and per input.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">5</span><b>Across runtimes</b>The same input through the simulation and the deployed engine, tensor by tensor.</div>
<div class="fa">→</div>
<div class="fn c6"><span class="k">6</span><b>The profiler</b>Only once it is correct: which kernels ran, and where the time went.</div>
</div>

<div class="callout pitfall"><span class="ct">Debugging pitfalls</span><ul><li><b>Tuning before verifying</b>: no calibrator fixes a sign bug.</li><li><b>Comparing against labels only</b>: compare against the float model's predictions; label accuracy mixes in the model's own errors.</li><li><b>One batch, one seed</b>: rare-input failures and small effects need the full set and paired comparisons.</li><li><b>Changing two things at once</b>: the bug zoo works because each run changes exactly one thing.</li></ul></div>

<div class="rung" data-r="5" data-t="Where debugging tools are going"></div>

## Tools that do this for you

Vendor tools increasingly ship parts of this harness: AIMET's quantization analyzer (per-layer sensitivity, histograms), NNCF's accuracy-control loop (sensitivity-ranked fallback), TensorRT's Polygraphy (cross-runtime comparison), and model explorers that colour each node of a graph by its numerical error. LLM toolkits report per-layer KL or SQNR during calibration.

<div class="callout frontier"><span class="ct">Open question</span>Could a quantization toolkit diagnose itself — detect a cliff in local SQNR, run the round trips, classify the failure as bug, sensitivity, domain mismatch or outlier, and propose the fix — before a person ever sees a wrong prediction?</div>

<div class="rung-end"></div>

## Key Takeaways

- Debug from the symptom: chance accuracy means a bug; a small drop means sensitivity; post-export breakage means semantics; production-only failures mean calibration domain; partial failures mean outliers; no speed-up means kernels.
- Local SQNR (one layer, float inputs) finds broken layers; cumulative SQNR shows propagation; round trips split weights from activations.
- Clip rates on deployment data expose calibration mismatch that calibration-time checks cannot.
- A sensitivity sweep plus selective fallback recovers most low-bit losses with few high-precision layers.
- Compare against the float model's predictions, change one thing at a time, and profile only once outputs are right.

## Check yourself

<details class="check"><summary>A W8A8 model scores 11% on a 10-class task. What do you check first?</summary><p>That it is a bug, not noise: run local per-layer SQNR to find the layer whose SQNR is negative, then round-trip that layer's weights and activations to see which path is wrong — zero-point sign, signedness, axis or scale.</p></details>

<details class="check"><summary>Local SQNR is 40 dB everywhere, but cumulative SQNR falls steadily to 15 dB at the output. Bug or noise?</summary><p>Noise accumulating across layers — no single layer is broken. Use a sensitivity sweep and selective fallback, better calibration, or reconstruction, not bug hunting.</p></details>

<details class="check"><summary>Calibration-time clip rates are zero, production clip rates are 20% at the input. What happened and what do you do?</summary><p>Production inputs come from a different distribution than the calibration set. Recalibrate on a few hundred production samples, or use percentile ranges or dynamic activation quantization.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | The PTQ debugging flow: per-layer analysis and fallback |
| Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation | Wu et al., 2020 | [arXiv:2004.09602](https://arxiv.org/abs/2004.09602) | Sensitivity analysis and partial quantization |
| Polygraphy | NVIDIA | [github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy) | Comparing runtimes layer by layer |
| AIMET quantization analyzer | Qualcomm | [github.com/quic/aimet](https://github.com/quic/aimet) | Per-layer sensitivity and histogram tools |
| NNCF accuracy control | Intel / OpenVINO | [github.com/openvinotoolkit/nncf](https://github.com/openvinotoolkit/nncf) | Sensitivity-ranked fallback |
