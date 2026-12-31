---
title: "Chapter 42 — Hands-On: Quantizing a CNN End to End"
description: "INT8 post-training quantization of a CNN from scratch, twice: on torchvision's ResNet-18 and MobileNetV2 with ImageNet data on your machine, and on a MobileNetV2 in miniature that trains in 20 seconds on a CPU and prints every number this chapter quotes. Min–max, percentile, MSE and entropy calibrators implemented directly; BatchNorm folding; per-tensor vs per-channel weights; top-1 and per-layer SQNR; a sensitivity sweep; the entropy calibrator's failure on ReLU6 outputs; and MobileNetV2's collapse under per-tensor weights, reproduced from its real cause and rescued by per-channel scales."
related:
  - { id: mo-ptq, why: "Classic PTQ: equalization, bias correction and AdaRound for when this chapter's recipe isn't enough." }
  - { id: mo-calib, why: "Calibration estimators from the optimization-workflow side." }
  - { id: vision, why: "The vision models being quantized." }
  - { id: pytorch, why: "Hooks, modules and the PyTorch mechanics used in Track A." }
---

[← Back to Table of Contents](./README.md)

# Chapter 42 — Hands-On: Quantizing a CNN End to End

> *"The quantized model agreed with the float one on 94% of the test set. The per-layer SQNR said which 6 dB it gave away to get there."*

<div class="rung" data-r="0" data-t="A recipe you can follow with your hands"></div>

## Doing it once, by hand

You have read about rulers with too few marks, about choosing where the marks go, and about giving every column of numbers its own ruler. Now you do it — on a real network, with your own hands, and you check every step against a number.

There are two ways to follow along. On your own computer you can quantize two famous image networks, ResNet-18 and MobileNetV2, on real photographs. And right here, in a box you can run anywhere in half a minute, a tiny MobileNetV2 learns to recognize eight shapes — and then goes through exactly the same steps. The tiny one shows every number in this chapter, so you can check that what you see is what should happen.

<div class="rung" data-r="1" data-t="The pipeline and the two tracks"></div>

## Seven steps, two tracks

<div class="flow">
<div class="fn c1"><span class="k">1</span><b>Float baseline</b>Top-1 on a held-out set: the number to defend.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">2</span><b>Fold BatchNorm</b>Into the conv before it; check the logits did not move.</div>
<div class="fa">→</div>
<div class="fn c3"><span class="k">3</span><b>Collect activations</b>At the input of every conv and linear layer, on calibration data.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">4</span><b>Calibrate</b>Min–max, percentile, MSE, entropy: one range per tensor.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">5</span><b>Quantize weights</b>Symmetric INT8, per tensor or per output channel.</div>
<div class="fa">→</div>
<div class="fn c6"><span class="k">6</span><b>Measure</b>Top-1, logit SQNR, and SQNR layer by layer.</div>
<div class="fa">→</div>
<div class="fn c1"><span class="k">7</span><b>Escalate</b>Only if needed: the ladder of <a href="./18_cnn_ptq_practice.html">Chapter 18</a>.</div>
</div>

<div class="compare">
<div><h4>Track A · your machine</h4><ul><li>torchvision ResNet-18 and MobileNetV2, ImageNet weights</li><li>512 calibration and 5,000 test images from ImageNet validation (or Imagenette)</li><li>A GPU makes it minutes; a CPU makes it an hour</li><li>Calibrators and fake quantization written by hand with forward hooks — no quantization library</li></ul></div>
<div><h4>Track B · runs anywhere</h4><ul><li>A MobileNetV2 in miniature: stem, depthwise-separable block, inverted residual with a linear bottleneck, ReLU6</li><li>Trained from scratch in NumPy on eight synthetic shapes, 16 × 16 pixels</li><li>About 30 seconds on one CPU core, deterministic</li><li>Prints every number quoted in this chapter</li></ul></div>
</div>

<div class="lab" data-lab="dwconv"><noscript>Interactive: depthwise per-channel ranges spanning 100× and channels that quantize to zero.</noscript></div>

<div class="rung" data-r="2" data-t="Track A: ResNet-18 and MobileNetV2 in PyTorch"></div>

## Step by step on torchvision models

Everything below uses plain PyTorch: no `torch.ao`, no TorchAO, no vendor toolkit. That is deliberate — every quantization decision is visible in a dozen lines. ([Chapter 43](./43_handson_export_and_deploy.md) then does the same with the real toolchains and proves the integer kernels run.)

**Fold BatchNorm.** Each Conv → BN pair becomes one conv with a bias; the BN is turned into an identity so the module tree is unchanged ([Chapter 5](./05_graph_representation.md)).

**Collect activations.** A forward pre-hook on every `Conv2d` and `Linear` records a random sample of its input on four calibration batches, plus each batch's exact minimum and maximum, so min–max sees the true extremes and the histogram calibrators see the bulk.

**Calibrate, quantize, measure.** The calibrators are the four of [Chapter 6](./06_calibration.md), written for NumPy arrays (the same functions run in Track B). Weights get symmetric INT8 with one scale per tensor or per output channel; activations get asymmetric UINT8 through a pre-hook that fake-quantizes each layer's input.

<details class="code-fold" markdown="1">
<summary>Track A: the complete script</summary>

```python
# no-run — needs PyTorch, torchvision, ImageNet validation images (or Imagenette) and ideally a GPU
import copy, numpy as np, torch, torchvision as tv
from torchvision import transforms as T
torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
tfm = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
val = tv.datasets.ImageFolder("imagenet/val", tfm); idx = torch.randperm(len(val))
calib, test = torch.utils.data.Subset(val, idx[:512]), torch.utils.data.Subset(val, idx[512:5512])
loader = lambda ds: torch.utils.data.DataLoader(ds, batch_size=128, num_workers=8)
layers = lambda model: [(n, m) for n, m in model.named_modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]

def fold_bn(model):                                   # Conv -> BN pairs are adjacent in named_modules() for these models
    model = copy.deepcopy(model).eval(); mods = list(model.modules())
    for c, bn in zip(mods, mods[1:]):
        if isinstance(c, torch.nn.Conv2d) and isinstance(bn, torch.nn.BatchNorm2d):
            a = bn.weight / torch.sqrt(bn.running_var + bn.eps); b = c.bias if c.bias is not None else torch.zeros_like(a)
            c.weight.data *= a.view(-1, 1, 1, 1); c.bias = torch.nn.Parameter((b - bn.running_mean) * a + bn.bias)
            bn.running_mean.zero_(); bn.running_var.fill_(1 - bn.eps); bn.weight.data.fill_(1); bn.bias.data.zero_()
    return model

@torch.no_grad()
def collect(model, batches=4):                        # a sample of every layer input, plus the exact min and max
    st = {n: [] for n, _ in layers(model)}
    def hook(n):
        def f(m, inp):
            x = inp[0].flatten(); st[n].append(torch.cat([x[torch.randint(0, x.numel(), (100_000,), device=x.device)], x.min()[None], x.max()[None]]).cpu().numpy())
        return f
    hs = [m.register_forward_pre_hook(hook(n)) for n, m in layers(model)]
    for k, (x, _) in zip(range(batches), loader(calib)): model(x.to(dev))
    for h in hs: h.remove()
    return {n: np.concatenate(v) for n, v in st.items()}

def fq(x, lo, hi, bits=8):                            # asymmetric fake quantization of an activation
    lo, hi = min(lo, 0.0), max(hi, 0.0); s = (hi - lo) / (2 ** bits - 1); z = round(-lo / s)
    return (torch.clamp(torch.round(x / s) + z, 0, 2 ** bits - 1) - z) * s

def quantize(model, ranges, gran):                    # symmetric INT8 weights; inputs fake-quantized by a pre-hook
    q = copy.deepcopy(model)
    for n, m in layers(q):
        w = m.weight.data; a = w.flatten(1).abs().amax(1).view(-1, *[1] * (w.dim() - 1)) if gran == "channel" else w.abs().max()
        s = a.clamp_min(1e-12) / 127; m.weight.data = torch.clamp(torch.round(w / s), -127, 127) * s
        m.register_forward_pre_hook(lambda m, inp, r=ranges[n]: (fq(inp[0], *r),))
    return q

@torch.no_grad()
def top1(model):
    hit = n = 0
    for x, y in loader(test): hit += (model(x.to(dev)).argmax(1).cpu() == y).sum().item(); n += len(y)
    return hit / n

@torch.no_grad()
def layer_sqnr(fp, q, x):                             # SQNR of every layer's output, float vs quantized model
    rec = {"fp": {}, "q": {}}
    hs = [m.register_forward_hook(lambda m, i, o, n=n, t=t: rec[t].__setitem__(n, o.float())) for t, net in (("fp", fp), ("q", q)) for n, m in layers(net)]
    fp(x); q(x); [h.remove() for h in hs]
    return {n: 10 * torch.log10(rec["fp"][n].pow(2).mean() / (rec["fp"][n] - rec["q"][n]).pow(2).mean()).item() for n in rec["fp"]}

# c_minmax, c_pct, c_mse, c_kl: paste the four calibrator functions from Track B below
CAL = {"min-max": c_minmax, "percentile 99.99": c_pct, "MSE": c_mse, "KL, zeros dropped": lambda a: c_kl(a, drop_zeros=True)}
for name, ctor in (("resnet18", tv.models.resnet18), ("mobilenet_v2", tv.models.mobilenet_v2)):
    fp = fold_bn(ctor(weights="DEFAULT")).to(dev); st = collect(fp)
    print(f"{name}: FP32 top-1 {top1(fp):.2%}")
    for cname, cal in CAL.items():
        ranges = {n: tuple(map(float, cal(v))) for n, v in st.items()}
        for gran in ("tensor", "channel"):
            print(f"  W8 per-{gran:7s} A8 {cname:18s} top-1 {top1(quantize(fp, ranges, gran)):.2%}")
    x = next(iter(loader(test)))[0].to(dev)
    worst = sorted(layer_sqnr(fp, quantize(fp, {n: c_minmax(v) for n, v in st.items()}, "tensor"), x).items(), key=lambda kv: kv[1])[:5]
    print("  lowest per-layer SQNR, per-tensor weights:", [(n, round(v, 1)) for n, v in worst])
```

</details>

<div class="callout practice"><span class="ct">Checkpoints for Track A</span><ul><li><b>After folding</b>, top-1 must equal the unfolded model's to the last image. If it moved, the fold is wrong — stop.</li><li><b>ResNet-18</b> with per-channel weights and any sensible calibrator should land within a few tenths of a point of FP32; per-tensor weights cost a little more.</li><li><b>MobileNetV2</b> with per-tensor weights should collapse towards chance — Krishnamoorthi (2018) reported about 0.1% top-1 under per-layer INT8 — and recover to within one to two points of FP32 with per-channel weights ([Chapter 18](./18_cnn_ptq_practice.md)).</li><li><b>The lowest per-layer SQNR</b> under per-tensor weights should be MobileNetV2's depthwise convolutions: the layers whose folded filters span the widest ranges ([Chapter 17](./17_cnn_quantization_anatomy.md)).</li></ul></div>

<details class="walk" id="walk-minmax" data-walk="calib/minmax"><summary>Min–max, per tensor: a conv weight from float32 to int8</summary></details>

<details class="walk" id="walk-intconv" data-walk="calib/intconv"><summary>PTQ end to end: one convolution executed with integers only</summary></details>

<div class="rung" data-r="3" data-t="Track B: every number, computed"></div>

## The miniature, end to end

The code trains a MobileNetV2 in miniature — a 3 × 3 stem, a depthwise-separable block, and an inverted residual (expand 24 → 64, depthwise, linear projection back to 24, skip connection), all with ReLU6 — on eight procedurally drawn shapes under heavy noise. It then follows the seven steps exactly: fold, record, calibrate with four estimators, quantize per tensor and per channel, measure top-1 and logit SQNR, and sweep sensitivity one layer at a time. Finally it reproduces MobileNetV2's failure from its real cause.

<details class="code-fold" markdown="1">
<summary>Track B: train, fold, calibrate, quantize, measure (198 lines)</summary>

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
def run(ops, x, ranges=None, gran=None, only=None, record=None):
    k = 0; skip = None
    for op in ops:
        if op[0] in ("conv3", "conv1", "dw", "head"):
            on = only is None or only == k
            if record is not None: record.append(x)
            if ranges is not None and on: x = fq(x, *ranges[k])
            w = wquant(op[1], gran) if gran and on else op[1]
            if op[0] == "conv3": x = Conv.cols(type("c", (), {"k": 3})(), x) @ w.reshape(-1, w.shape[-1]) + op[2]
            elif op[0] == "conv1": x = x @ w + op[2]
            elif op[0] == "dw": xp = pad1(x); H, W_ = x.shape[1:3]; x = sum(xp[:, i:i + H, j:j + W_] * w[i, j] for i in range(3) for j in range(3)) + op[2]
            else: x = x.mean((1, 2)) @ w + op[2]
            k += 1
        elif op[0] == "relu6": x = np.clip(x, 0, 6)
        elif op[0] == "pool": N, H, W_, C = x.shape; x = x.reshape(N, H // 2, 2, W_ // 2, 2, C).mean((2, 4))
        elif op[0] == "save": skip = x
        elif op[0] == "add": x = x + skip
    return x
ops = fold_net(); ref = run(ops, Xte); top1 = lambda z: (z.argmax(1) == yte).mean()
sq = lambda z: 10 * np.log10((ref ** 2).mean() / ((ref - z) ** 2).mean())
print(f"BN folded: float top-1 {top1(ref):.1%} (unchanged: {np.allclose(ref, forward(Xte), atol=1e-3)}), {sum(o[0] in ('conv3', 'conv1', 'dw', 'head') for o in ops)} quantizable layers")

# ---- calibrators, from Chapter 6, on 256 training images
acts = []; run(ops, Xtr[:256], record=acts)
def c_minmax(a): return a.min(), a.max()
def c_pct(a, p=99.99): return np.percentile(a, 100 - p), np.percentile(a, p)
def c_mse(a):
    lo, hi = a.min(), a.max(); sub = a.ravel()[::7]
    return min(((lo * f, hi * f) for f in np.linspace(0.2, 1, 41)), key=lambda r: ((sub - fq(sub, *r)) ** 2).mean())
def c_kl(a, bins=2048, drop_zeros=False):                         # the textbook entropy (KL) calibration on |x|
    v = np.abs(a.ravel()); v = v[v > 0] if drop_zeros else v
    hist, edges = np.histogram(v, bins, (0, v.max())); nq = 256 if a.min() >= 0 else 128; best = (np.inf, bins)
    for i in range(nq, bins + 1, 8):
        P = hist[:i].astype(float); P[-1] += hist[i:].sum(); Q = np.zeros(i)
        for c in np.array_split(np.arange(i), nq):
            nz = hist[c] > 0; Q[c[nz]] = hist[c].sum() / max(nz.sum(), 1)
        P /= P.sum(); Q /= Q.sum(); m = P > 0
        kl = np.sum(P[m] * np.log(P[m] / np.maximum(Q[m], 1e-12)))
        if kl < best[0]: best = (kl, i)
    T = edges[best[1]]; return (0.0, T) if a.min() >= 0 else (-T, T)
cal = {n: [f(a) for a in acts] for n, f in (("min-max", c_minmax), ("percentile 99.99", c_pct), ("MSE", c_mse), ("entropy (KL)", c_kl),
                                            ("KL, zeros dropped", lambda a: c_kl(a, drop_zeros=True)))}
print("ReLU6 output of the first depthwise layer, calibrated range:", {n: round(float(r[2][1]), 2) for n, r in cal.items()}, "| exact zeros:", f"{np.mean(acts[2] == 0):.0%}")
print(f"{'weights':12s} {'activations':18s} {'top-1':>7s} {'logit SQNR':>11s}")
for gran in ("tensor", "channel"):
    for name, r in cal.items():
        z = run(ops, Xte, r, gran); print(f"{'per-' + gran:12s} {name:18s} {top1(z):7.1%} {sq(z):9.1f} dB")

# ---- sensitivity sweep: quantize one layer at a time (per-channel W8, min-max A8)
names = ["stem 3x3", "dw 3x3 (16)", "pw 16->24", "expand 24->64", "dw 3x3 (64)", "project 64->24", "head"]
print("one layer at a time:", ", ".join(f"{n} {sq(run(ops, Xte, cal['min-max'], 'channel', only=k)):.1f}" for k, n in enumerate(names)), "dB")

# ---- MobileNetV2's failure: switched-off channels. Long ImageNet runs leave depthwise channels whose input is
# always zero; BatchNorm then sees zero variance and folding multiplies those filters by gamma/sqrt(eps).
blk = net[9].body; h = Xtr[:2000]
for l in net[:9]: h = l.forward(h, False)
for l in blk[:6]: h = l.forward(h, False)
dead = np.argsort(h.std((0, 1, 2)) * np.linalg.norm(blk[6].p["w"], axis=1))[:3]   # the three channels that matter least
blk[1].p["g"][dead] = 0; blk[1].p["b"][dead] = -1.0               # switch them off: their ReLU6 output is now zero
h = Xtr[:2000]
for l in net[:9]: h = l.forward(h, False)
for l in blk[:4]: h = l.forward(h, False)                         # re-estimate the depthwise BatchNorm on real data
blk[4].rm, blk[4].rv = h.mean((0, 1, 2)), h.var((0, 1, 2))
ops = fold_net(); ref = run(ops, Xte); w = ops[9][1]; r = np.abs(w).reshape(9, -1).max(0)
print(f"3 switched-off channels: float top-1 {top1(ref):.1%}; folded depthwise ranges now span {r.max() / np.sort(r)[3]:.0f}x (dead {r[dead].min():.0f}+, live median {np.median(r):.2f})")
for gran in ("tensor", "channel"):
    z = run(ops, Xte, cal["min-max"], gran); print(f"  per-{gran} W8, min-max A8: top-1 {top1(z):.1%}, logit SQNR {sq(z):.1f} dB")
```

```text
trained 6 epochs: float test top-1 94.0%
BN folded: float top-1 94.0% (unchanged: True), 7 quantizable layers
ReLU6 output of the first depthwise layer, calibrated range: {'min-max': 6.0, 'percentile 99.99': 6.0, 'MSE': 6.0, 'entropy (KL)': 1.5, 'KL, zeros dropped': 6.0} | exact zeros: 51%
weights      activations          top-1  logit SQNR
per-tensor   min-max              93.9%      31.2 dB
per-tensor   percentile 99.99     94.0%      31.2 dB
per-tensor   MSE                  93.9%      31.2 dB
per-tensor   entropy (KL)         77.1%       3.3 dB
per-tensor   KL, zeros dropped    94.0%      31.0 dB
per-channel  min-max              93.8%      37.8 dB
per-channel  percentile 99.99     94.1%      37.4 dB
per-channel  MSE                  93.9%      37.6 dB
per-channel  entropy (KL)         76.5%       3.3 dB
per-channel  KL, zeros dropped    94.0%      37.6 dB
one layer at a time: stem 3x3 44.4, dw 3x3 (16) 40.9, pw 16->24 48.4, expand 24->64 43.8, dw 3x3 (64) 50.4, project 64->24 47.9, head 50.4 dB
3 switched-off channels: float top-1 93.9%; folded depthwise ranges now span 471x (dead 129+, live median 0.82)
  per-tensor W8, min-max A8: top-1 27.5%, logit SQNR -0.3 dB
  per-channel W8, min-max A8: top-1 94.1%, logit SQNR 37.8 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Float top-1 94.0%, unchanged by folding. With min–max, percentile or MSE activations, INT8 top-1 stays within 0.2 points of float either way — but logit SQNR says per-channel weights are 6.6 dB better (37.8 vs 31.2 dB). Textbook entropy calibration clips ReLU6 outputs to 1.5 and drops top-1 to 77%; dropping exact zeros from its histogram restores the range to 6.0 and top-1 to 94.0%. The most sensitive layer is the first depthwise conv (40.9 dB alone). With three switched-off channels, the folded depthwise ranges span 471×: per-tensor INT8 weights collapse to 27.5% while the float model still scores 93.9% and per-channel weights 94.1%.</div>

## Reading the results

**Top-1 hides, SQNR tells.** On a healthy network, INT8 PTQ often costs nothing measurable in top-1 — the decision margin absorbs the noise. Per-layer and logit SQNR measure the noise directly: the 6.6 dB gap between per-tensor and per-channel weights is real headroom you would want before going to fewer bits or a harder test set.

**The entropy calibrator's failure is structural.** About half the values of a ReLU6 output are exactly zero, and they all land in the histogram's first bin. When the entropy algorithm merges i candidate bins into n<sub>q</sub> quantized bins, the first merged bin spreads that spike evenly over its i/n<sub>q</sub> members, so the divergence gains roughly

$$p_0 \ln \frac{i}{n_q}$$

from the spike alone — about 0.5 × ln 8 ≈ 1.0 nat for the full range against 0.5 × ln 2 ≈ 0.35 at i = 2n<sub>q</sub>. The algorithm is pushed toward the smallest thresholds whatever the rest of the distribution says. Excluding exact zeros from the histogram (the quantizer represents zero exactly anyway) removes the bias; so does calibrating ReLU6 outputs with their known range.

**MobileNetV2's collapse has one cause.** A depthwise channel whose input is always zero has zero output variance, so its BatchNorm multiplier γ/√(σ² + ε) becomes γ/√ε ≈ 316γ. The folded filter is huge but multiplies only zeros, so the float model doesn't care — and a per-tensor INT8 scale, set by that filter, leaves every live filter one or two codes wide. Training on ImageNet produces such channels; the 20-second training run here does not, so the code switches off the three expansion channels that matter least, re-estimates BatchNorm as training would, and shows the same failure and the same rescue. Cross-layer equalization ([Chapter 10](./10_data_free_quantization.md)) or simply zeroing dead filters before quantization also fixes it.

<div class="rung" data-r="4" data-t="Turning the numbers into decisions"></div>

## What to do with each result

| You see | It means | Do this |
|---|---|---|
| Folded model's top-1 differs from the original | Folding bug (axis, eps, bias) | Fix before anything else |
| Top-1 at chance after quantization | Scale/zero-point or dtype bug, or a dead-channel per-tensor collapse | Check one layer's dequantized weights; switch to per-channel ([Chapter 47](./47_debugging_playbook.md)) |
| Per-channel ≫ per-tensor in SQNR | Folded weight ranges vary across channels | Per-channel weights (every toolchain supports them — [Chapter 39](./39_deployment_toolchains.md)) |
| One calibrator much worse than the others | Its assumptions break on this tensor (zero spike, saturation spike, heavy tail) | Inspect that tensor's histogram and chosen range |
| One layer's SQNR far below the rest | A sensitive layer | Keep it in 16-bit, or reconstruct it (AdaRound, [Chapter 11](./11_reconstruction_ptq.md)) |
| Everything ~1 point short | Accumulated noise across layers | Climb the ladder: CLE + bias correction, AdaRound, then QAT ([Chapters 18](./18_cnn_ptq_practice.md)–[19](./19_cnn_qat_practice.md)) |

<div class="callout pitfall"><span class="ct">Hands-on pitfalls</span><ul><li><b>Calibrating in training mode</b>: BatchNorm uses batch statistics and the ranges are wrong. <code>model.eval()</code> first.</li><li><b>Calibration images from the test set</b>: optimistic numbers. Keep them disjoint, as both tracks do.</li><li><b>Sampled minima and maxima</b>: a random sample misses the extremes; record exact min and max separately (Track A does).</li><li><b>Quantizing the network input with the wrong range</b>: normalized images are signed; an unsigned range from zero clips half of them.</li></ul></div>

<div class="rung" data-r="5" data-t="Where hands-on PTQ is going"></div>

## From scripts to compilers

The steps in this chapter are what every toolchain automates: PT2E Quantizers and ModelOpt insert the observers, choose the calibrators and place the Q/DQ nodes ([Chapters 38](./38_pytorch_quantization.md)–[39](./39_deployment_toolchains.md)). Doing it by hand once is how you learn to read what they produce — and how you debug them when a model collapses.

<div class="callout frontier"><span class="ct">Open question</span>Calibrators are still chosen by rule of thumb per tensor type. A calibrator that picks itself — from the tensor's histogram shape, its consumer's sensitivity and the target's grid — would remove the most common source of silent PTQ damage.</div>

<div class="rung-end"></div>

## Key Takeaways

- Fold BatchNorm first and verify the logits did not move.
- Collect activations at every quantized layer's input; record exact extremes alongside samples.
- INT8 PTQ can leave top-1 unchanged while costing 6 dB of SQNR — measure SQNR, layer by layer.
- Entropy calibration is biased by the spike of exact zeros in ReLU outputs; drop zeros from its histogram.
- MobileNetV2's per-tensor collapse comes from switched-off depthwise channels whose folded filters are huge; per-channel weights or equalization rescue it.

## Check yourself

<details class="check"><summary>Why can per-tensor and per-channel INT8 give the same top-1 but different logit SQNR?</summary><p>Top-1 only changes when noise moves a logit past the runner-up; with a comfortable margin both variants classify the same images. SQNR measures the noise itself, which per-channel scales reduce by giving small-range filters finer steps.</p></details>

<details class="check"><summary>A depthwise channel's input is always zero. What does BatchNorm folding do to its filter, and why doesn't the float model notice?</summary><p>Its running variance is zero, so folding multiplies the filter by γ/√ε — about 316γ for ε = 10<sup>−5</sup>. The filter only ever multiplies zeros, so the float output is unchanged; but a per-tensor weight scale is set by this filter and crushes all the others.</p></details>

<details class="check"><summary>Entropy calibration picked a threshold of 1.5 for a ReLU6 output. What do you check first?</summary><p>The fraction of exact zeros: a large spike in the first histogram bin biases the KL toward small thresholds. Drop exact zeros from the histogram, or use the known [0, 6] range.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Quantizing deep convolutional networks for efficient inference: A whitepaper | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | MobileNetV2's collapse under per-layer INT8; per-channel weights |
| Data-Free Quantization Through Weight Equalization and Bias Correction | Nagel et al., 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | Dead depthwise channels and the per-tensor failure; CLE |
| 8-bit Inference with TensorRT | Migacz, 2017 | [GTC slides](https://on-demand.gputechconf.com/gtc/2017/presentation/s7310-8-bit-inference-with-tensorrt.pdf) | The entropy calibration algorithm |
| MobileNetV2: Inverted Residuals and Linear Bottlenecks | Sandler et al., 2018 | [arXiv:1801.04381](https://arxiv.org/abs/1801.04381) | The architecture reproduced in miniature |
| Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation | Wu et al., 2020 | [arXiv:2004.09602](https://arxiv.org/abs/2004.09602) | Calibrator comparisons across CNNs |
| torchvision models | PyTorch | [docs.pytorch.org/vision](https://docs.pytorch.org/vision/stable/models.html) | ResNet-18 and MobileNetV2 weights for Track A |
