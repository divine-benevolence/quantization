---
title: "Chapter 44 — Hands-On: QAT From Scratch"
description: "Quantization-aware training built by hand: a straight-through fake-quant autograd function and an LSQ quantizer with a learned step size and its gradient scale, checked against PyTorch's own fake-quant kernels; a QAT loop for torchvision's MobileNetV2; and, runnable anywhere, QAT of Chapter 42's MobileNetV2 miniature at W4A4, W3A3 and W2A4 — recovering most of what post-training quantization loses, with LSQ pulling ahead at three bits and swinging with its learning rate at two."
related:
  - { id: mo-qat, why: "QAT methods and schedules from the optimization-workflow side." }
  - { id: mo-kd, why: "Distillation, the usual partner of QAT at low bits." }
  - { id: pytorch, why: "Custom autograd functions and training loops used in Track A." }
---

[← Back to Table of Contents](./README.md)

# Chapter 44 — Hands-On: QAT From Scratch

> *"PTQ asks the network to survive the rounding. QAT lets it practise."*

<div class="rung" data-r="0" data-t="Practising with the real equipment"></div>

## Training with the heavy shoes on

A runner who will race in heavy shoes should train in them. If she trains barefoot and puts the shoes on for the race, her stride is all wrong. If she trains in them, her legs learn to work with the extra weight, and on race day she barely notices.

A quantized network races in heavy shoes: every number it uses gets rounded. Post-training quantization puts the shoes on at the start line. **Quantization-aware training** lets the network practise with rounding switched on, so its weights settle where rounding hurts least. There is one catch — rounding is a staircase, and a staircase is flat almost everywhere, so it gives the learning process no hint which way to step. The trick is to pretend, on the way back, that the stairs were a smooth ramp.

<div class="rung" data-r="1" data-t="The QAT loop"></div>

## One training step, with rounding in the loop

<div class="flow">
<div class="fn c1"><span class="k">forward</span><b>Fake-quantize</b>Weights and layer inputs are rounded to the target grid and dequantized: the network computes with the values it will deploy with.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">loss</span><b>Task loss</b>Cross-entropy (or distillation against the float model, <a href="./13_quantization_aware_distillation.html">Chapter 13</a>).</div>
<div class="fa">→</div>
<div class="fn c3"><span class="k">backward</span><b>Straight through</b>Rounding is treated as the identity inside the clipping range, as zero outside it.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">update</span><b>Latent weights</b>Full-precision weights move; LSQ also moves each quantizer's step size.</div>
</div>

<div class="compare">
<div><h4>STE with fixed steps</h4><ul><li>Scales come from calibration (Chapter 42) and stay put</li><li>Only the weights learn to live on the grid</li><li>Robust, nothing to tune beyond the learning rate</li></ul></div>
<div><h4>LSQ: learned step size</h4><ul><li>Every step size is a parameter with its own gradient</li><li>The grid moves to meet the weights and activations</li><li>A gradient scale 1/√(N·Q<sub>P</sub>) keeps step updates in proportion</li><li>Wins at very low bits — and adds a learning rate to get right</li></ul></div>
</div>

<div class="lab" data-lab="lsq"><noscript>Interactive: gradient descent on the quantizer step with and without LSQ's gradient scale.</noscript></div>

<div class="rung" data-r="2" data-t="Track A: STE and LSQ in PyTorch, checked against the built-ins"></div>

## The two quantizers as autograd functions

**STE fake quantization.** Forward: q = clamp(round(x/s) + z, q<sub>min</sub>, q<sub>max</sub>), output s·(q − z). Backward: pass the gradient through where the **rounded, unclamped** value lies inside [q<sub>min</sub>, q<sub>max</sub>], zero elsewhere — exactly the mask PyTorch's `fake_quantize_per_tensor_affine` uses.

**LSQ** (Esser et al., 2020). Same forward with a learnable s. With v = x/s and q̂ the rounded, clamped value, the step's gradient is

$$\frac{\partial \hat x}{\partial s} = \begin{cases} \hat q - v & \text{inside the range}\\ Q_N \text{ or } Q_P & \text{clipped below or above,}\end{cases}$$

summed over every element sharing the step and multiplied by g = 1/√(N·Q<sub>P</sub>), N being the number of elements (weights) or features (activations) the step covers ([Chapter 12](./12_qat_foundations.md)). PyTorch ships this as `torch._fake_quantize_learnable_per_tensor_affine`, the kernel behind `_LearnableFakeQuantize`.

<details class="code-fold" markdown="1">
<summary>STE and LSQ as autograd functions, verified against PyTorch's kernels</summary>

```python
# no-run — needs PyTorch; checked against PyTorch 2.15
import math, torch
class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, z, qmin, qmax):
        r = torch.round(x / s) + z                                   # round half to even, as torch's kernels do
        ctx.save_for_backward((r >= qmin) & (r <= qmax))
        return (torch.clamp(r, qmin, qmax) - z) * s
    @staticmethod
    def backward(ctx, g):
        mask, = ctx.saved_tensors; return g * mask, None, None, None, None

class LSQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, qmin, qmax, gscale):
        v = x / s; r = torch.round(v); q = torch.clamp(r, qmin, qmax)
        ctx.save_for_backward(v, r, q); ctx.k = (qmin, qmax, gscale, s.shape)
        return q * s
    @staticmethod
    def backward(ctx, g):
        v, r, q = ctx.saved_tensors; qmin, qmax, gscale, sshape = ctx.k
        lo, hi = r < qmin, r > qmax; inside = ~(lo | hi)
        ds = torch.where(inside, q - v, torch.where(lo, torch.full_like(v, qmin), torch.full_like(v, qmax)))
        return g * inside, (g * ds).sum_to_size(sshape) * gscale, None, None, None    # s may be per tensor or per channel

torch.manual_seed(0); x = (torch.randn(8192) * 2).requires_grad_(); g = torch.randn(8192)
s, qmin, qmax = 0.05, -128, 127
y1 = FakeQuantSTE.apply(x, s, 0, qmin, qmax); (gx1,) = torch.autograd.grad(y1, x, g)
y2 = torch.fake_quantize_per_tensor_affine(x, s, 0, qmin, qmax); (gx2,) = torch.autograd.grad(y2, x, g)
print("STE matches torch.fake_quantize_per_tensor_affine:", torch.equal(y1, y2), torch.equal(gx1, gx2))

gs = 1 / math.sqrt(x.numel() * qmax)
s1 = torch.tensor([s], requires_grad=True); y3 = LSQ.apply(x, s1, qmin, qmax, gs); gx3, gs3 = torch.autograd.grad(y3, (x, s1), g)
s2 = torch.tensor([s], requires_grad=True); zp = torch.tensor([0.0])
y4 = torch._fake_quantize_learnable_per_tensor_affine(x, s2, zp, qmin, qmax, gs); gx4, gs4 = torch.autograd.grad(y4, (x, s2), g)
print("LSQ matches torch._fake_quantize_learnable_per_tensor_affine:", torch.allclose(y3, y4), torch.equal(gx3, gx4),
      torch.allclose(gs3, gs4, rtol=1e-4))
```

</details>

<details class="walk" id="walk-qat" data-walk="qat/qat"><summary>Quantization-aware training: one step with fake quantization</summary></details>

<details class="walk" id="walk-lsq" data-walk="qat/lsq"><summary>LSQ: learn the step size together with the weights</summary></details>

## QAT on MobileNetV2

Wrap every `Conv2d` and `Linear` so its weight (per output channel) and its input (per tensor) pass through a quantizer, initialize the steps from Chapter 42's calibration, and fine-tune from the float weights with a small learning rate. BatchNorm is folded first and frozen, which is the simplest correct treatment; [Chapter 19](./19_cnn_qat_practice.md) covers folding with running statistics during QAT.

<details class="code-fold" markdown="1">
<summary>A QAT loop for torchvision's MobileNetV2</summary>

```python
# no-run — continues from Chapter 42 (fold_bn, collect, top1) and the LSQ function above
import copy, math, numpy as np, torch, torchvision as tv
def c_mse_step(a, bits):                                     # MSE-optimal step on a signed or unsigned grid (Chapter 6)
    signed = a.min() < 0; qp = 2 ** (bits - 1) - 1 if signed else 2 ** bits - 1; qn = -qp - 1 if signed else 0
    cands = np.abs(a).max() * np.linspace(0.2, 1, 41) / qp
    return float(min(cands, key=lambda s: ((a - np.clip(np.round(a / s), qn, qp) * s) ** 2).mean())), bool(signed)
class QWrap(torch.nn.Module):                                # LSQ on the weight (per output channel) and the input (per tensor)
    def __init__(self, m, bits_w, bits_a, a_step, signed):
        super().__init__(); self.m = m; w = m.weight.detach()
        self.qw = (-(2 ** (bits_w - 1) - 1), 2 ** (bits_w - 1) - 1)
        self.sw = torch.nn.Parameter(w.flatten(1).abs().amax(1).clamp_min(1e-8) / self.qw[1])
        self.qa = (-2 ** (bits_a - 1), 2 ** (bits_a - 1) - 1) if signed else (0, 2 ** bits_a - 1)
        self.sa = torch.nn.Parameter(torch.tensor([a_step]))
    def forward(self, x):
        w = self.m.weight; shape = (-1,) + (1,) * (w.dim() - 1)
        wq = LSQ.apply(w, self.sw.view(shape), *self.qw, 1 / math.sqrt(w[0].numel() * self.qw[1]))
        xq = LSQ.apply(x, self.sa, *self.qa, 1 / math.sqrt(x[0].numel() * self.qa[1]))
        if isinstance(self.m, torch.nn.Conv2d): return self.m._conv_forward(xq, wq, self.m.bias)
        return torch.nn.functional.linear(xq, wq, self.m.bias)

def make_qat(fp, steps, bits_w=4, bits_a=4):
    q = copy.deepcopy(fp)
    for name, m in list(q.named_modules()):
        for cname, c in list(m.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(c, (torch.nn.Conv2d, torch.nn.Linear)): setattr(m, cname, QWrap(c, bits_w, bits_a, *steps[full]))
    return q

fp = fold_bn(tv.models.mobilenet_v2(weights="DEFAULT")).cuda(); st = collect(fp)
steps = {n: c_mse_step(v, 4) for n, v in st.items()}                          # MSE step and signedness per layer input
q = make_qat(fp, steps).cuda().train()
for m in q.modules():                                                           # BN already folded: keep it frozen
    if isinstance(m, torch.nn.BatchNorm2d): m.eval()
opt = torch.optim.SGD(q.parameters(), lr=1e-3, momentum=0.9, weight_decay=0)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(train_loader) * 3)
for epoch in range(3):
    for x, y in train_loader:
        loss = torch.nn.functional.cross_entropy(q(x.cuda()), y.cuda())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(epoch, top1(q.eval())); q.train()
```

</details>

**Swapping in the library versions.** For eager or FX graphs, `torch.ao.quantization.FakeQuantize` is the STE quantizer and `_LearnableFakeQuantize` the LSQ one; with PT2E, `prepare_qat_pt2e` inserts fake-quant modules chosen by the backend Quantizer; for LLM layers, TorchAO's QAT configs ([Chapter 38](./38_pytorch_quantization.md)). Because the kernels match bit for bit, a model trained with the functions above and one trained with the library modules follow the same trajectory for the same seed and data order.

<div class="rung" data-r="3" data-t="Track B: QAT of the miniature, every number computed"></div>

## W4A4, W3A3 and W2A4 on the miniature

The code retrains Chapter 42's MobileNetV2 miniature, folds BatchNorm, and implements fake quantization with STE and LSQ gradients and a full backward pass through the folded graph — stem, depthwise and pointwise convolutions, ReLU6, pooling, the residual connection and the classifier. It measures PTQ at several bit-widths, then fine-tunes for two epochs from the float weights with Adam, comparing fixed calibrated steps (STE) against learned steps (LSQ) at two learning rates.

<details class="code-fold" markdown="1">
<summary>Track B: STE and LSQ QAT in NumPy (233 lines)</summary>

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
                gr = l.g[k] + (1e-4 * v if k == "w" else 0); m[...] = 0.9 * m + 0.1 * gr; s2[...] = 0.999 * s2 + 0.001 * gr ** 2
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
ops = fold_net(); KINDS = [o[0] for o in ops if o[0] in ("conv3", "conv1", "dw", "head")]
P = [[o[1].copy(), o[2].copy()] for o in ops if o[0] in ("conv3", "conv1", "dw", "head")]   # folded weights and biases, trainable

def cols3(x): return np.lib.stride_tricks.sliding_window_view(pad1(x), (3, 3), (1, 2)).reshape(*x.shape[:3], -1)
def conv_fwd(k, x, w, b):
    kd = KINDS[k]
    if kd == "conv3": return cols3(x) @ w.reshape(-1, w.shape[-1]) + b
    if kd == "conv1": return x @ w + b
    if kd == "dw": xp = pad1(x); H, W_ = x.shape[1:3]; return sum(xp[:, i:i + H, j:j + W_] * w[i, j] for i in range(3) for j in range(3)) + b
    return x.mean((1, 2)) @ w + b
def conv_bwd(k, x, w, g):                                          # returns grad wrt input, weights, bias
    kd = KINDS[k]; gb = g.reshape(-1, g.shape[-1]).sum(0)
    if kd == "head":
        H, W_ = x.shape[1:3]; return np.broadcast_to((g @ w.T)[:, None, None] / (H * W_), x.shape), x.mean((1, 2)).T @ g, gb
    if kd == "conv1": return g @ w.T, x.reshape(-1, x.shape[-1]).T @ g.reshape(-1, g.shape[-1]), gb
    N, H, W_, C = x.shape
    if kd == "conv3":
        c = cols3(x); gw = (c.reshape(-1, c.shape[-1]).T @ g.reshape(-1, g.shape[-1])).reshape(w.shape)
        gc = (g @ w.reshape(-1, w.shape[-1]).T).reshape(N, H, W_, C, 3, 3); gx = np.zeros((N, H + 2, W_ + 2, C), np.float32)
        for i in range(3):
            for j in range(3): gx[:, i:i + H, j:j + W_] += gc[..., i, j]
        return gx[:, 1:-1, 1:-1], gw, gb
    xp = pad1(x); gx = np.zeros_like(xp); gw = np.zeros_like(w)
    for i in range(3):
        for j in range(3): gw[i, j] = (xp[:, i:i + H, j:j + W_] * g).sum((0, 1, 2)); gx[:, i:i + H, j:j + W_] += g * w[i, j]
    return gx[:, 1:-1, 1:-1], gw, gb

class Quant:                                                       # fake quantizer: round(clip(x/s, qn, qp)) * s
    def __init__(s, scale, qn, qp, learn, axes):                   # axes: dimensions the scale is shared over
        s.s, s.qn, s.qp, s.learn, s.axes = np.asarray(scale, np.float32), qn, qp, learn, axes
    def fwd(s, x):
        s.v = x / s.s; s.q = np.round(np.clip(s.v, s.qn, s.qp)); s.g_scale = 1 / np.sqrt(x[0].size * s.qp if s.axes == "act" else x.size / s.s.size * s.qp)
        return s.q * s.s
    def bwd(s, g):                                                 # STE inside the range, zero outside; LSQ gradient for the step
        inside = (s.v > s.qn) & (s.v < s.qp)
        if s.learn:
            d = np.where(inside, s.q - s.v, np.where(s.v <= s.qn, s.qn, s.qp)) * g
            s.gs = (d.sum() if s.axes == "act" else d.reshape(-1, d.shape[-1]).sum(0)) * s.g_scale
        return g * inside
SIGNED = [True, False, False, True, False, False, True]           # which layer inputs can be negative (image, pooled pw, residual sum)
def make_quantizers(bw, ba, acts, learn, init="mse"):
    WQ, AQ = [], []
    for k, (w, _) in enumerate(P):
        qp = 2 ** (bw - 1) - 1; a = np.abs(w).reshape(-1, w.shape[-1]).max(0)
        WQ.append(Quant(a / qp, -qp, qp, learn, "chan"))
        a_ = acts[k]; qpa = 2 ** (ba - 1) - 1 if SIGNED[k] else 2 ** ba - 1; qna = -qpa - 1 if SIGNED[k] else 0
        cands = np.abs(a_).max() * np.linspace(0.2, 1, 41) / qpa; sub = a_.ravel()[::5]   # MSE-calibrated activation step
        best = cands[-1] if init == "minmax" else min(cands, key=lambda s_: ((sub - np.round(np.clip(sub / s_, qna, qpa)) * s_) ** 2).mean())
        AQ.append(Quant(best, qna, qpa, learn, "act"))
    return WQ, AQ
def qforward(x, WQ, AQ, train=False):
    cache = []; skip = None; k = 0
    for op in ops:
        if op[0] in ("conv3", "conv1", "dw", "head"):
            xq = AQ[k].fwd(x) if AQ else x; wq = WQ[k].fwd(P[k][0]) if WQ else P[k][0]
            cache.append((k, xq, wq)); x = conv_fwd(k, xq, wq, P[k][1]); k += 1
            if WQ and train: WQ[k - 1].cache = (WQ[k - 1].v, WQ[k - 1].q); AQ[k - 1].cache = (AQ[k - 1].v, AQ[k - 1].q)
        elif op[0] == "relu6": cache.append(("relu6", x)); x = np.clip(x, 0, 6)
        elif op[0] == "pool": cache.append(("pool", x.shape)); N, H, W_, C = x.shape; x = x.reshape(N, H // 2, 2, W_ // 2, 2, C).mean((2, 4))
        elif op[0] == "save": skip = x; cache.append(("save",))
        elif op[0] == "add": x = x + skip; cache.append(("add",))
    return x, cache
def qbackward(g, cache, WQ, AQ, lr, opt, t):
    gskip = None; grads = {}
    for item in reversed(cache):
        if isinstance(item[0], int):
            k, xq, wq = item; gx, gw, gb = conv_bwd(k, xq, wq, g)
            AQ[k].v, AQ[k].q = AQ[k].cache; WQ[k].v, WQ[k].q = WQ[k].cache
            grads[(k, "w")] = WQ[k].bwd(gw); grads[(k, "b")] = gb; g = AQ[k].bwd(gx)
            if AQ[k].learn: grads[(k, "sa")] = AQ[k].gs; grads[(k, "sw")] = WQ[k].gs
        elif item[0] == "relu6": g = g * ((item[1] > 0) & (item[1] < 6))
        elif item[0] == "pool": g = np.repeat(np.repeat(g, 2, 1), 2, 2) / 4
        elif item[0] == "add": gskip = g
        elif item[0] == "save": g = g + gskip
    for (k, n), gr in grads.items():                               # Adam on weights, biases and (LSQ) step sizes
        ref = {"w": (P[k], 0), "b": (P[k], 1), "sa": (AQ[k], "s"), "sw": (WQ[k], "s")}[n]
        v = ref[0][ref[1]] if n in "wb" else getattr(ref[0], "s")
        m, s2 = opt.setdefault((k, n), (np.zeros_like(v), np.zeros_like(v)))
        m[...] = 0.9 * m + 0.1 * gr; s2[...] = 0.999 * s2 + 0.001 * gr ** 2; upd = lr * (m / (1 - 0.9 ** t)) / (np.sqrt(s2 / (1 - 0.999 ** t)) + 1e-8)
        if n in "wb": ref[0][ref[1]] -= upd
        else: setattr(ref[0], "s", np.maximum(v - upd, 1e-6))
top1 = lambda z: (z.argmax(1) == yte).mean()
acts = []; xx = Xtr[:256]; k = 0
_, cache = qforward(xx, None, None)
acts = [c[1] for c in cache if isinstance(c[0], int)]
print(f"folded float model: top-1 {top1(qforward(Xte, None, None)[0]):.1%}")
P0 = [[w.copy(), b.copy()] for w, b in P]
for bw, ba, init in ((8, 8, "mse"), (4, 8, "mse"), (4, 4, "mse"), (4, 4, "minmax")):
    WQ, AQ = make_quantizers(bw, ba, acts, False, init)
    print(f"PTQ W{bw}A{ba}, per-channel weights, {init:6s} activation steps: top-1 {top1(qforward(Xte, WQ, AQ)[0]):.1%}")

def qat(learn, epochs=2, lr=5e-4, bits=(4, 4)):                  # fine-tune from the float weights, steps from MSE calibration
    global P
    P = [[w.copy(), b.copy()] for w, b in P0]; WQ, AQ = make_quantizers(*bits, acts, learn); opt = {}; t = 0; r = np.random.default_rng(1)
    for ep in range(epochs):
        perm = r.permutation(len(Xtr))
        for b0 in range(0, len(Xtr), 64):
            idx = perm[b0:b0 + 64]; z, cache = qforward(Xtr[idx], WQ, AQ, True); z = z - z.max(1, keepdims=True)
            pr = np.exp(z); pr /= pr.sum(1, keepdims=True); pr[np.arange(len(idx)), ytr[idx]] -= 1; t += 1
            qbackward(pr / len(idx), cache, WQ, AQ, lr, opt, t)
    return top1(qforward(Xte, WQ, AQ)[0]), AQ
print("QAT, 2 epochs:   PTQ     STE (fixed steps)   LSQ (lr 5e-4)   LSQ (lr 2e-3)")
for bits in ((4, 4), (3, 3), (2, 4)):
    P = [[w.copy(), b.copy()] for w, b in P0]                      # PTQ from the float weights, not the last QAT run's
    WQ, AQ = make_quantizers(*bits, acts, False); ptq = top1(qforward(Xte, WQ, AQ)[0])
    ste, _ = qat(False, bits=bits); lsq, AQl = qat(True, bits=bits); lsq2 = qat(True, bits=bits, lr=2e-3)[0] if bits != (4, 4) else float("nan")
    print(f"  W{bits[0]}A{bits[1]}        {ptq:6.1%}    {ste:6.1%}              {lsq:6.1%}          {'—' if bits == (4, 4) else f'{lsq2:.1%}'}")
    if bits == (3, 3): print("    learned activation steps vs calibrated:", ", ".join(f"{a.s:.3f}->{b.s:.3f}" for a, b in zip(AQ, AQl)))
```

```text
trained 6 epochs: float test top-1 94.0%
folded float model: top-1 94.0%
PTQ W8A8, per-channel weights, mse    activation steps: top-1 94.1%
PTQ W4A8, per-channel weights, mse    activation steps: top-1 88.4%
PTQ W4A4, per-channel weights, mse    activation steps: top-1 86.7%
PTQ W4A4, per-channel weights, minmax activation steps: top-1 86.0%
QAT, 2 epochs:   PTQ     STE (fixed steps)   LSQ (lr 5e-4)   LSQ (lr 2e-3)
  W4A4         86.7%     92.7%               92.9%          —
  W3A3         67.3%     88.3%               90.1%          88.3%
    learned activation steps vs calibrated: 0.455->0.447, 0.416->0.396, 0.514->0.504, 0.702->0.676, 0.703->0.687, 0.583->0.592, 1.637->1.675
  W2A4         20.9%     73.3%               56.1%          81.1%
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>PTQ costs nothing at W8A8 (94.1% against 94.0% float), 5.6 points at W4A8 and 7.3 at W4A4. Two epochs of QAT bring W4A4 back to 92.7% (STE) and 92.9% (LSQ); W3A3 from 67.3% to 88.3% (STE) and 90.1% (LSQ); W2A4 from 20.9% to 73.3% (STE), while LSQ gives 56.1% at a learning rate of 5·10<sup>−4</sup> and 81.1% at 2·10<sup>−3</sup>. The learned W3A3 activation steps stay within 5% of their calibrated values.</div>

## Reading the results

**QAT recovers most of what PTQ loses.** At W4A4 the gap to float shrinks from 7.3 points to about 1.2 in two epochs; at W3A3 from 27 to 4–6. The weights move toward values that round well — exactly what PTQ cannot do.

**LSQ is not free accuracy.** With 1,000 test images, top-1 carries about ±0.8 points of sampling noise near 93% (√(0.93·0.07/1000)) and ±1.4 near 75%. At four bits LSQ and STE are indistinguishable; at three, LSQ's 1.8-point lead is about two standard deviations; at two-bit weights the learned steps make the result depend strongly on their learning rate — 25 points apart between two reasonable settings — while STE with fixed steps sits in between. Learned steps are a capability *and* a hyperparameter.

**The steps barely move — and that is the point.** Because the steps were initialized by MSE calibration, LSQ's job is fine adjustment: under 5% at W3A3. Its gradient scale g = 1/√(N·Q<sub>P</sub>) exists to keep step updates in proportion to weight updates; without it, the step gradient — a sum over every element sharing the step — would dwarf the per-weight gradients ([Chapter 12](./12_qat_foundations.md)).

**Calibration error is not task loss.** MSE-optimal activation steps give a better PTQ start at W4A4 than min–max steps here (86.7% vs 86.0%), but the difference is within noise; minimizing per-tensor reconstruction error is a proxy, which is one more reason QAT, optimizing the task loss through the quantizers, wins at low bits.

<div class="rung" data-r="4" data-t="A QAT recipe"></div>

## The recipe

| Decision | Default | Why |
|---|---|---|
| Starting point | The float model, with PTQ-calibrated steps | QAT from a good initialization needs epochs, not a full training run |
| Learning rate | 1–10% of the original training rate; cosine decay | Weights only need to move by fractions of a step ([Chapter 19](./19_cnn_qat_practice.md)) |
| Epochs | A few (CNNs); hundreds of millions of tokens (LLMs, with distillation) | Recovery is fast; the last points are slow |
| Steps | Fixed (STE) at 8 and often 4 bits; learned (LSQ) at 3 bits and below | Learned steps help at low bits but add a learning rate |
| BatchNorm | Fold and freeze, or fold with running statistics and freeze late | Batch statistics under quantization noise are unstable |
| Activations | Per tensor, signed or unsigned to match the target | Train with the grid you will deploy |
| Loss | Cross-entropy, or KL to the float model | Distillation adds a dense signal at low bits ([Chapter 13](./13_quantization_aware_distillation.md)) |

<div class="callout pitfall"><span class="ct">QAT pitfalls</span><ul><li><b>Fake-quant that doesn't match the runtime</b>: different rounding, symmetry or quantization points, and the accuracy gained in training is lost at deployment ([Chapter 43](./43_handson_export_and_deploy.md)).</li><li><b>Too high a learning rate</b>: weights oscillate across rounding boundaries ([Chapter 12](./12_qat_foundations.md)'s STE lab); freeze or dampen late in training.</li><li><b>Evaluating in training mode</b>: BatchNorm and observers keep updating.</li><li><b>Forgetting the head and stem</b>: keep them at 8 bits unless the target forces otherwise.</li></ul></div>

<div class="rung" data-r="5" data-t="Where QAT is going"></div>

## From CNNs to LLMs

For CNNs, QAT is a mature last step. For LLMs, full QAT is expensive, so the field uses **quantization-aware distillation** against the BF16 model ([Chapter 13](./13_quantization_aware_distillation.md)), block-wise QAT that trains one block at a time (EfficientQAT), and fine-tuning only low-rank adapters over a quantized base ([Chapter 32](./32_quantized_finetuning.md)). Native low-precision training (FP8, MX formats) blurs the line further: a model trained in FP8 needs no quantization step for FP8 inference.

<div class="callout frontier"><span class="ct">Open question</span>At two bits, the outcome of QAT depends on hyperparameters that are not transferable between models — the step learning rate here moved the result by 25 points. Can quantizer parameters be made as robust to tune as weights, or is very-low-bit QAT inherently a search?</div>

<div class="rung-end"></div>

## Key Takeaways

- QAT runs the forward pass on fake-quantized values and passes gradients straight through the rounding inside the clipping range.
- LSQ also learns each step size, with gradient q̂ − v inside the range and Q<sub>N</sub> or Q<sub>P</sub> outside, scaled by 1/√(N·Q<sub>P</sub>).
- Hand-written STE and LSQ functions can match PyTorch's fake-quant kernels exactly — check yours that way.
- Two epochs of QAT recovered most of PTQ's loss at W4A4 and W3A3 on the miniature.
- LSQ helps at three bits and below, but its step learning rate becomes a hyperparameter that can swing the result.

## Check yourself

<details class="check"><summary>What does the straight-through estimator pass back for a value whose rounded code lies outside [q<sub>min</sub>, q<sub>max</sub>]?</summary><p>Zero: the value was clipped, so a small change in it does not change the output. Inside the range it passes the gradient unchanged, treating rounding as the identity.</p></details>

<details class="check"><summary>Why does LSQ scale the step gradient by 1/√(N·Q<sub>P</sub>)?</summary><p>The step's gradient is a sum over all N elements that share it, so it grows with N, and the step's useful size grows with Q<sub>P</sub>. The scale keeps the relative update of the step comparable to that of a single weight, so neither learns much faster than the other.</p></details>

<details class="check"><summary>LSQ and STE give the same top-1 at W4A4 on 1,000 test images: 92.9% vs 92.7%. Is LSQ better?</summary><p>No conclusion: the sampling noise is about ±0.8 points, four times the difference. Use more test images, several seeds, or a paired comparison of predictions.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation | Bengio, Léonard, Courville, 2013 | [arXiv:1308.3432](https://arxiv.org/abs/1308.3432) | The straight-through estimator |
| Learned Step Size Quantization | Esser et al., 2020 | [arXiv:1902.08153](https://arxiv.org/abs/1902.08153) | LSQ's step gradient and gradient scale |
| LSQ+: Improving low-bit quantization through learnable offsets and better initialization | Bhalgat et al., 2020 | [arXiv:2004.09576](https://arxiv.org/abs/2004.09576) | Learnable offsets; the basis of PyTorch's learnable fake-quant |
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | Simulated quantization in training, BN folding |
| torch.ao.quantization fake-quant modules | PyTorch | [github.com/pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/fake_quantize.py) | `FakeQuantize`, `_LearnableFakeQuantize` |
| EfficientQAT: Efficient Quantization-Aware Training for Large Language Models | Chen et al., 2024 | [arXiv:2407.11062](https://arxiv.org/abs/2407.11062) | Block-wise QAT for LLMs |
