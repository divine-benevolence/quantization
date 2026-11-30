---
title: "Appendix B — Math Reference"
description: "The derivations of the book in one place, in its notation, each ending with a numerical check that runs: quantization noise and 6 dB per bit, the clipping–rounding trade-off and ACIQ's optimal thresholds for Gaussian and Laplace inputs, the entropy calibration objective, the OBS/GPTQ update, the straight-through estimator and its bias, error propagation through layers, effective bits per weight, fixed-point requantization, the roofline crossover, the cost of symmetric and power-of-two grids, and the KV-cache memory formula."
related:
  - { id: math, why: "The mathematical background: probability, linear algebra and optimization." }
  - { id: mo-fund, why: "Quantization fundamentals from the optimization-workflow side." }
---

[← Back to Table of Contents](./README.md)

# Appendix B — Math Reference

> *"The derivations, pulled out of the chapters so they can be found again."*

Notation follows the book throughout: $x$ a real value, $x_q$ its integer code, $\hat x = s(x_q - z)$ the dequantized value, $s$ the scale, $z$ the zero-point, $b$ the bit-width, $\Delta = x - \hat x$ the error, $g$ the group size. Every section ends with a check that runs; [`tools/run_snippets.py`](https://github.com/divine-benevolence/quantization/blob/main/tools/run_snippets.py) re-executes them so the printed numbers stay true.

## B.1 Rounding noise and 6 dB per bit

If the input is spread over many steps, the rounding error is uniform on $[-s/2, s/2]$, so

$$\mathbb{E}[\Delta^2] = \frac{1}{s}\int_{-s/2}^{s/2} u^2\,du = \frac{s^2}{12}.$$

A signal of power $P$ spanning $[-A, A]$ with $2^b$ levels has $s = 2A/2^b$, so $\text{SQNR} = 10\log_{10}\frac{12P\,4^b}{4A^2}$: each extra bit multiplies the signal-to-noise ratio by 4, **6.02 dB**. For a full-scale sine, $P = A^2/2$ and $\text{SQNR} = 6.02\,b + 1.76$ dB ([Chapter 3](./03_the_quantization_formula.md)). The uniform-noise model needs the signal to span many steps: the check below finds the error variance 3% above $s^2/12$ at 8 bits and 13% above it at 4.

```python
import numpy as np
rng = np.random.default_rng(0)
x = np.sin(2 * np.pi * rng.random(1_000_000))                     # full-scale sine, amplitude 1
for b in (4, 8):
    s = 2 / 2 ** b; xh = (np.floor(x / s) + 0.5) * s                # mid-rise grid with 2^b levels over [-1, 1]
    print(f"b = {b}: measured SQNR {10 * np.log10(np.mean(x ** 2) / np.mean((x - xh) ** 2)):.2f} dB, "
          f"6.02b + 1.76 = {6.02 * b + 1.76:.2f} dB, error variance / (s^2/12) = {np.var(x - xh) / (s ** 2 / 12):.4f}")
```

```text
b = 4: measured SQNR 25.31 dB, 6.02b + 1.76 = 25.84 dB, error variance / (s^2/12) = 1.1305
b = 8: measured SQNR 49.78 dB, 6.02b + 1.76 = 49.92 dB, error variance / (s^2/12) = 1.0341
```

## B.2 The clipping–rounding trade-off and ACIQ

Clipping a symmetric input at $\pm c$ and spending $2^b$ levels on $[-c, c]$ gives two error terms: rounding noise $\frac{(2c/2^b)^2}{12} = \frac{c^2}{3\cdot 4^b}$ on the values inside, and clipping error on the tails. For a Laplace input with scale $\beta$,

$$\text{MSE}(c) \approx 2\beta^2 e^{-c/\beta} + \frac{c^2}{3\cdot 4^b};$$

for a Gaussian with standard deviation $\sigma$, the clipping term is $2\big[(\sigma^2 + c^2)\,\bar\Phi(c/\sigma) - c\,\sigma\,\varphi(c/\sigma)\big]$ with $\bar\Phi$ the upper tail and $\varphi$ the density. Minimizing over $c$ gives ACIQ's thresholds (Banner et al.): $c^*/\beta = 2.83, 3.90, 5.03, 9.90$ at 2, 3, 4, 8 bits for Laplace, and $c^*/\sigma = 1.71, 2.15, 2.56, 3.92$ for a Gaussian ([Chapters 3](./03_the_quantization_formula.md) and [6](./06_calibration.md)). The rounding term inherits B.1's uniform-noise assumption, so at 2–3 bits the simulated optimum sits 5–15% above the formula's; at 8 bits they agree to within 2%.

```python
import numpy as np
from math import erfc, exp, pi, sqrt
rng = np.random.default_rng(0)
lap = lambda c, b: 2 * exp(-c) + c * c / (3 * 4 ** b)                                    # beta = 1
gau = lambda c, b: 2 * ((1 + c * c) * 0.5 * erfc(c / sqrt(2)) - c * exp(-c * c / 2) / sqrt(2 * pi)) + c * c / (3 * 4 ** b)
grid = np.linspace(0.5, 15, 29001)
def fq(x, c, b): s = 2 * c / 2 ** b; return np.clip(np.floor(x / s) + 0.5, -2 ** (b - 1) + 0.5, 2 ** (b - 1) - 0.5) * s
xl, xg = rng.laplace(0, 1, 400_000), rng.standard_normal(400_000)
for b in (2, 3, 4, 8):
    cl, cg = grid[np.argmin([lap(c, b) for c in grid])], grid[np.argmin([gau(c, b) for c in grid])]
    emp_l = min(np.linspace(cl * 0.7, cl * 1.3, 61), key=lambda c: np.mean((xl - fq(xl, c, b)) ** 2))
    emp_g = min(np.linspace(cg * 0.7, cg * 1.3, 61), key=lambda c: np.mean((xg - fq(xg, c, b)) ** 2))
    print(f"b = {b}: Laplace c*/beta formula {cl:.2f}, simulated {emp_l:.2f} | Gaussian c*/sigma formula {cg:.2f}, simulated {emp_g:.2f}")
```

```text
b = 2: Laplace c*/beta formula 2.83, simulated 3.09 | Gaussian c*/sigma formula 1.71, simulated 1.98
b = 3: Laplace c*/beta formula 3.90, simulated 4.17 | Gaussian c*/sigma formula 2.15, simulated 2.35
b = 4: Laplace c*/beta formula 5.03, simulated 5.23 | Gaussian c*/sigma formula 2.56, simulated 2.69
b = 8: Laplace c*/beta formula 9.90, simulated 10.09 | Gaussian c*/sigma formula 3.92, simulated 3.92
```

## B.3 The entropy (KL) calibration objective

Entropy calibration builds a histogram $P$ of $|x|$ over $[0, \max|x|]$ in $N$ bins (2,048 in TensorRT's description) and, for each candidate threshold bin $i$, folds the tail mass $\sum_{j \ge i} P_j$ into bin $i-1$, merges the $i$ bins into $n_q$ quantization levels to form $Q$ (each merged level's mass spread uniformly over its non-empty bins), and picks

$$i^* = \arg\min_i \; \mathrm{KL}(P_{[0,i)} \,\|\, Q_{[0,i)}) = \arg\min_i \sum_j P_j \log \frac{P_j}{Q_j}.$$

A point mass $p_0$ in the first bin (the exact zeros of a ReLU) contributes about $p_0 \ln(i/n_q)$, which biases the threshold low unless zeros are excluded ([Chapter 42](./42_handson_cnn_ptq.md)).

```python
import numpy as np
rng = np.random.default_rng(0)
def kl_threshold(v, nq=128, bins=2048):
    hist, edges = np.histogram(v, bins, (0, v.max())); best = (np.inf, bins)
    for i in range(nq, bins + 1, 4):
        P = hist[:i].astype(float); P[-1] += hist[i:].sum(); Q = np.zeros(i)
        for c in np.array_split(np.arange(i), nq):
            nz = hist[c] > 0; Q[c[nz]] = hist[c].sum() / max(nz.sum(), 1)
        P /= P.sum(); Q /= Q.sum(); m = P > 0; kl = np.sum(P[m] * np.log(P[m] / np.maximum(Q[m], 1e-12)))
        best = min(best, (kl, i))
    return edges[best[1]]
x = np.abs(rng.laplace(0, 1, 500_000)); relu = np.maximum(rng.standard_normal(500_000), 0) * 2
print(f"|Laplace|: KL threshold {kl_threshold(x):.2f} (max {x.max():.2f}); ACIQ 8-bit optimum ~9.9")
print(f"ReLU output with {np.mean(relu == 0):.0%} exact zeros: KL threshold {kl_threshold(relu, 256):.2f} with zeros, "
      f"{kl_threshold(relu[relu > 0], 256):.2f} without (max {relu.max():.2f})")
```

```text
|Laplace|: KL threshold 10.55 (max 13.50); ACIQ 8-bit optimum ~9.9
ReLU output with 50% exact zeros: KL threshold 3.49 with zeros, 8.28 without (max 9.31)
```

## B.4 The OBS update behind GPTQ

Quantizing one row $w$ of a linear layer to minimize the output error $\|(w - \hat w)X\|^2 = (w - \hat w)^\top H (w - \hat w)/2$ with $H = 2XX^\top$: if weight $q$ is forced to its quantized value, the optimal adjustment of the remaining weights and the resulting error increase are

$$\delta w = -\frac{w_q - \operatorname{quant}(w_q)}{[H^{-1}]_{qq}}\,H^{-1}_{:,q}, \qquad \delta E = \frac{(w_q - \operatorname{quant}(w_q))^2}{2\,[H^{-1}]_{qq}}.$$

GPTQ applies this column by column in a fixed order, with the inverse Hessian of the remaining columns read from a Cholesky factor ([Chapters 11](./11_reconstruction_ptq.md) and [24](./24_gptq.md)).

```python
import numpy as np
rng = np.random.default_rng(0)
d, n = 16, 400
X = rng.standard_normal((d, n)) * np.exp(rng.standard_normal((d, 1))); H = 2 * X @ X.T; Hi = np.linalg.inv(H)
w = rng.standard_normal(d); q = 3; target = np.round(w[q] * 4) / 4                    # force weight q onto a grid of step 0.25
dw = -(w[q] - target) / Hi[q, q] * Hi[:, q]; w_obs = w + dw
free = [j for j in range(d) if j != q]                                                 # brute force: least squares with w_q fixed
A = X[free].T; rhs = X.T @ w - X[q] * target; w_ls = w.copy(); w_ls[free] = np.linalg.lstsq(A, rhs, rcond=None)[0]; w_ls[q] = target
E = lambda v: 0.5 * (w - v) @ H @ (w - v)
print(f"OBS update == constrained least squares: {np.allclose(w_obs, w_ls)}; error {E(w_obs):.6f} vs predicted {(w[q] - target) ** 2 / (2 * Hi[q, q]):.6f}")
```

```text
OBS update == constrained least squares: True; error 0.199236 vs predicted 0.199236
```

## B.5 The straight-through estimator and its bias

Rounding has zero derivative almost everywhere, so QAT backpropagates through $\hat x = s\lfloor x/s \rceil$ as if $\partial \hat x/\partial x = 1$ inside the clipping range ([Chapter 12](./12_qat_foundations.md)). For a loss $L(\hat x)$ the STE gradient is $L'(\hat x)$ where the smoothed objective $\mathbb{E}_u[L(x + u)]$, $u \sim U(-s/2, s/2)$, has gradient $\mathbb{E}_u[L'(x+u)]$. For $L = (\hat x - t)^2$ the STE gradient is $2(\hat x - t)$ against $2(x - t)$ for the smoothed loss: a per-point bias of $2(\hat x - x) = -2\Delta$, bounded by $s$ and zero on average over $x$ — which is why STE works well when steps are small relative to the weight updates' scale, and why weights near rounding boundaries oscillate.

```python
import numpy as np
rng = np.random.default_rng(0)
s, t = 0.1, 0.37; x = rng.uniform(-1, 1, 1_000_000); xh = s * np.round(x / s)
ste = 2 * (xh - t); smooth = 2 * (x - t)
print(f"mean STE gradient {ste.mean():.5f} vs smoothed {smooth.mean():.5f}; per-point bias within ±s: {np.abs(ste - smooth).max():.4f} <= {s}")
```

```text
mean STE gradient -0.73930 vs smoothed -0.73936; per-point bias within ±s: 0.1000 <= 0.1
```

## B.6 Error propagation through a linear layer and through depth

With $\hat W = W + \Delta_W$ and $\hat x = x + \Delta_x$ independent and zero-mean, the output error is $\Delta_W x + W \Delta_x + \Delta_W \Delta_x$, and to first order the noise powers add:

$$\frac{1}{\text{SQNR}_y} \approx \frac{1}{\text{SQNR}_{y \mid W}} + \frac{1}{\text{SQNR}_{y \mid x}}.$$

Through $L$ layers contributing equal independent noise, SQNR falls by $10\log_{10} L$ dB — 15 dB for 32 layers. This is why a network can lose accuracy with no single bad layer ([Chapter 47](./47_debugging_playbook.md)).

```python
import numpy as np
rng = np.random.default_rng(0)
W = rng.standard_normal((256, 256)) * 0.05; X = rng.standard_normal((256, 4096)); Y = W @ X
q = lambda a, b: np.round(a / (np.abs(a).max() / (2 ** (b - 1) - 1))) * (np.abs(a).max() / (2 ** (b - 1) - 1))
db = lambda e: 10 * np.log10(np.mean(Y ** 2) / np.mean(e ** 2))
sw, sx, sb = db(Y - q(W, 6) @ X), db(Y - W @ q(X, 6)), db(Y - q(W, 6) @ q(X, 6))
print(f"weights only {sw:.2f} dB, activations only {sx:.2f} dB, both {sb:.2f} dB; predicted {-10 * np.log10(10 ** (-sw / 10) + 10 ** (-sx / 10)):.2f} dB")
print(f"32 equal independent noise sources: {10 * np.log10(32):.1f} dB below one")
```

```text
weights only 27.13 dB, activations only 26.64 dB, both 23.86 dB; predicted 23.87 dB
32 equal independent noise sources: 15.1 dB below one
```

## B.7 Effective bits per weight

A format with $b$-bit codes, a $b_s$-bit scale and a $b_z$-bit zero-point per group of $g$, and second-level metadata of $b_2$ bits per super-group of $G$:

$$b_\text{eff} = b + \frac{b_s + b_z}{g} + \frac{b_2}{G}.$$

([Chapter 4](./04_granularity.md).)

```python
fmts = {"INT4 g128, FP16 scale + FP16 zero": 4 + 32 / 128, "INT4 g128, FP16 scale + 4-bit zero (AWQ packing)": 4 + 20 / 128,
        "MXFP4 (E8M0 per 32)": 4 + 8 / 32, "NVFP4 (E4M3 per 16, FP32 per tensor)": 4 + 8 / 16,
        "NF4 + double quantization (FP8 per 64, FP32 per 256 blocks)": 4 + 8 / 64 + 32 / (64 * 256),
        "GGUF Q4_0 (18 bytes per 32)": 18 * 8 / 32, "GGUF Q4_K (144 bytes per 256)": 144 * 8 / 256, "GGUF Q6_K (210 bytes per 256)": 210 * 8 / 256}
for k, v in fmts.items(): print(f"{k:60s} {v:.4f} bits/weight")
```

```text
INT4 g128, FP16 scale + FP16 zero                            4.2500 bits/weight
INT4 g128, FP16 scale + 4-bit zero (AWQ packing)             4.1562 bits/weight
MXFP4 (E8M0 per 32)                                          4.2500 bits/weight
NVFP4 (E4M3 per 16, FP32 per tensor)                         4.5000 bits/weight
NF4 + double quantization (FP8 per 64, FP32 per 256 blocks)  4.1270 bits/weight
GGUF Q4_0 (18 bytes per 32)                                  4.5000 bits/weight
GGUF Q4_K (144 bytes per 256)                                4.5000 bits/weight
GGUF Q6_K (210 bytes per 256)                                6.5625 bits/weight
```

## B.8 Fixed-point requantization

Integer kernels rescale an int32 accumulator by the real multiplier $M = s_x s_w / s_y$, stored as $M = M_0 \cdot 2^{-n}$ with $M_0$ a 31-bit integer in $[2^{30}, 2^{31})$; the product is a rounding high multiply followed by a rounding right shift. The representation error of $M$ is below $2^{-31}$ relative, so the result differs from $\operatorname{round}(\text{acc}\cdot M)$ by at most one code ([Chapters 1](./01_hardware_and_the_qdq_contract.md) and [43](./43_handson_export_and_deploy.md)).

```python
import numpy as np
rng = np.random.default_rng(0)
def qmul(M): m, e = np.frexp(M); m0 = int(np.round(m * 2 ** 31)); return (2 ** 30, -(e + 1)) if m0 == 2 ** 31 else (m0, -e)
def requant(acc, m0, sh):
    ab = acc * m0; t = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30)); hi = np.where(t >= 0, t >> 31, -((-t) >> 31))
    mask = (1 << sh) - 1; return (hi >> sh) + ((hi & mask) > ((mask >> 1) + (hi < 0)))
worst = 0
for _ in range(200):
    M = rng.uniform(1e-5, 0.9); m0, sh = qmul(M); acc = rng.integers(-2 ** 24, 2 ** 24, 1000).astype(np.int64)
    worst = max(worst, int(np.abs(requant(acc, m0, sh) - np.round(acc * M)).max()))
print(f"largest difference from round(acc * M) over 200,000 accumulators: {worst} code")
```

```text
largest difference from round(acc * M) over 200,000 accumulators: 1 code
```

## B.9 The roofline crossover

A GEMM with $M$ tokens, $K \times N$ weights of $b_w$ bits and 16-bit activations performs $2MKN$ operations on about $KN\,b_w/8$ bytes when $M$ is small, so its arithmetic intensity is $16M/b_w$ FLOP per byte. It becomes compute-bound at the device's ridge point $R = F/\text{BW}$:

$$M^* = \frac{R\,b_w}{16}, \qquad M^*_\text{mixed-input} = \frac{R\,b_w\,\eta}{16},$$

with $\eta$ the efficiency of a mixed-input kernel ([Chapters 22](./22_why_llms_differ.md) and [41](./41_quantized_kernels.md)).

```python
F, BW = 989e12, 3.35e12; R = F / BW
for name, bw, eta in (("BF16", 16, 1.0), ("W8A16", 8.25, 0.9), ("W4A16", 4.25, 0.85)):
    print(f"H100 {name:6s}: compute-bound from M* = {R * bw * eta / 16:.0f} tokens per GEMM")
```

```text
H100 BF16  : compute-bound from M* = 295 tokens per GEMM
H100 W8A16 : compute-bound from M* = 137 tokens per GEMM
H100 W4A16 : compute-bound from M* = 67 tokens per GEMM
```

## B.10 The cost of constrained grids

**Signed symmetric on a non-negative tensor**: the step is $a/127$ instead of $a/255$, a loss of $20\log_{10}(255/127) = 6.06$ dB. **Power-of-two scales**: rounding $s$ up to $2^{\lceil \log_2 s \rceil}$ multiplies the step by $r = 2^u$, $u \in [0, 1)$; for $\log_2 s$ spread uniformly, the expected loss is $20\log_{10}(2)\,\mathbb{E}[u] = 3.01$ dB and the worst $6.02$ dB ([Chapter 39](./39_deployment_toolchains.md)).

```python
import numpy as np
rng = np.random.default_rng(0)
x = np.maximum(rng.standard_normal(1_000_000), 0); a = x.max()
sq = lambda s, lo, hi: 10 * np.log10(np.mean(x ** 2) / np.mean((x - np.clip(np.round(x / s), lo, hi) * s) ** 2))
print(f"post-ReLU tensor: unsigned {sq(a / 255, 0, 255):.2f} dB, signed symmetric {sq(a / 127, -128, 127):.2f} dB, "
      f"difference {sq(a / 255, 0, 255) - sq(a / 127, -128, 127):.2f} dB (theory {20 * np.log10(255 / 127):.2f})")
u = rng.random(1_000_000); print(f"power-of-two scales: mean loss {np.mean(20 * np.log10(2 ** u)):.2f} dB, worst {20 * np.log10(2):.2f} dB")
```

```text
post-ReLU tensor: unsigned 45.42 dB, signed symmetric 39.38 dB, difference 6.04 dB (theory 6.05)
power-of-two scales: mean loss 3.01 dB, worst 6.02 dB
```

## B.11 KV-cache memory

Each token stores a key and a value per layer and KV head:

$$\text{KV bytes} = 2 \cdot L \cdot n_\text{kv} \cdot d_h \cdot \frac{b_\text{kv}}{8} \cdot \text{context} \cdot \text{batch}.$$

Multi-head latent attention stores one compressed latent per layer instead ([Chapters 7](./07_what_to_quantize.md), [31](./31_kv_cache_quantization.md) and [40](./40_llm_serving_stacks.md)).

```python
for name, L, kv, hd in (("Llama-3.1-8B", 32, 8, 128), ("Llama-3.1-70B", 80, 8, 128), ("Qwen3-32B", 64, 8, 128)):
    per_tok = 2 * L * kv * hd * 2
    print(f"{name:14s} BF16 KV: {per_tok / 1024:.0f} KiB per token, {per_tok * 32768 / 1e9:.1f} GB per 32K-token sequence, FP8 half of that")
```

```text
Llama-3.1-8B   BF16 KV: 128 KiB per token, 4.3 GB per 32K-token sequence, FP8 half of that
Llama-3.1-70B  BF16 KV: 320 KiB per token, 10.7 GB per 32K-token sequence, FP8 half of that
Qwen3-32B      BF16 KV: 256 KiB per token, 8.6 GB per 32K-token sequence, FP8 half of that
```
