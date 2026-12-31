---
title: "Chapter 3 — The Quantization Formula, Derived"
description: "The affine map and its inverse derived from first principles: scale and zero-point, symmetric and asymmetric, signed and restricted ranges, rounding modes, the clipping–rounding U-curve, SQNR and where 6.02b + 1.76 dB breaks, error propagation through a layer, and integer-only inference worked to the last bit."
related:
  - { id: mo-fund, why: "The compact version of this chapter inside the optimization atlas." }
  - { id: mo-calib, why: "How the clip threshold derived here is chosen in practice." }
  - { id: math, why: "Expectations, uniform noise and the algebra used in the derivations." }
---

[← Back to Table of Contents](./README.md)

# Chapter 3 — The Quantization Formula, Derived

> *"Two equations. The rest of the book is about choosing their parameters."*

<div class="rung" data-r="0" data-t="A ruler with too few marks"></div>

## The ruler with only four marks

Imagine you want to tell a friend how tall your toys are, but the only ruler you have is a strange one: it has just **four marks** on it. When you hold a toy against it, you can't say "6.3 centimetres". You can only say which mark the top of the toy is closest to.

That means two kinds of mistakes can happen.

The first mistake happens **between the marks**. A toy that is 6.3 cm tall gets called "6.7 cm", because 6.7 is the closest mark. The mistake is never bigger than half the gap between two marks. If you want smaller mistakes, you need more marks.

The second mistake happens **off the end of the ruler**. If a toy is taller than the ruler, all you can say is "it's at least as tall as the ruler". A 13 cm dinosaur and a 20 cm giraffe both get called "10 cm". If you want fewer of those mistakes, you need a longer ruler.

Here is the catch: your ruler can only have four marks. If you make it longer, the marks spread out and the first kind of mistake gets bigger. If you make it shorter, more toys stick out the top. Choosing how long to make the ruler is a puzzle — and that puzzle is most of what this book is about.

<div class="lab" data-lab="ruler"><noscript>Interactive: toys of different heights measured with a ruler that has 2–32 marks. Shows rounding mistakes and toys that are too tall for the ruler.</noscript></div>

<div class="story"><span class="ct">The whole idea in one breath</span>A computer stores numbers in a few bits, which means it has only a few "marks" to choose from. Quantization is choosing where to put the marks, then calling every number by its closest mark.</div>

<div class="rung" data-r="1" data-t="Grids, staircases and two kinds of error"></div>

## From the ruler to the machine

Everything in the story has an exact counterpart in a neural network. The toys are the numbers inside the network — weights and activations. The ruler is the **range** you decide to cover. The marks are the **levels** your bits can name: $b$ bits name $2^b$ levels. The gap between marks is the **scale** $s$. Where the ruler starts — which mark means "zero" — is the **zero-point** $z$.

<div class="mapping">
<div class="m-h"><span>In the story</span><span></span><span>In the network</span></div>
<div><span class="m-s">a toy's height</span><span class="m-a">→</span><span class="m-t">a real value $x$ (a weight or an activation)</span></div>
<div><span class="m-s">the number of marks</span><span class="m-a">→</span><span class="m-t">$2^b$ levels for $b$ bits</span></div>
<div><span class="m-s">the gap between marks</span><span class="m-a">→</span><span class="m-t">the scale $s$</span></div>
<div><span class="m-s">which mark means "nothing"</span><span class="m-a">→</span><span class="m-t">the zero-point $z$</span></div>
<div><span class="m-s">the mark you read off</span><span class="m-a">→</span><span class="m-t">the integer code $x_q$</span></div>
<div><span class="m-s">the height that mark stands for</span><span class="m-a">→</span><span class="m-t">the dequantized value $\hat{x}$</span></div>
<div><span class="m-s">mistake between marks</span><span class="m-a">→</span><span class="m-t">rounding error, at most $s/2$</span></div>
<div><span class="m-s">toy taller than the ruler</span><span class="m-a">→</span><span class="m-t">clipping error, unbounded</span></div>
</div>

Draw the rule "replace every number by its nearest level" as a graph of output against input and you get a **staircase**. Inside the range the staircase hugs the diagonal; the gap between them is the rounding error, a sawtooth that never exceeds half a step. Outside the range the staircase goes flat; the gap grows without limit, and that is clipping.

The same idea applies to a picture: each pixel's red, green and blue values get rounded to a few allowed levels. With 8 bits per channel you cannot see the difference. With 2 bits smooth skies break into bands — the staircase made visible.

<div class="lab" data-lab="poster"><noscript>Interactive: a painted scene quantized to 1–8 bits per colour channel, with dithering and learned-palette options and PSNR readout.</noscript></div>

Two pictures carry the rest of the chapter. First, **where you put the grid matters**: a grid centred on zero wastes half its levels on data that is never negative. Second, **the two errors trade against each other**: stretching the range to stop clipping spreads the levels and increases rounding error everywhere else. Every calibration algorithm in [Chapter 6](./06_calibration.md) is a different way of settling that trade.

<div class="rung" data-r="2" data-t="The affine map with real numbers"></div>

## The affine map

A uniform quantizer with $b$ bits maps a real number $x$ to an integer code $x_q$, and back to a real approximation $\hat{x}$:

$$x_q = \operatorname{clamp}\!\left(\left\lfloor \frac{x}{s} \right\rceil + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s\,(x_q - z).$$

$\lfloor \cdot \rceil$ is round-half-to-even unless stated otherwise. The integer code range $[q_{\min}, q_{\max}]$ is $[0, 2^b - 1]$ for unsigned codes and $[-2^{b-1}, 2^{b-1} - 1]$ for signed ones. The map is called **affine** because $\hat{x}$ is a linear function of $x_q$ plus an offset; the offset is what the zero-point buys.

### A worked example: four bits over [−0.6, 2.4]

Take activations known to lie in $[\alpha, \beta] = [-0.6, 2.4]$ and quantize them to 4-bit unsigned codes, $[q_{\min}, q_{\max}] = [0, 15]$. The scale spreads the range over the 15 gaps between 16 levels, and the zero-point is the code that lands on real zero:

$$s = \frac{2.4 - (-0.6)}{15} = 0.2, \qquad z = \left\lfloor 0 - \frac{-0.6}{0.2} \right\rceil = 3.$$

| $x$ | $x/s$ | $\lfloor x/s \rceil + z$ | $x_q$ (clamped) | $\hat{x} = s(x_q - z)$ | $\Delta = x - \hat{x}$ | What happened |
|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 1.00 | 5.00 | 8 | 8 | 1.00 | 0.00 | exact: on a level |
| 0.47 | 2.35 | 5 | 5 | 0.40 | +0.07 | rounding, $\lvert\Delta\rvert \le s/2$ |
| 0.00 | 0.00 | 3 | 3 | 0.00 | 0.00 | zero is always exact |
| 2.90 | 14.50 | 17 | 15 | 2.40 | +0.50 | clipped at $\beta$ |
| −0.70 | −3.50 | −1 | 0 | −0.60 | −0.10 | clipped at $\alpha$ (−3.5 rounds to −4, even) |

The last two rows show both errors at once. Rounding never costs more than $s/2 = 0.1$; clipping cost 0.5 on a value only slightly outside the range.

<div class="callout check"><span class="ct">Numerical check</span>Dequantize every code: $\hat{x} \in \{-0.6, -0.4, \dots, 2.4\}$, sixteen values 0.2 apart, the lowest $s(0 - 3) = -0.6 = \alpha$ and the highest $s(15 - 3) = 2.4 = \beta$. The grid covers the range exactly and contains 0.</div>

### Symmetric and asymmetric grids

**Symmetric** quantization fixes $z = 0$ and covers $[-c, c]$ for a clip value $c$, usually $c = \max\lvert x \rvert$. Its scale is $s = c / (2^{b-1} - 1)$. It is the right grid for weights, which are close to zero-centred, and it keeps the zero-point out of the integer arithmetic entirely (see [Section 6](#integer-only-inference-worked-end-to-end)).

**Asymmetric** quantization lets $z$ float so the grid follows the data. For skewed tensors — post-ReLU and post-GELU activations, softmax outputs — a symmetric grid leaves the negative half empty. On the example data, a symmetric 4-bit grid with $c = 2.4$ has $s = 2.4/7 \approx 0.343$; the lowest data value $-0.6$ maps to code $-2$, so codes $-8 \ldots -3$ are never used — six of sixteen levels wasted, and a step 71% larger than the asymmetric one.

<div class="lab" data-lab="quantizer"><noscript>Interactive: data histogram with quantization levels, transfer staircase, error histogram; controls for bit-width, symmetric/asymmetric, restricted range, clipping and rounding mode.</noscript></div>

<details class="walk" id="walk-minmax" data-walk="calib/minmax"><summary>Min–max, per tensor: a conv weight from float32 to int8</summary></details>

### Signed, unsigned and the restricted range

Signed 8-bit codes run from $-128$ to $127$: one more negative code than positive. Many integer pipelines restrict symmetric weights to $[-127, 127]$ instead. The TFLite quantization specification requires exactly this for int8 weights ([TFLite spec](https://ai.google.dev/edge/litert/models/quantization_spec)). Three reasons:

- **Negation is closed.** $-(-128)$ does not fit in int8; $-(-127)$ does. Kernels that negate or take absolute values of codes stay in range.
- **The grid is symmetric.** With $[-127, 127]$ the levels $\pm s, \pm 2s, \ldots$ pair up exactly, so $\hat{x}(-x) = -\hat{x}(x)$.
- **Accumulator bounds tighten slightly.** The worst-case product of two codes is $127 \times 127$ instead of $128 \times 128$, which matters on 16-bit accumulators ([Chapter 1](./01_hardware_and_the_qdq_contract.md)).

The cost is one of 256 levels, about 0.006 bits.

### Rounding modes

| Mode | Rule | Bias on continuous data | Where it is used | Choose this when |
|---|---|:---:|---|---|
| **Half to even** | nearest; ties go to the even integer | none | PyTorch `torch.round`, NumPy, IEEE 754 default | Default for inference |
| **Half away from zero** | nearest; ties go away from 0 | none on continuous data; on exact ties, magnitude bias | C `roundf`, many hand-written kernels | Matching a reference that uses it |
| **Floor / truncate** | drop the fraction | $-s/2$ on average | cheap fixed-point hardware, some legacy DSPs | Never for accuracy; know when a kernel does it |
| **Stochastic** | up with probability equal to the fraction | none in expectation; adds variance | low-precision training, FP8/FP4 gradient paths | Values are accumulated over many steps |
| **Learned** | optimized up/down decision per weight | n/a | AdaRound, [Chapter 11](./11_reconstruction_ptq.md) | You have calibration data and minutes to spend |

Half-to-even and half-away-from-zero agree except on exact ties, which are rare for real-valued data but common when the input is already an integer multiple of $s/2$. That is exactly the case when a toolchain re-quantizes an already-quantized tensor — a frequent source of off-by-one mismatches between frameworks ([Chapter 47](./47_debugging_playbook.md)).

Stochastic rounding exists for one reason: **accumulation**. If a weight receives updates smaller than half a step, round-to-nearest discards every one of them and the weight never moves. Stochastic rounding is unbiased, $\mathbb{E}[\mathrm{SR}(x)] = x$, so many small updates add up correctly on average.

<div class="lab" data-lab="rounding"><noscript>Interactive: accumulating small updates under nearest, stochastic and floor rounding; nearest rounding stagnates when updates are below half a step.</noscript></div>

<div class="callout practice"><span class="ct">In practice</span>For a single inference pass, round to nearest. Stochastic rounding adds variance without removing anything that matters once nothing accumulates. It belongs in training: low-precision optimizer states, gradient quantization, and FP4 training recipes.</div>

<div class="rung" data-r="3" data-t="Deriving every piece, then checking it"></div>

## Deriving scale and zero-point

Take a target real range $[\alpha, \beta]$ with $\alpha \le 0 \le \beta$, and an integer range $[q_{\min}, q_{\max}]$. The affine dequantizer $\hat{x} = s(x_q - z)$ has two unknowns. Require that the end codes land on the ends of the range:

$$s\,(q_{\min} - z) = \alpha, \qquad s\,(q_{\max} - z) = \beta.$$

Subtract the first from the second to eliminate $z$:

$$s\,(q_{\max} - q_{\min}) = \beta - \alpha \quad\Longrightarrow\quad s = \frac{\beta - \alpha}{q_{\max} - q_{\min}}.$$

Substitute back into the first equation:

$$z = q_{\min} - \frac{\alpha}{s}.$$

In general $\alpha/s$ is not an integer, so $z$ is not either. We **round $z$ to an integer** and accept that the grid's ends move by less than $s/2$. This is not cosmetic. With an integer $z$, the code $x_q = z$ dequantizes to $s(z - z) = 0$ exactly, so **real zero is always representable without error**. Zero padding in convolutions, ReLU outputs, attention masks and dropped tokens all produce exact zeros; a zero-point with a fractional part would turn each of them into a small constant bias that accumulates layer after layer. Jacob et al. state this as a hard requirement ([Jacob et al., 2018](https://arxiv.org/abs/1712.05877), §2.1).

The condition $\alpha \le 0 \le \beta$ is what guarantees $z \in [q_{\min}, q_{\max}]$. Calibrators therefore widen any observed range to include zero before computing $s$ and $z$.

**Symmetric is the special case $z = 0$.** Setting $z = 0$ in $s(q_{\max} - z) = \beta$ with $\beta = c$ gives $s = c / q_{\max}$. With signed codes $q_{\max} = 2^{b-1} - 1$, so $s = c / (2^{b-1} - 1)$ — for INT8, $c/127$.

<div class="callout check"><span class="ct">Numerical check</span>$[\alpha, \beta] = [-0.6, 2.4]$, $[q_{\min}, q_{\max}] = [0, 15]$: $s = 3.0 / 15 = 0.2$; $z = 0 - (-0.6)/0.2 = 3$, already an integer. With $\alpha = -0.55$ instead: $z = 2.75 \to 3$, and the bottom of the grid becomes $0.2 \times (0 - 3) = -0.6$, a shift of 0.05 — under $s/2 = 0.1$, as promised.</div>

## Rounding error under the uniform-noise model

Inside the range, $\Delta = x - \hat{x}$ lies in $[-s/2, s/2]$. If the data varies on scales much larger than $s$, the position of $x$ within its step is effectively random, and $\Delta$ is close to uniformly distributed. Its mean is zero and its variance is

$$\mathbb{E}[\Delta^2] = \frac{1}{s}\int_{-s/2}^{s/2} \delta^2\, d\delta = \frac{1}{s}\cdot\frac{2}{3}\left(\frac{s}{2}\right)^3 = \frac{s^2}{12}.$$

This is the single most useful number in the field: **quantization noise power is $s^2/12$**. Halving $s$ — one more bit at a fixed range — quarters it.

### SQNR for a uniform quantizer: 6.02b + 1.76 dB

Define the signal-to-quantization-noise ratio $\mathrm{SQNR} = 10\log_{10}\!\big(\mathbb{E}[x^2] / \mathbb{E}[\Delta^2]\big)$. Drive a $b$-bit quantizer over $[-A, A]$ with a full-scale sine of amplitude $A$. With $2^b$ levels across $2A$, $s = 2A/2^b$, so

$$\mathbb{E}[\Delta^2] = \frac{s^2}{12} = \frac{4A^2}{12\cdot 4^b} = \frac{A^2}{3\cdot 4^b}, \qquad \mathbb{E}[x^2] = \frac{A^2}{2}.$$

$$\mathrm{SQNR} = 10\log_{10}\!\left(\frac{A^2/2}{A^2/(3\cdot 4^b)}\right) = 10\log_{10}(1.5) + b\cdot 20\log_{10} 2 = 1.76 + 6.02\,b \ \text{dB}.$$

The slope, **6.02 dB per bit**, is universal: it comes only from $s \propto 2^{-b}$. The offset depends on the ratio of signal power to the square of the range — the **crest factor** of the data:

| Data, range | Signal power | $s$ | SQNR | Offset |
|---|:---:|:---:|:---:|:---:|
| **Sine**, full scale $\pm A$ | $A^2/2$ | $2A/2^b$ | $1.5 \cdot 4^b$ | +1.76 dB |
| **Uniform** on $\pm A$ | $A^2/3$ | $2A/2^b$ | $4^b$ | 0 dB |
| **Gaussian**, clip at $\pm 3\sigma$ (ignoring clipped tail) | $\sigma^2$ | $6\sigma/2^b$ | $4^b/3$ | −4.77 dB |
| **Gaussian**, clip at $\pm 4\sigma$ | $\sigma^2$ | $8\sigma/2^b$ | $4^b/5.33$ | −7.27 dB |

<div class="lab" data-lab="sqnr"><noscript>Interactive: SQNR against bit-width for several distributions under min–max and MSE-optimal clipping, against the 6.02b + 1.76 dB line.</noscript></div>

### Why the formula breaks

Three assumptions hide inside $s^2/12$, and real tensors break all three.

1. **Enough levels.** The uniform model needs the data to vary over many steps. At 2–3 bits it does not: the error is correlated with the signal, its distribution is far from uniform, and SQNR falls below the line. Widrow's quantization theorem makes this precise — the noise is exactly uniform and independent of the signal when the signal's characteristic function is band-limited relative to $2\pi/s$, and only approximately so otherwise ([Widrow & Kollár, 2008](https://doi.org/10.1017/CBO9780511754661)).
2. **No clipping.** The derivation ignores values outside the range. Real activations have tails, and the clipped mass adds error that $s^2/12$ does not count.
3. **A range matched to the data.** With min–max on heavy-tailed data, the range is set by one extreme value; the crest factor is huge and the offset collapses by tens of dB. That is the outlier problem of [Chapter 15](./15_outliers.md) in one sentence.

## The clipping–rounding trade-off

Choose a symmetric clip $c$. The quantizer has $2^b$ levels across $2c$, so $s \approx 2c/2^b$. The mean squared error splits into the in-range rounding part and the clipped tail:

$$\mathrm{MSE}(c) = \underbrace{\frac{c^2}{3\cdot 4^{b}}\,P(\lvert x\rvert \le c)}_{\text{rounding}} \;+\; \underbrace{2\int_c^{\infty} (x - c)^2\, p(x)\, dx}_{\text{clipping}}.$$

The rounding term grows as $c^2$; the clipping term falls as $c$ grows. The sum is a U-shaped curve with a single minimum. Differentiating and setting the derivative to zero gives the optimal clip for any density; Banner et al. did this in closed form for Laplace and Gaussian priors ([ACIQ, 2019](https://arxiv.org/abs/1810.05723)). For a Laplace density with scale $\beta_L$, the clipping term is $2\beta_L^2 e^{-c/\beta_L}$, and

$$\frac{\partial}{\partial c}\left[\frac{c^2}{3\cdot 4^b} + 2\beta_L^2 e^{-c/\beta_L}\right] = \frac{2c}{3\cdot 4^b} - 2\beta_L e^{-c/\beta_L} = 0,$$

which has no closed form in $c$ but solves numerically in one line.

| Bits | Optimal $c$, Laplace | Optimal $c$, Gaussian |
|:---:|:---:|:---:|
| 2 | $2.83\,\beta_L$ | $1.71\,\sigma$ |
| 3 | $3.90\,\beta_L$ | $2.15\,\sigma$ |
| 4 | $5.03\,\beta_L$ | $2.56\,\sigma$ |
| 8 | $9.90\,\beta_L$ | $3.93\,\sigma$ |

These match the ACIQ paper's table to the second decimal (the paper reports 3.89 and 9.89, rounding differently); the values here were computed by the golden-section search in `assets/js/ql-core.js`, checked in `tools/test_labs.js`.

<div class="lab" data-lab="ucurve"><noscript>Interactive: MSE against clip threshold, split into clipping and rounding parts, with the optimum and the ACIQ prediction marked.</noscript></div>

Read the table as the chapter's central law: **the fewer the bits, the harder you should clip.** At 8 bits the grid is fine enough that the tail is worth keeping; at 2 bits most of the range is better spent on the bulk of the distribution.

## Error propagation through one linear layer

A linear layer computes $y = \sum_{k=1}^{K} w_k x_k$. Quantize both operands: $\hat{w}_k = w_k - \Delta w_k$ and $\hat{x}_k = x_k - \Delta x_k$. Then

$$y - \hat{y} = \sum_k \left(w_k \Delta x_k + x_k \Delta w_k - \Delta w_k \Delta x_k\right).$$

Assume weights, activations and both errors are zero-mean and mutually independent, with variances $\sigma_w^2, \sigma_x^2, \sigma_{\Delta w}^2, \sigma_{\Delta x}^2$, and drop the second-order product. The output signal and error powers are

$$\mathbb{E}[y^2] = K\sigma_w^2\sigma_x^2, \qquad \mathbb{E}[(y-\hat{y})^2] \approx K\left(\sigma_w^2\sigma_{\Delta x}^2 + \sigma_x^2\sigma_{\Delta w}^2\right).$$

Divide, and the $K$ cancels:

$$\frac{1}{\mathrm{SQNR}_y} \approx \frac{1}{\mathrm{SQNR}_w} + \frac{1}{\mathrm{SQNR}_x}.$$

Two consequences. First, **the dot-product length does not matter** under these assumptions: a 4096-wide layer is no worse than a 64-wide one. Second, **the worse operand dominates**: combining a 39 dB weight with a 13 dB activation gives a 13 dB output, not 26. This is why W4A8 behaves like its 4-bit side and why fixing activations (outliers, [Chapter 15](./15_outliers.md)) and fixing weights (GPTQ, [Chapter 24](./24_gptq.md)) are separate problems with separate tools.

```python
import numpy as np
rng = np.random.default_rng(0)
K, N = 4096, 2000
W = rng.standard_normal((256, K)) * 0.02
X = rng.standard_normal((K, N))

def q(a, b):                       # symmetric, per-tensor, restricted range
    s = np.abs(a).max() / (2 ** (b - 1) - 1)
    return np.clip(np.round(a / s), -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1) * s

def sqnr(a, ah):
    return 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())

for bw, bx in [(8, 8), (4, 8), (8, 4), (4, 4)]:
    Wh, Xh = q(W, bw), q(X, bx)
    sw, sx, sy = sqnr(W, Wh), sqnr(X, Xh), sqnr(W @ X, Wh @ Xh)
    pred = -10 * np.log10(10 ** (-sw / 10) + 10 ** (-sx / 10))
    print(f"W{bw}A{bx}: SQNR_w {sw:5.2f}  SQNR_x {sx:5.2f}  SQNR_y {sy:5.2f}  predicted {pred:5.2f} dB")
```

```text
W8A8: SQNR_w 38.90  SQNR_x 38.30  SQNR_y 35.61  predicted 35.58 dB
W4A8: SQNR_w 13.72  SQNR_x 38.30  SQNR_y 13.73  predicted 13.71 dB
W8A4: SQNR_w 38.90  SQNR_x 13.12  SQNR_y 13.13  predicted 13.11 dB
W4A4: SQNR_w 13.72  SQNR_x 13.12  SQNR_y 10.33  predicted 10.40 dB
```

The independence assumption fails in two well-known ways: when activation errors are correlated across channels (outlier channels push the same error into every output), and when weight errors are correlated with the inputs that multiply them — which is exactly what GPTQ exploits by shaping the error with the input covariance.

## Integer-only inference, worked end to end

The point of quantization on most accelerators is that the arithmetic itself runs on integers. Jacob et al. derived how ([2018](https://arxiv.org/abs/1712.05877)); every INT8 runtime since — TFLite, gemmlowp, CMSIS-NN, QNN, TensorRT — implements a variant.

### The derivation

Write the three tensors of a matrix multiplication $Y = WX$ in quantized form, each with its own scale and zero-point: $x = s_x(x_q - z_x)$, $w = s_w(w_q - z_w)$, $y = s_y(y_q - z_y)$. For one output,

$$s_y(y_q - z_y) = \sum_{k=1}^{K} s_w(w_{q,k} - z_w)\; s_x(x_{q,k} - z_x).$$

Move the scales to one side:

$$y_q = z_y + \underbrace{\frac{s_w s_x}{s_y}}_{M} \sum_{k=1}^{K} (w_{q,k} - z_w)(x_{q,k} - z_x).$$

Everything inside the sum is an integer. Expanding it:

$$\sum_k (w_{q,k} - z_w)(x_{q,k} - z_x) = \underbrace{\sum_k w_{q,k} x_{q,k}}_{\text{INT8 GEMM}} - z_x \underbrace{\sum_k w_{q,k}}_{\text{offline}} - z_w \underbrace{\sum_k x_{q,k}}_{\text{per input, at run time}} + K z_w z_x.$$

The activation zero-point $z_x$ costs a precomputed correction; a **weight** zero-point $z_w$ costs a sum over every input at run time. That asymmetry is why nearly every integer pipeline uses **symmetric weights** ($z_w = 0$) and asymmetric or symmetric activations.

**Bias** is added inside the accumulator. Because the accumulator is in units of $s_w s_x$, the bias is quantized to int32 with scale $s_b = s_w s_x$ and zero-point 0 — it needs no scale of its own, and at 32 bits its rounding error is negligible.

**The multiplier** $M = s_w s_x / s_y$ is the only real number left, and it is not executed as a float either. Write $M = M_0 \cdot 2^{-n}$ with $M_0 \in [0.5, 1)$, store $M_0$ as a 31-bit fixed-point integer, and the requantization becomes an integer multiply, a rounding right shift, and an add of $z_y$. [Chapter 1](./01_hardware_and_the_qdq_contract.md) covers the three hardware realizations of this step.

### The full pipeline with real numbers

The code below runs one 4-input, 3-output layer through exactly this arithmetic — uint8 asymmetric activations, int8 symmetric weights, int32 bias, int32 accumulation, a Q31 fixed-point multiplier — and compares against the float result.

<details class="code-fold" markdown="1">
<summary>Integer-only linear layer, checked against FP32 (44 lines)</summary>

```python
import numpy as np

def qparams(lo, hi, qmin, qmax):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    s = (hi - lo) / (qmax - qmin)
    z = int(np.clip(np.round(qmin - lo / s), qmin, qmax))
    return s, z

def quantize_multiplier(M):            # M = M0 * 2^-shift, M0 in [2^30, 2^31)
    m, e = np.frexp(M)                 # M = m * 2^e, m in [0.5, 1)
    M0 = int(np.round(m * (1 << 31)))
    if M0 == 1 << 31: M0, e = M0 // 2, e + 1
    return M0, -e

def requant(acc, M0, shift):           # gemmlowp: SRDHM then rounding shift
    prod = acc * M0
    nudge = (1 << 30) if prod >= 0 else 1 - (1 << 30)
    high = int((prod + nudge) / (1 << 31))
    mask, rem = (1 << shift) - 1, high & ((1 << shift) - 1)
    return (high >> shift) + (1 if rem > (mask >> 1) + (high < 0) else 0)

x = np.array([0.62, -0.31, 1.27, 0.05])
W = np.array([[0.41, -0.83, 0.22, 0.95],
              [-0.36, 0.54, 0.71, -0.12],
              [0.88, 0.19, -0.47, 0.33]])
b = np.array([0.10, -0.25, 0.05])
y = W @ x + b

sx, zx = qparams(x.min(), x.max(), 0, 255)            # uint8, asymmetric
sw = np.abs(W).max() / 127                            # int8, symmetric, z_w = 0
sy, zy = qparams(y.min(), y.max(), 0, 255)            # output range from calibration

xq = np.clip(np.round(x / sx) + zx, 0, 255).astype(np.int64)
wq = np.clip(np.round(W / sw), -127, 127).astype(np.int64)
bq = np.round(b / (sx * sw)).astype(np.int64)          # int32 bias at scale sx*sw
acc = wq @ (xq - zx) + bq                             # int32 accumulate
M0, shift = quantize_multiplier(sx * sw / sy)
yq = np.array([np.clip(requant(int(a), M0, shift) + zy, 0, 255) for a in acc])
yhat = sy * (yq - zy)

print("s_x, z_x =", round(sx, 6), zx, "  s_w =", round(sw, 6), "  s_y, z_y =", round(sy, 6), zy)
print("x_q =", xq, "  w_q row 0 =", wq[0], "  b_q =", bq)
print("acc (int32) =", acc, "  M =", round(sx * sw / sy, 8), "-> M0 =", M0, "shift =", shift)
print("y_q =", yq)
print("y_hat =", np.round(yhat, 4), "  y =", np.round(y, 4))
print("max |y_hat - y| =", round(np.abs(yhat - y).max(), 5), " vs output step s_y =", round(sy, 5))
```

```text
s_x, z_x = 0.006196 50   s_w = 0.00748   s_y, z_y = 0.003851 11
x_q = [150   0 255  58]   w_q row 0 = [  55 -111   29  127]   b_q = [ 2158 -5394  1079]
acc (int32) = [20169  5553  -934]   M = 0.01203431 -> M0 = 1653983222 shift = 6
y_q = [254  78   0]
y_hat = [ 0.9359  0.258  -0.0424]   y = [ 0.9384  0.2551 -0.0437]
max |y_hat - y| = 0.00294  vs output step s_y = 0.00385
```

</details>

<div class="lab" data-lab="intpipe"><noscript>Interactive: the integer-only pipeline for a small linear layer with editable inputs: input codes, int8 weights, int32 bias and accumulators, fixed-point multiplier and output codes.</noscript></div>

<div class="callout check"><span class="ct">Numerical check</span>The integer path lands within 0.0029 of the FP32 result, under one output step ($s_y = 0.0039$). That error is the rounding of $x$, $W$ and $y$ themselves; the int32 bias and the Q31 multiplier ($M = 0.01203431 = 1653983222 \cdot 2^{-31} \cdot 2^{-6}$) contribute nothing visible at four decimal places. Note that $y_0$ sits at code 254 — the output range here was set from this one input, so it is almost saturated.</div>

<details class="walk" id="walk-intconv" data-walk="calib/intconv"><summary>PTQ end to end: one convolution executed with integers only</summary></details>

<div class="rung" data-r="4" data-t="Code, libraries and the bugs that bite"></div>

## The formula in PyTorch

PyTorch exposes the affine map directly. `torch.fake_quantize_per_tensor_affine` performs quantize-then-dequantize in floating point — the "simulated" lifecycle of [Chapter 1](./01_hardware_and_the_qdq_contract.md). `torch.quantize_per_tensor` produces a real quantized tensor that stores codes.

```python
# no-run
import torch
x = torch.tensor([1.00, 0.47, 0.00, 2.90, -0.70])
s, z = 0.2, 3
fq = torch.fake_quantize_per_tensor_affine(x, s, z, quant_min=0, quant_max=15)   # 4-bit grid, float32 out
print(fq)                     # tensor([ 1.0000,  0.4000,  0.0000,  2.4000, -0.6000])
xq = torch.quantize_per_tensor(x[:3], scale=s, zero_point=z, dtype=torch.quint8)  # real uint8 codes
print(xq.int_repr())          # tensor([8, 5, 3], dtype=torch.uint8)
```

The fake-quant row matches the worked-example table: `quant_min`/`quant_max` of 0/15 make it a 4-bit quantizer even though its output is float32. The `quint8` tensor stores the same codes as real bytes, but with 256 codes instead of 16 — same formula, different $q_{\max}$. (The example avoids 2.90 for `quint8`: $2.90/0.2$ lands exactly on a rounding tie in float32 arithmetic, and whether it becomes 17 or 18 depends on how the kernel computes the division — a preview of the bit-exactness problems in [Chapter 47](./47_debugging_playbook.md).)

## The bugs that bite

<div class="callout pitfall"><span class="ct">Zero-point in the wrong dtype</span>Storing $z$ in int8 when the codes are uint8 (or the reverse) silently shifts every value by 128 codes. Accuracy collapses to chance. If a quantized model is <em>completely</em> broken rather than slightly worse, check dtypes before anything else.</div>

<div class="callout pitfall"><span class="ct">Clamping before adding z</span>The order is round, add $z$, then clamp. Clamping $\lfloor x/s \rceil$ to $[q_{\min}, q_{\max}]$ and then adding $z$ shifts the valid range by $z$ codes and clips the wrong end.</div>

<div class="callout pitfall"><span class="ct">Rounding mode mismatch</span><code>torch.round</code> and NumPy round half to even; C <code>roundf</code> and many DSP intrinsics round half away from zero; some fixed-point units truncate. On already-quantized inputs, ties are common and the outputs disagree by one code. That is enough to fail a bit-exact comparison between a framework and an exported runtime.</div>

<div class="callout pitfall"><span class="ct">A range that excludes zero</span>Feeding $[\alpha, \beta] = [0.3, 2.4]$ straight into the formula gives $z = -1.6 \to -2$, outside $[0, 15]$. Every calibrator must widen the range to include 0 first.</div>

<div class="callout hw"><span class="ct">Hardware reality</span>The affine map is the same everywhere, but what is <em>allowed</em> differs: some NPUs accept only symmetric activations, only per-tensor weight scales, or only power-of-two scales. The formula in this chapter is the superset; [Chapter 1](./01_hardware_and_the_qdq_contract.md) and [Appendix D](./appendix_d_hardware_matrix.md) list the restrictions per target.</div>

<div class="rung" data-r="5" data-t="Where the formula is being bent"></div>

## Beyond the uniform affine map

The affine map is a choice, and research keeps relaxing its assumptions.

- **Non-uniform grids.** When the data is far from uniform, levels should be denser where the data is. NF4 places 16 levels at Gaussian quantiles; Lloyd–Max and k-means learn them; lattice and trellis codebooks (QuIP#, QTIP) quantize vectors instead of scalars. The cost is that dequantization becomes a table lookup. [Chapter 16](./16_nonuniform_and_codebook.md).
- **Learned rounding and learned scales.** AdaRound treats each up/down decision as a variable to optimize; LSQ makes $s$ a trainable parameter with its own gradient. The formula stays, but nothing in it is chosen by a closed-form rule any more. [Chapters 11](./11_reconstruction_ptq.md) and [12](./12_qat_foundations.md).
- **Two-level and micro-scaled grids.** MXFP4 and NVFP4 put a shared scale on every 32 or 16 values, and the scale itself is quantized (E8M0 or E4M3). The "scale" in the formula becomes a quantized tensor of its own. [Chapters 4](./04_granularity.md) and [29](./29_fp8_and_fp4.md).
- **Stochastic rounding inside training.** Fully quantized FP4 training recipes use stochastic rounding on gradients while keeping round-to-nearest on the forward path, because only the gradient path accumulates ([Chapter 29](./29_fp8_and_fp4.md)).

<div class="callout frontier"><span class="ct">Open question</span>The uniform-noise model underlies most sensitivity analysis — Hessian-weighted error estimates, mixed-precision search, error-propagation bounds — yet at 2–4 bits it is visibly wrong: errors correlate with the signal and with each other. Better error models at very low bit-widths, especially for the correlated activation errors of LLMs, remain an open problem.</div>

<div class="rung-end"></div>

## Key Takeaways

- Quantization is the affine map $x_q = \operatorname{clamp}(\lfloor x/s \rceil + z, q_{\min}, q_{\max})$ and its inverse $\hat{x} = s(x_q - z)$; every method in this book chooses $s$, $z$, the rounding and the format.
- $s = (\beta - \alpha)/(q_{\max} - q_{\min})$ and $z = q_{\min} - \alpha/s$, rounded to an integer so that real zero is exactly representable — a correctness requirement, not a convenience.
- Symmetric weights keep the zero-point out of the integer GEMM; asymmetric activations stop half the codes being wasted on skewed data.
- In-range rounding noise has power $s^2/12$, giving 6.02 dB per bit; the offset depends on the crest factor, which is why heavy tails and outliers cost tens of dB.
- Clipping and rounding error trade against each other, and the optimal clip moves inward as bits decrease (Laplace: 9.90 $\beta_L$ at 8 bits, 2.83 $\beta_L$ at 2 bits).
- Through a linear layer, $1/\mathrm{SQNR}_y \approx 1/\mathrm{SQNR}_w + 1/\mathrm{SQNR}_x$: the worse operand sets the output quality.
- Integer-only inference needs one real multiplier per layer, $M = s_w s_x / s_y$, and even that runs as an int32 multiply and a shift.

## Check yourself

<details class="check"><summary>Why must the zero-point be an integer?</summary><p>So that the code $x_q = z$ dequantizes to exactly 0. Zero padding, ReLU outputs and masks produce exact zeros; a fractional zero-point would turn them into a constant error that accumulates through layers.</p></details>

<details class="check"><summary>A 4-bit symmetric quantizer covers ±2.4. What is the worst-case rounding error, and what is the noise power under the uniform model?</summary><p>$s = 2.4/7 \approx 0.343$, so the worst case is $s/2 \approx 0.171$ and the noise power is $s^2/12 \approx 0.0098$.</p></details>

<details class="check"><summary>Weights quantize at 40 dB SQNR, activations at 20 dB. Roughly what is the output SQNR?</summary><p>$1/(10^{-4} + 10^{-2}) \approx 99$, about 19.96 dB — essentially the activation's 20 dB.</p></details>

<details class="check"><summary>Why do almost all integer GEMMs use symmetric weights?</summary><p>A weight zero-point adds a term $z_w \sum_k x_{q,k}$ that must be computed for every input at run time; an activation zero-point only needs $z_x \sum_k w_{q,k}$, which is precomputed offline.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | The affine scheme, exact zero, integer-only GEMM, int32 bias, fixed-point multiplier |
| Post-training 4-bit quantization of convolution networks for rapid-deployment (ACIQ) | Banner, Nahshan, Soudry, 2019 | [arXiv:1810.05723](https://arxiv.org/abs/1810.05723) | MSE as clipping plus rounding; optimal clip ratios for Laplace and Gaussian priors |
| Quantization Noise: Roundoff Error in Digital Computation, Signal Processing, Control, and Communications | Widrow & Kollár, 2008 | [Cambridge UP](https://doi.org/10.1017/CBO9780511754661) | The quantization theorem: when the uniform-noise model is exact |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | Notation, symmetric vs asymmetric cost in the GEMM, rounding conventions |
| Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation | Wu et al. (NVIDIA), 2020 | [arXiv:2004.09602](https://arxiv.org/abs/2004.09602) | Restricted range, calibration choices, empirical INT8 accuracy |
| LiteRT (TFLite) 8-bit quantization specification | Google | [ai.google.dev](https://ai.google.dev/edge/litert/models/quantization_spec) | int8 weights restricted to [−127, 127], zero-point conventions |
| gemmlowp: low-precision matrix multiplication | Google | [github.com/google/gemmlowp](https://github.com/google/gemmlowp) | SaturatingRoundingDoublingHighMul and RoundingDivideByPOT |
| IEEE Standard for Floating-Point Arithmetic (IEEE 754-2019) | IEEE | [doi:10.1109/IEEESTD.2019.8766229](https://doi.org/10.1109/IEEESTD.2019.8766229) | Round-half-to-even as the default rounding |
