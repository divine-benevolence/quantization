---
title: "Chapter 2 — Number Formats & Bit Layouts"
description: "Every format a quantized network meets — FP32, TF32, BF16, FP16, FP8 E4M3/E5M2 and their FNUZ variants, FP6, FP4 E2M1, E8M0 and UE4M3 scales, INT8/INT4, NF4, ternary — with exact bit layouts, ranges and precision; floating point vs integer error, derived; and the micro-scaling formats MXFP4 and NVFP4."
related:
  - { id: mo-formats, why: "The same formats from the optimization-atlas side, with its own format lab." }
  - { id: langmod-dtypes, why: "FP32 to FP4 from the LLM training and serving side." }
  - { id: chips, why: "How these formats are implemented in silicon." }
---

[← Back to Table of Contents](./README.md)

# Chapter 2 — Number Formats & Bit Layouts

> *"A format is a decision about which numbers you are willing to lose."*

<div class="rung" data-r="0" data-t="Writing numbers in a tiny box"></div>

## A box with eight slots

Suppose every number you write down has to fit in a box with exactly eight slots, and each slot holds a single 0 or 1. You can't write more. How should you use the slots?

**Plan one: count.** Use all eight slots to count, like an odometer. You can write every whole number from 0 to 255 (or from −128 to 127 if one slot says "minus"). Every step is the same size: from 6 to 7 is the same as from 200 to 201. But you can't write 0.5, and you can't write a million.

**Plan two: a size and some detail.** Use a few slots to say *how big* the number is — like "it's in the thousands" or "it's a tiny fraction" — and the rest to say *which* number of that size. Now you can write tiny numbers and huge numbers, but each one is only roughly right. 1003 and 1007 might look the same, because at the size of "thousands" you only have a few slots left for detail.

**Plan three: a shared size.** Write a list of numbers that are all about the same size. Say the size *once* at the top of the list, then use all eight slots of each number for detail. You get both: the range of plan two and the detail of plan one.

Every number format in this chapter is one of these three plans: integers count, floating-point numbers store a size and some detail, and block formats share the size across a group.

<div class="rung" data-r="1" data-t="Even marks, stretched marks, and a shared zoom"></div>

## Three kinds of ruler

Back to the ruler of [Chapter 3](./03_the_quantization_formula.md). An **integer** format is a ruler with evenly spaced marks: the gap between neighbours is always the same. A **floating-point** format is a ruler whose marks get further apart as you move away from zero — dense near zero, sparse far out — so that the gap is always about the same *fraction* of the number. A **block-scaled** format is an even or float ruler with a zoom knob, and each small group of numbers turns the knob for itself.

<div class="mapping">
<div class="m-h"><span>Plan</span><span></span><span>Format family</span></div>
<div><span class="m-s">count with every slot</span><span class="m-a">→</span><span class="m-t">INT8, INT4, UINT4: uniform grid, needs a scale $s$ from outside</span></div>
<div><span class="m-s">a size plus some detail</span><span class="m-a">→</span><span class="m-t">FP32, BF16, FP16, FP8, FP6, FP4: exponent bits (range) + mantissa bits (precision)</span></div>
<div><span class="m-s">a list of special values</span><span class="m-a">→</span><span class="m-t">NF4, IQ4_NL, ternary: a lookup table of levels</span></div>
<div><span class="m-s">say the size once per group</span><span class="m-a">→</span><span class="m-t">MXFP8/6/4, NVFP4, GGUF blocks: element format + shared block scale</span></div>
</div>

The single most useful fact about the difference: an integer grid has a constant **absolute** error, so it is excellent when values are similar in size and poor when a few are much larger than the rest; a float grid has a constant **relative** error, so it is mediocre everywhere and never catastrophic.

<div class="lab" data-lab="ladder"><noscript>Interactive: relative step size against magnitude for FP32, BF16, FP16, FP8, FP6, FP4, INT8 and INT4 on one logarithmic axis.</noscript></div>

<div class="rung" data-r="2" data-t="Every format, bit by bit"></div>

## The layouts

<div class="bitrows">
<div class="bitrow"><span class="bn">FP32</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>±3.4e38 · ε 2⁻²³</span></div>
<div class="bitrow"><span class="bn">TF32</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>FP32 range, FP16 precision (19 bits used)</span></div>
<div class="bitrow"><span class="bn">BF16</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>±3.4e38 · ε 2⁻⁷</span></div>
<div class="bitrow"><span class="bn">FP16</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>±65 504 · ε 2⁻¹⁰</span></div>
<div class="bitrow"><span class="bn">FP8 E4M3</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>±448 · ε 2⁻³</span></div>
<div class="bitrow"><span class="bn">FP8 E5M2</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i></span><span>±57 344 · ε 2⁻²</span></div>
<div class="bitrow"><span class="bn">FP6 E3M2</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i></span><span>±28</span></div>
<div class="bitrow"><span class="bn">FP6 E2M3</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="m"></i><i class="m"></i><i class="m"></i></span><span>±7.5</span></div>
<div class="bitrow"><span class="bn">FP4 E2M1</span><span class="bits"><i class="s"></i><i class="e"></i><i class="e"></i><i class="m"></i></span><span>±6</span></div>
<div class="bitrow"><span class="bn">E8M0</span><span class="bits"><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i><i class="e"></i></span><span>2⁻¹²⁷ … 2¹²⁷, scale only</span></div>
<div class="bitrow"><span class="bn">INT8</span><span class="bits"><i class="v"></i><i class="v"></i><i class="v"></i><i class="v"></i><i class="v"></i><i class="v"></i><i class="v"></i><i class="v"></i></span><span>−128 … 127</span></div>
<div class="bitrow"><span class="bn">INT4</span><span class="bits"><i class="v"></i><i class="v"></i><i class="v"></i><i class="v"></i></span><span>−8 … 7</span></div>
<div class="bitrow"><span class="bn">NF4</span><span class="bits"><i class="x"></i><i class="x"></i><i class="x"></i><i class="x"></i></span><span>16 table entries</span></div>
<div class="bitrow"><span class="bn">Ternary</span><span class="bits"><i class="x"></i><i class="x"></i></span><span>{−1, 0, 1} (1.58 bits of information)</span></div>
<div class="bitlegend"><span class="s">sign</span><span class="e">exponent</span><span class="m">mantissa</span><span class="v">two's-complement integer</span><span class="x">index into a table</span></div></div>

### Floating point: what the bits mean

A float with $e$ exponent bits, $m$ mantissa bits and bias $\beta = 2^{e-1} - 1$ encodes sign $S$, exponent field $E$ and mantissa field $M$ as

$$v = (-1)^S \times \begin{cases} 2^{E - \beta}\,\left(1 + \dfrac{M}{2^m}\right) & 1 \le E \le E_{\max} \quad\text{(normal)} \\[2mm] 2^{1 - \beta}\,\dfrac{M}{2^m} & E = 0 \quad\text{(subnormal, including 0)} \end{cases}$$

Which values of the top exponent are reserved for infinity and NaN is where formats differ, and it decides their maximum.

<div class="lab" data-lab="formats"><noscript>Interactive: choose any format, click individual bits to toggle them and see the decoded value and its class; encode a real number and see the nearest representable value and error; view every representable value on a number line.</noscript></div>

### The 8-bit floats: E4M3 and E5M2

FP8 comes in two layouts, standardized in the NVIDIA/Arm/Intel proposal and adopted by OCP ([Micikevicius et al., 2022](https://arxiv.org/abs/2209.05433)):

- **E4M3** (bias 7) trades range for precision. It follows the *FN* convention ("finite, NaN"): there is no infinity, and only the patterns `S.1111.111` are NaN. That frees exponent 1111 for ordinary values, so the largest finite value is `0.1111.110` $= 2^{15-7} \times 1.75 = 448$. Without the FN trick the maximum would be 240.
- **E5M2** (bias 15) keeps IEEE conventions — infinities at `S.11111.00`, NaNs above — and reaches $2^{15} \times 1.75 = 57{,}344$ with only two mantissa bits. It is the gradient format: gradients span more dynamic range and tolerate less precision.

AMD's MI300 implemented **FNUZ** variants ("finite, NaN, unsigned zero"): no negative zero (that pattern becomes the single NaN) and the bias increased by one. E4M3FNUZ therefore tops out at 240, not 448, and the same bits decode to *half* the OCP value. Mixing checkpoints between the two conventions without conversion silently halves or doubles every weight.

<details class="walk" id="walk-fp8" data-walk="qat/fp8"><summary>Casting to FP8 (E4M3): sign, exponent, mantissa</summary></details>

### FP6 and FP4

The OCP MX specification adds **FP6** in two flavours, E3M2 (max 28) and E2M3 (max 7.5), and **FP4 E2M1**, which has no infinity, no NaN and exactly fifteen distinct values:

$$\text{E2M1} = \{0,\ \pm 0.5,\ \pm 1,\ \pm 1.5,\ \pm 2,\ \pm 3,\ \pm 4,\ \pm 6\}.$$

Fifteen values cannot cover a tensor's range on their own. FP4 is only usable with a fine-grained scale, which is what MXFP4 and NVFP4 add (below).

### Integers, tables and the scale-only formats

INT8 and INT4 are two's complement ($[-2^{b-1}, 2^{b-1}-1]$); UINT4 codes with a zero-point are how GPTQ and AWQ store weights. **NF4** is not arithmetic at all: a 4-bit index into sixteen fixed levels, scaled per block ([Chapter 16](./16_nonuniform_and_codebook.md) builds it from Gaussian quantiles). **E8M0** is an exponent with no sign and no mantissa — every value is a power of two from $2^{-127}$ to $2^{127}$, plus one NaN — used only as the MX block scale. **UE4M3** is E4M3 with the sign bit unused, the NVFP4 block scale.

### The format table

| Format | Bits | Max normal | Min normal | Min subnormal | Relative step $2^{-m}$ | Finite values | Where it is used |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **FP32** | 32 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | $1.4 \times 10^{-45}$ | $1.2 \times 10^{-7}$ | ~$4.3 \times 10^9$ | master weights, accumulation |
| **TF32** | 19 (in 32) | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | — | $9.8 \times 10^{-4}$ | — | Ampere+ FP32 matmul inputs |
| **BF16** | 16 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | $9.2 \times 10^{-41}$ | $7.8 \times 10^{-3}$ | 65,279 | training and serving default |
| **FP16** | 16 | 65,504 | $6.1 \times 10^{-5}$ | $6.0 \times 10^{-8}$ | $9.8 \times 10^{-4}$ | 63,487 | inference, scales |
| **FP8 E4M3 (FN)** | 8 | 448 | $2^{-6} = 0.0156$ | $2^{-9} = 0.00195$ | 0.125 | 253 | FP8 weights/activations, NVFP4 scales |
| **FP8 E5M2** | 8 | 57,344 | $6.1 \times 10^{-5}$ | $1.5 \times 10^{-5}$ | 0.25 | 247 | FP8 gradients |
| **FP8 E4M3 FNUZ** | 8 | 240 | $2^{-7}$ | $2^{-10}$ | 0.125 | 255 | AMD MI300 |
| **FP6 E3M2** | 6 | 28 | 0.25 | 0.0625 | 0.25 | 63 | MXFP6 |
| **FP6 E2M3** | 6 | 7.5 | 1 | 0.125 | 0.125 | 63 | MXFP6 |
| **FP4 E2M1** | 4 | 6 | 1 | 0.5 | 0.5 | 15 | MXFP4, NVFP4 elements |
| **E8M0** | 8 | $2^{127}$ | $2^{-127}$ | — | n/a (powers of 2) | 255 | MX block scales |
| **INT8** | 8 | 127 | — | — | $1/\lvert x_q \rvert$ | 256 | CNN PTQ, W8A8 |
| **INT4** | 4 | 7 | — | — | $1/\lvert x_q \rvert$ | 16 | weight-only LLMs |
| **NF4** | 4 | 1 (×scale) | — | — | varies | 16 | QLoRA |

All float rows were checked against `ml_dtypes.finfo` and against the decoder in this book's `ql-core.js`. "Finite values" counts distinct values including zero once.

## Saturation, wrap-around and the cast that returns NaN

Converting a number larger than the format's maximum can do three different things depending on the format and the conversion routine:

| Behaviour | Example | Who does this | Choose this when |
|---|---|---|---|
| **Saturate** | 1000 → 448 in E4M3 | CUDA `__nv_cvt_float_to_fp8` with `__NV_SATFINITE`, TensorRT, most quantize kernels | Always, for activations and weights |
| **Overflow to Inf/NaN** | 1000 → NaN in E4M3FN; $10^6$ → Inf in E5M2 | `ml_dtypes` casts, most framework `.to(fp8)` casts | Never in inference; a sign you forgot to scale |
| **Wrap** | 130 → −126 in int8 | C integer casts without clamping | Never; the classic accumulator bug |

The middle row is a trap: a plain cast to FP8 is **not** a quantizer. TorchAO wraps every FP8 cast in an explicit clamp to the format's maximum for this reason. Integer quantizers clamp in the formula itself ([Chapter 3](./03_the_quantization_formula.md)); float quantizers must do it by hand.

```python
import numpy as np, ml_dtypes
x = np.array([300.0, 448.0, 464.0, 1000.0], np.float32)
print("E4M3FN cast:", x.astype(ml_dtypes.float8_e4m3fn))
print("E4M3FN after clamp:", np.clip(x, -448, 448).astype(ml_dtypes.float8_e4m3fn))
print("E5M2 cast of 1e6:", np.array([1e6], np.float32).astype(ml_dtypes.float8_e5m2))
```

```text
E4M3FN cast: [288 448 448 nan]
E4M3FN after clamp: [288 448 448 448]
E5M2 cast of 1e6: [inf]
```

Note 300 → 288: with three mantissa bits, the representable values between 256 and 448 are 256, 288, 320, 352, 384, 416, 448 — steps of 32. And 464 rounds *down* to 448, because the next code up, 480, would be `0.1111.111`, which is NaN.

## Micro-scaling: MXFP and NVFP4

Block-scaled formats attach one scale to a small block of elements. Two families dominate in 2026:

| Format | Block | Element | Scale | Effective bits | Max per block | Hardware | Choose this when |
|---|:---:|---|---|:---:|---|---|---|
| **MXFP8** | 32 | E4M3 or E5M2 | E8M0 | 8.25 | $448 \cdot 2^X$ | Blackwell, MI350 | FP8 training with no per-tensor amax tracking |
| **MXFP6** | 32 | E3M2 or E2M3 | E8M0 | 6.25 | — | Blackwell, MI350 | A middle ground between FP8 and FP4 |
| **MXFP4** | 32 | E2M1 | E8M0 | 4.25 | $6 \cdot 2^X$ | Blackwell, MI350 | Open-standard FP4 checkpoints (e.g. gpt-oss) |
| **MXINT8** | 32 | INT8 | E8M0 | 8.25 | — | MX-compliant hardware | INT8 with free per-block range |
| **NVFP4** | 16 | E2M1 | E4M3 + FP32 per tensor | 4.5 | $6 \cdot s_{\text{blk}} \cdot s_{\text{tensor}}$ | Blackwell | Best FP4 accuracy on NVIDIA |

The OCP MX v1.0 rule for the shared exponent is

$$X = \left\lfloor \log_2 \max_i |v_i| \right\rfloor - e_{\max}^{\text{elem}},$$

where $e_{\max}^{\text{elem}}$ is the exponent of the element format's largest normal (2 for E2M1, whose max is $1.5 \times 2^2 = 6$). Elements are $v_i / 2^X$, rounded to the element format and clamped.

<div class="callout pitfall"><span class="ct">MXFP4's scale rounds down</span>Because $X$ uses a floor, the block maximum divided by $2^X$ lands anywhere in $[4, 8)$ — but E2M1 stops at 6. Values in the top quarter of that interval are clipped to 6. NVFP4 sidesteps this by choosing its scale as $\max|v| / 6$ in E4M3, which lands the block max within one E4M3 step of 6. The FP4 lab in [Chapter 29](./29_fp8_and_fp4.md) counts the clipped values.</div>

NVFP4's design is deliberately two-level. The E4M3 block scale has only 3 mantissa bits and a range of about 17 binades; a per-tensor FP32 scale first maps the tensor's maximum to $448 \times 6$, so that every block scale lands inside E4M3's range ([NVIDIA, 2025](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)).

<details class="walk" id="walk-fp4" data-walk="qat/fp4"><summary>Block-scaled FP4: MXFP4 and NVFP4</summary></details>

## Log and power-of-two formats

A **log** quantizer stores $\operatorname{round}(\log_2 |x|)$ and a sign: every level is a power of two, so multiplication by a weight is a bit shift. It is the cheapest possible multiplier and the coarsest possible grid (one level per octave, a relative step of 100%). It survives in two places: shift-only accelerators and FPGA flows, and the **log₂ quantization of softmax outputs** in ViTs ([Chapter 21](./21_vision_transformers.md)), where values span many decades and only their order of magnitude matters.

<details class="walk" id="walk-apot" data-walk="qat/apot"><summary>Powers of two: multiply by shifting</summary></details>

<div class="rung" data-r="3" data-t="Float vs integer error, derived"></div>

## Why floats have constant relative error

Take a float with $m$ mantissa bits and consider values in one binade, $x \in [2^k, 2^{k+1})$. The spacing between representable values there is $2^{k-m}$, so round-to-nearest error is uniform on $\pm 2^{k-m-1}$ with variance $4^{k-m}/12$. If $x$ is spread uniformly over the binade, its mean square is

$$\mathbb{E}[x^2] = \frac{1}{2^k}\int_{2^k}^{2^{k+1}} x^2\,dx = \frac{7}{3}\,4^k.$$

The SQNR within the binade is therefore

$$\mathrm{SQNR} = \frac{\tfrac{7}{3} 4^k}{4^{k-m}/12} = 28 \cdot 4^m \quad\Longrightarrow\quad 14.47 + 6.02\,m\ \text{dB},$$

**independent of $k$**: a float format's SQNR does not depend on where in its range the data sits, only on $m$ — as long as the data stays inside the normal range. That gives about 32.5 dB for E4M3, 26.5 dB for E5M2 and 20.5 dB for E2M1.

Compare an integer grid of $b$ bits scaled to the data's max: from [Chapter 3](./03_the_quantization_formula.md), its SQNR is $6.02b$ plus an offset set by the data's crest factor — about $+1.8$ dB for a sine, $-10$ dB or worse for heavy tails, because the step is set by the largest value and every small value pays for it.

<div class="callout check"><span class="ct">Numerical check</span>The code below quantizes a million samples to each format, scaling so the absolute maximum lands on the format's maximum. FP8's SQNR is the same on Gaussian and heavy-tailed data (31.6 dB, within 1 dB of the 32.5 dB derived above — the gap is subnormals). INT8 is 8 dB <em>better</em> on Gaussian data and 18 dB <em>worse</em> on heavy tails.</div>

```python
import numpy as np, ml_dtypes
rng = np.random.default_rng(0)
data = {"Gaussian": rng.standard_normal(1_000_000),
        "Student-t (nu=3)": rng.standard_t(3, 1_000_000) / np.sqrt(3)}

def sqnr(x, xh): return 10 * np.log10((x ** 2).mean() / ((x - xh) ** 2).mean())

def int_q(x, b):                       # symmetric, scale from absmax
    qm = 2 ** (b - 1) - 1; s = np.abs(x).max() / qm
    return np.clip(np.round(x / s), -qm, qm) * s

def fp_q(x, dt):                       # scale absmax onto the format's max, then cast
    fmax = float(ml_dtypes.finfo(dt).max); s = np.abs(x).max() / fmax
    return (x / s).astype(dt).astype(np.float64) * s

fmts = [("INT8", lambda x: int_q(x, 8)), ("FP8 E4M3", lambda x: fp_q(x, ml_dtypes.float8_e4m3fn)),
        ("FP8 E5M2", lambda x: fp_q(x, ml_dtypes.float8_e5m2)), ("INT4", lambda x: int_q(x, 4)),
        ("FP4 E2M1", lambda x: fp_q(x, ml_dtypes.float4_e2m1fn))]
print(f"{'format':10s}" + "".join(f"{k:>20s}" for k in data))
for name, f in fmts:
    print(f"{name:10s}" + "".join(f"{sqnr(x, f(x)):17.2f} dB" for x in data.values()))
```

```text
format                Gaussian    Student-t (nu=3)
INT8                  39.37 dB            13.55 dB
FP8 E4M3              31.57 dB            31.55 dB
FP8 E5M2              25.58 dB            25.59 dB
INT4                  14.19 dB             0.76 dB
FP4 E2M1              17.66 dB             1.34 dB
```

Read the table as the chapter's verdict, which agrees with the careful study by [van Baalen et al. (2023)](https://arxiv.org/abs/2303.17951): **for well-behaved tensors, INT8 is more accurate than FP8; FP8 wins only when outliers dominate.** FP8 in LLMs is popular because LLM activations do have outliers, and because FP8 tensor cores exist — not because floats are intrinsically better grids. At 4 bits neither format survives heavy tails with a per-tensor scale: both need block scales, which is what MXFP4 and NVFP4 provide.

## Where the max of each float format comes from

| Format | Largest finite pattern | Value | Why not larger |
|---|---|---|---|
| **FP16** | `0.11110.1111111111` | $2^{15} \times (2 - 2^{-10}) = 65{,}504$ | `11111` is Inf/NaN (IEEE) |
| **BF16** | `0.11111110.1111111` | $2^{127} \times (2 - 2^{-7}) \approx 3.39 \times 10^{38}$ | `11111111` is Inf/NaN |
| **E4M3FN** | `0.1111.110` | $2^{8} \times 1.75 = 448$ | `1111.111` is NaN |
| **E5M2** | `0.11110.11` | $2^{15} \times 1.75 = 57{,}344$ | `11111` is Inf/NaN |
| **E4M3FNUZ** | `0.1111.111` | $2^{15-8} \times 1.875 = 240$ | bias 8 instead of 7 |
| **E3M2** | `0.111.11` | $2^{4} \times 1.75 = 28$ | no reserved patterns |
| **E2M1** | `0.11.1` | $2^{2} \times 1.5 = 6$ | no reserved patterns |

<div class="rung" data-r="4" data-t="Formats in code, and how they bite"></div>

## Formats in code

`ml_dtypes` gives NumPy every format in this chapter (`float8_e4m3fn`, `float8_e5m2`, the FNUZ variants, `float6_e3m2fn`, `float6_e2m3fn`, `float4_e2m1fn`, `float8_e8m0fnu`) and is the easiest way to check a kernel's numerics on a CPU. PyTorch has native `torch.float8_e4m3fn`, `torch.float8_e5m2`, the FNUZ types and `torch.float4_e2m1fn_x2` (two FP4 values packed per byte).

```python
# no-run
import torch
w = torch.randn(4096, 4096, dtype=torch.bfloat16)
amax = w.abs().max().float()
scale = amax / torch.finfo(torch.float8_e4m3fn).max            # 448
w_fp8 = (w.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)   # clamp first: casts do not saturate
w_back = w_fp8.float() * scale
```

<div class="callout pitfall"><span class="ct">Bugs that come from the format, not the method</span><ul><li><b>FN vs FNUZ.</b> Loading an OCP E4M3 checkpoint as E4M3FNUZ (or the reverse) scales every value by 2 or ½. Some converters handle it; check.</li><li><b>Unclamped casts.</b> A value above 448 becomes NaN in E4M3FN and the NaN spreads through the next matmul. Always clamp before casting.</li><li><b>FP16 scales underflow.</b> A per-group scale smaller than $6 \times 10^{-8}$ flushes to zero in FP16 — possible for near-dead weight groups. GGUF and GPTQ store scales in FP16; a zero scale silently zeroes the group.</li><li><b>BF16 is not FP16.</b> BF16 has FP32's range and 3 fewer mantissa bits; quantization code that assumes FP16 precision for scales (e.g. "scales are exact to $10^{-3}$") is wrong by 8× in BF16.</li></ul></div>

<div class="callout hw"><span class="ct">Hardware reality</span>Format support is per architecture: FP8 needs Ada/Hopper/Blackwell or MI300+; FP4 needs Blackwell or MI350; INT4 tensor-core math exists on Turing/Ampere/Ada but not Hopper. Storing in a format and computing in it are different things ([Chapter 1](./01_hardware_and_the_qdq_contract.md)).</div>

<div class="rung" data-r="5" data-t="Formats still being invented"></div>

## New formats, 2025–2026

The format list is still growing, mostly at 4 bits, and mostly by changing how the block scale is chosen rather than the element format:

- **Adaptive block scaling for NVFP4.** *Four Over Six* evaluates two candidate scales per block — mapping the max to 6, or to 4 — and keeps the better one. With the max at 4, a value at 75% of the max (3) is representable; with the max at 6 it is not, since E2M1 has nothing between 4 and 6 ([Cook et al., 2025](https://arxiv.org/abs/2512.02010)).
- **Choosing the element format per block.** Follow-up work proposes picking INT4 or FP4 per group of 16 values, using whichever grid suits that block ([arXiv:2603.28765](https://arxiv.org/abs/2603.28765)).
- **Redundant-zero remapping.** E2M1 has both $+0$ and $-0$; RaZeR reassigns one of them to a useful extra value ([arXiv:2501.04052](https://arxiv.org/abs/2501.04052)).
- **FP4 for training.** Fully FP4 pretraining recipes now match FP8 at multi-trillion-token scale using random Hadamard transforms, 2-D block scaling and stochastic rounding on gradients ([NVIDIA, 2025](https://arxiv.org/abs/2509.25149); [Quartet](https://arxiv.org/abs/2505.14669) for MXFP4).

<div class="callout frontier"><span class="ct">Open question</span>The element formats (E2M1, E4M3) are now fixed in silicon for years, so innovation has moved into the scale: its format, how it is chosen, and how many levels of it there are. Whether a third level of scaling, or learned per-block codebooks, can close the remaining gap to BF16 at 4 bits without retraining is open.</div>

<div class="rung-end"></div>

## Key Takeaways

- Every format is a count (INT), a size plus detail (FP), a table (NF4, ternary) or one of those with a shared block scale (MX, NVFP4, GGUF).
- Float SQNR is about $14.5 + 6.02m$ dB regardless of where the data sits in the range; integer SQNR depends on the crest factor. INT8 beats FP8 on well-behaved data and loses badly on outlier-heavy data.
- E4M3FN reaches 448 because it drops infinities; E4M3FNUZ reaches only 240 because its bias is one larger. Confusing the two scales weights by 2.
- A cast to FP8 is not a quantizer: unclamped overflow becomes NaN (E4M3FN) or Inf (E5M2).
- FP4 E2M1 has fifteen values and is useless without a fine block scale; MXFP4 uses a power-of-two scale per 32 (and can clip the top of each block), NVFP4 an E4M3 scale per 16 plus an FP32 tensor scale.
- New 4-bit formats differ mainly in how the scale is chosen, not in the element bits.

## Check yourself

<details class="check"><summary>What value does the E4M3FN pattern 0.1110.101 encode?</summary><p>$E = 14$, $M = 5$: $2^{14-7} \times (1 + 5/8) = 128 \times 1.625 = 208$.</p></details>

<details class="check"><summary>Why is BF16 preferred over FP16 for training but FP16 often preferred for storing scales?</summary><p>BF16 has FP32's exponent range, so gradients and activations rarely overflow; FP16 has 3 more mantissa bits, so a scale stored in FP16 is 8× more precise, and scales rarely need FP16's missing range.</p></details>

<details class="check"><summary>An MXFP4 block's largest magnitude is 0.9. What is the shared exponent, and what happens to a value of 0.8 in that block?</summary><p>$\lfloor \log_2 0.9 \rfloor = -1$, so $X = -1 - 2 = -3$ and the scale is $1/8$. Then $0.9 \to 7.2$ and $0.8 \to 6.4$, both above E2M1's 6, so both clip to $6 \times 1/8 = 0.75$.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| FP8 Formats for Deep Learning | Micikevicius et al., 2022 | [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) | E4M3 and E5M2 definitions, FN convention |
| OCP Microscaling Formats (MX) Specification v1.0 | Open Compute Project, 2023 | [opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | MXFP8/6/4, MXINT8, E8M0, shared-exponent rule |
| Microscaling Data Formats for Deep Learning | Rouhani et al., 2023 | [arXiv:2310.10537](https://arxiv.org/abs/2310.10537) | Empirical case for MX block scaling |
| Introducing NVFP4 for Efficient and Accurate Low-Precision Inference | NVIDIA, 2025 | [developer.nvidia.com](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | NVFP4 two-level scaling |
| FP8 versus INT8 for efficient deep learning inference | van Baalen et al., 2023 | [arXiv:2303.17951](https://arxiv.org/abs/2303.17951) | INT8 vs FP8 accuracy and hardware cost |
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4 definition |
| IEEE Standard for Floating-Point Arithmetic (IEEE 754-2019) | IEEE | [doi:10.1109/IEEESTD.2019.8766229](https://doi.org/10.1109/IEEESTD.2019.8766229) | FP32/FP16 encodings, subnormals |
| ml_dtypes | Google / JAX | [github.com/jax-ml/ml_dtypes](https://github.com/jax-ml/ml_dtypes) | Reference implementations used to check every table entry |
| Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling | Cook et al., 2025 | [arXiv:2512.02010](https://arxiv.org/abs/2512.02010) | Choosing the NVFP4 block scale between 4 and 6 |
| Adaptive Block-Scaled Data Types | 2026 | [arXiv:2603.28765](https://arxiv.org/abs/2603.28765) | Per-block choice of INT4 vs FP4 |
| RaZeR | 2025 | [arXiv:2501.04052](https://arxiv.org/abs/2501.04052) | Remapping the redundant zero of FP4 |
| Pretraining Large Language Models with NVFP4 | NVIDIA, 2025 | [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) | FP4 pretraining recipe |
| Quartet: Native FP4 Training Can Be Optimal | Castro et al., 2025 | [arXiv:2505.14669](https://arxiv.org/abs/2505.14669) | MXFP4 training |
