---
title: "Chapter 1 — Hardware Compatibility & the Q/DQ Contract"
description: "What accelerators physically execute — tensor-core INT8/INT4/FP8/FP4 paths, NPU MAC arrays, CPU VNNI and sdot — why Q/DQ nodes are annotations with three possible lifecycles, accumulator widths and overflow, the three hardware realizations of requantization, and the roofline test for whether quantization will speed anything up at all."
related:
  - { id: mo-landscape, why: "The roofline and where quantization sits among all optimizations." }
  - { id: langmod-gpu, why: "Tensor cores, SMs and the memory hierarchy in depth." }
  - { id: chips, why: "From transistors to accelerators and their number formats." }
  - { id: mo-dataflow, why: "Spatial dataflow hardware, which rewards per-layer bit-widths." }
---

[← Back to Table of Contents](./README.md)

# Chapter 1 — Hardware Compatibility & the Q/DQ Contract

> *"A quantized model is a promise about arithmetic. The hardware decides whether the promise is kept."*

<div class="rung" data-r="0" data-t="A friend who only adds whole numbers"></div>

## The fast friend and the slow conversions

You have a friend who can add numbers incredibly fast — faster than anyone — but only **whole numbers**, and only **small ones**. Give them 3 + 4 and the answer comes back before you finish asking. Give them 3.75 + 4.2 and they just shrug.

So you invent a trick. Instead of "3.75 dollars", you say "15 quarters". Instead of "4.25 dollars", you say "17 quarters". Your friend adds 15 + 17 = 32 instantly, and you turn it back into money: 32 quarters is 8 dollars. You did a little work at the start (turning dollars into quarters) and a little at the end (turning quarters back into dollars), and your friend did the big job in the middle.

Three things can go wrong with this plan.

First, your friend might not know how to do some job at all — say, "split this into thirds". Then you have to turn the quarters back into dollars, do the job yourself, and turn the answer back into quarters for your friend. If you have to do that all the time, the trick costs more than it saves.

Second, if you ask your friend to add up a really long list, the total can get bigger than the biggest number they know. Then the answer comes back wrong.

Third — and this surprises people — sometimes the adding isn't the slow part at all. Sometimes the slow part is **carrying the numbers over** from the other side of the room. Then it helps to write the numbers with fewer digits, even if your friend adds them no faster.

That is this whole chapter: what the fast friend (the chip) can do, where the conversions happen, how big the totals can get, and whether the slow part is the adding or the carrying.

<div class="rung" data-r="1" data-t="Three pictures: the menu, the label, the roofline"></div>

## Three pictures to keep in your head

<div class="mapping">
<div class="m-h"><span>In the story</span><span></span><span>On the chip</span></div>
<div><span class="m-s">the fast friend</span><span class="m-a">→</span><span class="m-t">an integer or low-precision float unit: tensor cores, NPU MAC arrays, SIMD dot-product instructions</span></div>
<div><span class="m-s">"15 quarters"</span><span class="m-a">→</span><span class="m-t">a quantized code $x_q$ with scale $s$ = one quarter</span></div>
<div><span class="m-s">turning dollars into quarters and back</span><span class="m-a">→</span><span class="m-t">Quantize (Q) and Dequantize (DQ)</span></div>
<div><span class="m-s">a job the friend can't do</span><span class="m-a">→</span><span class="m-t">an operator with no integer kernel on this backend</span></div>
<div><span class="m-s">a total too big to say</span><span class="m-a">→</span><span class="m-t">accumulator overflow</span></div>
<div><span class="m-s">carrying the numbers across the room</span><span class="m-a">→</span><span class="m-t">reading weights from DRAM/HBM: memory bandwidth</span></div>
</div>

**Picture one: the menu.** Every chip has a fixed menu of arithmetic it does fast. An H100 does FP8 and INT8 matrix multiplies natively but not INT4. A B200 adds FP4. A phone's NPU does INT8 and INT16 and little else quickly. Quantizing to a format that is not on the menu saves memory but buys no speed, and can cost speed.

**Picture two: the label.** A Q/DQ pair in a model graph is a **label** that says "this tensor may be represented as integers with this scale here". It is not, by itself, an instruction to convert anything. The backend reads the labels and decides whether they become real integer arithmetic, vanish entirely, or turn into real (and expensive) conversions.

**Picture three: the roof.** A computation is limited either by how fast the chip does arithmetic or by how fast it reads memory. Picture a roof made of two lines: a sloped one (memory) and a flat one (compute). Small batches live under the slope, where fewer bits per weight means faster. Big batches live under the flat part, where only a faster arithmetic path helps.

<div class="lab" data-lab="roofline"><noscript>Interactive roofline: attainable TFLOPS against arithmetic intensity for BF16, W8A8, W4A16 and W4A4 GEMMs on A100, H100, H200, B200, RTX 4090, L4 and Jetson Orin.</noscript></div>

<div class="rung" data-r="2" data-t="What chips execute, and how Q/DQ becomes arithmetic"></div>

## What an accelerator actually executes

### GPU tensor-core paths, Turing to Blackwell

NVIDIA tensor cores execute small matrix multiply-accumulates on fixed input types. Which types exist is a property of the architecture, and the list has changed in both directions:

| Architecture (example) | Year | Tensor-core input types | Notes for quantization | Choose this when |
|---|:---:|---|---|---|
| **Volta** (V100) | 2017 | FP16 | INT8 only via `dp4a` on CUDA cores (from Pascal sm_61) | Legacy; FP16 only |
| **Turing** (T4) | 2018 | FP16, INT8, INT4, INT1 | First integer tensor cores | INT8 CNN serving on T4 |
| **Ampere** (A100) | 2020 | TF32, BF16, FP16, INT8, INT4, INT1 | 2:4 structured sparsity doubles peak | INT8 W8A8, W4A16 via Marlin |
| **Ada** (L4, RTX 4090) | 2022 | + FP8 (E4M3, E5M2) | INT4 retained | FP8 on a budget GPU |
| **Hopper** (H100, H200) | 2022 | TF32, BF16, FP16, FP8, INT8 | **INT4 and INT1 MMA removed** | FP8 W8A8; INT4 only as weight-only |
| **Blackwell** (B200, RTX 50) | 2024 | + FP6, FP4 (MXFP4, NVFP4), MX scaling | Block scales consumed by the tensor core | NVFP4 W4A4, MXFP8 training |

Sources: NVIDIA architecture whitepapers for Turing, Ampere, Ada, Hopper and Blackwell (see References). The Hopper row is the one that surprises people: an INT4 model on H100 cannot use INT4 arithmetic, because there is none. "INT4 on Hopper" always means INT4 *storage* with dequantization to FP16/BF16 or FP8 before the multiply.

AMD's Instinct line follows a similar arc: MI300X added FP8, using the *FNUZ* variants (no negative zero, no infinities, bias shifted by one — [Chapter 2](./02_number_formats.md)); the MI350 series added OCP MXFP4 and MXFP6.

### Integer-only DSP and NPU MAC arrays

Mobile and embedded NPUs — Qualcomm Hexagon, Arm Ethos-U, Apple's Neural Engine, Google Edge TPU, Hailo, Renesas DRP-AI — are arrays of integer multiply-accumulate units, usually INT8 × INT8 with wider accumulators, sometimes INT16 activations, sometimes INT4 weights. Three properties matter more than peak TOPS:

1. **Which granularities the hardware accepts.** Per-channel weight scales are now nearly universal on NPUs, but per-tensor-only targets still exist, and per-group weights are rare outside GPUs and CPUs.
2. **Whether activations may be asymmetric.** Some targets require $z = 0$ for activations.
3. **Which operators have integer kernels.** A NPU that lacks an integer kernel for, say, `LayerNorm`, `Softmax` or `GELU` falls back — to an FP16 unit on the same chip if there is one, or to the CPU, with a Q/DQ boundary on each side.

The per-target details live in [Chapter 39](./39_deployment_toolchains.md) and [Appendix D](./appendix_d_hardware_matrix.md).

### CPU SIMD: AVX-512 VNNI and Arm sdot

CPUs reach integer speed through dot-product instructions that multiply groups of 8-bit values and accumulate into 32-bit lanes:

| Instruction | ISA | Operands | Accumulator | Gotcha | Choose this when |
|---|---|---|---|---|---|
| **`VPDPBUSD`** | AVX-512 VNNI / AVX-VNNI (x86) | **u8 × s8**, 4 products per lane | int32 | Activations must be unsigned: asymmetric uint8 activations are natural, symmetric int8 activations need a +128 shift | Server x86 (Cascade Lake onward) |
| **`VPMADDUBSW`** | AVX2 (x86, no VNNI) | u8 × s8, pairs | **int16 with saturation** | Two products can saturate int16 — PyTorch's fbgemm sets `reduce_range=True` (7-bit activations) to avoid it | Older x86 |
| **`SDOT` / `UDOT`** | Armv8.2 dotprod | s8 × s8 or u8 × u8, 4 products | int32 | Signedness must match | Phones, Graviton, Apple CPU |
| **`SMMLA`** | Armv8.6 I8MM | 2×8 by 8×2 int8 tile | int32 | Needs repacked weights | Newer Arm cores; llama.cpp repacks Q4_0 for it |
| **AMX `TDPBSSD`** | Intel AMX (Sapphire Rapids) | int8 tiles | int32 | Tile layout | Intel Xeon 4th gen and later |

The `VPMADDUBSW` row is a real accumulator story hiding in a CPU: 127 × 255 + 127 × 255 = 64,770 exceeds int16's 32,767, so a full-range uint8 activation can saturate the pairwise sum. Losing one bit of activation range (0…127) removes the problem — that is all `reduce_range` does.

### What "supported" really means

A precision is usable only if *all* of the following hold for your operator: the instruction exists; a kernel exists for this op, shape and layout; the kernel accepts your granularity (per-tensor/per-channel/per-group/block) and zero-point convention; and the runtime's graph optimizer fuses your Q/DQ pattern into that kernel. A missing link anywhere turns "INT8 supported" into "INT8 stored, FP16 computed".

## Why Q/DQ nodes exist

### Q/DQ as a graph annotation, not an operation

In ONNX, TensorRT, PT2E and TFLite's converter, a quantized model is represented as an ordinary floating-point graph with **QuantizeLinear** and **DequantizeLinear** nodes inserted around tensors. A `Q → DQ` pair on a tensor computes $\hat{x} = s(\operatorname{clamp}(\lfloor x/s \rceil + z) - z)$ — exactly the fake quantization of [Chapter 3](./03_the_quantization_formula.md). Read naively, it is a no-op that adds error. Its real job is to **carry the parameters $(s, z, \text{dtype}, \text{axis})$ to the backend**, which pattern-matches `DQ → op → Q` and replaces the triple with an integer kernel.

<div class="lab" data-lab="qdq"><noscript>Interactive: a Conv → ReLU → Add graph with Q/DQ pairs shown in three lifecycles: simulated in FP32, folded into INT8 kernels, or surviving as real conversions where a backend lacks an integer Add.</noscript></div>

### Lifecycle A — simulated quantization

In PyTorch QAT, in accuracy-evaluation runs, and in any runtime that does not understand them, Q/DQ nodes **execute** as float operations. The arithmetic stays FP32 or BF16; you pay two extra elementwise kernels per quantized tensor and gain nothing but an estimate of quantized accuracy. A model in this state is slower than the unquantized one. That is fine for training and wrong for deployment.

### Lifecycle B — folded into a genuinely integer kernel

The backend sees `DQ(x_q) → Conv(DQ(w_q)) → ReLU → Q`, knows it has an INT8 convolution with fused ReLU and requantization, and emits a single kernel that reads int8, accumulates in int32, and writes int8. The Q/DQ nodes disappear; their scales become the kernel's requantization multiplier (below). This is the only lifecycle in which quantization makes arithmetic faster.

### Lifecycle C — real conversions at a precision boundary

When the next operator has no integer kernel — a `Softmax`, a `LayerNorm`, an `Add` on some NPUs — the backend must hand it floating-point data. The `DQ` before it and the `Q` after it become real kernels that read and write whole tensors. Each boundary costs a round trip through memory, and a graph with many of them can end up slower than FP16. Counting surviving Q/DQ pairs in the optimized graph is one of the first diagnostics in [Chapter 43](./43_handson_export_and_deploy.md).

## Accumulators, overflow and saturation

### Why INT8 inputs need INT32 accumulation

A product of a $b_x$-bit and a $b_w$-bit signed code needs $b_x + b_w - 1$ bits; a sum of $K$ such products needs about $\log_2 K$ more. For INT8 × INT8 the worst-case product is $(-128)(-128) = 16{,}384 = 2^{14}$, so

$$\text{bits needed} \approx 15 + \lceil \log_2 K \rceil.$$

A 4096-wide dot product needs 27 bits; a 3×3 convolution over 512 channels ($K = 4608$) needs 28. Int32 accumulators cover every realistic layer with room to spare, which is why GPUs, CPUs and most NPUs use them.

### 16-bit accumulators and the channel-count ceiling

Some NPUs and older DSPs accumulate in 16 or 24 bits to save area and power. With INT8 × INT8 into a 16-bit accumulator, the **worst case** overflows at $K = 2$ (two products of 16,384 exceed 32,767). Real data is far from the worst case — codes cluster near zero — so overflow becomes a probabilistic event whose likelihood grows with $K$. Hardware and compilers handle it in one of three ways: saturate (silently clip the sum), split $K$ into chunks and accumulate the partial sums at higher precision (extra passes), or require narrower operands (e.g. INT8 × INT4).

<div class="lab" data-lab="accum"><noscript>Interactive: probability of accumulator overflow against dot-product length for 16, 20, 24 and 32-bit accumulators and 2–8-bit operands.</noscript></div>

<div class="callout hw"><span class="ct">Hardware reality</span>If a model works in the framework and fails on an NPU in a way that gets worse for layers with more input channels, suspect accumulator saturation before anything else. Vendor converters usually log a warning; the fix is either chunked accumulation (a compiler flag) or lowering activation precision for that layer.</div>

## Requantization between layers

An integer layer produces an int32 accumulator in units of $s_x s_w$. The next layer wants int8 in units of $s_y$. Converting between them multiplies by $M = s_x s_w / s_y$ — a real number between 0 and 1 in nearly every layer. Hardware does this in one of three ways.

### FP32 multiply

Convert the accumulator to float, multiply by $M$, round, add $z_y$, clamp. Exact to float precision, simple, and the choice on GPUs and CPUs with fast FP units. It requires an FPU in the integer datapath, which small NPUs and microcontrollers may not have.

### Fixed-point integer multiplier and shift (derived)

Write $M$ in normalized binary form. Every positive real can be written as

$$M = M_0 \cdot 2^{-n}, \qquad M_0 \in [0.5, 1),\ n \in \mathbb{Z}.$$

Represent $M_0$ as a 31-bit fixed-point fraction, $M_0^{\text{int}} = \lfloor M_0 \cdot 2^{31} \rceil \in [2^{30}, 2^{31})$. Then for an int32 accumulator $a$,

$$a \cdot M \approx \frac{a \cdot M_0^{\text{int}}}{2^{31}} \cdot 2^{-n}.$$

The product $a \cdot M_0^{\text{int}}$ fits in 64 bits; taking its rounded high 32 bits divides by $2^{31}$ (gemmlowp's `SaturatingRoundingDoublingHighMul`), and a rounding right shift by $n$ applies $2^{-n}$ (`RoundingDivideByPOT`). The only error is the representation of $M_0$, at most $2^{-32}$ relative — far below one output step.

<div class="callout check"><span class="ct">Numerical check</span>$M = 0.0072$. $\log_2 0.0072 = -7.12$, so $M = 0.9216 \times 2^{-7}$: $M_0 = 0.9216$, $n = 7$. $M_0^{\text{int}} = \lfloor 0.9216 \times 2^{31} \rceil = 1{,}979{,}120{,}930$ (0x75F6FD22). Reconstructing: $1979120930 / 2^{31} \times 2^{-7} = 0.0072000000000116$, a relative error of $1.6 \times 10^{-12}$. For $a = 12{,}345$: $a \cdot M = 88.884$; the fixed-point path gives 89, the same as rounding the exact product.</div>

<details class="walk" id="walk-intconv" data-walk="calib/intconv"><summary>PTQ end to end: one convolution executed with integers only</summary></details>

### Power-of-two shift only

If $M$ is constrained to $2^{-n}$, requantization is a single arithmetic shift — the cheapest possible datapath, used by some NPUs and FPGA flows. The catch is that $M$ is a ratio of three scales; it is a power of two only if the scales were *trained* to make it one (TQT, [Chapter 12](./12_qat_foundations.md)), or if you accept rounding $M$ to the nearest power of two, an error of up to $\sqrt{2}$ — up to 41% — in every output.

<div class="lab" data-lab="requant"><noscript>Interactive: relative scale error and output LSB error of FP32, Q31 fixed-point and power-of-two requantization for any multiplier M.</noscript></div>

## Granularity support is a hardware property

### Which targets support per-channel weights

Per-output-channel weight scales cost nothing in the integer GEMM: each output's accumulator is multiplied by its own $M_j = s_x s_{w,j} / s_y$, one multiplier per output channel. TFLite's int8 spec, TensorRT, ONNX Runtime, OpenVINO, QNN and Ethos-U all support it, and it is the default for CNN weights. Per-tensor-only targets persist in older DSP flows and some FPGA overlays; on them, depthwise convolutions suffer badly ([Chapter 17](./17_cnn_quantization_anatomy.md)).

Per-**channel activation** scales are a different matter: an activation scale must factor out of the dot product, so it can depend on the token (row) but not on the channel being summed over. That single algebraic fact drives the whole outlier story of [Chapter 15](./15_outliers.md).

### Symmetric-only hardware and what it costs on asymmetric activations

If a target forces $z = 0$ on signed int8 activations, a post-ReLU tensor uses codes 0…127 only: half the grid is wasted, the step doubles, and SQNR drops by $20\log_{10} 2 = 6.02$ dB — exactly one bit. Two escapes: use **unsigned** codes with $z = 0$ (0…255) when the hardware has a u8 input path, or accept the bit. For GELU and SiLU outputs, which dip slightly negative, unsigned $z=0$ clips the negative tail; most toolchains then choose asymmetric if allowed.

<div class="rung" data-r="3" data-t="The roofline, derived and checked"></div>

## Do you need quantization at all?

### Memory-bound vs compute-bound: the roofline argument

A kernel that performs $F$ floating-point operations and moves $B$ bytes on a device with peak throughput $P$ (FLOP/s) and bandwidth $W$ (byte/s) takes at least

$$t \ge \max\!\left(\frac{F}{P},\ \frac{B}{W}\right).$$

Its **arithmetic intensity** is $I = F/B$. The two terms are equal at the **ridge point** $I^* = P/W$. Below $I^*$ the kernel is memory-bound; above, compute-bound.

For a linear layer multiplying $M$ tokens by a $K \times N$ weight matrix stored at $b_w$ bits, with activations and outputs at $b_a$ bits:

$$F = 2MKN, \qquad B = \frac{KN\,b_w + MK\,b_a + MN\,b_a}{8}.$$

When $M \ll K, N$, the weight term dominates $B$, and

$$I \approx \frac{2MKN}{KN\,b_w/8} = \frac{16\,M}{b_w}.$$

At batch 1 with BF16 weights ($b_w = 16$), $I \approx 1$ FLOP/byte. The H100's ridge point is $989 \times 10^{12} / 3.35 \times 10^{12} \approx 295$ FLOP/byte. Single-sequence decode is therefore memory-bound by a factor of about 300, and its time is the time to read the weights. Halving $b_w$ halves that time — **regardless of whether any arithmetic happens in low precision**.

### When weight-only quantization stops helping

Set the compute and memory terms equal with $b_w$-bit weights and BF16 math:

$$\frac{2MKN}{P} = \frac{KN\,b_w}{8W} \quad\Longrightarrow\quad M^* = \frac{P\,b_w}{16\,W}.$$

For W4A16 on H100, $M^* = 295 \times 4 / 16 \approx 74$ tokens. Beyond roughly this batch the layer becomes compute-bound, still runs on BF16 tensor cores, and now pays for dequantization in its inner loop. The model in the lab gives the same picture for an 8192 × 8192 layer: W4A16 is 3.8–4× faster than BF16 up to $M = 64$, about 2× at 128, about 1× at 256, and *slower* (0.85×, at an assumed 85% mixed-input efficiency) beyond.

<div class="callout check"><span class="ct">Numerical check</span>Decode of a 70B-parameter model on one H100 at batch 1, ignoring the KV cache: BF16 moves $70 \times 10^9 \times 2$ bytes per token, $140\,\text{GB} / 3.35\,\text{TB/s} = 41.8$ ms, about 23.9 tokens/s. At 4.25 bits per weight (INT4 g128 with scales and zeros): $37.2\,\text{GB} / 3.35\,\text{TB/s} = 11.1$ ms, about 90.1 tokens/s — a 3.76× speed-up from storage alone. (A real 70B BF16 model does not fit on one 80 GB GPU; the arithmetic is the point.)</div>

### When INT8 is slower than FP16

Three situations make a quantized model slower than its float version:

1. **No kernel.** If the backend lacks an integer kernel for an op, it dequantizes the weights to FP16 and runs the float kernel. For a memory-bound layer this reads INT8 (1 byte), writes FP16 (2 bytes), and reads FP16 again (2 bytes): 5 bytes per weight against 2 for plain FP16 — 2.5× slower.
2. **Boundary churn.** Lifecycle C everywhere: every non-integer op forces a DQ and a Q, each a full pass over the tensor.
3. **Dynamic quantization on compute-bound kernels.** Computing a per-token max and scale before every matmul adds a reduction; for large convolutions with small channel counts the reduction is not free ([Chapter 9](./09_dynamic_vs_static.md)).

<div class="rung" data-r="4" data-t="Checking what really runs, and deciding what to try"></div>

## Proving the integer kernels ran

"It exported" and "it runs in INT8" are different claims. Each toolchain has a way to prove the second one.

```bash
# TensorRT: build with INT8 and FP16 allowed, then print the precision of every layer
trtexec --onnx=model_qdq.onnx --int8 --fp16 --profilingVerbosity=detailed \
        --dumpLayerInfo --exportLayerInfo=layers.json
# grep the layer info for "Int8" vs "Half"/"Float" precisions per layer
```

```python
# no-run
# PyTorch: look at the kernels that actually executed
import torch
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    model(x)
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
# W4A16 should show kernels like "marlin" / "gemm_w4a16"; FP8 "cutlass ... e4m3";
# a plain "ampere_bf16_s16816gemm" next to dequant kernels means you are in lifecycle A or a fallback.
```

For ONNX Runtime, enable profiling (`sess_options.enable_profiling = True`) and look for `QLinearConv`/`MatMulInteger` or fused `QOperator` kernels in the trace. [Chapter 43](./43_handson_export_and_deploy.md) works through all three end to end.

## Decision flowchart: hardware × model × objective

<div class="flow v">
<div class="fn ca"><span class="k">step 1</span><b>Is the workload memory-bound?</b>Batch-1 LLM decode, small-batch serving, edge CNNs with large weights → yes. Large-batch prefill, big convolutions → no.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">if memory-bound</span><b>Reduce bytes: weight-only quantization</b>W8A16 or W4A16 (GPTQ/AWQ/GGUF). Needs only a fused dequant kernel, not low-precision math.</div>
<div class="fa">→</div>
<div class="fn c1"><span class="k">if compute-bound</span><b>Reduce FLOP cost: quantize both operands</b>Pick the fastest format on the menu: FP8 (Hopper/Ada), NVFP4/MXFP4 (Blackwell), INT8 (NPUs, CPUs, Ampere).</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">step 3</span><b>Check the menu's fine print</b>Granularity (per-channel? per-group?), symmetric-only activations, operator coverage, accumulator width.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">step 4</span><b>Measure</b>Profile which kernels ran; count surviving Q/DQ boundaries; then measure accuracy (Chapter 48).</div>
</div>

| Hardware | Model | Objective | First thing to try | Choose this when |
|---|---|---|---|---|
| **Hopper / Ada GPU** | LLM | throughput | FP8 W8A8, dynamic per-token activations, FP8 KV | Batch is large and you want math speed |
| **Hopper / Ampere GPU** | LLM | single-user latency | W4A16 (GPTQ/AWQ) with Marlin kernels | Decode is memory-bound |
| **Blackwell GPU** | LLM | both | NVFP4 W4A4 (+QAD if needed) | You have native FP4 tensor cores |
| **CPU / laptop** | LLM | fits in RAM | GGUF Q4_K_M with an imatrix | No GPU, or a small one |
| **Mobile NPU** | CNN | latency, power | INT8 per-channel weights, per-tensor activations, static | The NPU's converter supports it |
| **MCU (Cortex-M)** | CNN | fits at all | INT8 TFLite / CMSIS-NN, fixed-point requant | Flash and SRAM are the constraint |
| **Any** | any | accuracy-critical, latency OK | No quantization, or FP8/INT8 weight-only | The roofline says you are not bound by what quantization fixes |

<div class="callout practice"><span class="ct">In practice</span>Before quantizing anything, run the model in BF16 under a profiler and classify its time: memory-bound GEMMs, compute-bound GEMMs, attention, and "everything else". Quantization only accelerates the first two. If "everything else" is 40% of the time, the best achievable speed-up is capped at 2.5× by Amdahl's law no matter how few bits you use.</div>

<div class="rung" data-r="5" data-t="Where the hardware is heading"></div>

## Where the contract is moving

- **Block scales move into the hardware.** MX and NVFP4 scales are consumed by the tensor core itself, so per-block scaling — once a software trick for weight-only kernels — is now free for both operands. This shifts the balance away from transforms that fight outliers: block-scaled floats tolerate them natively. The "great inversion" argument is that under NVFP4, rotations matter much less than under INT4 ([arXiv:2608.25188](https://arxiv.org/abs/2608.25188)).
- **Float wins the datacenter, integer holds the edge.** Every new datacenter format since 2022 is a float (FP8, FP6, FP4) with block scales. NPUs and MCUs remain integer machines because integer MACs are smaller and cheaper per operation; INT8 PTQ remains the edge default.
- **Accumulator precision is being negotiated.** FP8 GEMMs on Hopper accumulate with limited internal precision unless the kernel promotes partial sums periodically (DeepSeek-V3's FP8 training recipe does exactly this, [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)); block-scaled FP4 accumulates in FP32. Expect accumulator width to reappear as a correctness issue in new formats.

<div class="callout frontier"><span class="ct">Open question</span>Weight-only formats win when decode is memory-bound, but speculative decoding, large-batch serving and long-context attention all push LLM inference toward compute-bound. How the optimal format shifts as serving systems raise effective batch sizes — and whether W4A16's advantage survives at all on Blackwell-class hardware with native FP4 math — is an active engineering question, not a settled one.</div>

<div class="rung-end"></div>

## Key Takeaways

- A precision is "supported" only if the instruction, a kernel for your op and layout, your granularity and zero-point convention, and a graph fusion all exist; otherwise the model is stored low and computed high.
- Hopper has no INT4 tensor-core path; INT4 on H100 is storage only. Blackwell adds native FP4 with block scales.
- Q/DQ nodes are annotations; they become integer arithmetic (folded), nothing at all (simulated), or real conversions (boundaries). Only the folded lifecycle is faster.
- INT8 × INT8 needs about $15 + \log_2 K$ accumulator bits; 16-bit accumulators make overflow a function of channel count.
- Requantization multiplies by $M = s_x s_w / s_y$; the fixed-point $M_0 \cdot 2^{-n}$ form is exact to $2^{-32}$, while power-of-two scales can be off by up to 41% unless trained for.
- Batch-1 decode has arithmetic intensity near 1 FLOP/byte against a ridge of ~300: weight bits are pure speed there. Weight-only quantization stops helping near $M^* = P\,b_w / 16W$, about 74 tokens for W4A16 on H100.
- Quantization can make a model slower: missing kernels, boundary conversions, or dynamic-scale reductions on compute-bound ops.

## Check yourself

<details class="check"><summary>Your INT4 GPTQ model runs on an H100. Which tensor-core precision does its matmul use?</summary><p>Not INT4 — Hopper has no INT4 MMA. Kernels such as Marlin dequantize INT4 weights to FP16/BF16 in registers and use the 16-bit tensor-core path. The speed-up comes from reading 4× fewer weight bytes.</p></details>

<details class="check"><summary>An NPU accumulates INT8 × INT8 in 24 bits. What is the worst-case safe dot-product length?</summary><p>The limit is $2^{23} - 1 = 8{,}388{,}607$; each worst-case product is $2^{14}$, so $K \le 511$ is guaranteed safe. Real data is far from worst case, so overflow at larger $K$ is possible but unlikely.</p></details>

<details class="check"><summary>A layer's scales are $s_x = 0.02$, $s_w = 0.004$, $s_y = 0.05$. What does a shift-only requantizer use, and what error does it introduce?</summary><p>$M = 0.0016$; the nearest power of two is $2^{-9} = 0.00195$, a 22% over-scale on every output. Fixed-point gives $M_0 = 0.8192$, $n = 9$, with error below $10^{-9}$.</p></details>

<details class="check"><summary>Why do x86 INT8 kernels prefer unsigned activations?</summary><p>VNNI's <code>VPDPBUSD</code> multiplies unsigned 8-bit by signed 8-bit. Asymmetric uint8 activations map directly; symmetric int8 activations need a +128 shift and a correction term.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| NVIDIA Turing Architecture Whitepaper | NVIDIA, 2018 | [nvidia.com](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf) | INT8/INT4/INT1 tensor cores |
| NVIDIA A100 Tensor Core GPU Architecture | NVIDIA, 2020 | [nvidia.com](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) | A100 precisions, peaks, 2:4 sparsity |
| NVIDIA Ada GPU Architecture | NVIDIA, 2022 | [nvidia.com](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf) | FP8 on Ada; RTX 4090 tensor throughput |
| NVIDIA H100 Tensor Core GPU Architecture | NVIDIA, 2022 | [nvidia.com](https://resources.nvidia.com/en-us-tensor-core) | FP8 tensor cores; H100 peaks; no INT4 MMA |
| NVIDIA Blackwell Architecture Technical Brief | NVIDIA, 2024 | [nvidia.com](https://resources.nvidia.com/en-us-blackwell-architecture) | FP4/FP6, micro-tensor scaling, B200 peaks |
| AMD CDNA 3 Architecture Whitepaper | AMD, 2023 | [amd.com](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf) | MI300 FP8 (FNUZ) support |
| Intel 64 and IA-32 Architectures Software Developer's Manual (VPDPBUSD, VPMADDUBSW, AMX) | Intel | [intel.com](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html) | x86 integer dot-product semantics |
| Arm Architecture Reference Manual (SDOT/UDOT, SMMLA) | Arm | [developer.arm.com](https://developer.arm.com/documentation/ddi0487/latest) | Arm int8 dot-product instructions |
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | Fixed-point requantization; int32 accumulation |
| gemmlowp | Google | [github.com/google/gemmlowp](https://github.com/google/gemmlowp) | SaturatingRoundingDoublingHighMul, RoundingDivideByPOT |
| Roofline: An Insightful Visual Performance Model | Williams, Waterman, Patterson, 2009 | [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785) | The roofline model |
| PyTorch fbgemm observer `reduce_range` | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/quantization.html) | 7-bit activations to avoid int16 saturation on x86 |
| ONNX QuantizeLinear / DequantizeLinear | ONNX | [onnx.ai](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) | Q/DQ semantics, axis and block_size |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | FP8 GEMM accumulation promotion |
| Transforms for LLM Quantization: the Great Inversion | 2026 | [arXiv:2608.25188](https://arxiv.org/abs/2608.25188) | Rotations matter less under block-scaled formats |
