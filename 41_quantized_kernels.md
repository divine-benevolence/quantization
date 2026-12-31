---
title: "Chapter 41 — How a Quantized Matmul Runs"
description: "Why quantization sometimes speeds nothing up. The three ways a quantized GEMM can execute — dequantize-then-GEMM, mixed-input (W4A16), and native low-precision math (W8A8, W4A4) — down to the instructions: dp4a and integer MMA, int32 accumulators and epilogue scales, why per-group scales along K cost a rescale inside the loop, the 0x6400 trick that turns nibbles into FP16 in three instructions, Marlin, Machete and CUTLASS mixed-input GEMMs, batch-1 GEMV, FP8 accumulator precision, Blackwell's block-scaled tensor cores, and the batch size at which W4A16 stops helping — each one reimplemented and checked."
related:
  - { id: langmod-gpu, why: "GPU architecture: SMs, tensor cores and the memory hierarchy these kernels live in." }
  - { id: chips, why: "Accelerators, memory and number formats from the hardware side." }
  - { id: nvidia, why: "The NVIDIA stack: CUDA, CUTLASS and the tensor-core generations." }
  - { id: mo-graph, why: "Compilers and fused kernels." }
---

[← Back to Table of Contents](./README.md)

# Chapter 41 — How a Quantized Matmul Runs

> *"W4A16 does not do 4-bit math. It does 16-bit math on weights that arrived cheaply."*

<div class="rung" data-r="0" data-t="Shorthand has to be read out loud"></div>

## Unpacking at the stove

A cook keeps the recipe book on a shelf across the room. Every time she needs the next line, she walks over, reads it, and walks back. A recipe written in shorthand is shorter, so each walk carries more of it — that is a real saving when the walking is the slow part.

But the cook can only cook from full sentences. So every shorthand line has to be read out in full before she uses it. If she does it in her head right at the stove, it costs almost nothing. If she instead rewrote the whole book in long-hand first, she'd walk twice as far. And on a day when she is cooking for a hundred people, the walking stops mattering at all — the cooking is the slow part, and shorthand doesn't make her chop any faster.

That is a quantized matrix multiply. The shelf is memory, the walk is bandwidth, the cooking is arithmetic. **Shorthand weights (W4A16) make the walk shorter; only a cook who can chop in shorthand (W8A8, W4A4) cooks faster.**

<div class="rung" data-r="1" data-t="Three ways to run a quantized GEMM"></div>

## Three execution paths

<div class="cards">
<div class="card c5"><span class="k">path 1 · avoid</span><h4>Dequantize, then GEMM</h4><p>Expand weights to FP16 in memory, then call an ordinary GEMM. Costs an extra write and read of the full-size weights; only sensible at large batch, where the GEMM dominates.</p></div>
<div class="card c2"><span class="k">path 2 · bandwidth</span><h4>Mixed-input (W4A16, W8A16)</h4><p>Packed weights stream from memory and are unpacked <b>in registers</b> right before a BF16/FP16 tensor-core MMA. Fewer bytes, same math.</p></div>
<div class="card c1"><span class="k">path 3 · arithmetic</span><h4>Native low precision (W8A8, W4A4)</h4><p>Both operands enter the tensor core as INT8, FP8 or FP4; accumulate in int32 or FP32; scales applied in the epilogue — or, on Blackwell, inside the tensor core.</p></div>
</div>

Every path moves data through the same hierarchy; what changes is where the bits get expanded:

<div class="flow">
<div class="fn c1"><span class="k">HBM</span><b>Packed weights</b>4 or 8 bits each, plus scales — the bytes the roofline counts.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">shared memory</span><b>Tiles</b>Loaded asynchronously (cp.async, TMA) in a multi-stage pipeline.</div>
<div class="fa">→</div>
<div class="fn c3"><span class="k">registers</span><b>Unpack</b>Path 2 only: nibbles → FP16 pairs, scale and zero applied.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">tensor core</span><b>MMA</b>BF16, INT8, FP8 or FP4 inputs; int32 or FP32 accumulators.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">epilogue</span><b>Scales, bias, activation</b>Per-token × per-channel scales, then store or requantize.</div>
</div>

<div class="facts">
<div><b>989 / 1979</b><span>H100 dense TFLOPS, BF16 / FP8 (and INT8)</span></div>
<div><b>3.35 TB/s</b><span>H100 HBM3 bandwidth</span></div>
<div><b>295 FLOP/B</b><span>H100 BF16 ridge point R</span></div>
<div><b>9,000</b><span>B200 dense FP4 TFLOPS — 4× its BF16</span></div>
<div><b>16 / b<sub>w</sub></b><span>the best W-only speed-up: memory-bound, batch 1</span></div>
</div>

<div class="lab" data-lab="w4a16"><noscript>Interactive: speed-up over BF16 against batch size for W4A16, W8A16, W8A8 and W4A4 on real GPUs.</noscript></div>

<div class="rung" data-r="2" data-t="Instructions, kernels and epilogues"></div>

## Integer paths: dp4a and integer MMA

**`dp4a`** (NVIDIA GPUs since Pascal, compute capability 6.1) multiplies four INT8 pairs and adds them into an int32 in one instruction on the ordinary CUDA cores — four times the multiply-adds of an FP32 FMA. It needs no tensor cores and no tile shapes, which is why llama.cpp's CUDA kernels use it to multiply quantized weights with activations quantized to 8 bits on the fly.

**Integer MMA** puts the same idea in the tensor cores: Turing and Ampere `mma.sync` take s8/u8 (and s4/u4) fragments with int32 accumulators; Hopper's warpgroup `wgmma` takes s8 and FP8 (E4M3, E5M2) — and **dropped INT4**, so on an H100 a 4-bit weight must become 8 or 16 bits before it reaches a tensor core. Blackwell adds FP6 and FP4.

The accumulator matters. An INT8 product is at most 127² ≈ 2<sup>14</sup>, so a 4,096-long dot product needs up to 2<sup>26</sup>: int32 is safe, int16 is not — in the code below, an int16 accumulator would overflow on 64% of the outputs of an ordinary layer ([Chapter 1](./01_hardware_and_the_qdq_contract.md)).

<details class="walk" id="walk-intconv" data-walk="calib/intconv"><summary>PTQ end to end: one convolution executed with integers only</summary></details>

## Where the scales go: the epilogue, or the loop

With per-token activation scales s<sub>x,m</sub> and per-output-channel weight scales s<sub>w,n</sub>, the scales factor out of the sum:

$$y_{mn} = \sum_k (s_{x,m} q^x_{mk})(s_{w,n} q^w_{nk}) = s_{x,m}\, s_{w,n} \underbrace{\sum_k q^x_{mk} q^w_{nk}}_{\text{int32 accumulator}}.$$

So the tensor core runs pure integer math and the scales cost **one multiply per output** in the epilogue — this is why W8A8 uses exactly these granularities ([Chapter 4](./04_granularity.md)). A scale that varies **along K** — a weight group of 128 inputs — does not factor out: each group's partial sum must be rescaled and added inside the K loop. For W4A8 with g128 that is K/128 rescale-and-adds per output: few in count (0.78% of the MACs) but in the hot loop and in FP32, which is why QServe restructures W4A8 with progressive quantization ([Chapter 28](./28_w4a8_and_fullstack.md)).

**Blackwell moves block scales into the tensor core.** Its block-scaled MMA instructions take FP8/FP6/FP4 operands together with their per-block scale factors — E8M0 per 32 elements for MX formats, E4M3 per 16 for NVFP4 — and apply them inside the accumulation, so microscaled formats pay nothing for scales along K ([Chapter 29](./29_fp8_and_fp4.md)).

<details class="walk" id="walk-bitserial" data-walk="qat/bitserial"><summary>Bit-serial arithmetic: one bit-plane at a time</summary></details>

<details class="walk" id="walk-pack" data-walk="qat/pack"><summary>Packing odd widths: 3-bit or 6-bit codes into bytes</summary></details>

## FP8 accumulators are not quite FP32

Hopper's FP8 tensor cores accumulate with limited precision — DeepSeek's V3 report measured about 14 bits retained, and a maximum relative error near 2% on K = 4,096 GEMMs. Their fix, now standard in fine-grained FP8 kernels such as DeepGEMM: after every 128 elements of K (four `wgmma` steps), **promote** the partial sum to FP32 registers on the CUDA cores, where the per-block scales are also applied. The code simulates both and gets the same picture: 0.52% mean and 2.46% worst-case error with a 14-bit accumulator over the full K, 0.02% and 0.10% with promotion every 128.

## Mixed-input GEMM: W4A16

A W4A16 kernel never multiplies 4-bit numbers. It loads packed INT4 weights, **unpacks them to FP16 or BF16 in registers**, applies scale and zero-point, and feeds an ordinary 16-bit MMA. The win is purely bandwidth: 4.25 bits read per weight instead of 16.

The unpacking has to be nearly free, and there is a trick that makes it so. FP16 numbers between 1,024 and 2,048 are spaced exactly 1 apart, and 1,024.0 is the bit pattern `0x6400` with an all-zero mantissa. OR-ing a 4-bit code q into the low mantissa bits gives the FP16 number 1,024 + q — no conversion instruction. One `LOP3` (a three-input logic op) does the AND-mask and the OR on both 16-bit halves of a register at once, producing two FP16 values; one `HFMA2` with the precomputed constant −(1,024 + z)·s finishes the dequantization of both. **Three instructions per two weights**, against shift, AND, convert, subtract and multiply for each weight done naively.

<div class="lab" data-lab="unpack"><noscript>Interactive: the 0x6400 magic-number trick bit by bit, and why AWQ interleaves its nibbles.</noscript></div>

This is the reason for AWQ's odd nibble order 0, 2, 4, 6, 1, 3, 5, 7 ([Chapter 37](./37_other_formats.md)): the mask `0x000F000F` picks nibbles i and i + 4, and with that interleaving they hold **consecutive** output columns — exactly the pair an FP16x2 MMA fragment wants. Sequential order would give columns i and i + 4, and need a byte permute first.

## Marlin, Machete and CUTLASS

**Marlin** (Frantar et al., 2024) is the W4A16 kernel behind most GPU serving engines on Ampere and newer. It reaches close to the ideal ~4× over FP16 up to batch sizes of about 16–32 by: re-shuffling the weights **offline** so each thread's 128-bit load lands directly in its MMA fragment layout; streaming them with asynchronous copies through a multi-stage shared-memory pipeline so the tensor cores never wait; keeping the small activation matrix resident and reused; dequantizing with the trick above; and partitioning work across SMs so odd matrix shapes still fill the GPU. Variants cover INT8, FP8 and FP4 weights, act-order checkpoints, MoE layers and 2:4 sparsity.

**Machete** (Neural Magic, now Red Hat, 2024) is the Hopper successor: built on CUTLASS 3 with `wgmma` and TMA, it keeps the mixed-input speed-up to larger batches than Marlin's Ampere-style instructions can on an H100. **CUTLASS** itself supports mixed-input GEMMs — 16-bit activations with INT4, INT8 or FP8 weights, with scale-only or scale-and-zero dequantization in the main loop — which TensorRT-LLM and others build on.

## Batch 1: GEMV

At batch 1 the GEMM is a matrix-vector product. Tensor-core tiles need at least 8–16 rows, so most of the MMA would multiply padding; dedicated **GEMV** kernels instead have each warp stream whole rows of packed weights with wide coalesced loads, dequantize, multiply-accumulate on CUDA cores, and reduce with warp shuffles. The only goal is to read memory at full speed. llama.cpp's MMVQ goes one step further: it quantizes the activation vector to 8 bits and uses `dp4a`, so the dot product itself is integer.

<div class="rung" data-r="3" data-t="The integer pipeline and the crossover, computed"></div>

## Checking every claim

The code runs an INT8 GEMM with int32 accumulation and epilogue scales against the fake-quant float reference, counts the in-loop rescales a g128 W4A8 GEMM needs, verifies the `0x6400` unpack and AWQ's pairing on a real packed word, simulates a 14-bit FP8 accumulator with and without promotion every 128 elements, and computes the W4A16 speed-up curve for an 8192 × 8192 layer on an H100.

<details class="code-fold" markdown="1">
<summary>The quantized GEMM, instruction by instruction (60 lines)</summary>

```python
import numpy as np, ml_dtypes
rng = np.random.default_rng(0)

# 1. W8A8 INT8 GEMM: int8 x int8 products accumulated in int32, scales applied once in the epilogue
M, K, N = 16, 4096, 256
X = rng.standard_normal((M, K)).astype(np.float32) * np.exp(rng.standard_normal((M, 1)))   # tokens of different sizes
W = rng.standard_normal((N, K)).astype(np.float32) * 0.02
sx = np.abs(X).max(1, keepdims=True) / 127; sw = np.abs(W).max(1, keepdims=True) / 127   # per-token, per-output-channel
Xq = np.round(X / sx).astype(np.int8); Wq = np.round(W / sw).astype(np.int8)
acc = Xq.astype(np.int32) @ Wq.astype(np.int32).T                                       # what the tensor core computes
Y_int = acc * sx * sw.T                                                                  # epilogue: one multiply per output
Y_fq = (Xq * sx) @ (Wq * sw).T                                                           # fake-quant reference in float
print(f"INT8 GEMM: max |acc| = {np.abs(acc).max():,} (int32 limit 2,147,483,647; int16 would overflow at {np.mean(np.abs(acc) > 32767):.0%} of outputs)")
print(f"  epilogue scaling == fake-quant float GEMM: max relative difference {np.abs(Y_int - Y_fq).max() / np.abs(Y_fq).max():.1e}")

# Per-group scales along K (W4A8 g128) cannot be pulled out of the sum: each group's partial sum is rescaled inside the K loop
G = 128; Wg = W.reshape(N, K // G, G); swg = np.abs(Wg).max(2, keepdims=True) / 7
Wq4 = np.clip(np.round(Wg / swg), -7, 7).astype(np.int32)                               # INT4 codes, one scale per 128 inputs
part = np.einsum("mgk,ngk->mng", Xq.reshape(M, K // G, G).astype(np.int32), Wq4)        # int32 partial sum per group
Y_g = (part * swg[:, :, 0][None]).sum(2) * sx                                            # K/G rescale-and-add per output
print(f"W4A8 g128: {K // G} partial sums per output, so {M * N * (K // G):,} extra multiply-adds next to {M * N * K:,} MACs "
      f"({K // G / K:.2%}); matches float: {np.allclose(Y_g, (Xq * sx) @ (Wq4 * swg).reshape(N, K).T, rtol=1e-4, atol=1e-6)}")

# 2. INT4 -> FP16 without a conversion instruction: OR the nibble into the mantissa of 1024.0 (0x6400), subtract 1024
q = np.arange(16, dtype=np.uint16)
print("magic-number unpack exact for all 16 codes:", np.array_equal(((q | 0x6400).view(np.float16) - np.float16(1024)).astype(np.int32), q.astype(np.int32)))
codes = rng.integers(0, 16, 8)                                     # eight output columns' codes, AWQ-packed into one int32
pos = [0, 4, 1, 5, 2, 6, 3, 7]                                     # column j lives in nibble pos[j]
word = np.uint32(sum(int(codes[j]) << (4 * pos[j]) for j in range(8)))
pairs = []
for i in range(4):                                                  # one shift, one AND-OR (LOP3), one FP16x2 subtract per pair
    h = np.array([((int(word) >> (4 * i)) & 0x000F000F) | 0x64006400], dtype=np.uint32).view(np.float16) - np.float16(1024)
    pairs.append(h.astype(int).tolist())
print(f"codes by column {codes.tolist()} | AWQ word 0x{int(word):08X} | four shifts give FP16x2 pairs {pairs}")
print("  pairs are consecutive columns (0,1),(2,3),(4,5),(6,7):", [c for p in pairs for c in p] == codes.tolist())

# 3. FP8 accumulation precision: Hopper's FP8 tensor cores keep only ~14 bits in the accumulator (DeepSeek-V3 report)
def trunc(x, bits):                                                 # keep `bits` mantissa bits, round toward zero
    m, e = np.frexp(x); return np.ldexp(np.trunc(m * 2.0 ** bits) / 2.0 ** bits, e)
Kd, T = 4096, 2000
a = rng.standard_normal((T, Kd)); b = rng.standard_normal((T, Kd))
a8 = (a / (np.abs(a).max(1, keepdims=True) / 448)).astype(ml_dtypes.float8_e4m3fn).astype(np.float64)
b8 = (b / (np.abs(b).max(1, keepdims=True) / 448)).astype(ml_dtypes.float8_e4m3fn).astype(np.float64)
prod = a8 * b8; exact = prod.sum(1)
def accumulate(chunk, bits):                                        # limited-precision accumulator, promoted to FP32 every `chunk` elements
    out = np.zeros(T)
    for c0 in range(0, Kd, chunk):
        s = np.zeros(T)
        for k in range(c0, c0 + chunk, 32): s = trunc(s + prod[:, k:k + 32].sum(1), bits)    # one MMA step adds 32 products
        out = (out + s).astype(np.float32).astype(np.float64)
    return out
for name, chunk, bits in (("FP32 accumulator", Kd, 23), ("14-bit accumulator over all K", Kd, 13), ("14-bit, promoted every 128", 128, 13)):
    rel = np.abs(accumulate(chunk, bits) - exact) / np.sqrt(np.mean(exact ** 2))        # error relative to a typical output
    print(f"  {name:31s}: mean relative error {rel.mean():.2%}, worst {rel.max():.2%}")

# 4. The W4A16 crossover on an H100 (BF16 989 TFLOPS, 3.35 TB/s; dequant path at 85% of peak)
F, BW, eta, Kg, Ng = 989e12, 3.35e12, 0.85, 8192, 8192
t = lambda Mb, wb, e: max(Kg * Ng * wb / 8 / BW + 2 * Mb * (Kg + Ng) / BW, 2 * Mb * Kg * Ng / (F * e))
print("W4A16 speed-up over BF16 at M =", {m: round(t(m, 16, 1) / t(m, 4.25, eta), 2) for m in (1, 16, 64, 128, 256, 1024, 4096)})
print(f"compute-bound from M* = R·b_w·η/16 = {F / BW * 4.25 * eta / 16:.0f} (W4A16) and R = {F / BW:.0f} (BF16)")
```

```text
INT8 GEMM: max |acc| = 299,652 (int32 limit 2,147,483,647; int16 would overflow at 64% of outputs)
  epilogue scaling == fake-quant float GEMM: max relative difference 3.1e-08
W4A8 g128: 32 partial sums per output, so 131,072 extra multiply-adds next to 16,777,216 MACs (0.78%); matches float: True
magic-number unpack exact for all 16 codes: True
codes by column [0, 13, 5, 7, 10, 14, 4, 10] | AWQ word 0xAE7D4A50 | four shifts give FP16x2 pairs [[0, 13], [5, 7], [10, 14], [4, 10]]
  pairs are consecutive columns (0,1),(2,3),(4,5),(6,7): True
  FP32 accumulator               : mean relative error 0.00%, worst 0.00%
  14-bit accumulator over all K  : mean relative error 0.52%, worst 2.46%
  14-bit, promoted every 128     : mean relative error 0.02%, worst 0.10%
W4A16 speed-up over BF16 at M = {1: 3.76, 16: 3.72, 64: 3.61, 128: 2.02, 256: 1.04, 1024: 0.85, 4096: 0.85}
compute-bound from M* = R·b_w·η/16 = 67 (W4A16) and R = 295 (BF16)
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Epilogue scaling of the int32 accumulator equals the float fake-quant GEMM to 3·10<sup>−8</sup> relative. W4A8 g128 needs 32 partial sums per output (0.78% extra multiply-adds, all inside the loop). The magic-number unpack is exact for all 16 codes, and the four shifts of an AWQ word give columns (0,1), (2,3), (4,5), (6,7). A 14-bit FP8 accumulator errs by 0.52% on average and 2.46% at worst over K = 4,096; promoting every 128 cuts that to 0.02% and 0.10%. W4A16 runs 3.76× faster than BF16 at batch 1, 3.61× at 64, 2.02× at 128, 1.04× at 256 and 0.85× beyond.</div>

## The crossover, derived

For an M × K × N GEMM with b<sub>w</sub>-bit weights and 16-bit activations, the time is the larger of the memory and compute terms:

$$t(M) = \max\!\left(\frac{KN\,b_w/8 + 2M(K + N)}{\text{BW}},\; \frac{2MKN}{\eta F}\right).$$

At small M the weight bytes dominate and the speed-up over BF16 is 16/b<sub>w</sub> — 3.76 for 4.25 bits. The W4A16 GEMM turns compute-bound at M* = R·b<sub>w</sub>·η/16 = 295 × 4.25 × 0.85 / 16 ≈ **67**; the BF16 GEMM only at M = R = 295. Between the two, BF16 is still paying for bytes while W4A16 is paying for math, so the speed-up falls as ηR/M — 2.02 at 128. Past 295 both are compute-bound and W4A16 runs at η = 0.85 of BF16: **slower**, by the dequantization it does in the inner loop.

| Scheme | Weight bytes | Math | Speed-up, memory-bound | Speed-up, compute-bound | What it costs in accuracy |
|---|---|---|---|---|---|
| W4A16 | 0.27× | BF16 | ~3.8× | ~0.85× | Small with GPTQ/AWQ at g128 ([Chapters 24](./24_gptq.md)–[25](./25_awq.md)) |
| W8A16 | 0.5× | BF16 | ~2× | ~0.9× | Negligible |
| W8A8 INT8 | 0.5× | INT8 | ~2× | ~2× (A100: 624 vs 312) | Needs SmoothQuant on LLMs ([Chapter 26](./26_smoothquant.md)) |
| W8A8 FP8 | 0.5× | FP8 | ~2× | ~2× (H100: 1979 vs 989) | Near-lossless with per-token/per-channel scales ([Chapter 29](./29_fp8_and_fp4.md)) |
| W4A4 NVFP4 | 0.28× | FP4 | ~3.5× | ~4× (B200: 9000 vs 2250) | Needs microscaling, rotations or QAD ([Chapters 27](./27_rotation_methods.md), [29](./29_fp8_and_fp4.md), [13](./13_quantization_aware_distillation.md)) |
| W4A4 INT4 | 0.27× | INT4 | ~3.8× | ~4× on A100 only — no INT4 MMA on Hopper | Needs rotations ([Chapter 27](./27_rotation_methods.md)) |

**Only schemes that quantize both operands reduce arithmetic time**, and each step down in activation precision has to be paid for in accuracy work.

<div class="rung" data-r="4" data-t="Finding out which kernel actually ran"></div>

## Reading a profile

| Batch (tokens in the GEMM) | Bound | Kernel family that should run | If it doesn't |
|---|---|---|---|
| 1 | memory | dequant-fused GEMV, Marlin/Machete, llama.cpp MMVQ | A generic dequantize + cuBLAS path: slower than BF16 |
| 2–64 | memory | Marlin (Ampere, Ada), Machete (Hopper), CUTLASS mixed-input | Same |
| 64–300 | transition | W4A16 still helps a little; W8A8 FP8/INT8 now wins | W4A16 at or below BF16 speed |
| > 300 (prefill) | compute | FP8/INT8 or FP4 GEMMs (CUTLASS, DeepGEMM); BF16 for W4A16 | W4A16 slower than BF16 |

<details class="code-fold" markdown="1">
<summary>Measure the crossover on your own GPU</summary>

```python
# no-run — W4A16 (TorchAO, tinygemm layout) vs BF16 across batch sizes; needs a CUDA GPU
import torch, torch.utils.benchmark as tb
from torchao.quantization import quantize_, Int4WeightOnlyConfig
K = N = 8192
ref = torch.nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda")
q = torch.nn.Linear(K, N, bias=False, dtype=torch.bfloat16, device="cuda"); q.load_state_dict(ref.state_dict())
quantize_(q, Int4WeightOnlyConfig(group_size=128))
ref_c, q_c = torch.compile(ref, mode="max-autotune"), torch.compile(q, mode="max-autotune")
for M in (1, 16, 64, 128, 256, 1024, 4096):
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    t = {n: tb.Timer("f(x)", globals={"f": f, "x": x}).blocked_autorange(min_run_time=0.5).median for n, f in (("bf16", ref_c), ("w4", q_c))}
    print(f"M={M:5d}  BF16 {t['bf16'] * 1e6:8.1f} us  W4A16 {t['w4'] * 1e6:8.1f} us  speed-up {t['bf16'] / t['w4']:.2f}x")
# Then: nsys profile -o w4 python bench.py  — and read the kernel names in the GEMM rows.
```

</details>

<div class="callout pitfall"><span class="ct">Kernel pitfalls</span><ul><li><b>Shape constraints.</b> Fast mixed-input kernels require K and N to be multiples of their tile sizes and support a fixed set of group sizes; other layers silently route to a slower kernel.</li><li><b>Missing repack.</b> Marlin-family kernels need weights in their shuffled layout; engines repack at load — a custom loader that skips it gets wrong results or a fallback.</li><li><b>Benchmarking at batch 1 only.</b> The headline 3–4× disappears at prefill and at large decode batches.</li><li><b>Old GPUs.</b> Before Ampere there is no Marlin, and before Ada and Hopper no FP8 math: FP8 checkpoints run weight-only.</li><li><b>Unpromoted FP8 accumulation</b> in a hand-written kernel: fine for short K, visible error for long K.</li></ul></div>

<div class="rung" data-r="5" data-t="Where kernels are going"></div>

## Scales in silicon, tables in registers

Two directions are visible. **Hardware absorbs the quantization metadata**: Blackwell applies MX and NVFP4 block scales inside the tensor core, so the per-group-along-K problem that shaped W4A8 kernels disappears for microscaled formats. And **look-up-table kernels** serve formats that are not uniform grids at all: codebook and trellis formats (AQLM, QuIP#, EXL3) and LUT-based mixed-precision GEMMs such as FLUTE on GPUs and T-MAC on CPUs replace multiplication by table lookups — attractive at very low bits and batch 1, harder to keep fast as batch grows ([Chapter 30](./30_extreme_low_bit.md)).

<div class="callout frontier"><span class="ct">Open question</span>With FP4 math native and block scales free, does weight-only quantization keep a role in datacenter serving — or does it retreat to the edge and to batch-1 decoding, where bandwidth is all that matters?</div>

<div class="rung-end"></div>

## Key Takeaways

- W4A16 is a bandwidth optimization: 16-bit math on weights that were cheap to load. It peaks at ~16/b<sub>w</sub> at batch 1 and falls below BF16 once compute-bound.
- On an H100, W4A16 turns compute-bound at about 67 tokens per GEMM, BF16 at 295.
- Per-token and per-channel scales factor out into the epilogue; scales along K (groups) must be applied inside the loop — unless the tensor core does it (Blackwell block scaling).
- The `0x6400` trick turns two nibbles into two FP16 values with one LOP3; AWQ's interleaved packing exists to feed it consecutive columns.
- Hopper's FP8 accumulators keep about 14 bits; promote partial sums to FP32 every 128 elements.
- Only W8A8 and W4A4 reduce arithmetic time — and each requires its own accuracy work.

## Check yourself

<details class="check"><summary>Compute W4A16's speed-up over BF16 at batch 1 and at batch 1,024 on an H100, with η = 0.85.</summary><p>Batch 1: memory-bound, 16/4.25 = 3.76×. Batch 1,024: both compute-bound, so the ratio is η = 0.85 — W4A16 is 15% slower.</p></details>

<details class="check"><summary>Why can W8A8 with per-token and per-channel scales run as a pure int32 GEMM, while W4A8 with g128 cannot?</summary><p>The per-token and per-channel scales are constant along K and factor out of the sum, so they are applied once per output. A group scale changes every 128 elements of K, so each group's partial sum must be scaled before being added.</p></details>

<details class="check"><summary>What does OR-ing 0x6400 into a 4-bit code do, and why is it exact?</summary><p>It builds the FP16 number 1,024 + q: 0x6400 is 1,024.0 with a zero mantissa, and between 1,024 and 2,048 FP16 values are spaced by exactly 1, so the four low mantissa bits encode q exactly. Subtracting 1,024 (folded into an HFMA2 with the scale and zero-point) recovers the weight.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models | Frantar, Castro, Chen, Hoefler, Alistarh, 2024 | [arXiv:2408.11743](https://arxiv.org/abs/2408.11743) | Marlin's design and near-ideal W4A16 speed-ups to batch 16–32 |
| Who Says Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production | Kim et al., 2022 | [arXiv:2211.10017](https://arxiv.org/abs/2211.10017) | Fast integer-to-FP16 conversion with magic numbers, interleaved layouts |
| Introducing Machete, a mixed-input GEMM kernel optimized for NVIDIA Hopper GPUs | Neural Magic, 2024 | [neuralmagic.com](https://neuralmagic.com/blog/introducing-machete-a-mixed-input-gemm-kernel-optimized-for-nvidia-hopper-gpus/) | Hopper mixed-input GEMM on CUTLASS 3 |
| CUTLASS | NVIDIA | [github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | Mixed-input GEMMs, block-scaled GEMMs, epilogues |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | FP8 accumulation precision on Hopper, promotion every 128 elements |
| DeepGEMM | DeepSeek | [github.com/deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | Fine-grained-scaled FP8 GEMMs |
| PTX ISA (mma, wgmma, tcgen05) | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/cuda/parallel-thread-execution/) | Supported input types per tensor-core generation, block-scaled MMA |
| QServe: W4A8KV4 Quantization and System Co-design | Lin et al., 2024 | [arXiv:2405.04532](https://arxiv.org/abs/2405.04532) | The cost of group scales along K in W4A8 |
| FLUTE: Flexible Lookup Table Engine for LUT-quantized LLMs | Guo et al., 2024 | [arXiv:2407.10960](https://arxiv.org/abs/2407.10960) | LUT-based mixed-input GEMMs on GPUs |
| T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge | Wei et al., 2024 | [arXiv:2407.00088](https://arxiv.org/abs/2407.00088) | LUT-based low-bit kernels on CPUs |
