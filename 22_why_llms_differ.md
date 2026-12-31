---
title: "Chapter 22 — Why LLMs Are a Different Problem"
description: "The roofline argument that organizes all of LLM quantization: decode reads every weight for every token and is memory-bound, so weight-only 4-bit gives near-linear decode speed-ups and nothing for prefill; arithmetic intensity of prefill and decode derived; the batch size where the regime flips; outlier channels; why per-token dynamic scales are nearly free; the KV cache overtaking the weights; and why 'quantize the weights, leave the activations alone' is right for LLMs and wrong for CNNs — with ResNet-50 and Llama byte accounting."
related:
  - { id: mo-llm, why: "The LLM quantization chapter of the model-optimization guide." }
  - { id: langmod-gpu, why: "GPU memory hierarchy and the roofline for language models." }
  - { id: inference, why: "Prefill, decode and serving metrics." }
---

[← Back to Table of Contents](./README.md)

# Chapter 22 — Why LLMs Are a Different Problem

> *"For every word it writes, a language model reads its whole brain from memory once. Everything else follows from that."*

<div class="rung" data-r="0" data-t="Reading the whole encyclopedia for every word"></div>

## One word, one encyclopedia

Imagine a storyteller who knows everything because she has a giant encyclopedia. The strange rule is this: **to say the next word, she must read the entire encyclopedia from cover to cover.** Then the next word: read it all again.

She reads very fast and thinks even faster, but the encyclopedia is enormous, so almost all her time goes into reading. If someone prints the same encyclopedia with smaller letters on thinner pages — the same knowledge, a quarter of the paper — she reads it four times faster and tells the story four times faster.

Now suppose a hundred children each want their own story. She can read the encyclopedia once and say the next word for all hundred stories at the same time. Now reading isn't the slow part any more — thinking of a hundred words is. Thinner pages hardly help; she needs to think faster.

And one more thing: she keeps notes of everything said so far in each story, so she doesn't lose track. With a hundred long stories, the pile of notes grows until it is bigger than the encyclopedia itself.

That is a large language model. The encyclopedia is the weights; reading is memory bandwidth; thinking is arithmetic; the notes are the KV cache. Quantization for LLMs is mostly about thinner pages and smaller notes.

<div class="rung" data-r="1" data-t="Two phases, two bottlenecks"></div>

## The numbers that frame everything

<div class="facts">
<div><b>16.1 GB</b><span>Llama-3.1-8B weights in BF16</span></div>
<div><b>4.8 ms</b><span>to read them once at 3.35 TB/s (H100)</span></div>
<div><b>1 FLOP/B</b><span>intensity of a decode GEMM at batch 1</span></div>
<div><b>295 FLOP/B</b><span>H100's BF16 ridge point</span></div>
<div><b>128 KiB</b><span>KV cache per token, Llama-3.1-8B, BF16</span></div>
</div>

## Prefill and decode

<div class="compare">
<div><h4>Prefill — reading the prompt</h4><ul><li>All prompt tokens go through each layer together: a GEMM with $M$ = prompt length</li><li>Each weight is reused $M$ times: <b>compute-bound</b></li><li>Speeds up only if the <b>math</b> gets faster: FP8, INT8, FP4 tensor cores</li><li>Sets time-to-first-token (TTFT)</li></ul></div>
<div><h4>Decode — writing the answer</h4><ul><li>One new token per sequence per step: a GEMV, or a skinny GEMM with $M$ = batch size</li><li>Each weight is read once per step and used $M$ times: <b>memory-bound</b> until $M$ is in the hundreds</li><li>Speeds up if the <b>bytes</b> get fewer: weight-only INT4/INT8, smaller KV cache</li><li>Sets time per output token (TPOT)</li></ul></div>
</div>

The lab shows the consequence for a single layer: weight-only formats give large speed-ups at small batch and fade as the batch grows past the ridge, while formats that change the math (W8A8, W4A4) keep their speed-up.

<div class="lab" data-lab="w4a16"><noscript>Interactive: speed-up over BF16 against batch size for W4A16, W8A16, W8A8 and W4A4 on real GPUs.</noscript></div>

And the second consequence — at long context and large batch, the KV cache, not the weights, fills memory:

<div class="lab" data-lab="memory"><noscript>Interactive: weights, KV cache and activation memory for real LLMs at any format, context length and batch.</noscript></div>

<div class="rung" data-r="2" data-t="Why the LLM recipe is the opposite of the CNN recipe"></div>

## The roofline argument

A kernel's time is bounded below by both its arithmetic and its memory traffic: $t \ge \max(\text{FLOPs}/\text{peak},\ \text{bytes}/\text{bandwidth})$ ([Chapter 1](./01_hardware_and_the_qdq_contract.md)). Which term wins depends on **arithmetic intensity**, FLOPs per byte moved, compared with the hardware's **ridge point**, peak FLOP/s divided by bandwidth — 295 FLOP/byte for an H100 in BF16.

A linear layer applied to $M$ tokens is a GEMM of $M \times K$ activations with a $K \times N$ weight. In decode, $M$ is the batch size — often 1 to 32 — and the intensity is a few FLOP/byte: nearly 300 times below the ridge. The tensor cores wait for memory. **Halving the bytes of the weights halves the time**, and making the arithmetic faster changes nothing. In prefill, $M$ is the prompt length — thousands — and the intensity is in the thousands: compute-bound. Fewer weight bytes change nothing; faster arithmetic is the only lever.

## Weight-only 4-bit: near-linear for decode, zero for prefill

W4A16 stores weights in 4 bits (plus scales, ~4.25 bits total) and dequantizes them to BF16 inside the GEMM kernel ([Chapter 41](./41_quantized_kernels.md)). The arithmetic is still BF16. So:

- **Decode at small batch:** bytes fall by ~3.8×, and time falls by nearly as much.
- **Prefill and large-batch decode:** the GEMM is compute-bound on BF16 tensor cores — now with extra dequantization work in the inner loop. Speed-up is at most 1×, and a poor kernel is slower than BF16.

This is why every interactive, single-user LLM deployment — llama.cpp on a laptop, a chatbot on one GPU — uses weight-only quantization, and why high-throughput serving uses W8A8 FP8 or, on Blackwell, NVFP4 W4A4.

## Outlier channels

LLM activations have a few hidden-dimension channels with magnitudes tens to hundreds of times the rest, systematically, across tokens; they emerge with scale (LLM.int8() reported them becoming pervasive around 6.7B parameters) and are tied to "massive activations" that act as attention sinks. [Chapter 15](./15_outliers.md) covers the mechanism and the general fixes. What is specific to LLMs:

- The outliers sit in the **inputs** to the QKV and MLP projections — exactly the activations W8A8 must quantize.
- They make **per-tensor activation scales unusable** at INT8 and push activation quantization toward per-token scales, smoothing ([Chapter 26](./26_smoothquant.md)) or rotation ([Chapter 27](./27_rotation_methods.md)).
- **Weight-only quantization sidesteps them entirely**, which is a large part of its popularity.

## Per-token dynamic quantization is cheap here

A per-token dynamic scale needs one absolute-maximum over each token's $K$ activations at runtime — $K$ operations next to a GEMM's $2KN$. For $K = N = 4096$ that is about 0.01% overhead, and it fuses into the preceding kernel (RMSNorm or the activation function). It also adapts to every token, so tokens with an outlier don't wreck the scale of the others ([Chapter 9](./09_dynamic_vs_static.md)). In CNNs, the same idea is expensive: a spatial feature map has thousands of "rows" per image and NPUs want static scales compiled into fixed-point multipliers.

## The KV cache grows with context

Every generated or prompt token leaves keys and values in every layer: $2 \times L \times n_{kv} \times d_\text{head}$ numbers. For Llama-3.1-8B (32 layers, 8 KV heads of 128 dimensions, thanks to grouped-query attention) that is 128 KiB per token in BF16; for the 70B model, 320 KiB. The cache grows linearly with context length and batch size, the weights do not, so beyond some number of tokens in flight the cache is the larger of the two — and once the weights are quantized to 4 bits, that point arrives four times sooner. It then dominates both memory capacity (how many sequences fit) and decode bandwidth (attention reads the whole cache every step). KV-cache quantization is [Chapter 31](./31_kv_cache_quantization.md).

## Why "quantize the weights, leave the activations alone" is right for LLMs and wrong for CNNs

| Property | LLM decode | CNN inference | Consequence |
|---|---|---|---|
| Weight reuse per byte read | batch size ($M$ = 1–64) | output pixels × batch (thousands) | LLM decode is memory-bound on weights |
| Share of bytes that are weights | > 99.9% at small batch | about half at batch 1, a few % at batch 32 | weight-only helps LLMs a lot, CNNs little |
| Activation outliers | severe, systematic | mild | activation quantization is the hard part for LLMs |
| Where it runs | GPUs with BF16 math | NPUs with INT8 math | CNNs need INT8 activations to use the hardware at all |
| Recipe | W4A16 (interactive), W8A8 FP8 / W4A4 (throughput) | W8A8 INT8, static | Opposite defaults |

The measurement in rung 3 makes the middle row concrete. For a CNN, the feature maps are a large share of memory traffic and the target's integer units need integer inputs; weight-only quantization leaves both untouched.

## The scheme space, by regime

| Scheme | Helps decode | Helps prefill | Main risk | Choose this when |
|---|---|---|---|---|
| **W4A16** (GPTQ, AWQ, GGUF) | ~3.5–3.8× at batch 1 | no | weight error at 4 bits | Interactive, single-user, memory-limited |
| **W8A16** | ~2× | no | negligible accuracy loss | Conservative memory savings |
| **W8A8 FP8** | 2× | 2× | activation outliers (mild in FP8) | Throughput serving on Hopper/Blackwell |
| **W8A8 INT8** | 2× | 2× | activation outliers (needs smoothing) | Ampere-class GPUs, CPUs |
| **W4A8** (QServe) | ~3.5× | ~2× | dequantization cost in the kernel | High-throughput on INT8 hardware |
| **W4A4 NVFP4** | ~3.5× | ~4× | 4-bit activations | Blackwell |
| **KV-cache FP8 / INT4** | at long context | no | attention quality at very low bits | Long context or large batch |

<div class="rung" data-r="3" data-t="Arithmetic intensity, derived and counted"></div>

## Intensity of a linear layer

A GEMM with $M$ tokens, a $K \times N$ weight stored at $b_w$ bits, and 2-byte activations performs $2MKN$ FLOPs and moves at least

$$\underbrace{KN\,\tfrac{b_w}{8}}_{\text{weights}} + \underbrace{2MK}_{\text{input}} + \underbrace{2MN}_{\text{output}} \ \text{bytes}.$$

For $M \ll K, N$ the weight term dominates, so

$$I(M) \approx \frac{2MKN}{KN\,b_w/8} = \frac{16\,M}{b_w}\ \text{FLOP/byte}.$$

At $M = 1$: 1 FLOP/byte for BF16, 4 for INT4. The kernel stays memory-bound until $I(M)$ reaches the ridge $R$, i.e. until

$$M^* = \frac{R\, b_w}{16}.$$

On an H100 ($R = 295$ in BF16), $M^* \approx 295$ tokens for BF16 weights and $\approx 78$ for 4.25-bit weights. Past $M^*$, the 4-bit kernel is compute-bound on BF16 tensor cores and its advantage is gone — exactly the crossover the W4A16 lab shows. For prefill, $M$ is the prompt length, far past $M^*$.

## Counting it

The code computes intensities for an 8192 × 8192 layer, roofline step times for Llama-3.1-8B, the byte split of ResNet-50 at batch 1 and 32, the KV-cache crossover for Llama-3.1-8B and 70B, and the cost of per-token scales. It uses the H100 SXM's published bandwidth and dense peaks; real kernels reach 70–90% of these bounds, so ratios are more reliable than absolute times.

<details class="code-fold" markdown="1">
<summary>Prefill vs decode, ResNet vs Llama, weights vs KV (48 lines)</summary>

```python
BW, PEAK = 3.35e12, {"bf16": 989e12, "fp8": 1979e12}       # H100 SXM: HBM bytes/s, dense tensor FLOP/s
print(f"H100 ridge point: {PEAK['bf16'] / BW:.0f} FLOP/byte (BF16), {PEAK['fp8'] / BW:.0f} (FP8)")

def gemm(M, K, N, wbits, abytes=2):                          # one GEMM: arithmetic intensity and roofline time
    flops = 2 * M * K * N
    bytes_ = K * N * wbits / 8 + M * K * abytes + M * N * abytes
    return flops / bytes_, flops, bytes_
for M, what in ((1, "decode, batch 1"), (16, "decode, batch 16"), (4096, "prefill, 4096 tokens")):
    ai = {b: gemm(M, 8192, 8192, b)[0] for b in (16, 8, 4)}
    print(f"8192x8192 layer, {what:21s}: intensity BF16 {ai[16]:7.1f} | W8A16 {ai[8]:7.1f} | W4A16 {ai[4]:7.1f} FLOP/byte")

# Whole-model roofline for Llama-3.1-8B: 8.03e9 parameters, 2 FLOP per parameter per token
P = 8.03e9
def step_time(tokens, wbits, peak="bf16"):
    return max(P * wbits / 8 / BW, 2 * P * tokens / PEAK[peak])
for tokens, what in ((1, "decode step, batch 1"), (256, "decode step, batch 256"), (4096, "prefill, 4096 tokens")):
    t16 = step_time(tokens, 16)
    print(f"Llama-3.1-8B {what:22s}: BF16 {t16 * 1e3:7.2f} ms | W4A16 speed-up {t16 / step_time(tokens, 4.25):4.2f}x"
          f" | W8A8-FP8 speed-up {t16 / step_time(tokens, 8, 'fp8'):4.2f}x")

# ResNet-50 at batch B: where do the bytes go? (conv weights vs feature maps read and written, no fusion)
def resnet50(B, wbytes=2, abytes=2):
    layers, C = [(7, 3, 64, 112, 2)], 64                     # (kernel, C_in, C_out, output size, stride)
    for blocks, mid, out, size in ((3, 64, 256, 56), (4, 128, 512, 28), (6, 256, 1024, 14), (3, 512, 2048, 7)):
        for i in range(blocks):
            layers += [(1, C, mid, size, 1), (3, mid, mid, size, 1), (1, mid, out, size, 1)] + ([(1, C, out, size, 1)] if i == 0 else [])
            C = out
    w = sum(k * k * ci * co for k, ci, co, s, _ in layers) * wbytes
    a = sum(B * (s * st) ** 2 * ci + B * s * s * co for k, ci, co, s, st in layers) * abytes
    f = sum(2 * B * s * s * k * k * ci * co for k, ci, co, s, _ in layers)
    return w, a, f
for B in (1, 32):
    w, a, f = resnet50(B)
    print(f"ResNet-50, batch {B:2d}: weights {w / 1e6:5.1f} MB, feature maps {a / 1e6:6.1f} MB "
          f"-> weights are {w / (w + a):5.1%} of the bytes; intensity {f / (w + a):5.0f} FLOP/byte")
w, a, f = resnet50(1)
print(f"  batch 1, W4A16: bytes x{(w + a) / (w / 4 + a):.2f} fewer | W8A8: x{(w + a) / (w / 2 + a / 2):.2f} fewer, and INT8 math")

# The KV cache: bytes per token = 2 (K and V) * layers * kv_heads * head_dim * bytes
for name, L, kvh, Pm in (("Llama-3.1-8B", 32, 8, 8.03e9), ("Llama-3.1-70B", 80, 8, 70.6e9)):
    kv = 2 * L * kvh * 128 * 2
    for wb in (16, 4.25):
        print(f"{name:14s} KV {kv // 1024} KiB/token (BF16); weights at {wb:5.2f} bits = {Pm * wb / 8 / 1e9:6.1f} GB; "
              f"KV overtakes weights at {Pm * wb / 8 / kv:9,.0f} tokens in flight")

# Per-token dynamic activation scales: one absmax per token row, next to a K x N GEMM
K, N = 4096, 4096
print(f"per-token absmax costs {K} ops per token against {2 * K * N:,} GEMM FLOPs: {K / (2 * K * N):.4%} overhead")
```

```text
H100 ridge point: 295 FLOP/byte (BF16), 591 (FP8)
8192x8192 layer, decode, batch 1      : intensity BF16     1.0 | W8A16     2.0 | W4A16     4.0 FLOP/byte
8192x8192 layer, decode, batch 16     : intensity BF16    15.9 | W8A16    31.8 | W4A16    63.0 FLOP/byte
8192x8192 layer, prefill, 4096 tokens : intensity BF16  2048.0 | W8A16  2730.7 | W4A16  3276.8 FLOP/byte
Llama-3.1-8B decode step, batch 1  : BF16    4.79 ms | W4A16 speed-up 3.76x | W8A8-FP8 speed-up 2.00x
Llama-3.1-8B decode step, batch 256: BF16    4.79 ms | W4A16 speed-up 1.15x | W8A8-FP8 speed-up 2.00x
Llama-3.1-8B prefill, 4096 tokens  : BF16   66.51 ms | W4A16 speed-up 1.00x | W8A8-FP8 speed-up 2.00x
ResNet-50, batch  1: weights  46.9 MB, feature maps   37.2 MB -> weights are 55.8% of the bytes; intensity    92 FLOP/byte
ResNet-50, batch 32: weights  46.9 MB, feature maps 1191.4 MB -> weights are  3.8% of the bytes; intensity   199 FLOP/byte
  batch 1, W4A16: bytes x1.72 fewer | W8A8: x2.00 fewer, and INT8 math
Llama-3.1-8B   KV 128 KiB/token (BF16); weights at 16.00 bits =   16.1 GB; KV overtakes weights at   122,528 tokens in flight
Llama-3.1-8B   KV 128 KiB/token (BF16); weights at  4.25 bits =    4.3 GB; KV overtakes weights at    32,547 tokens in flight
Llama-3.1-70B  KV 320 KiB/token (BF16); weights at 16.00 bits =  141.2 GB; KV overtakes weights at   430,908 tokens in flight
Llama-3.1-70B  KV 320 KiB/token (BF16); weights at  4.25 bits =   37.5 GB; KV overtakes weights at   114,460 tokens in flight
per-token absmax costs 4096 ops per token against 33,554,432 GEMM FLOPs: 0.0122% overhead
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>A decode GEMM at batch 1 has intensity 1 FLOP/byte (4 with INT4 weights) against a ridge of 295; prefill over 4096 tokens has 2048. On the roofline, W4A16 speeds up Llama-3.1-8B decode by 3.76× at batch 1, 1.15× at batch 256 and 1.00× in prefill; W8A8-FP8 gives 2× everywhere because it changes the math. ResNet-50's weights are 56% of its bytes at batch 1 and 4% at batch 32, so W4A16 would cut its traffic by at most 1.7× at batch 1 while W8A8 halves all of it and enables INT8 math. The KV cache overtakes BF16 weights at ~123k tokens in flight for the 8B model — and at ~33k once the weights are 4-bit. Per-token scales cost 0.01% of the GEMM's arithmetic.</div>

"Tokens in flight" counts all sequences together: 32 concurrent requests at 4k context are 131k tokens, already past the crossover for a 4-bit 8B model. This is why serving systems quantize the KV cache even when single-user tools don't.

<div class="rung" data-r="4" data-t="Finding your regime before choosing a format"></div>

## Diagnose the regime first

1. **Measure prefill and decode separately**: time-to-first-token and time per output token at your real prompt lengths and concurrency. Most quantization decisions follow from which one you need to improve.
2. **Know your batch.** Interactive single-user (batch 1–4): memory-bound decode → weight-only. Shared serving (batch 32–256): approaching compute-bound → W8A8 FP8 or W4A4/W4A8. The crossover is $M^* = R\,b_w/16$ for your GPU.
3. **Count tokens in flight × KV bytes per token** against your weights. If the cache is larger, quantize it first.
4. **Then pick a method** for the chosen format: GPTQ/AWQ for W4A16 (Chapters 24–25), SmoothQuant or FP8 for W8A8 (Chapters 26, 29), rotation for W4A4 (Chapter 27), KV methods (Chapter 31).

```bash
# no-run — serve the same model three ways in vLLM and compare TTFT/TPOT at your load
vllm serve meta-llama/Llama-3.1-8B-Instruct                                   # BF16 baseline
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization fp8 --kv-cache-dtype fp8   # W8A8 FP8 + FP8 KV
vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4                 # W4A16 (AWQ checkpoint)
```

<div class="callout pitfall"><span class="ct">Regime pitfalls</span><ul><li><b>Benchmarking at batch 1, deploying at batch 64.</b> A W4A16 model that is 3.5× faster in a single-user benchmark may be no faster — or slower — under serving load.</li><li><b>Judging by prefill-heavy benchmarks.</b> Long-prompt, short-answer workloads are compute-bound; weight-only quantization does little for them.</li><li><b>Ignoring the KV cache.</b> At long context, quantizing weights from 8 to 4 bits saves less memory than quantizing the cache from 16 to 8.</li></ul></div>

<div class="rung" data-r="5" data-t="How the regime boundaries are moving"></div>

## Changes to the picture

- **Speculative decoding** verifies several draft tokens per step, multiplying $M$ in decode and pushing it toward compute-bound — reducing what weight-only quantization buys.
- **Mixture-of-experts** reads only the active experts' weights per token at batch 1 but nearly all of them at large batch ([Chapter 33](./33_moe_ssm_multimodal.md)); the effective intensity per expert is lower than for a dense model at the same batch.
- **Disaggregated serving** runs prefill and decode on separate GPU pools, so each phase can use the format that suits its bottleneck.
- **FP4 tensor cores** (Blackwell) make W4A4 the first format that helps both phases by about 4×, which is why NVFP4 is reshaping LLM serving ([Chapter 29](./29_fp8_and_fp4.md)).

<div class="callout frontier"><span class="ct">Open question</span>As batch sizes grow and speculative decoding spreads, decode moves toward the compute-bound regime where weight-only formats stop paying. Whether weight-only 4-bit remains the default for interactive deployments, or W4A4 with native FP4 math replaces it everywhere, depends on how quickly FP4-capable hardware reaches laptops and phones.</div>

<div class="rung-end"></div>

## Key Takeaways

- Decode reads every weight once per step and uses it $M$ times; at small batch it is memory-bound by a factor of hundreds. Prefill is compute-bound.
- Weight-only 4-bit cuts decode time almost in proportion to bytes and does nothing for prefill or large-batch decode; the crossover batch is $M^* = R\,b_w/16$.
- Formats that change the arithmetic (FP8, INT8, FP4 activations) are the only way to speed up prefill and high-throughput serving.
- Per-token dynamic activation scales are nearly free in LLMs.
- The KV cache grows with tokens in flight and overtakes the weights — sooner once the weights are quantized.
- CNNs move a large share of their bytes as feature maps and run on integer hardware, so their default is W8A8; LLMs' default for interactive use is W4A16.

## Check yourself

<details class="check"><summary>Why does W4A16 not speed up prefill?</summary><p>Prefill's GEMMs have intensity in the thousands, far above the ridge point; they are compute-bound on BF16 tensor cores. Fewer weight bytes don't reduce the arithmetic, and dequantization adds work.</p></details>

<details class="check"><summary>On a GPU with a ridge point of 150 FLOP/byte, at roughly what batch does a 4.25-bit weight-only GEMM become compute-bound?</summary><p>$M^* = R\,b_w/16 = 150 \times 4.25 / 16 \approx 40$ tokens.</p></details>

<details class="check"><summary>A 4-bit Llama-3.1-8B serves 32 users at 8k context. Which is bigger, the weights or the BF16 KV cache?</summary><p>Weights ≈ 4.3 GB. KV = 32 × 8192 × 128 KiB ≈ 34 GB — eight times the weights.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Roofline: An Insightful Visual Performance Model for Multicore Architectures | Williams, Waterman, Patterson, 2009 | [doi:10.1145/1498765.1498785](https://dl.acm.org/doi/10.1145/1498765.1498785) | The roofline model |
| Efficiently Scaling Transformer Inference | Pope et al., 2022 | [arXiv:2211.05102](https://arxiv.org/abs/2211.05102) | Prefill vs decode cost analysis |
| LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale | Dettmers et al., 2022 | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) | Emergent outlier features with scale |
| Massive Activations in Large Language Models | Sun et al., 2024 | [arXiv:2402.17762](https://arxiv.org/abs/2402.17762) | Massive activations as attention sinks |
| The Llama 3 Herd of Models | Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Model dimensions used for the KV arithmetic |
| Efficient Memory Management for Large Language Model Serving with PagedAttention | Kwon et al., 2023 | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | KV-cache capacity as the serving bottleneck |
| DistServe: Disaggregating Prefill and Decoding | Zhong et al., 2024 | [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) | Separate pools for prefill and decode |
| NVIDIA H100 Tensor Core GPU datasheet | NVIDIA | [nvidia.com](https://www.nvidia.com/en-us/data-center/h100/) | Bandwidth and dense peak throughput |
