---
title: "Chapter 40 — LLM Serving Stacks"
description: "vLLM, SGLang, TensorRT-LLM, llama.cpp and Ollama, ExLlamaV2/V3, MLC-LLM and TGI on one template — which quantized formats each ingests, which kernels run them, what it can quantize on the fly, how it quantizes the KV cache, and where it silently takes a slow path — plus llm-compressor and the other producers, a single 'format X on hardware Y' table, and a capacity planner showing that quantization's biggest serving win is room for more sequences."
related:
  - { id: langmod-serve, why: "Serving systems, batching and scheduling in depth." }
  - { id: langmod-kv, why: "KV-cache management, which sets the batch quantization makes room for." }
  - { id: mo-tools, why: "The producer toolkits that write these checkpoints." }
  - { id: inference, why: "Inference notes and recommendations for HPC serving." }
---

[← Back to Table of Contents](./README.md)

# Chapter 40 — LLM Serving Stacks

> *"A format your server cannot execute natively is a compression scheme, not an optimization."*

<div class="rung" data-r="0" data-t="Recipe cards and cooks"></div>

## The cook has to read the card

A restaurant gets its recipes on cards. Some cards are written in a shorthand that saves paper — a quantized model is one of those cards. A cook who reads that shorthand fluently cooks fast. A cook who doesn't can still make the dish, by translating every line back into long-hand first — and the dish comes out the same but takes far longer. Nobody tells the customer which cook they got.

And a restaurant isn't judged by one plate. It's judged by how many tables it can serve at once, and that depends on counter space: every table's order in progress takes up room on the counter. Shorthand cards take less room on the shelf, which leaves more counter for orders. That is most of what quantization does for a server: not one plate faster, but **many more tables at once**.

<div class="rung" data-r="1" data-t="Producers, formats, engines, kernels"></div>

## From checkpoint to kernel

<div class="flow">
<div class="fn c1"><span class="k">1 · produce</span><b>Quantize</b>llm-compressor, ModelOpt, GPTQModel, AutoRound, llama-quantize, EXL converters.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">2 · store</span><b>Checkpoint format</b>compressed-tensors, GPTQ/AWQ, ModelOpt FP8/NVFP4, GGUF, EXL2/EXL3, MLX (<a href="./37_other_formats.html">Chapter 37</a>).</div>
<div class="fa">→</div>
<div class="fn c3"><span class="k">3 · load</span><b>Serving engine</b>Maps the format to a quantization method and its layers.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">4 · dispatch</span><b>Kernel</b>Marlin, Machete, CUTLASS, DeepGEMM, MMQ — or a slow fallback.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">5 · run</span><b>Hardware path</b>INT8/FP8/FP4 tensor cores, or BF16 after dequantization.</div>
</div>

<div class="cards">
<div class="card c1"><span class="k">datacenter, throughput</span><h4>vLLM · SGLang · TensorRT-LLM</h4><p>Paged KV cache, continuous batching, the widest kernel coverage for FP8, INT8, W4A16 and FP4.</p></div>
<div class="card c4"><span class="k">local, any hardware</span><h4>llama.cpp · Ollama</h4><p>GGUF on CPUs, Apple silicon, CUDA, ROCm and Vulkan.</p></div>
<div class="card c5"><span class="k">one consumer GPU</span><h4>ExLlamaV2/V3 · TabbyAPI</h4><p>EXL2 and EXL3 at fractional bitrates for one or a few users.</p></div>
<div class="card c6"><span class="k">compile anywhere</span><h4>MLC-LLM</h4><p>TVM-compiled kernels for GPUs, phones and the browser.</p></div>
</div>

Quantization touches the three serving metrics differently:

<div class="compare">
<div><h4>Prefill (time to first token)</h4><ul><li>Many tokens at once: GEMMs are <b>compute-bound</b></li><li>Only formats that change the math help — W8A8 (FP8, INT8), W4A4 (NVFP4)</li><li>W4A16 can be slightly <b>slower</b>: dequantization inside a compute-bound loop (<a href="./41_quantized_kernels.html">Chapter 41</a>)</li></ul></div>
<div><h4>Decode (inter-token latency, throughput)</h4><ul><li>One token per sequence per step: <b>memory-bound</b> at small batch</li><li>Fewer weight bytes → faster steps; W4A16 shines at batch 1</li><li>Smaller weights and KV leave room for <b>more sequences</b> — the aggregate win</li></ul></div>
</div>

<div class="lab" data-lab="servefit"><noscript>Interactive: weights, KV budget, maximum concurrency and decode throughput for BF16, FP8, INT8, W4A16 and NVFP4 on real GPUs.</noscript></div>

<div class="rung" data-r="2" data-t="Engine by engine"></div>

Each engine below is described by the same five fields: the formats it **ingests**, the **kernels** that run them, what it can **quantize on the fly**, how it quantizes the **KV cache**, and where it **silently** takes a slow path.

## vLLM

<dl class="spec c1">
<dt>Ingests</dt><dd><b>compressed-tensors</b> (llm-compressor's output: W4A16, W8A16, W8A8 INT8 and FP8 — per-tensor, per-channel or block-scaled — NVFP4, 2:4 sparse), GPTQ and AWQ checkpoints, ModelOpt FP8/NVFP4 exports, MXFP4 (gpt-oss), bitsandbytes, AMD Quark, TorchAO, and GGUF (experimental).</dd>
<dt>Kernels</dt><dd><b>Marlin</b> for weight-only INT4/INT8/FP8/FP4 on Ampere and newer; <b>Machete</b>, the Hopper mixed-input GEMM; CUTLASS scaled-mm for W8A8 INT8 and FP8; CUTLASS and FlashInfer FP4 GEMMs on Blackwell; fused MoE kernels for each family; ROCm kernels on AMD.</dd>
<dt>On the fly</dt><dd><code>--quantization fp8</code> quantizes BF16 weights to FP8 at load (dynamic per-token activations; weight-only W8A16 through Marlin on Ampere); bitsandbytes quantizes at load too.</dd>
<dt>KV cache</dt><dd><code>--kv-cache-dtype fp8</code> (E4M3 or E5M2), with per-tensor scales from the checkpoint — or 1.0 when the checkpoint has none.</dd>
<dt>Silent slow paths</dt><dd><ul><li>The kernel is chosen per layer from the format and the GPU; the startup log names it — read it.</li><li>Uncalibrated FP8 KV scales (1.0) can cost accuracy on models with large K or V values.</li><li>GGUF runs, but through slower paths than native formats.</li><li>GPUs older than Ampere lose Marlin and fall back to older kernels, or to no support at all.</li></ul></dd>
</dl>

## SGLang

<dl class="spec c2">
<dt>Ingests</dt><dd>FP8 (including DeepSeek-style block-scaled FP8), compressed-tensors, GPTQ and AWQ, ModelOpt FP8 and NVFP4, W8A8 INT8, MXFP4.</dd>
<dt>Kernels</dt><dd><code>sgl-kernel</code> (CUTLASS INT8/FP8/FP4 GEMMs, Marlin), FlashInfer attention, and <b>DeepGEMM</b> for fine-grained-scaled FP8 GEMMs on Hopper and Blackwell.</dd>
<dt>On the fly</dt><dd><code>--quantization fp8</code>; TorchAO configs with <code>--torchao-config</code> (for example <code>int4wo-128</code>, <code>int8dq</code>).</dd>
<dt>KV cache</dt><dd><code>--kv-cache-dtype fp8_e4m3</code> or <code>fp8_e5m2</code>.</dd>
<dt>Silent slow paths</dt><dd><ul><li>As in vLLM: a format/GPU pair without a fused kernel runs a generic path; check the log.</li><li>On-the-fly quantization repeats at every start and is round-to-nearest — no calibration.</li></ul></dd>
</dl>

## TensorRT-LLM

<dl class="spec c3">
<dt>Ingests</dt><dd>Checkpoints quantized by <b>ModelOpt</b> — FP8 (per-tensor and block-scaled), NVFP4, INT4 AWQ (W4A16), W4A8 AWQ, INT8 SmoothQuant, INT8/INT4 weight-only — and pre-quantized FP8/NVFP4 checkpoints in Hugging Face format.</dd>
<dt>Kernels</dt><dd>NVIDIA's own CUTLASS-based GEMMs (FP8, NVFP4 on Blackwell, mixed-input INT4), weight-only GEMV kernels for small batches, FP8 attention, MoE kernels.</dd>
<dt>On the fly</dt><dd>The LLM API can run ModelOpt calibration when it builds the model; otherwise quantize with ModelOpt first.</dd>
<dt>KV cache</dt><dd>FP8 and INT8 (NVFP4 on Blackwell), with calibrated scales.</dd>
<dt>Silent slow paths</dt><dd><ul><li>On the TensorRT backend, format, KV dtype, batch and sequence limits are baked into the engine: changing any of them means a rebuild.</li><li>A layer excluded from quantization (often <code>lm_head</code>) runs in BF16 — intended, but count it in the memory budget.</li></ul></dd>
</dl>

## llama.cpp and Ollama

<dl class="spec c4">
<dt>Ingests</dt><dd><b>GGUF only</b>: legacy, K-, I-, ternary and MXFP4 types (<a href="./35_gguf_part1.html">Chapters 35</a> and <a href="./36_gguf_part2.html">36</a>). Ollama wraps the same formats and pulls Q4_K_M by default.</dd>
<dt>Kernels</dt><dd>CPU dot products of quantized weights with activations quantized to 8 bits on the fly, with Q4_0 and IQ4_NL repacked at load into interleaved layouts for AVX2/AVX-512/NEON (and AMX on Xeon). CUDA: <b>MMQ</b> integer kernels (dp4a and INT8 tensor cores on Q8_1-quantized activations), <b>MMVQ</b> for batch 1, dequantize-plus-cuBLAS for large batches. Metal, Vulkan, HIP and SYCL backends.</dd>
<dt>On the fly</dt><dd>No: <code>llama-quantize</code> runs offline — in minutes, from a BF16 GGUF, with an imatrix and per-tensor overrides.</dd>
<dt>KV cache</dt><dd><code>--cache-type-k</code>/<code>--cache-type-v</code> in f16, q8_0, q5_1, q5_0, q4_1, q4_0 or iq4_nl; a quantized V cache needs flash attention. Ollama: <code>OLLAMA_KV_CACHE_TYPE=q8_0</code> with <code>OLLAMA_FLASH_ATTENTION=1</code>.</dd>
<dt>Silent slow paths</dt><dd><ul><li>Layers that don't fit in VRAM run on the CPU: with <code>-ngl</code> too low (llama.cpp) or memory short (Ollama — <code>ollama ps</code> shows the CPU/GPU split).</li><li>An op a backend lacks runs on the CPU.</li><li>I-quants decode more slowly than K-quants on CPUs and some GPUs.</li></ul></dd>
</dl>

## ExLlamaV2 and ExLlamaV3

<dl class="spec c5">
<dt>Ingests</dt><dd><b>EXL2</b> (V2): GPTQ-derived, with bits mixed per layer by a measurement pass to hit a target average from about 2 to 8 bits per weight; V2 also loads GPTQ. <b>EXL3</b> (V3): a streamlined QTIP — trellis-coded quantization after Hadamard incoherence processing — at a target average bitrate, with the output head set separately.</dd>
<dt>Kernels</dt><dd>Hand-written CUDA kernels tuned for one to a few concurrent sequences on consumer NVIDIA GPUs; served through <b>TabbyAPI</b> (OpenAI-compatible).</dd>
<dt>On the fly</dt><dd>No: a converter with calibration data, minutes to hours depending on size.</dd>
<dt>KV cache</dt><dd>Quantized caches at 4, 6 or 8 bits (V2), and configurable bits for K and V (V3).</dd>
<dt>Silent slow paths</dt><dd><ul><li>Built for low concurrency: aggregate throughput at high batch trails the datacenter engines.</li><li>Trellis decoding costs more arithmetic per weight than a nibble lookup: at equal size, EXL3 can decode slower than a K-quant on the same GPU.</li></ul></dd>
</dl>

## MLC-LLM

<dl class="spec c6">
<dt>Ingests</dt><dd>Weights converted by <code>mlc_llm convert_weight</code> into its own group-quantized layout — <code>q4f16_1</code> (4-bit, group 32, FP16 scales), <code>q4f32_1</code>, <code>q3f16_1</code>, <code>q0f16</code> (unquantized) — and an AWQ mode.</dd>
<dt>Kernels</dt><dd>Generated by Apache TVM for each target: CUDA, ROCm, Vulkan, Metal, OpenCL, WebGPU (WebLLM), iOS and Android.</dd>
<dt>On the fly</dt><dd>Quantization happens in the conversion: round-to-nearest, data-free, fast.</dd>
<dt>KV cache</dt><dd>Paged FP16 cache.</dd>
<dt>Silent slow paths</dt><dd><ul><li><code>q4f16_1</code> is plain RTN: no GPTQ- or AWQ-level quality unless you use the AWQ mode.</li><li>Each model × quantization × target needs a compiled model library.</li></ul></dd>
</dl>

## Text Generation Inference

<dl class="spec c1">
<dt>Status</dt><dd>Hugging Face put TGI in <b>maintenance mode in December 2025</b> — bug fixes only. New deployments should use vLLM or SGLang.</dd>
<dt>Ingests</dt><dd>GPTQ, AWQ, Marlin, EXL2, compressed-tensors and FP8 checkpoints; quantizes at load with EETQ (INT8), bitsandbytes (NF4, INT8) and FP8.</dd>
<dt>Migrating</dt><dd>Checkpoints in GPTQ, AWQ, FP8 and compressed-tensors formats load in vLLM and SGLang unchanged; EXL2 needs ExLlamaV2/TabbyAPI or re-quantization.</dd>
</dl>

## The producer side: llm-compressor and friends

**llm-compressor** (from the vLLM project) applies a **recipe** of modifiers to a Hugging Face model and saves compressed-tensors safetensors that vLLM and SGLang load directly: `QuantizationModifier` (round-to-nearest with a scheme such as `FP8_DYNAMIC`, `W4A16`, `NVFP4`), `GPTQModifier`, `AWQModifier`, `SmoothQuantModifier`, rotation modifiers (QuIP-style Hadamard, SpinQuant), and `SparseGPTModifier` for 2:4 sparsity. Each modifier takes `targets` (usually `"Linear"`) and `ignore` (usually `lm_head` and MoE routers). The other producers: **ModelOpt** (for TensorRT-LLM, vLLM and SGLang), **GPTQModel** (GPTQ format), **AutoRound** (Intel; exports GPTQ, AWQ and GGUF), **AMD Quark**, `llama-quantize` (GGUF) and the EXL2/EXL3 converters. AutoAWQ is archived; its role passed to llm-compressor's `AWQModifier`.

## "I have format X and hardware Y — what serves it?"

| You have | NVIDIA Blackwell | NVIDIA Hopper | Ampere / Ada | AMD Instinct | CPU | Apple silicon |
|---|---|---|---|---|---|---|
| **FP8 W8A8** (compressed-tensors, ModelOpt) | vLLM, SGLang, TRT-LLM | vLLM, SGLang, TRT-LLM | Ada native; Ampere as W8A16 (vLLM Marlin) | vLLM, SGLang (MI300 and later) | — | — |
| **FP8 block-scaled** (DeepSeek style) | vLLM, SGLang (DeepGEMM), TRT-LLM | same | Ada: vLLM, SGLang | vLLM, SGLang | — | — |
| **NVFP4** | vLLM, SGLang, TRT-LLM — native FP4 math | weight-only FP4 kernels (vLLM): memory savings, BF16 math | same as Hopper | — | — | — |
| **MXFP4** (gpt-oss) | native | weight-only kernels (vLLM, SGLang) | weight-only (vLLM) | MI355 native | llama.cpp (GGUF) | llama.cpp, MLX |
| **INT8 W8A8** (SmoothQuant) | vLLM, SGLang, TRT-LLM | vLLM, SGLang, TRT-LLM | vLLM, SGLang, TRT-LLM | vLLM | OpenVINO, IPEX | — |
| **GPTQ / AWQ W4A16** | vLLM, SGLang (Marlin), TRT-LLM (AWQ) | + Machete | vLLM, SGLang, ExLlamaV2 | vLLM (ROCm kernels) | convert to GGUF | convert to MLX or GGUF |
| **GGUF** | llama.cpp | llama.cpp; vLLM (experimental) | llama.cpp, Ollama | llama.cpp (HIP, Vulkan) | llama.cpp, Ollama | llama.cpp (Metal), Ollama |
| **EXL2 / EXL3** | ExLlamaV2/V3 + TabbyAPI | same | same (the main target) | partial (V2) | — | — |
| **MLX** | — | — | — | — | — | MLX-LM, LM Studio |
| **bitsandbytes NF4** | vLLM, transformers | vLLM, transformers | vLLM, transformers | partial | — | — |

Two rules follow from the table. A format whose math the GPU lacks still loads — FP8 on Ampere, NVFP4 on Hopper — but runs weight-only: you get the memory savings and none of the compute savings. And a format the engine treats as second-class (GGUF in vLLM, bitsandbytes anywhere) works but rarely reaches the native kernels' speed.

<div class="rung" data-r="3" data-t="Capacity planning, derived and computed"></div>

## The arithmetic of a serving GPU

Three quantities decide what a GPU can serve. The **KV cache per token** for a model with L layers, n<sub>kv</sub> KV heads of dimension d<sub>h</sub>, stored in b<sub>kv</sub> bits:

$$\text{kv}_\text{tok} = 2\,L\,n_\text{kv}\,d_h\,\frac{b_\text{kv}}{8} \text{ bytes}$$

— 320 KiB in BF16 for Llama-3.1-70B (2 × 80 × 8 × 128 × 2), so 1.34 GB for one 4,096-token sequence. The **maximum concurrency** with usable memory u·M, weights W and C tokens per sequence:

$$B_\max = \left\lfloor \frac{u\,M - W}{\text{kv}_\text{tok}\cdot C} \right\rfloor.$$

And the **decode step time** at batch B — every weight read once, every sequence's KV read once, compute at the format's peak F with path efficiency η:

$$t(B) = \max\!\left(\frac{W}{\text{BW}},\; \frac{2PB}{\eta F}\right) + \frac{B\,C\,\text{kv}_\text{tok}}{\text{BW}}, \qquad \text{throughput} = \frac{B}{t(B)}.$$

The weight term stops being the bottleneck at B* = b<sub>w</sub>·η·F/(16·BW) — the M* = R·b<sub>w</sub>/16 of [Chapter 22](./22_why_llms_differ.md), with R = F/BW. On an H100, W4A16 (b<sub>w</sub> = 4.25, η = 0.85, BF16 ridge 295) turns compute-bound at B* ≈ 67; FP8 W8A8 (8 bits, FP8 ridge 591) only at B* ≈ 295. And the KV term is not small: 42 sequences of 4,096 FP8 tokens read 28 GB per step against 41 GB of W4A16 weights — which is why an FP8 KV cache speeds up decoding as well as doubling capacity.

<details class="code-fold" markdown="1">
<summary>A capacity and throughput planner (44 lines)</summary>

```python
# GPUs: memory (GB), bandwidth (TB/s), dense tensor TFLOPS by math type (None = no native path)
GPU = {"RTX 4090": (24, 1.008, {"bf16": 165, "fp8": 330, "fp4": None}),
       "A100 80GB": (80, 2.039, {"bf16": 312, "fp8": None, "fp4": None}),
       "H100 SXM": (80, 3.35, {"bf16": 989, "fp8": 1979, "fp4": None}),
       "H200 SXM": (141, 4.8, {"bf16": 989, "fp8": 1979, "fp4": None}),
       "B200": (180, 8.0, {"bf16": 2250, "fp8": 4500, "fp4": 9000})}
# Dense models: total params (B), vocabulary, hidden size, layers, KV heads, head dim
MODEL = {"Llama-3.1-8B": (8.03, 128256, 4096, 32, 8, 128), "Qwen3-32B": (32.8, 151936, 5120, 64, 8, 128),
         "Llama-3.1-70B": (70.6, 128256, 8192, 80, 8, 128)}
# Formats: weight bits/param (metadata included), math type when compute-bound, efficiency of that path
FMT = {"BF16": (16, "bf16", 1.0), "FP8 W8A8": (8.0, "fp8", 1.0), "W4A16 g128": (4.25, "bf16", 0.85), "NVFP4 W4A4": (4.5, "fp4", 1.0)}

def plan(model, gpu, fmt, kv_bits, ctx=4096, util=0.90, reserve=0.04, max_seqs=256):
    P, V, d, L, KV, hd = MODEL[model]; mem, bw, peak = GPU[gpu]; wb, math_t, eta = FMT[fmt]
    Pe = 2 * V * d / 1e9                                          # untied embedding + lm_head, kept in BF16
    if peak[math_t] is None:                                      # no native path: FP8 runs as W8A16 (e.g. Marlin) on Ampere
        if fmt == "FP8 W8A8": math_t, eta = "bf16", 0.85
        else: return None
    w_gb = ((P - Pe) * wb + Pe * 16) / 8                          # weights in GB (1e9 params x bits / 8)
    kv_budget = mem * (util - reserve) - w_gb                     # what is left for the paged KV cache
    if kv_budget <= 0: return {"w": w_gb, "kv": kv_budget}
    kv_tok = 2 * L * KV * hd * kv_bits / 8                        # bytes of K and V per token
    seqs = min(max_seqs, int(kv_budget * 1e9 // (kv_tok * ctx)))
    def step(B):                                                  # one decode step: read every weight once, read B contexts of KV
        t_w = max(w_gb * 1e9 / (bw * 1e12), 2 * P * 1e9 * B / (peak[math_t] * 1e12 * eta))
        return t_w + B * ctx * kv_tok / (bw * 1e12)
    return {"w": w_gb, "kv": kv_budget, "seqs": seqs, "b1": 1 / step(1), "agg": seqs / step(seqs) if seqs else 0.0}

print(f"{'model on GPU':27s} {'weights':10s} {'KV':5s} {'weights GB':>10s} {'KV budget':>10s} {'seqs@4K':>8s} {'tok/s B=1':>10s} {'tok/s total':>12s}")
for model, gpu, fmts in [("Llama-3.1-8B", "RTX 4090", ["BF16", "FP8 W8A8", "W4A16 g128"]),
                         ("Qwen3-32B", "RTX 4090", ["BF16", "FP8 W8A8", "W4A16 g128"]),
                         ("Llama-3.1-70B", "A100 80GB", ["FP8 W8A8", "W4A16 g128"]),
                         ("Llama-3.1-70B", "H100 SXM", ["BF16", "FP8 W8A8", "W4A16 g128"]),
                         ("Llama-3.1-70B", "H200 SXM", ["FP8 W8A8", "W4A16 g128"]),
                         ("Llama-3.1-70B", "B200", ["BF16", "FP8 W8A8", "W4A16 g128", "NVFP4 W4A4"])]:
    for fmt in fmts:
        for kvb in (16, 8):
            r = plan(model, gpu, fmt, kvb)
            label = f"{model} / {gpu}"
            if r is None: print(f"{label:27s} {fmt:10s} {'—':5s}  no native kernel"); break
            if "seqs" not in r: print(f"{label:27s} {fmt:10s} {'—':5s} {r['w']:10.1f}  does not fit ({r['kv']:.1f} GB left for KV)"); break
            kv_name = "BF16" if kvb == 16 else "FP8"
            if r["seqs"] == 0: print(f"{label:27s} {fmt:10s} {kv_name:5s} {r['w']:10.1f} {r['kv']:10.1f}  weights fit, but not one 4K-token sequence"); continue
            print(f"{label:27s} {fmt:10s} {kv_name:5s} {r['w']:10.1f} {r['kv']:10.1f} {r['seqs']:8d} {r['b1']:10.1f} {r['agg']:12.0f}")
```

```text
model on GPU                weights    KV    weights GB  KV budget  seqs@4K  tok/s B=1  tok/s total
Llama-3.1-8B / RTX 4090     BF16       BF16        16.1        4.6        8       60.7          396
Llama-3.1-8B / RTX 4090     BF16       FP8         16.1        4.6       17       61.7          831
Llama-3.1-8B / RTX 4090     FP8 W8A8   BF16         9.1       11.6       21      104.8         1040
Llama-3.1-8B / RTX 4090     FP8 W8A8   FP8          9.1       11.6       43      107.8         2102
Llama-3.1-8B / RTX 4090     W4A16 g128 BF16         5.8       14.8       27      158.8         1340
Llama-3.1-8B / RTX 4090     W4A16 g128 FP8          5.8       14.8       55      165.9         2626
Qwen3-32B / RTX 4090        BF16       —           65.6  does not fit (-45.0 GB left for KV)
Qwen3-32B / RTX 4090        FP8 W8A8   —           34.4  does not fit (-13.7 GB left for KV)
Qwen3-32B / RTX 4090        W4A16 g128 BF16        19.7        0.9  weights fit, but not one 4K-token sequence
Qwen3-32B / RTX 4090        W4A16 g128 FP8         19.7        0.9        1       49.8           50
Llama-3.1-70B / A100 80GB   FP8 W8A8   —           72.7  does not fit (-3.9 GB left for KV)
Llama-3.1-70B / A100 80GB   W4A16 g128 BF16        40.6       28.2       21       48.6          623
Llama-3.1-70B / A100 80GB   W4A16 g128 FP8         40.6       28.2       42       49.4         1161
Llama-3.1-70B / H100 SXM    BF16       —          141.2  does not fit (-72.4 GB left for KV)
Llama-3.1-70B / H100 SXM    FP8 W8A8   —           72.7  does not fit (-3.9 GB left for KV)
Llama-3.1-70B / H100 SXM    W4A16 g128 BF16        40.6       28.2       21       79.9         1023
Llama-3.1-70B / H100 SXM    W4A16 g128 FP8         40.6       28.2       42       81.2         2046
Llama-3.1-70B / H200 SXM    FP8 W8A8   BF16        72.7       48.6       36       64.8         1428
Llama-3.1-70B / H200 SXM    FP8 W8A8   FP8         72.7       48.6       72       65.4         2856
Llama-3.1-70B / H200 SXM    W4A16 g128 BF16        40.6       80.7       60      114.5         2234
Llama-3.1-70B / H200 SXM    W4A16 g128 FP8         40.6       80.7      120      116.3         3249
Llama-3.1-70B / B200        BF16       BF16       141.2       13.6       10       56.1          517
Llama-3.1-70B / B200        BF16       FP8        141.2       13.6       20       56.4         1035
Llama-3.1-70B / B200        FP8 W8A8   BF16        72.7       82.1       61      108.0         3157
Llama-3.1-70B / B200        FP8 W8A8   FP8         72.7       82.1      122      109.0         6314
Llama-3.1-70B / B200        W4A16 g128 BF16        40.6      114.2       85      190.8         4139
Llama-3.1-70B / B200        W4A16 g128 FP8         40.6      114.2      170      193.9         6341
Llama-3.1-70B / B200        NVFP4 W4A4 BF16        42.7      112.1       83      181.5         4308
Llama-3.1-70B / B200        NVFP4 W4A4 FP8         42.7      112.1      166      184.3         8616
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Llama-3.1-70B on one H100: BF16 (141 GB) and FP8 (72.7 GB, embeddings and head in BF16) do not fit with a KV cache; W4A16 (40.6 GB) serves 21 sequences of 4K tokens with a BF16 cache and 42 with FP8, at 80 tokens/s per sequence alone and about 2,050 tokens/s in aggregate. On a B200, batch-1 speed tracks bytes (BF16 56, FP8 108, NVFP4 182, W4A16 191 tokens/s) while aggregate throughput tracks capacity and math: W4A16 and FP8 tie near 6,300 tokens/s, NVFP4 reaches 8,600. On an RTX 4090, Llama-3.1-8B goes from 8 sequences and 396 tokens/s (BF16 everything) to 55 sequences and 2,626 tokens/s (W4A16 + FP8 KV) — 6.6× — while Qwen3-32B fits only as W4A16, with room for a single 4K sequence.</div>

These are roofline upper bounds for decode alone — no prefill, scheduling, attention compute or communication — but they get the **ranking** right, and the ranking is the lesson: quantization's largest serving effect is usually capacity, and the format that wins depends on whether the GPU has the matching math.

<div class="rung" data-r="4" data-t="Serving a quantized model, verified"></div>

## Recipes

<details class="code-fold" markdown="1">
<summary>Produce a checkpoint with llm-compressor</summary>

```python
# no-run — W8A8 INT8 with SmoothQuant + GPTQ, and data-free FP8; outputs load in vLLM and SGLang
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", dataset="open_platypus",
        recipe=[SmoothQuantModifier(smoothing_strength=0.8),
                GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"])],
        max_seq_length=2048, num_calibration_samples=512, output_dir="Llama-3.1-8B-Instruct-W8A8")
oneshot(model="meta-llama/Llama-3.1-8B-Instruct",                    # FP8_DYNAMIC needs no calibration data
        recipe=QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]),
        output_dir="Llama-3.1-8B-Instruct-FP8-Dynamic")
```

</details>

<details class="code-fold" markdown="1">
<summary>Serve it: vLLM, SGLang, TensorRT-LLM, llama.cpp, Ollama</summary>

```bash
# no-run
vllm serve ./Llama-3.1-70B-Instruct-W4A16 --kv-cache-dtype fp8 --max-model-len 8192 --gpu-memory-utilization 0.9
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization fp8          # FP8 on the fly, no checkpoint needed
python -m sglang.launch_server --model-path ./Llama-3.1-70B-Instruct-FP8 --kv-cache-dtype fp8_e4m3 --tp 2
trtllm-serve ./Llama-3.1-70B-Instruct-NVFP4 --backend pytorch --tp_size 1
llama-server -m Llama-3.1-8B-Instruct-Q4_K_M.gguf -ngl 99 --flash-attn on -ctk q8_0 -ctv q8_0 -c 32768 --parallel 4
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve       # then: ollama run <model>; ollama ps
```

</details>

<div class="callout practice"><span class="ct">Prove the fast path</span><ul><li><b>Read the startup log</b> for the quantization method and linear kernel chosen (Marlin, Machete, CUTLASS, FP4) — and for warnings about fallbacks.</li><li><b>Profile one decode step</b> (Nsight Systems, the PyTorch profiler, or the engine's own): the GEMM kernel names say whether integer or FP8/FP4 math ran.</li><li><b>Check the KV-cache line</b>: the number of blocks or tokens the engine allocated is the concurrency you actually got.</li><li><b>Benchmark at your batch</b>, not at batch 1 — and measure quality against the BF16 model with KL divergence (<a href="./48_evaluating_quantized_models.html">Chapter 48</a>).</li></ul></div>

| Symptom | Likely cause | Check |
|---|---|---|
| Quantized model no faster than BF16 at large batch | W4A16 is compute-bound past B*; no faster math | Expected — use FP8/NVFP4 W8A8/W4A4 for throughput |
| Quantized model slower than BF16 | Fallback kernel (old GPU, unsupported group size or layout) | Startup log; GEMM kernel names in a profile |
| Fewer concurrent requests than expected | KV cache BF16; `max-model-len` too high; reserve too large | KV allocation line; FP8 KV cache |
| Quality worse than the quantizer reported | Uncalibrated FP8 KV scales; different chat template or sampling | Compare with KV in BF16; same prompts and template |
| Local model suddenly slow | Layers spilled to the CPU | `ollama ps`, llama.cpp offload log |

<div class="rung" data-r="5" data-t="Where serving is going"></div>

## FP4 everywhere, and formats per phase

On Blackwell, FP4 weights **and** activations make the compute-bound regime cheaper too, so the old trade — W4A16 for latency, W8A8 for throughput — collapses into one format when accuracy allows ([Chapter 29](./29_fp8_and_fp4.md)). KV caches are following weights down to FP8 and FP4. **Disaggregated serving** runs prefill and decode on different GPU pools, and nothing forces them to use the same precision: compute-bound prefill wants W4A4 or W8A8, memory-bound decode wants the fewest weight and KV bytes. Speculative decoding adds a third role — a heavily quantized draft model whose errors the full model corrects.

<div class="callout frontier"><span class="ct">Open question</span>Should a serving system choose precision per request, per phase and per layer at run time — FP4 for bulk traffic, FP8 for sensitive prompts, BF16 for the final layers — and can its scheduler account for the different memory footprints without fragmenting the KV cache?</div>

<div class="rung-end"></div>

## Key Takeaways

- An engine runs a format fast only if it has a kernel for that format **on that GPU**; otherwise it falls back — usually without saying so loudly.
- A format whose math the GPU lacks (FP8 on Ampere, NVFP4 on Hopper) runs weight-only: memory savings, no compute savings.
- vLLM, SGLang and TensorRT-LLM cover FP8, INT8, W4A16 and FP4; llama.cpp and Ollama own GGUF; ExLlama owns EXL2/EXL3; TGI is in maintenance mode.
- Quantization's largest serving win is usually **capacity**: smaller weights and an FP8 KV cache multiply the number of concurrent sequences.
- Batch-1 speed tracks bytes per weight; aggregate throughput tracks capacity and whether the format has native math.
- Verify: startup log, kernel names in a profile, the KV allocation, and quality against the BF16 model.

## Check yourself

<details class="check"><summary>How large is Llama-3.1-70B's BF16 KV cache for 32 sequences of 8,192 tokens, and what does an FP8 cache save?</summary><p>320 KiB per token × 8,192 × 32 = 86 GB in BF16; FP8 halves it to 43 GB — the difference between not fitting next to FP8 weights on a 141 GB H200 and fitting.</p></details>

<details class="check"><summary>Why does W4A16 lose its speed-up at large batch while FP8 W8A8 keeps one?</summary><p>W4A16 saves weight bytes but still multiplies in BF16, after dequantizing; once the GEMM is compute-bound (B* ≈ 67 on an H100) the byte savings stop mattering and the dequantization costs a little. FP8 W8A8 runs on FP8 tensor cores at twice the BF16 peak.</p></details>

<details class="check"><summary>You load an NVFP4 checkpoint on an H100 in vLLM. What do you get?</summary><p>The weights load and stay 4-bit in memory, but Hopper has no FP4 tensor cores: weight-only kernels dequantize to BF16, so you get W4A16-like memory and batch-1 speed, not W4A4 compute.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| vLLM quantization documentation | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/en/latest/features/quantization/) | Supported formats, hardware matrix, FP8 KV cache |
| Efficient Memory Management for LLM Serving with PagedAttention | Kwon et al., 2023 | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | Paged KV cache, the capacity model |
| SGLang | Zheng et al., 2024 | [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | Serving runtime; quantization options in its docs |
| TensorRT-LLM | NVIDIA | [github.com/NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | Supported quantization modes and KV caches |
| llm-compressor | vLLM project | [github.com/vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | Recipes, modifiers, compressed-tensors output |
| llama.cpp | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF kernels, KV cache types, offload |
| ExLlamaV3 | turboderp | [github.com/turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | EXL3 (QTIP-derived), TabbyAPI |
| QTIP: Quantization with Trellises and Incoherence Processing | Tseng et al., 2024 | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) | The method behind EXL3 |
| MLC-LLM | MLC team | [github.com/mlc-ai/mlc-llm](https://github.com/mlc-ai/mlc-llm) | Quantization modes, TVM compilation targets |
| Text Generation Inference | Hugging Face | [github.com/huggingface/text-generation-inference](https://github.com/huggingface/text-generation-inference) | Maintenance-mode notice, supported formats |
| Marlin: Mixed-Precision Auto-Regressive Parallel Inference on LLMs | Frantar et al., 2024 | [arXiv:2408.11743](https://arxiv.org/abs/2408.11743) | The W4A16 kernel behind most GPU engines |
| DeepGEMM | DeepSeek | [github.com/deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | Fine-grained-scaled FP8 GEMMs |
