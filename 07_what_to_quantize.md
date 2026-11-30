---
title: "Chapter 7 — Choosing What to Quantize"
description: "Weights, activations, KV cache, gradients, optimizer states, embeddings and lm_head: what quantizing each one buys (memory, bandwidth, FLOPs, context length), which layers almost always stay in high precision and why, and the memory arithmetic of 8B and 70B models worked end to end."
related:
  - { id: mo-landscape, why: "Where each kind of saving sits among all optimizations." }
  - { id: langmod-kv, why: "The KV cache from the LLM-serving side." }
  - { id: langmod-serve, why: "How memory budgets shape real serving deployments." }
---

[← Back to Table of Contents](./README.md)

# Chapter 7 — Choosing What to Quantize

> *"Every tensor in a network can be quantized. The question is which ones pay you back."*

<div class="rung" data-r="0" data-t="Packing a suitcase"></div>

## Packing for a trip

You are packing a suitcase that is too small. You could fold your clothes tighter — they take less room, but they come out a little wrinkled. Which things should you fold tight?

The big, heavy things that you carry every day are worth squashing: your sweaters take most of the space. Things you only touch once, at the very start of the trip, hardly matter. And some things must not be squashed at all: your passport, your glasses, the cake for grandma. Squash those and the whole trip goes wrong.

There's another kind of thing, too: the souvenirs you collect **during** the trip. The longer the trip, the more of them you have. On a short trip they don't matter; on a long one they end up taking more room than your clothes.

A neural network is the same. The **weights** are the sweaters: big, carried everywhere, usually worth squashing. A few small layers are the passport: tiny, and too important to squash. And the **KV cache** in a language model is the souvenirs: it grows with every word the model reads, and on long conversations it takes more room than the model itself.

<div class="rung" data-r="1" data-t="Four tensors, four kinds of saving"></div>

## What each tensor buys you

<div class="mapping">
<div class="m-h"><span>Quantize</span><span></span><span>What you get</span></div>
<div><span class="m-s">weights only</span><span class="m-a">→</span><span class="m-t">smaller model file and memory; faster when reading weights is the bottleneck (LLM decode). No faster arithmetic.</span></div>
<div><span class="m-s">weights and activations</span><span class="m-a">→</span><span class="m-t">all of the above, plus low-precision math on integer/FP8/FP4 tensor cores: faster when compute is the bottleneck.</span></div>
<div><span class="m-s">the KV cache</span><span class="m-a">→</span><span class="m-t">longer contexts and more concurrent users in the same memory; less memory traffic in attention.</span></div>
<div><span class="m-s">gradients and optimizer states</span><span class="m-a">→</span><span class="m-t">cheaper training and fine-tuning: less memory, less communication.</span></div>
</div>

The first row is the one people misjudge most. Weight-only quantization makes a matmul cheaper to **feed**, not cheaper to **compute**: the weights are dequantized to 16 bits before the multiply. Whether that makes the model faster depends entirely on the roofline of [Chapter 1](./01_hardware_and_the_qdq_contract.md).

<div class="lab" data-lab="memory"><noscript>Interactive: weights, KV cache and activation memory for Llama-3.1-8B/70B/405B, Qwen3, gpt-oss-120b and DeepSeek-V3 at any weight format, KV precision, context length and batch size, against GPU capacity.</noscript></div>

<div class="rung" data-r="2" data-t="Every tensor, and the layers that stay high"></div>

## The candidates, one at a time

| Tensor | Share of inference memory | What quantizing it buys | Typical precision | Risk | Choose this when |
|---|---|---|---|---|---|
| **Linear/conv weights** | 85–99% of parameters | memory, bandwidth | INT8, INT4, FP8, NVFP4, GGUF | low at 8 bits, moderate at 4, high below 3 | Always first |
| **Activations** | transient; large at big batch | FLOPs (with weights), activation bandwidth | INT8, FP8, FP4 | moderate; outliers in LLMs | Compute-bound serving or edge NPUs |
| **KV cache** | grows with context × batch | context length, concurrency, attention bandwidth | FP8, INT8, INT4, NVFP4 | low at 8, rises below 4 | Long contexts or many users |
| **Embedding table** | 5–15% of LLM parameters | memory only (it is a lookup) | 8- or 4-bit, often a step above the body | low | Memory-bound deployments, small models |
| **lm_head / classifier** | same as embedding if untied | memory and a large GEMV | often kept 8-bit or BF16 | higher: directly sets logits | Only with care; check KL |
| **Gradients** | training only | communication, memory | FP8 E5M2, 8/4-bit for all-reduce | moderate | Large-scale training |
| **Optimizer states** | 8–12 bytes/param in Adam | training memory | 8-bit, 4-bit block-wise | low with block-wise scales | Fine-tuning on limited GPUs |
| **Master weights** | 4 bytes/param | training memory | kept FP32 (or BF16 + compensation) | high if reduced naively | Rarely |

### Weights

Weights are static, so they can be quantized carefully, once, with as much calibration and optimization as you like (GPTQ, AWQ, AdaRound). Their distributions are close to Gaussian or Laplace, rarely with the extreme outliers activations show. Every serious deployment quantizes weights first.

### Activations

Activations change with every input, so their scales must be either calibrated (static) or computed on the fly (dynamic, [Chapter 9](./09_dynamic_vs_static.md)). Quantizing them is what unlocks integer or low-precision float **arithmetic** — an INT8 × INT8 or FP8 × FP8 GEMM needs both operands in that format. For CNNs on NPUs it is mandatory: there is no float path. For LLMs it is optional and hard, because of outlier channels ([Chapter 15](./15_outliers.md)).

### The KV cache

During autoregressive decoding, every layer caches the keys and values of every previous token. Its size per token is

$$\text{KV bytes per token} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times \frac{b_{\text{kv}}}{8},$$

with $L$ layers, $n_{\text{kv}}$ key/value heads (fewer than query heads under grouped-query attention) and $d_{\text{head}}$ the head dimension. It is paid **per token per sequence**, so at long context and high concurrency it overtakes the weights. [Chapter 31](./31_kv_cache_quantization.md) covers how to quantize it; here, the point is how much it weighs.

### Embeddings and the output head

An LLM's input embedding is a table of $V \times d$ values — for Llama-3.1-8B, $128{,}256 \times 4096 = 525$M parameters, 6.5% of the model, and another 525M in the untied `lm_head`. The embedding is a lookup: quantizing it saves memory but no compute, and errors in one row affect only that token. The `lm_head` is a large matrix-vector product whose errors land directly on the logits, so most recipes keep it at higher precision: GPTQ and AWQ configurations typically `ignore` it, and llama.cpp's K-quant mixes store `output.weight` as Q6_K ([Chapter 36](./36_gguf_part2.md)).

## Layers that stay in high precision

<div class="cards">
<div class="card c5"><span class="k">CNN</span><h4>First convolution</h4><p>Raw pixels in, only 3 input channels: $K = 27$ for a 3×3 conv, so it is a tiny fraction of FLOPs, and errors propagate through the whole network. Often kept at 8 bits when the rest goes to 4, or in FP16.</p></div>
<div class="card c5"><span class="k">CNN · LLM</span><h4>Final classifier / lm_head</h4><p>Produces logits directly; small errors flip top-1 decisions. Keep at 8 bits or higher.</p></div>
<div class="card c1"><span class="k">Transformer</span><h4>LayerNorm / RMSNorm</h4><p>Few parameters, and the variance computation needs range. Computed in FP32 on every serious path; its output is what gets quantized.</p></div>
<div class="card c1"><span class="k">Transformer</span><h4>Softmax and attention scores</h4><p>Exponentials amplify logit error. FlashAttention-style kernels keep the softmax in FP32 even in FP8 models; only the BMM inputs are quantized.</p></div>
<div class="card c6"><span class="k">MoE</span><h4>Router logits</h4><p>A tiny matmul whose output picks experts. A small error changes which expert runs — a discrete jump. Routers stay in BF16/FP32 in essentially every MoE quantization recipe.</p></div>
<div class="card c2"><span class="k">Everywhere</span><h4>Biases, scales, norms</h4><p>Negligible memory, large influence. Biases are int32 in integer pipelines; scales stay FP16/FP32 or a dedicated scale format.</p></div>
</div>

<div class="rung" data-r="3" data-t="Memory and bandwidth, worked end to end"></div>

## The memory arithmetic

Inference memory for an LLM is

$$M = \underbrace{P \cdot \frac{b_w}{8}}_{\text{weights}} + \underbrace{B \cdot T \cdot 2 L\, n_{\text{kv}}\, d_{\text{head}} \cdot \frac{b_{\text{kv}}}{8}}_{\text{KV cache}} + \underbrace{M_{\text{act}}}_{\text{activations, workspace}},$$

for $P$ parameters at $b_w$ effective bits, batch $B$ and context $T$. The code below works it out for Llama-3.1-8B and -70B (configurations from the models' `config.json`: 32 and 80 layers, 8 KV heads, head dimension 128).

```python
models = {  # params (B), layers, KV heads, head dim  (from the models' config.json)
    "Llama-3.1-8B":  (8.03, 32, 8, 128),
    "Llama-3.1-70B": (70.6, 80, 8, 128),
}
def weights_gb(P, bpw): return P * 1e9 * bpw / 8 / 1e9
def kv_bytes_per_token(L, kvh, hd, bits): return 2 * L * kvh * hd * bits / 8

for name, (P, L, kvh, hd) in models.items():
    print(f"{name}: KV per token = {kv_bytes_per_token(L, kvh, hd, 16) / 1024:.0f} KiB at BF16")
    print(f"  {'weights / KV':30s}{'weights GB':>11s}{'KV @ 32K x 8 seqs':>20s}")
    for wname, bpw, kvbits in [("BF16 / BF16", 16, 16), ("FP8 / FP8", 8, 8),
                               ("INT4 g128 (4.25) / FP8", 4.25, 8), ("Q4_K_M (~4.85) / Q8_0", 4.85, 8.5)]:
        kv = kv_bytes_per_token(L, kvh, hd, kvbits) * 32768 * 8 / 1e9
        print(f"  {wname:30s}{weights_gb(P, bpw):11.1f}{kv:17.1f} GB")
    # batch at which KV traffic per decode step exceeds weight traffic (32K context, 4.25-bit weights, BF16 KV)
    w = weights_gb(P, 4.25) * 1e9
    kv_seq = kv_bytes_per_token(L, kvh, hd, 16) * 32768
    print(f"  decode: KV read per step exceeds weight read once batch > {w / kv_seq:.1f} sequences (32K ctx, BF16 KV)")
```

```text
Llama-3.1-8B: KV per token = 128 KiB at BF16
  weights / KV                   weights GB   KV @ 32K x 8 seqs
  BF16 / BF16                          16.1             34.4 GB
  FP8 / FP8                             8.0             17.2 GB
  INT4 g128 (4.25) / FP8                4.3             17.2 GB
  Q4_K_M (~4.85) / Q8_0                 4.9             18.3 GB
  decode: KV read per step exceeds weight read once batch > 1.0 sequences (32K ctx, BF16 KV)
Llama-3.1-70B: KV per token = 320 KiB at BF16
  weights / KV                   weights GB   KV @ 32K x 8 seqs
  BF16 / BF16                         141.2             85.9 GB
  FP8 / FP8                            70.6             42.9 GB
  INT4 g128 (4.25) / FP8               37.5             42.9 GB
  Q4_K_M (~4.85) / Q8_0                42.8             45.6 GB
  decode: KV read per step exceeds weight read once batch > 3.5 sequences (32K ctx, BF16 KV)
```

### When the KV cache dominates the bandwidth, not just the memory

Each decode step reads every weight once (shared by the whole batch) and every sequence's entire KV cache. The time per step is roughly

$$t_{\text{step}} \approx \frac{P\,b_w/8 \;+\; B \cdot T \cdot \text{KV}_{\text{tok}}}{\text{bandwidth}}.$$

The KV term overtakes the weight term once $B \cdot T \cdot \text{KV}_{\text{tok}} > P\,b_w/8$.

<div class="callout check"><span class="ct">Numerical check</span>Llama-3.1-70B at 4.25 bits: weights are 37.5 GB. At 32K context, one sequence's BF16 KV cache is $320\,\text{KiB} \times 32{,}768 = 10.7$ GB. So beyond $37.5 / 10.7 \approx 3.5$ concurrent sequences, a decode step spends more time reading KV than weights. For Llama-3.1-8B at 4.25 bits the crossover is a single sequence: its 4.3 GB of weights equal one 32K-token BF16 cache. Quantizing the KV cache is therefore a <em>throughput</em> optimization at long context, not only a capacity one.</div>

## Training-side tensors

For training and fine-tuning the budget is per parameter. Mixed-precision Adam stores BF16 weights (2 bytes) and gradients (2), an FP32 master copy (4), and two FP32 Adam moments (8): **16 bytes per parameter** before activations. The quantizable pieces:

| Component | Standard | Quantized | Saving per param | Source |
|---|:---:|:---:|:---:|---|
| **Adam moments** | 8 bytes (FP32 × 2) | 2 bytes (8-bit block-wise) | 6 bytes | 8-bit Optimizers, Dettmers et al. 2021 |
| **Adam moments** | 8 bytes | ~1 byte (4-bit) | ~7 bytes | Li et al. 2023 |
| **Frozen base weights (LoRA)** | 2 bytes | ~0.52 bytes (NF4 + DQ) | ~1.5 bytes | QLoRA, Dettmers et al. 2023 |
| **Gradients for all-reduce** | 2 bytes | 1 byte (FP8) or less | ≥ 1 byte of traffic | FP8 training; quantized collectives |
| **Weights + activations in matmuls** | BF16 | FP8 or NVFP4 | compute and activation memory | Transformer Engine; NVFP4 pretraining |

The 8-bit optimizer result is the reference point for training-side quantization: block-wise dynamic quantization of the Adam states, with blocks of 2048 so that one outlier cannot ruin a whole tensor's scale ([arXiv:2110.02861](https://arxiv.org/abs/2110.02861)). The same block-wise idea is what makes 4-bit weights work.

<div class="rung" data-r="4" data-t="A policy for what to quantize first"></div>

## A policy by goal

| Goal | Quantize | Keep high | Typical result | Choose this when |
|---|---|---|---|---|
| **Fit the model at all** | weights (4-bit), then embeddings | lm_head (8-bit), norms, router | 3.5–4× smaller | Memory is the hard constraint |
| **Lower decode latency** | weights (4-bit) | activations BF16 | near 16/b speed-up at batch 1 | Single-user, memory-bound |
| **Higher throughput** | weights and activations (FP8 / NVFP4 / INT8), KV (FP8) | softmax, norms, router | ~2× math, ~2× KV capacity | Large batches, compute-bound |
| **Longer context** | KV cache (FP8 → INT4/NVFP4) | weights at a comfortable precision | 2–4× more tokens | Long documents, agents |
| **Fine-tune on one GPU** | frozen base (NF4), optimizer states (8-bit) | adapters BF16 | 65B fine-tuning on 48 GB (QLoRA) | Limited hardware |
| **Edge CNN** | weights and activations INT8 | first conv (often), classifier logits | 4× smaller, integer NPU path | NPU deployment |

In code, "keep high" is an ignore list. In llm-compressor, regular expressions select the modules to skip:

```python
# no-run
from llmcompressor.modifiers.quantization import QuantizationModifier
recipe = QuantizationModifier(
    targets="Linear", scheme="FP8_DYNAMIC",
    ignore=["lm_head", "re:.*mlp.gate$", "re:.*router.*"],   # output head and MoE routers stay BF16
)
```

<div class="callout pitfall"><span class="ct">Things people forget to quantize — or forget not to</span><ul><li><b>Tied embeddings.</b> When the input embedding and lm_head share one tensor, quantizing the "embedding" quantizes the output head too.</li><li><b>MoE router layers named like MLPs.</b> A blanket <code>targets="Linear"</code> catches the router (often <code>mlp.gate</code>). Exclude it explicitly.</li><li><b>Vision towers in VLMs.</b> The vision encoder and projector have very different sensitivity from the language model; quantize them separately or not at all ([Chapter 33](./33_moe_ssm_multimodal.md)).</li><li><b>KV cache defaults.</b> Many servers keep the KV cache in BF16 unless told otherwise (<code>--kv-cache-dtype fp8</code> in vLLM); at long context this may be the biggest memory item left.</li></ul></div>

<div class="rung" data-r="5" data-t="Quantizing everything, end to end"></div>

## Toward fully quantized pipelines

- **All-tensor FP4 training.** NVFP4 pretraining quantizes the GEMM inputs of forward, backward and weight-gradient computations, keeping a few layers in BF16 ([arXiv:2509.25149](https://arxiv.org/abs/2509.25149)); follow-up work extends low precision to optimizer states and attention ([arXiv:2607.04422](https://arxiv.org/abs/2607.04422)).
- **KV caches below 4 bits.** With FP8 KV the default on Hopper and NVFP4 KV on Blackwell ([NVIDIA, 2025](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)), 2-bit methods with residual windows are moving from papers into servers.
- **Architecture changes that shrink what is quantized.** Multi-head latent attention (DeepSeek) caches a 576-value latent per layer instead of full keys and values; this does more for KV memory than any quantizer, and the two stack.

<div class="callout frontier"><span class="ct">Open question</span>When every tensor is low precision — weights, activations, KV, gradients, optimizer states — errors interact in ways per-tensor analysis does not capture. Which tensor should get the last spare bit in a fully quantized training run is still answered empirically, model by model.</div>

<div class="rung-end"></div>

## Key Takeaways

- Weight-only quantization buys memory and bandwidth, not arithmetic; weights-plus-activations buys arithmetic; KV-cache quantization buys context and concurrency; training-side quantization buys optimizer and communication memory.
- Weights go first: they are the largest, static and best-behaved tensor.
- First conv, classifier/lm_head, norms, softmax and MoE routers usually stay at higher precision because they are small, sensitive, or both.
- KV bytes per token $= 2 L\, n_{\text{kv}}\, d_{\text{head}}\, b_{\text{kv}}/8$: 128 KiB for Llama-3.1-8B and 320 KiB for 70B at BF16.
- In decode, KV traffic overtakes weight traffic once $B \cdot T \cdot \text{KV}_{\text{tok}} > P\,b_w/8$ — at 32K context, about one sequence for an 8B model and 3.5 for 70B at 4-bit weights.
- Mixed-precision Adam costs 16 bytes per parameter; 8-bit block-wise optimizer states and NF4 frozen bases are the standard training-side savings.

## Check yourself

<details class="check"><summary>Why does weight-only INT4 make a large-batch prefill no faster?</summary><p>Prefill is compute-bound, and weight-only kernels still multiply in BF16/FP16 after dequantizing. Fewer weight bytes do not reduce the FLOPs.</p></details>

<details class="check"><summary>What is the KV cache size of Llama-3.1-70B serving 16 users at 8K context with an FP8 cache?</summary><p>$2 \times 80 \times 8 \times 128 \times 1$ byte $= 160$ KiB per token; $\times 8192 \times 16 = 21.5$ GB.</p></details>

<details class="check"><summary>Why are MoE router weights almost never quantized?</summary><p>They are a negligible fraction of parameters, and their outputs choose experts discretely: a small logit error can change which expert runs, a much larger change than the error itself.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Llama 3.1 model configurations | Meta, 2024 | [huggingface.co/meta-llama](https://huggingface.co/meta-llama/Llama-3.1-8B) | Layers, KV heads, head dim, vocabulary |
| The Llama 3 Herd of Models | Llama Team, Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Architecture and GQA details |
| 8-bit Optimizers via Block-wise Quantization | Dettmers et al., 2021 | [arXiv:2110.02861](https://arxiv.org/abs/2110.02861) | 8-bit Adam states, block-wise dynamic quantization |
| Memory Efficient Optimizers with 4-bit States | Li et al., 2023 | [arXiv:2309.01507](https://arxiv.org/abs/2309.01507) | 4-bit optimizer states |
| QLoRA | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4 frozen base for fine-tuning |
| Pretraining Large Language Models with NVFP4 | NVIDIA, 2025 | [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) | FP4 GEMM inputs in all three training GEMMs |
| Full-Stack FP4 | 2026 | [arXiv:2607.04422](https://arxiv.org/abs/2607.04422) | Extending FP4 to optimizers and attention |
| Optimizing Inference for Long Context and Large Batch Sizes with NVFP4 KV Cache | NVIDIA, 2025 | [developer.nvidia.com](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/) | NVFP4 KV cache |
| DeepSeek-V2 (multi-head latent attention) | DeepSeek-AI, 2024 | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) | Latent KV cache |
| llm-compressor | vLLM project | [github.com/vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | Ignore lists and schemes |

---

**Next:** [Chapter 8 — Beyond PTQ vs QAT](./08_method_taxonomy.md) — the six axes that actually separate quantization methods.
