---
title: "Chapter 31 — KV-Cache Quantization"
description: "KV-cache memory arithmetic, then why keys and values want different granularities — key outliers are per-channel, value outliers are not — as KIVI and KVQuant established; per-channel K and per-token V, pre-RoPE key quantization, the full-precision window for recent tokens and attention sinks, FP8 KV as the cheap default, and how quantized caches interact with PagedAttention and prefix caching — with attention-score, attention-output and needle-retrieval measurements as context grows."
related:
  - { id: langmod-kv, why: "The KV cache, attention variants and their memory." }
  - { id: langmod-serve, why: "Paged KV caches in serving systems." }
  - { id: mo-llm, why: "KV quantization among LLM compression techniques." }
---

[← Back to Table of Contents](./README.md)

# Chapter 31 — KV-Cache Quantization

> *"Weights are fixed and paid for once. The KV cache is paid for again with every token, every user, every turn."*

<div class="rung" data-r="0" data-t="The notebook that keeps growing"></div>

## The notebook

When you read a long story aloud, you keep a notebook: for every sentence you've read, you jot down a short note about who's in it and what happened. When something new happens, you flip back through the notes to remember who "she" is or where the treasure was hidden.

The notebook grows with every sentence. Read a whole book and the notebook is thicker than the book. Read to thirty children at once — each wanting a different story — and you need thirty notebooks.

So you start writing smaller. For most old notes, a quick shorthand is fine. But you write the **last few pages** in full, because you look back at those all the time. And you learn that some kinds of notes are easier to shorten than others: the "where" notes all use the same few big words, so you shorten those **by word**; the "what happened" notes vary from sentence to sentence, so you shorten those **by sentence**.

That notebook is the KV cache, the shorthand is quantization, and the two kinds of notes are keys and values.

<div class="rung" data-r="1" data-t="Bytes per token, and two different shapes"></div>

## KV memory arithmetic

Every token leaves a key and a value vector in every layer and every KV head:

$$\text{bytes per token} = 2 \times L \times n_{kv} \times d_\text{head} \times \text{bytes per element}.$$

For Llama-3.1-8B ($L = 32$, $n_{kv} = 8$ with grouped-query attention, $d_\text{head} = 128$) that is 128 KiB per token in BF16. A single 128k-token conversation needs 16 GiB of cache — as much as the BF16 weights — and every additional concurrent request adds its own. [Chapter 22](./22_why_llms_differ.md) showed the crossover: the cache overtakes 4-bit weights at about 33k tokens in flight for this model.

<div class="lab" data-lab="memory"><noscript>Interactive: weights, KV cache and activation memory for real LLMs at any format, context length and batch.</noscript></div>

## Keys and values have different shapes

<div class="compare">
<div><h4>Keys</h4><ul><li>A few <b>channels</b> are large for every token — fixed outlier channels, shaped by the projection and by RoPE's frequency pairs</li><li>Within a channel, values across tokens are similar in scale</li><li>So the right scale is <b>per channel</b>, shared over a group of tokens</li><li>Errors enter the attention <b>scores</b>, then go through softmax</li></ul></div>
<div><h4>Values</h4><ul><li>No persistent outlier channels</li><li>Magnitude varies from <b>token</b> to token</li><li>So the right scale is <b>per token</b> (in groups of channels)</li><li>Errors are averaged by the attention weights: errors on tokens nobody attends to don't matter</li></ul></div>
</div>

<div class="lab" data-lab="kvquant"><noscript>Interactive: 2/4/8-bit KV with outlier key channels, per-channel vs per-token scales and a full-precision recent window.</noscript></div>

<div class="rung" data-r="2" data-t="KIVI, KVQuant, FP8 and the serving stack"></div>

## The evidence: KIVI and KVQuant

**KIVI** (Liu et al., 2024) analyzed the element distributions of real KV caches and found keys with fixed outlier channels and values without them. Its tuning-free 2-bit scheme quantizes **keys per channel** and **values per token**, both in groups of 32, and keeps the **most recent 128 tokens in full precision**. Keys are grouped along tokens, so a group can only be quantized once it is complete — the full-precision residual is also what holds the partial group. KIVI reported 2.6× lower peak memory, enough for up to 4× larger batches and 2.35–3.47× higher throughput, with small accuracy loss on Llama, Falcon and Mistral models.

**KVQuant** (Hooper et al., 2024) added four refinements for long context:

- **Per-channel key quantization**, as in KIVI.
- **Pre-RoPE key quantization:** RoPE rotates each pair of channels by a position-dependent angle, mixing a large channel with its partner and making per-channel ranges vary with position. Quantizing keys *before* RoPE and applying RoPE after dequantization keeps the channel structure intact.
- **Non-uniform, sensitivity-weighted datatypes** per layer, and **dense-and-sparse** storage: the few largest elements per vector kept in FP16 as a sparse list.
- **Attention-sink awareness:** the first token, which receives a large share of attention in most heads, stays in FP16.

KVQuant reported serving LLaMA-7B with context lengths up to one million tokens on a single A100-80GB.

## Per-channel K, per-token V

| Tensor | Scale shared over | Why | Group size | Choose this when |
|---|---|---|---|---|
| **K, per channel** | one channel across a group of tokens | fixed outlier channels; similar scale along tokens | 32–128 tokens | 2–4-bit keys |
| **K, pre-RoPE** | as above, before rotation | RoPE mixes channel pairs by position | same | Long context, low bits |
| **V, per token** | one token across a group of channels | magnitude varies by token | 32–128 channels | 2–4-bit values |
| **K and V, per tensor FP8** | the whole layer's cache | FP8's relative precision tolerates range | — | The cheap default on Hopper |

<details class="walk" id="walk-kvq" data-walk="llmq/kvq"><summary>KV-cache quantization: keys by channel, values by token</summary></details>

## The full-precision window for recent tokens

Most heads attend heavily to recent tokens, and many generation errors start there. Keeping the last $R$ tokens (KIVI uses 128) in full precision costs $R \times$ bytes-per-token — a fixed few megabytes, independent of context length — and removes quantization error exactly where attention mass concentrates. Together with keeping the attention-sink tokens (the first few) in full precision, it is the cheapest accuracy fix in KV quantization. Rung 3 shows a local head going from 4 dB to 26 dB with a 128-token window.

## FP8 KV as the cheap default

On Hopper and newer GPUs, an **FP8 E4M3 cache** with one scale per layer (or per head) halves KV memory, needs no grouping logic, and is read directly by FP8-aware attention kernels (FlashAttention-3, FlashInfer, TensorRT-LLM's kernels). Its relative precision means outlier channels cost little, and in practice FP8 KV is close to lossless for most models. It is the first thing to turn on; INT4/INT2 schemes are for when FP8 isn't enough memory.

## Interaction with PagedAttention and prefix caching

Serving systems store the KV cache in fixed-size **pages** (vLLM's default block holds 16 tokens) so memory can be allocated per request without fragmentation ([Chapter 40](./40_llm_serving_stacks.md)). Quantization interacts with paging in four ways:

- **Scale storage.** Per-token scales live next to each token in the page; per-channel key scales over a token group need the group to align with page boundaries, or a separate scale table per page.
- **The residual window.** A recent-token window in BF16 means pages of two formats, or a separate small BF16 buffer that is flushed into quantized pages when a group fills.
- **Prefix caching.** Requests sharing a system prompt share its KV pages. Quantization must be deterministic per page — the same tokens must produce the same bytes regardless of which request created them — which rules out per-request calibrated scales.
- **Kernel support.** Attention kernels must read the quantized format directly; dequantizing whole pages to BF16 before attention gives back the bandwidth savings.

<div class="rung" data-r="3" data-t="Keys, values, windows and retrieval, measured"></div>

## The experiment

The code computes KV bytes per token for three models, then builds one attention head with 4096 tokens: pre-RoPE keys with four fixed outlier channels at 10×, RoPE applied, and values whose magnitude varies by token. It measures attention-**score** SQNR for key quantization (per-token, per-channel after RoPE, per-channel before RoPE) and attention-**output** SQNR for value quantization, then a KIVI-style INT2 cache on a local head with 0, 32 and 128 recent tokens in full precision, and FP8 against INT8. Finally, a needle-retrieval test at 1k, 4k and 16k tokens.

<details class="code-fold" markdown="1">
<summary>KV quantization: granularity, RoPE, the recent window, retrieval (62 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
d = 128                                                         # head dimension
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())

# KV bytes per token = 2 (K, V) x layers x KV heads x head_dim x bytes
for name, L, kvh in (("Llama-3.1-8B", 32, 8), ("Llama-3.1-70B", 80, 8), ("Qwen2.5-7B", 28, 4)):
    per = 2 * L * kvh * d
    print(f"{name:14s} KV per token: BF16 {per * 2 / 1024:4.0f} KiB | FP8 {per / 1024:4.0f} KiB | "
          f"INT4 + scales {per * (0.5 + 4 / 32) / 1024:4.0f} KiB | INT2 + scales {per * (0.25 + 4 / 32) / 1024:4.0f} KiB")

def rope(x, pos):                                               # rotary embedding on channel pairs (i, i + d/2)
    f = 10000.0 ** (-np.arange(d // 2) / (d // 2)); ang = pos[:, None] * f
    a, b = x[:, :d // 2], x[:, d // 2:]
    return np.c_[a * np.cos(ang) - b * np.sin(ang), a * np.sin(ang) + b * np.cos(ang)]
def head(T):                                                    # pre-RoPE keys with fixed outlier channels; values vary per token
    Kp = rng.standard_normal((T, d)); Kp[:, [3, 17, 70, 97]] *= 10
    return Kp, rng.standard_normal((T, d)) * np.exp(0.5 * rng.standard_normal((T, 1)))
def q(x, b, per, g=32):                                         # asymmetric; per="token": groups of g channels per token,
    if per == "token": xs = x.reshape(len(x), -1, g); ax = 2  # per="channel": per channel over groups of g tokens
    else: xs = x.reshape(-1, g, x.shape[1]); ax = 1
    lo, hi = xs.min(ax, keepdims=True), xs.max(ax, keepdims=True); s = (hi - lo) / (2 ** b - 1) + 1e-12
    return (np.round((xs - lo) / s) * s + lo).reshape(x.shape)
def e4m3(x):                                                    # FP8 E4M3 with one per-tensor scale
    s = np.abs(x).max() / 448; a = np.abs(x / s); e = np.maximum(np.floor(np.log2(np.maximum(a, 1e-30))), -6)
    return np.sign(x) * np.minimum(np.round(a / 2.0 ** (e - 3)) * 2.0 ** (e - 3), 448) * s
def attend(Qr, K, V, bias=0):
    a = Qr @ K.T / np.sqrt(d) + bias; p = np.exp(a - a.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return p @ V

T = 4096; pos = np.arange(T, dtype=float); Kp, V = head(T); K = rope(Kp, pos)
Qr = rng.standard_normal((64, d))                               # 64 queries (already rotated)
S = Qr @ K.T
print(f"--- one head, {T} tokens; groups of 32; SQNR in dB")
for b in (4, 2):
    print(f"INT{b} keys, attention-score SQNR: per-token {sqnr(S, Qr @ q(K, b, 'token').T):5.1f} | per-channel post-RoPE "
          f"{sqnr(S, Qr @ q(K, b, 'channel').T):5.1f} | per-channel pre-RoPE {sqnr(S, Qr @ rope(q(Kp, b, 'channel'), pos).T):5.1f}")
    O = attend(Qr, K, V)
    print(f"INT{b} values, attention-output SQNR: per-token {sqnr(O, attend(Qr, K, q(V, b, 'token'))):5.1f} | "
          f"per-channel {sqnr(O, attend(Qr, K, q(V, b, 'channel'))):5.1f}")
local = -0.03 * (T - 1 - pos)                                   # a local head: attention decays with distance
O = attend(Qr, K, V, local)
for R in (0, 32, 128):                                          # KIVI: K per-channel, V per-token, recent R tokens kept in FP16
    Kq, Vq = rope(q(Kp, 2, "channel"), pos), q(V, 2, "token")
    if R: Kq[T - R:], Vq[T - R:] = K[T - R:], V[T - R:]
    print(f"KIVI-style INT2 K and V on a local head, most recent {R:3d} tokens in FP16: output SQNR {sqnr(O, attend(Qr, Kq, Vq, local)):5.1f}")
O = attend(Qr, K, V)
print(f"FP8 E4M3 per-tensor K and V: output SQNR {sqnr(O, attend(Qr, e4m3(K), e4m3(V))):5.1f} | "
      f"INT8 per-token K and V: {sqnr(O, attend(Qr, q(K, 8, 'token'), q(V, 8, 'token'))):5.1f}")

# Quality vs context: one "needle" key must keep the highest score among T distractors
print("--- needle retrieval rate (query at the last position, needle anywhere before the last 256 tokens)")
for T in (1024, 4096, 16384):
    hits = dict.fromkeys(("FP16", "FP8", "INT4 KIVI", "INT2 KIVI", "INT2 K per-token"), 0)
    for trial in range(40):
        Kp, _ = head(T); posT = np.arange(T, dtype=float); n = int(rng.integers(0, T - 256))
        qr = rng.standard_normal(d)                                          # query, already rotated to its position
        Kp[n] = rope((0.9 * qr + 0.5 * rng.standard_normal(d))[None], np.array([-float(n)]))[0]   # needle (inverse RoPE)
        K = rope(Kp, posT)
        for name, Kq in (("FP16", K), ("FP8", e4m3(K)), ("INT4 KIVI", rope(q(Kp, 4, "channel"), posT)),
                         ("INT2 KIVI", rope(q(Kp, 2, "channel"), posT)), ("INT2 K per-token", q(K, 2, "token"))):
            hits[name] += int(np.argmax(Kq @ qr) == n)
    print(f"{T:6d} tokens: " + " | ".join(f"{k} {v / 40:4.0%}" for k, v in hits.items()))
```

```text
Llama-3.1-8B   KV per token: BF16  128 KiB | FP8   64 KiB | INT4 + scales   40 KiB | INT2 + scales   24 KiB
Llama-3.1-70B  KV per token: BF16  320 KiB | FP8  160 KiB | INT4 + scales  100 KiB | INT2 + scales   60 KiB
Qwen2.5-7B     KV per token: BF16   56 KiB | FP8   28 KiB | INT4 + scales   18 KiB | INT2 + scales   10 KiB
--- one head, 4096 tokens; groups of 32; SQNR in dB
INT4 keys, attention-score SQNR: per-token  19.2 | per-channel post-RoPE  21.5 | per-channel pre-RoPE  22.2
INT4 values, attention-output SQNR: per-token  21.9 | per-channel  20.8
INT2 keys, attention-score SQNR: per-token   4.7 | per-channel post-RoPE   7.5 | per-channel pre-RoPE   8.2
INT2 values, attention-output SQNR: per-token   7.6 | per-channel   7.2
KIVI-style INT2 K and V on a local head, most recent   0 tokens in FP16: output SQNR   4.2
KIVI-style INT2 K and V on a local head, most recent  32 tokens in FP16: output SQNR   6.6
KIVI-style INT2 K and V on a local head, most recent 128 tokens in FP16: output SQNR  26.4
FP8 E4M3 per-tensor K and V: output SQNR  17.3 | INT8 per-token K and V:  34.8
--- needle retrieval rate (query at the last position, needle anywhere before the last 256 tokens)
  1024 tokens: FP16  90% | FP8  90% | INT4 KIVI  92% | INT2 KIVI  88% | INT2 K per-token  72%
  4096 tokens: FP16  88% | FP8  85% | INT4 KIVI  90% | INT2 KIVI  78% | INT2 K per-token  57%
 16384 tokens: FP16  68% | FP8  68% | INT4 KIVI  68% | INT2 KIVI  62% | INT2 K per-token  25%
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Keys: per-channel scales beat per-token at INT4 (21.5 vs 19.2 dB of score SQNR) and INT2 (7.5 vs 4.7 dB), and quantizing before RoPE adds another 0.7 dB. Values: per-token beats per-channel slightly (21.9 vs 20.8 dB at INT4). On a local head, an INT2 KIVI-style cache gives 4.2 dB with no full-precision window, 6.6 dB with 32 recent tokens and 26.4 dB with 128. FP8 per-tensor gives 17.3 dB of output SQNR here and INT8 with per-token groups 34.8 dB. In needle retrieval, FP8 and INT4 KIVI match FP16 at every length; INT2 KIVI loses a few points; INT2 with per-token keys falls from 72% to 25% as context grows from 1k to 16k tokens, against 90% to 68% for FP16.</div>

Two of these results are the heart of KV quantization:

- **Key errors are amplified by context length.** A score error turns into an attention error relative to every other token's score. With more tokens, there are more distractors whose noisy scores can overtake the right one — which is why per-token keys look acceptable at 1k tokens and fail at 16k, while the per-channel keys, whose score errors are smaller, degrade with context only as fast as FP16 does.
- **Value errors are filtered by attention.** A value error matters in proportion to the attention its token receives. That is why values tolerate coarser treatment, and why a full-precision window over the recent tokens — where attention concentrates — removes most of the remaining error.

### Why per-channel scales fit keys

Write a key as $k = \mu + \epsilon$ where $\mu$ holds the large, persistent per-channel component and $\epsilon$ the token-specific part. With per-token scales, each token's step is set by its largest channel, $\max_c |\mu_c|$, and every small channel is quantized with that coarse step. With per-channel scales over a group of tokens, each channel's step is set by its own range across tokens, which for the outlier channels is large and for the others small. The score error $\sum_c q_c\,\delta k_c$ is dominated by the small channels' errors under per-token scaling (many channels, coarse step) and by the few outlier channels under per-channel scaling (few channels, step matched to them) — the second sum is much smaller.

<div class="rung" data-r="4" data-t="Turning it on"></div>

## Recipes

```bash
# no-run — vLLM: FP8 KV cache (per-layer scales from the checkpoint if present, else computed)
vllm serve meta-llama/Llama-3.1-8B-Instruct --kv-cache-dtype fp8
```

```python
# no-run — llm-compressor: calibrate FP8 KV-cache scales into the checkpoint
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"],
                              kv_cache_scheme={"num_bits": 8, "type": "float", "strategy": "tensor", "dynamic": False, "symmetric": True})
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", dataset="open_platypus", recipe=recipe, num_calibration_samples=512,
        output_dir="Llama-3.1-8B-Instruct-FP8-KV")
```

```python
# no-run — transformers: a KIVI-style quantized cache with a full-precision residual window
out = model.generate(**inputs, max_new_tokens=512, cache_implementation="quantized",
                     cache_config={"backend": "quanto", "nbits": 4, "residual_length": 128})
```

```bash
# no-run — llama.cpp: 8-bit K and V caches (a quantized V cache needs flash attention)
./llama-server -m model-Q4_K_M.gguf -c 65536 -fa on --cache-type-k q8_0 --cache-type-v q8_0
```

## Choosing a KV format

| Need | Format | Expected impact | Choose this when |
|---|---|---|---|
| Halve KV memory, minimal risk | FP8 E4M3, per-layer scale | near-lossless | Hopper and newer; first step |
| Halve KV memory without FP8 attention | INT8 per-token (or q8_0) | near-lossless | Older GPUs, CPUs, llama.cpp |
| Quarter KV memory | INT4, K per-channel / V per-token, recent window | small loss; check long-context tasks | Long context or large batch |
| One-eighth | INT2 KIVI-style, recent window, sinks in FP16 | noticeable loss at long context | Extreme memory pressure; evaluate retrieval |

<div class="callout pitfall"><span class="ct">KV pitfalls</span><ul><li><b>Per-token keys at low bits.</b> The fixed outlier channels set every token's scale; retrieval collapses as context grows.</li><li><b>Quantizing the attention sink.</b> The first tokens absorb attention in most heads; keep them in full precision.</li><li><b>Evaluating on short prompts.</b> KV quantization damage grows with context; test at the deployment context length, with retrieval-style tasks.</li><li><b>Dequantizing pages before attention.</b> Without a kernel that reads the quantized cache, the bandwidth savings vanish.</li><li><b>Per-request scales with prefix caching.</b> Shared prefix pages must be quantized identically for every request.</li></ul></div>

<div class="rung" data-r="5" data-t="Beyond quantizing the cache"></div>

## Where KV compression is going

- **Architecture first.** Grouped-query attention, multi-head latent attention (DeepSeek's MLA compresses K and V into a low-rank latent) and sliding-window layers shrink the cache before quantization starts; quantization then applies to what remains.
- **Eviction and selection.** Methods that drop or merge tokens that receive little attention (H2O, SnapKV and successors) combine with quantization: keep important tokens at higher precision, drop or heavily quantize the rest.
- **Rotation for the cache.** QuaRot's online Hadamard on queries and keys (R3, [Chapter 27](./27_rotation_methods.md)) flattens key outlier channels so that per-token 4-bit keys work; QServe's SmoothAttention does the same with a diagonal scale ([Chapter 28](./28_w4a8_and_fullstack.md)).
- **FP4 caches** on Blackwell-class hardware, with block scales applied in the attention kernel.

<div class="callout frontier"><span class="ct">Open question</span>How should KV precision vary with position and head? Recent tokens and sinks matter most, some heads attend locally and others globally, and reasoning models generate tens of thousands of tokens whose early parts must stay retrievable. Mixed-precision caches that adapt per head and per age are being explored; which policy holds up on long multi-step reasoning is not settled.</div>

<div class="rung-end"></div>

## Key Takeaways

- KV bytes per token = 2 × layers × KV heads × head dim × bytes; the cache grows with every token and every concurrent request.
- Keys have fixed outlier channels → quantize them per channel (over token groups), ideally before RoPE. Values vary by token → quantize them per token.
- Key errors grow with context length because every distractor's score gets noisier; value errors are filtered by attention.
- Keep the recent window (~128 tokens) and the attention-sink tokens in full precision.
- FP8 KV is the cheap, near-lossless default on modern GPUs; INT4/INT2 schemes are for extreme memory pressure.
- Paged and prefix-cached serving needs page-aligned scales, deterministic quantization and kernels that read the quantized cache directly.

## Check yourself

<details class="check"><summary>Compute the BF16 KV cache for 32 concurrent 8k-token requests on Llama-3.1-70B.</summary><p>320 KiB per token × 32 × 8192 tokens = 80 GiB.</p></details>

<details class="check"><summary>Why does KIVI quantize keys per channel but values per token?</summary><p>Keys have a few channels that are large for every token, so a per-token scale is set by them and crushes the rest; per-channel scales isolate them. Values have no persistent outlier channels but vary in magnitude between tokens, so per-token scales fit them.</p></details>

<details class="check"><summary>Why does KVQuant quantize keys before RoPE?</summary><p>RoPE rotates each channel pair by a position-dependent angle, so a large channel leaks into its partner differently at every position. Before RoPE the per-channel structure is stable across positions, and per-channel scales fit it better.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | Liu et al., 2024 | [arXiv:2402.02750](https://arxiv.org/abs/2402.02750) | Per-channel K, per-token V, residual window, throughput |
| KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization | Hooper et al., 2024 | [arXiv:2401.18079](https://arxiv.org/abs/2401.18079) | Pre-RoPE keys, non-uniform types, dense-and-sparse, sinks |
| Efficient Streaming Language Models with Attention Sinks | Xiao et al., 2023 | [arXiv:2309.17453](https://arxiv.org/abs/2309.17453) | Attention sinks |
| Efficient Memory Management for Large Language Model Serving with PagedAttention | Kwon et al., 2023 | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | Paged KV caches |
| QServe | Lin et al., 2024 | [arXiv:2405.04532](https://arxiv.org/abs/2405.04532) | SmoothAttention for 4-bit KV |
| QuaRot | Ashkboos et al., 2024 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) | Online Hadamard on queries and keys |
| DeepSeek-V2 | DeepSeek-AI, 2024 | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) | Multi-head latent attention |
| vLLM quantized KV cache | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html) | FP8 KV cache usage and scales |
