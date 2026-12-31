---
title: "Chapter 36 — GGUF II: K-Quants, I-Quants and Choosing"
description: "K-quants as two-level quantization — 256-weight superblocks with quantized sub-block scales — walked byte by byte for Q4_K, with true bits-per-weight for Q2_K through Q6_K; I-quants' lattice codebooks and their CPU cost; TQ1_0/TQ2_0; the importance matrix as GGUF's answer to AWQ (and the diagonal of GPTQ's Hessian); what _S, _M and _L really change, read from llama-quant.cpp and reproduced to the byte against published files; and a selection table with the known-bad choices."
related:
  - { id: langmod-dtypes, why: "Storage formats for language models." }
  - { id: inference, why: "Running quantized models locally." }
  - { id: mo-mixed, why: "Mixed precision, which GGUF type mixes implement by rule." }
---

[← Back to Table of Contents](./README.md)

# Chapter 36 — GGUF II: K-Quants, I-Quants and Choosing

> *"Q4_K_M is not 'four bits'. It is 4.89 bits on average, with sixteen layers' worth of tensors quietly promoted to six."*

<div class="rung" data-r="0" data-t="Boxes inside boxes"></div>

## Notes on notes

In the last chapter, every bundle of 32 pages had its own sticky note saying "multiply by 0.03". Those notes take space too — half a bit for every number.

So now we pack smarter. Eight bundles go into one bigger box. The big box gets **one** carefully written note: "the bundles' numbers are in steps of 0.0001". Each bundle's own note is now just a small whole number — "multiply by 45 steps" — written in shorthand. Notes about notes: the bundles keep their own zoom setting, but it costs far less to write down.

And a second trick: some chapters of the book matter more than others — the ones every reader keeps going back to. So we print those chapters in slightly bigger type and the rest in small type. Nobody notices the small type where it doesn't matter, and the important parts stay sharp.

The first trick is the **K-quants**. The second is the **type mix** — the `_S`, `_M`, `_L` at the end of a GGUF file's name.

<div class="rung" data-r="1" data-t="The families at a glance"></div>

## The Q4_K superblock

<div class="bitfield">
<div class="bf-seg scale w2">d<small>FP16</small></div>
<div class="bf-seg zero w2">dmin<small>FP16</small></div>
<div class="bf-seg scale w12">scales[12]<small>8 × 6-bit scale + 8 × 6-bit min</small></div>
<div class="bf-seg payload w128">qs[128]<small>256 × 4-bit codes</small></div>
</div>
<div class="bitfield-label">block_q4_K: 144 bytes per 256 weights = 4.5 bits per weight · y = d·scₖ·q − dmin·mₖ</div>

<div class="cards">
<div class="card c1"><span class="k">K-quants</span><h4>Q2_K … Q6_K</h4><p>Two-level scales: 256-weight superblocks, 16 or 32-weight sub-blocks with 4–8-bit scales under an FP16 superblock scale.</p></div>
<div class="card c4"><span class="k">I-quants</span><h4>IQ1_S … IQ4_XS</h4><p>Codebooks: groups of 4 or 8 weights encoded as an index into a fixed grid of lattice points, with signs and scales. Lower bits at equal quality.</p></div>
<div class="card c5"><span class="k">imatrix</span><h4>Importance-weighted quantization</h4><p>Per-input-channel activation statistics from a calibration run weight the scale search. Required for the lowest I-quants.</p></div>
<div class="card c2"><span class="k">mixes</span><h4>_S, _M, _L</h4><p>Rules in <code>llama-quant.cpp</code> that give some tensors (attn_v, ffn_down, output) more bits than the rest.</p></div>
</div>

<div class="lab" data-lab="ggufmix"><noscript>Interactive: per-tensor type maps for each GGUF mix, reproduced from llama-quant.cpp, with the resulting average bits per weight.</noscript></div>

<div class="rung" data-r="2" data-t="K-quants, I-quants, the imatrix and the mixes"></div>

## K-quants: two-level quantization

Legacy types spend 16 bits of scale on every 32 weights. K-quants (Kawrakow, 2023) group 256 weights into a **superblock**, split it into sub-blocks of 16 or 32, give each sub-block its own scale (and min), and quantize **those** scales to 4–8 bits against one or two FP16 superblock scales. The scale overhead falls while the scale granularity stays fine.

| Type | Sub-blocks | Codes | Sub-block scales | Superblock fields | Dequantization | Bytes / 256 | Bits / weight |
|---|---|---|---|---|---|---|---|
| **Q2_K** | 16 × 16 | 2-bit | 4-bit scale + 4-bit min | d, dmin (FP16) | $d\,s_k\,q - d_\text{min}\,m_k$ | 84 | 2.625 |
| **Q3_K** | 16 × 16 | 3-bit (2 low + 1 high) | 6-bit signed | d (FP16) | $d\,(s_k - 32)\,(q - 4)$ | 110 | 3.4375 |
| **Q4_K** | 8 × 32 | 4-bit | 6-bit scale + 6-bit min | d, dmin (FP16) | $d\,s_k\,q - d_\text{min}\,m_k$ | 144 | 4.5 |
| **Q5_K** | 8 × 32 | 5-bit (4 low + 1 high) | 6-bit scale + 6-bit min | d, dmin (FP16) | $d\,s_k\,q - d_\text{min}\,m_k$ | 176 | 5.5 |
| **Q6_K** | 16 × 16 | 6-bit (4 low + 2 high) | 8-bit signed | d (FP16) | $d\,s_k\,(q - 32)$ | 210 | 6.5625 |
| *Q8_K* | 1 × 256 | 8-bit | — | d (FP32), bsums | activations only | 292 | 9.125 |

The **names lie by about half a bit**: "Q2_K" is 2.625 bits per weight, "Q3_K" 3.44. And no real file uses one type throughout — the mixes below raise the average further.

### Q4_K, byte by byte

| Bytes | Field | Contents |
|---|---|---|
| 0–1 | `d` | FP16 scale of the sub-block scales |
| 2–3 | `dmin` | FP16 scale of the sub-block mins |
| 4–15 | `scales[12]` | eight 6-bit scales and eight 6-bit mins, packed: bytes 0–3 hold scales 0–3 in their low 6 bits, bytes 4–7 mins 0–3; scales and mins 4–7 are split into a low nibble in bytes 8–11 and their top 2 bits in the spare high bits of bytes 0–7 |
| 16–143 | `qs[128]` | 256 codes as nibbles, in four chunks of 64 weights: chunk $c$'s 32 bytes hold weights $64c \ldots 64c{+}31$ in low nibbles and $64c{+}32 \ldots 64c{+}63$ in high nibbles |

Element $i$ of sub-block $k$ decodes to $y = d \cdot s_k \cdot q_i - d_\text{min} \cdot m_k$. Overhead: two FP16 superblock fields (32 bits) plus 8 × 12 bits of sub-block scale and min = 128 bits per 256 weights = 0.5 bits per weight — the same as Q4_0's FP16 per 32, but with an asymmetric min and a search-optimized scale per 32 weights.

<details class="walk" id="walk-gguf" data-walk="llmq/gguf"><summary>GGUF Q4_K: scales that are quantized themselves</summary></details>

## I-quants: codebooks

I-quants (also Kawrakow's, from 2024) move from scalar grids to **vector codebooks**, in the spirit of QuIP#'s lattice codebooks ([Chapter 30](./30_extreme_low_bit.md)). A group of 8 (or 4) weights' **magnitudes** is encoded as an index into a fixed grid of points — chosen from a lattice and stored as a table in the code — while signs are stored separately (for groups of 8, often 7 bits with the eighth implied by parity) and a scale is kept per sub-block.

| Type | Bytes / 256 | Bits / weight | Structure | imatrix | Choose this when |
|---|---|---|---|---|---|
| **IQ1_S** | 50 | 1.5625 | 8-weight groups from a 2048-point ternary-like grid, scale and shift per 32 | required | Very large models, extreme memory limits |
| **IQ1_M** | 56 | 1.75 | as IQ1_S with finer scales | required | Same, slightly better |
| **IQ2_XXS** | 66 | 2.0625 | 8-weight groups from a 256-point grid, 7-bit signs | required | Large models at ~2 bits |
| **IQ2_XS** | 74 | 2.3125 | 512-point grid, 4-bit sub-block scales | required | ~2.3 bits |
| **IQ2_S** | 82 | 2.5625 | 1024-point grid | required | ~2.5 bits |
| **IQ3_XXS** | 98 | 3.0625 | 4-weight groups from a 256-point grid | required | ~3 bits |
| **IQ3_S** | 110 | 3.4375 | 512-point grid, separate signs and scales | recommended | Instead of Q3_K |
| **IQ4_NL** | 18 / 32 | 4.5 | 16 non-uniform levels (`kvalues_iq4nl`), block of 32 | optional | Non-linear 4-bit, small blocks |
| **IQ4_XS** | 136 | 4.25 | IQ4_NL levels in a 256-superblock with 6-bit sub-block scales | optional | Best 4-bit per byte |
| **TQ1_0** | 54 | 1.6875 | ternary, 5 trits per byte (3⁵ = 243) | — | BitNet-style ternary models |
| **TQ2_0** | 66 | 2.0625 | ternary, 2 bits per trit | — | BitNet-style, faster unpacking |

**Why I-quants reach lower bits at equal quality:** at 2–3 bits, a scalar grid wastes most of its levels ([Chapter 16](./16_nonuniform_and_codebook.md)); a codebook places its points where groups of weights actually fall. **Their cost:** each group needs a table lookup to expand its index into 8 values. GPU kernels absorb that easily; on CPUs, I-quants can be slower than K-quants of similar size, especially for prompt processing.

## The importance matrix

`llama-imatrix` runs the model over a calibration text and, for every weight tensor, accumulates the **mean squared activation of each input column**, $\overline{x_j^2}$. `llama-quantize --imatrix` then uses those values as weights in the scale and min search: in the K-quant code the error weight of weight $j$ becomes

$$w_j = \overline{x_j^2}\,\sqrt{\sigma^2 + x_j^2} \qquad\text{instead of}\qquad w_j = \sigma + |x_j|,$$

where $\sigma^2$ is the block's mean squared weight. Errors on weights that meet large activations count more, and the search shapes each block's grid around them.

This is **GGUF's answer to AWQ** ([Chapter 25](./25_awq.md)): the same signal — per-channel activation magnitude — used to protect the weights that matter. It is also exactly the **diagonal of GPTQ's Hessian**, $H_{jj} = 2\,\overline{x_j^2}$ ([Chapter 24](./24_gptq.md)): the imatrix is the part of GPTQ's information that fits in a per-column weight, used to choose scales rather than to update weights.

Which types **require** it (from `tensor_requires_imatrix` in `llama-quant.cpp`): IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, and Q2_K tensors in a Q2_K_S file. Every other type accepts it optionally, and it helps most at 3 bits and below.

**The calibration corpus** matters less than GPTQ's, because only per-column means are kept — but it still decides which channels look important. A mix of prose, code and the deployment's chat format is the common choice; a domain-specific model benefits from domain text.

## What _S, _M and _L change

A "Q4_K_M" file is not all Q4_K. `llama_tensor_get_type` in `llama-quant.cpp` promotes specific tensors. For a Llama-style model (grouped-query attention, not MoE):

| Mix | Base type | attn_v | ffn_down | attn_output | output | Choose this when |
|---|---|---|---|---|---|---|
| **Q2_K** | Q2_K | Q4_K (GQA ≥ 4) | Q3_K | Q3_K | Q6_K | Last resort; use IQ2 with imatrix instead |
| **Q3_K_S** | Q3_K | Q3_K | Q3_K | Q3_K | Q6_K | Tight memory |
| **Q3_K_M** | Q3_K | Q5_K first 2 layers, else Q4_K | Q5_K first n/16, else Q4_K | Q4_K | Q6_K | ~4 bits on average |
| **Q3_K_L** | Q3_K | Q5_K | Q5_K | Q5_K | Q6_K | Q3 with headroom |
| **Q4_K_S** | Q4_K | Q5_K first 4 layers | Q5_K first n/8 | Q4_K | Q6_K | A bit smaller than _M |
| **Q4_K_M** | Q4_K | Q6_K on "more-bits" layers | Q6_K on "more-bits" layers | Q4_K | Q6_K | The default |
| **Q5_K_S** | Q5_K | Q5_K | Q5_K | Q5_K | Q6_K | Near-lossless, small |
| **Q5_K_M** | Q5_K | Q6_K on "more-bits" layers | Q6_K on "more-bits" layers | Q5_K | Q6_K | Near-lossless |
| **Q6_K** | Q6_K | Q6_K | Q6_K | Q6_K | Q6_K | Effectively lossless for most uses |

The "more-bits" layers are chosen by `use_more_bits(i, n)`: the first eighth of layers, the last eighth, and every third layer in between — `i < n/8 || i >= 7n/8 || (i − n/8) % 3 == 2`. For 32 layers that is 16 of them. The output projection is Q6_K in every K-quant mix, and the code has further rules for MoE models, Falcon, fused QKV tensors and 70B-class models (whose `attn_v` gets Q5_K because it is eight times smaller than `attn_q`).

<div class="rung" data-r="3" data-t="Decoding Q4_K, the imatrix effect, and file sizes to the byte"></div>

## A Q4_K codec and the imatrix

The first snippet implements Q4_K: the exact decoder (`get_scale_min_k4` and the nibble layout), a quantizer with ggml's weighted scale-and-min search per sub-block, and the 6-bit packing. It then quantizes a 1024-input layer with 16 loud input channels with and without an importance matrix computed from calibration activations.

<details class="code-fold" markdown="1">
<summary>Q4_K from scratch, with and without an importance matrix (61 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)

# --- Q4_K: 256 weights = 8 sub-blocks of 32; 6-bit sub-block scales and mins under FP16 d and dmin (144 bytes)
def scale_min_k4(j, s):                                        # ggml's get_scale_min_k4
    if j < 4: return s[j] & 63, s[j + 4] & 63
    return (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4)
def dequant_q4_k(blk):
    d, dmin = np.frombuffer(blk[:4], np.float16).astype(np.float32); s, qs = blk[4:16], np.frombuffer(blk[16:], np.uint8)
    y = np.empty(256, np.float32)
    for c in range(4):                                         # 4 chunks of 64: low nibbles, then high nibbles
        q = qs[32 * c:32 * c + 32]
        for h, nib in ((0, q & 0xF), (1, q >> 4)):
            sc, m = scale_min_k4(2 * c + h, s); y[64 * c + 32 * h:64 * c + 32 * h + 32] = d * sc * nib - dmin * m
    return y
def fit(x, w, nmax):                                           # weighted search for one sub-block's scale and min (min <= 0)
    lo, hi = min(x.min(), 0.0), x.max(); best = (np.inf, 0.0, 0.0)
    for k in range(21):
        if hi == lo: break
        L = np.clip(np.round((x - lo) * (nmax - 1 + 0.1 * k) / (hi - lo)), 0, nmax)
        A = np.array([[np.sum(w * L * L), np.sum(w * L)], [np.sum(w * L), np.sum(w)]])
        b = np.array([np.sum(w * L * x), np.sum(w * x)])
        sc, mn = np.linalg.lstsq(A, b, rcond=None)[0]
        if mn > 0: mn = 0.0; sc = np.sum(w * L * x) / max(np.sum(w * L * L), 1e-30)
        e = np.sum(w * (sc * L + mn - x) ** 2); best = min(best, (e, sc, mn))
    return max(best[1], 0.0), -best[2]
def quant_q4_k(x, imp=None):
    w = imp if imp is not None else np.ones(256)
    sw = w * np.sqrt(2 * np.mean(x ** 2) + x ** 2) if imp is not None else np.sqrt(2 * np.mean(x ** 2)) + np.abs(x)  # ggml's weights
    sc, mn = zip(*[fit(x[32 * j:32 * j + 32], sw[32 * j:32 * j + 32], 15) for j in range(8)])
    sc, mn = np.array(sc), np.array(mn); d, dmin = np.float16(sc.max() / 63), np.float16(mn.max() / 63)
    Ls = np.clip(np.round(sc / np.float32(d)), 0, 63).astype(int) if d else np.zeros(8, int)
    Ms = np.clip(np.round(mn / np.float32(dmin)), 0, 63).astype(int) if dmin else np.zeros(8, int)
    s = np.zeros(12, np.uint8)
    for j in range(8):                                         # pack eight 6-bit scales and mins into 12 bytes
        if j < 4: s[j] |= Ls[j]; s[j + 4] |= Ms[j]
        else: s[j + 4] = (Ls[j] & 0xF) | ((Ms[j] & 0xF) << 4); s[j - 4] |= (Ls[j] >> 4) << 6; s[j] |= (Ms[j] >> 4) << 6
    q = np.zeros(256, np.uint8)
    for j in range(8):
        dd, mm = np.float32(d) * Ls[j], np.float32(dmin) * Ms[j]
        if dd: q[32 * j:32 * j + 32] = np.clip(np.round((x[32 * j:32 * j + 32] + mm) / dd), 0, 15)
    qs = np.concatenate([q[64 * c:64 * c + 32] | (q[64 * c + 32:64 * c + 64] << 4) for c in range(4)]).astype(np.uint8)
    return d.tobytes() + dmin.tobytes() + s.tobytes() + qs.tobytes()

x = rng.standard_normal(256).astype(np.float32) * 0.02
blk = quant_q4_k(x)
print(f"Q4_K block: {len(blk)} bytes for 256 weights = {8 * len(blk) / 256} bits/weight; "
      f"d = {np.frombuffer(blk[:2], np.float16)[0]:.3e}, dmin = {np.frombuffer(blk[2:4], np.float16)[0]:.3e}")
print("  sub-block (6-bit scale, 6-bit min):", [scale_min_k4(j, blk[4:16]) for j in range(8)])
print(f"  round-trip SQNR {10 * np.log10(np.mean(x ** 2) / np.mean((x - dequant_q4_k(blk)) ** 2)):.2f} dB")

# --- The importance matrix: per-input-column mean squared activation, used as weights in the scale search
K, N = 1024, 256
W = (rng.standard_normal((N, K)) * 0.02).astype(np.float32)
X = rng.standard_normal((2048, K)).astype(np.float32); X[:, rng.choice(K, 16, replace=False)] *= 12   # a few loud input channels
Xt = rng.standard_normal((4096, K)).astype(np.float32); Xt[:, np.argsort(-np.abs(X).mean(0))[:16]] *= 12
imatrix = np.mean(X ** 2, axis=0)                              # what llama-imatrix accumulates for this tensor
def layer_sqnr(Wq): Y = Xt @ W.T; return 10 * np.log10(np.mean(Y ** 2) / np.mean((Y - Xt @ Wq.T) ** 2))
plain = np.stack([np.concatenate([dequant_q4_k(quant_q4_k(row[i:i + 256])) for i in range(0, K, 256)]) for row in W])
weighted = np.stack([np.concatenate([dequant_q4_k(quant_q4_k(row[i:i + 256], imatrix[i:i + 256])) for i in range(0, K, 256)]) for row in W])
print(f"Q4_K on a layer with 16 loud input channels: output SQNR without imatrix {layer_sqnr(plain):.2f} dB, with imatrix {layer_sqnr(weighted):.2f} dB")
```

```text
Q4_K block: 144 bytes for 256 weights = 4.5 bits/weight; d = 1.165e-04, dmin = 9.747e-04
  sub-block (6-bit scale, 6-bit min): [(45, 47), (37, 26), (49, 45), (41, 46), (43, 49), (44, 41), (57, 40), (63, 63)]
  round-trip SQNR 22.98 dB
Q4_K on a layer with 16 loud input channels: output SQNR without imatrix 22.86 dB, with imatrix 27.07 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>The Q4_K block is 144 bytes (4.5 bits per weight) with eight (6-bit scale, 6-bit min) pairs under FP16 d and dmin, and round-trips at 23 dB. Weighting the scale search with the importance matrix lifts the layer's output SQNR from 22.9 to 27.1 dB at the same size. Separately, this decoder agrees exactly with gguf-py's Q4_K dequantizer on 50 random blocks.</div>

## File sizes from the mix rules

The second snippet implements the mix rules above for Llama-3.1-8B (32 layers, hidden 4096, 8 KV heads, FFN 14336, vocabulary 128256) and adds up every tensor's bytes.

<details class="code-fold" markdown="1">
<summary>Per-tensor types and file sizes for every K-quant mix (48 lines)</summary>

```python
import numpy as np
# Bytes per block, from the structs in ggml-common.h (256-weight superblocks for K-quants)
SIZE = {"Q2_K": (84, 256), "Q3_K": (110, 256), "Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256),
        "Q8_0": (34, 32), "F32": (4, 1)}
bpw = lambda t: 8 * SIZE[t][0] / SIZE[t][1]
print("bits per weight:", ", ".join(f"{t} {bpw(t):.4f}" for t in SIZE if t != "F32"))

# llama-quant.cpp's per-tensor rules for a Llama-style model (GQA ratio 4, not MoE, not Falcon, not a "70B" type)
def more_bits(i, n): return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2
def tensor_type(ftype, kind, i, n):
    base = {"Q2_K": "Q2_K", "Q3_K_S": "Q3_K", "Q3_K_M": "Q3_K", "Q3_K_L": "Q3_K", "Q4_K_S": "Q4_K", "Q4_K_M": "Q4_K",
            "Q5_K_S": "Q5_K", "Q5_K_M": "Q5_K", "Q6_K": "Q6_K"}[ftype]
    if kind == "output": return "Q6_K"
    if kind == "attn_v":
        if ftype == "Q2_K": return "Q4_K"                                    # n_gqa >= 4
        if ftype == "Q3_K_M": return "Q5_K" if i < 2 else "Q4_K"
        if ftype == "Q3_K_L": return "Q5_K"
        if ftype in ("Q4_K_M", "Q5_K_M") and more_bits(i, n): return "Q6_K"
        if ftype == "Q4_K_S" and i < 4: return "Q5_K"
    if kind == "ffn_down":
        if ftype == "Q2_K": return "Q3_K"
        if ftype == "Q3_K_M": return "Q5_K" if i < n // 16 else "Q4_K"
        if ftype == "Q3_K_L": return "Q5_K"
        if ftype in ("Q4_K_M", "Q5_K_M") and more_bits(i, n): return "Q6_K"
        if ftype == "Q4_K_S" and i < n // 8: return "Q5_K"
    if kind == "attn_output":
        if ftype == "Q2_K": return "Q3_K"
        if ftype == "Q3_K_M": return "Q4_K"
        if ftype == "Q3_K_L": return "Q5_K"
    return base

# Llama-3.1-8B: 32 layers, d = 4096, 8 KV heads of 128, FFN 14336, vocab 128256 (untied embeddings)
L, d, kv, ff, V = 32, 4096, 1024, 14336, 128256
shapes = {"attn_q": d * d, "attn_k": kv * d, "attn_v": kv * d, "attn_output": d * d, "ffn_gate": ff * d, "ffn_up": ff * d, "ffn_down": d * ff}
def file_bytes(ftype):
    total = V * d * SIZE[tensor_type(ftype, "token_embd", 0, L)][0] / 256 + V * d * SIZE["Q6_K"][0] / 256   # embeddings + output
    total += (2 * L + 1) * d * 4                                                                         # RMSNorm weights in F32
    for i in range(L):
        for kind, n in shapes.items():
            t = tensor_type(ftype, kind, i, L); total += n * SIZE[t][0] / SIZE[t][1]
    return total
params = 2 * V * d + L * sum(shapes.values()) + (2 * L + 1) * d
print(f"Llama-3.1-8B: {params / 1e9:.2f}B parameters")
for f in ("Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K"):
    b = file_bytes(f)
    print(f"{f:7s}: {b / 1e9:5.2f} GB of tensor data, {8 * b / params:5.3f} bits/weight on average"
          f" | attn_v: {' '.join(tensor_type(f, 'attn_v', i, L)[1] for i in range(L))} | ffn_down Q6_K layers: "
          f"{sum(tensor_type(f, 'ffn_down', i, L) == 'Q6_K' for i in range(L))}")
```

```text
bits per weight: Q2_K 2.6250, Q3_K 3.4375, Q4_K 4.5000, Q5_K 5.5000, Q6_K 6.5625, Q8_0 8.5000
Llama-3.1-8B: 8.03B parameters
Q2_K   :  3.17 GB of tensor data, 3.159 bits/weight on average | attn_v: 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 | ffn_down Q6_K layers: 0
Q3_K_S :  3.66 GB of tensor data, 3.643 bits/weight on average | attn_v: 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 | ffn_down Q6_K layers: 0
Q3_K_M :  4.01 GB of tensor data, 3.996 bits/weight on average | attn_v: 5 5 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 | ffn_down Q6_K layers: 0
Q3_K_L :  4.31 GB of tensor data, 4.298 bits/weight on average | attn_v: 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 | ffn_down Q6_K layers: 0
Q4_K_S :  4.68 GB of tensor data, 4.667 bits/weight on average | attn_v: 5 5 5 5 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 | ffn_down Q6_K layers: 0
Q4_K_M :  4.91 GB of tensor data, 4.894 bits/weight on average | attn_v: 6 6 6 6 4 4 6 4 4 6 4 4 6 4 4 6 4 4 6 4 4 6 4 4 6 4 4 6 6 6 6 6 | ffn_down Q6_K layers: 16
Q5_K_S :  5.59 GB of tensor data, 5.570 bits/weight on average | attn_v: 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 | ffn_down Q6_K layers: 0
Q5_K_M :  5.73 GB of tensor data, 5.704 bits/weight on average | attn_v: 6 6 6 6 5 5 6 5 5 6 5 5 6 5 5 6 5 5 6 5 5 6 5 5 6 5 5 6 6 6 6 6 | ffn_down Q6_K layers: 16
Q6_K   :  6.59 GB of tensor data, 6.563 bits/weight on average | attn_v: 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 6 | ffn_down Q6_K layers: 32
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Q4_K_M averages 4.894 bits per weight, not 4.5: half of the attn_v and ffn_down tensors are Q6_K, and the 0.5-billion-parameter output projection is Q6_K too. The rules reproduce published files exactly: the computed tensor data for Q4_K_M (4,912,898,048 bytes) and Q6_K (6,588,170,240 bytes) are both exactly 7,841,120 bytes smaller than the corresponding published Llama-3.1-8B-Instruct GGUF files (4,920,739,168 and 6,596,011,360 bytes) — the same constant for both, which is the metadata and tokenizer.</div>

### Where the half-bit goes

For a K-quant with $n_s$ sub-blocks per 256 weights, $b$-bit codes, sub-block scale (and min) fields of $f$ bits each, and $F$ FP16 superblock fields:

$$\text{bits/weight} = b + \frac{n_s \cdot f + 16F}{256}.$$

Q4_K: $4 + (8 \cdot 12 + 32)/256 = 4.5$. Q2_K: $2 + (16 \cdot 8 + 32)/256 = 2.625$. Q6_K: $6 + (16 \cdot 8 + 16)/256 = 6.5625$. The overhead is a fixed 0.5–0.63 bits per weight across the family, which is why the low-bit types pay proportionally the most — and why I-quants, whose codes are cheaper per weight, win there.

<div class="rung" data-r="4" data-t="Choosing and producing a GGUF"></div>

## The commands

```bash
# no-run — an importance matrix, then a quantization that uses it, then an honest comparison
./llama-imatrix -m llama-f16.gguf -f calibration.txt -o imatrix.gguf --chunks 200
./llama-quantize --imatrix imatrix.gguf llama-f16.gguf llama-Q4_K_M.gguf Q4_K_M
./llama-quantize --imatrix imatrix.gguf --output-tensor-type q8_0 llama-f16.gguf llama-IQ3_M.gguf IQ3_M
./llama-perplexity -m llama-f16.gguf -f eval.txt --kl-divergence-base base-logits.bin          # once
./llama-perplexity -m llama-Q4_K_M.gguf -f eval.txt --kl-divergence-base base-logits.bin --kl-divergence
```

`--kl-divergence` reports mean KL-divergence and the fraction of tokens whose top choice changed against the F16 model — the metrics [Chapter 48](./48_evaluating_quantized_models.md) recommends over perplexity.

## The selection table

| RAM / VRAM budget relative to F16 size | Model size | Hardware | Quality floor | Type | Choose this when |
|---|---|---|---|---|---|
| ≥ 55% | any | any | effectively lossless | Q8_0 | Reference, or plenty of memory |
| ~ 40% | any | any | near-lossless | Q6_K or Q5_K_M | Quality first |
| ~ 30% | any | any | small loss | **Q4_K_M** (or IQ4_XS with imatrix) | The default |
| ~ 27% | ≥ 7B | GPU or modern CPU | small loss | IQ4_XS + imatrix | Same quality, ~7% smaller |
| ~ 25% | ≥ 13B | any | noticeable loss | Q3_K_M / IQ3_M + imatrix | Fit a larger model |
| ~ 15–20% | ≥ 30B | GPU preferred | clear loss | IQ2_XS / IQ2_M + imatrix | A large model on small hardware |
| < 15% | ≥ 70B | GPU | heavy loss; evaluate carefully | IQ1_M / IQ1_S + imatrix | Only when nothing else fits |

**Known-bad choices:**

- **Q4_0, Q4_1, Q5_0, Q5_1** when K-quants are available (except Q4_0 for ARM repacking): worse quality at the same size.
- **Q2_K and IQ2/IQ1 types on small models (≤ 8B)**: quality falls off a cliff; a smaller-bit larger model rarely beats a 4-bit small one at these sizes.
- **IQ2/IQ1 without an importance matrix**: refused for most types, and poor where allowed.
- **Re-quantizing an already quantized file**: always quantize from F16/BF16/F32.
- **Judging a choice by perplexity alone**: use `--kl-divergence`.

<div class="callout pitfall"><span class="ct">K/I-quant pitfalls</span><ul><li><b>Believing the name.</b> Q4_K_M is ~4.9 bits per weight on Llama-3.1-8B; compare file sizes, not names.</li><li><b>A generic imatrix for a specialized model.</b> A code model calibrated on prose will protect the wrong channels.</li><li><b>I-quants for CPU prompt processing.</b> Codebook lookups can make them slower than K-quants of the same size on CPUs.</li><li><b>Different files, same name.</b> Quantizers with and without an imatrix, or with custom <code>--tensor-type</code> overrides, produce different "Q4_K_M" files.</li></ul></div>

<div class="rung" data-r="5" data-t="Where GGUF quantization is going"></div>

## Beyond fixed mixes

- **Per-tensor search.** `llama-quantize --tensor-type` lets you override types per tensor name pattern; community "dynamic" quantizations choose per-layer types by measured sensitivity rather than by `use_more_bits` — mixed precision ([Chapter 14](./14_mixed_precision_search.md)) applied to GGUF.
- **New types.** MXFP4 (with a dedicated MoE mix that puts experts in MXFP4 and everything else in Q8_0), NVFP4, and other recent types extend GGUF toward hardware block formats.
- **Better calibration.** Imatrix collection with more representative corpora, and imatrix-like statistics that capture more than the diagonal, are active areas in the llama.cpp community.

<div class="callout frontier"><span class="ct">Open question</span>The mixes are hand-written rules from 2023–24 measurements on Llama-family models. Whether `use_more_bits` and the attn_v/ffn_down promotions are still right for today's architectures — MoE, MLA, hybrid attention — is checked case by case in the code (several architectures already have their own floors) rather than settled.</div>

<div class="rung-end"></div>

## Key Takeaways

- K-quants are two-level: 256-weight superblocks with 16- or 32-weight sub-blocks whose scales (and mins) are quantized to 4–8 bits under FP16 superblock scales.
- True bits per weight: Q2_K 2.625, Q3_K 3.4375, Q4_K 4.5, Q5_K 5.5, Q6_K 6.5625 — and mixes add more.
- I-quants encode groups of weights as indices into lattice-based codebooks; they win below ~3.5 bits and cost table lookups on CPUs.
- The importance matrix holds per-input-column mean squared activations — AWQ's signal and GPTQ's Hessian diagonal — and weights the scale search; it is required for the lowest I-quants.
- _S/_M/_L promote attn_v, ffn_down and the output tensor by explicit rules; Q4_K_M is about 4.9 bits per weight on Llama-3.1-8B, and the rules reproduce published file sizes to the byte.

## Check yourself

<details class="check"><summary>Derive Q3_K's bits per weight from its struct.</summary><p>hmask 32 bytes + qs 64 + scales 12 + d 2 = 110 bytes per 256 weights = 3.4375 bits per weight.</p></details>

<details class="check"><summary>In Q4_K_M for a 32-layer model, which layers' ffn_down tensors are Q6_K?</summary><p>Those where use_more_bits(i, 32) is true: layers 0–3, 28–31, and layers 4 ≤ i < 28 with (i − 4) mod 3 = 2, i.e. 6, 9, 12, 15, 18, 21, 24, 27 — 16 layers.</p></details>

<details class="check"><summary>How is the importance matrix related to GPTQ's Hessian?</summary><p>It is the Hessian's diagonal up to a factor of 2: H_jj = 2·mean(x_j²). GGUF uses it as a per-weight error weight when choosing scales; GPTQ uses the full matrix to update the remaining weights.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| k-quants (llama.cpp PR #1684) | Kawrakow, 2023 | [github.com/ggml-org/llama.cpp/pull/1684](https://github.com/ggml-org/llama.cpp/pull/1684) | K-quant design |
| `ggml-common.h`, `ggml-quants.c` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src) | Structs, quantization search, imatrix weighting |
| `llama-quant.cpp` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp) | Mix rules, `use_more_bits`, imatrix requirements |
| `llama-imatrix` | ggml-org | [github.com/ggml-org/llama.cpp/tree/master/tools/imatrix](https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix) | Importance-matrix collection |
| QuIP# | Tseng et al., 2024 | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) | Lattice codebooks that inspired I-quants |
| gguf-py | ggml-org | [pypi.org/project/gguf](https://pypi.org/project/gguf/) | Reference dequantizers used for cross-checking |
| Meta-Llama-3.1-8B-Instruct-GGUF | bartowski | [huggingface.co](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) | Published file sizes used to verify the mix rules |
