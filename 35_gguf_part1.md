---
title: "Chapter 35 — GGUF I: Container and Block Quantization"
description: "The GGUF file from the first byte: header, typed key–value metadata, tensor infos, alignment and data; the general.*, architecture and tokenizer keys; why llama.cpp quantizes in blocks of 32 with the scale next to the values rather than per channel; and the legacy types Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 with their exact ggml-common.h structs, dequantization formulas and bytes-per-block arithmetic — with a from-scratch Q4_0 codec and GGUF writer/reader verified byte for byte against gguf-py."
related:
  - { id: langmod-dtypes, why: "Datatypes and storage formats for language models." }
  - { id: mo-formats, why: "Quantized formats across the ecosystem." }
  - { id: inference, why: "Running models locally, where GGUF lives." }
---

[← Back to Table of Contents](./README.md)

# Chapter 35 — GGUF I: Container and Block Quantization

> *"A GGUF file is a model you can carry: one file with the tokenizer, the architecture and every weight — each little block of weights with its own scale stapled to it."*

<div class="rung" data-r="0" data-t="A box of bundles with a label on the front"></div>

## The moving box

You're moving house and packing a whole library into one box. On the front you tape a **label**: what kind of library it is, how many shelves, how the books are ordered, and a list saying "book 1 starts here, book 2 starts there". Then the books go in.

To save space, you don't pack books one by one — you tie them into **small bundles of 32 pages**, and on each bundle you stick a little note: "multiply every number on these pages by 0.03". That way, whoever unpacks a bundle has the note right there in their hand and never has to walk back to the front of the box to look something up.

That box is a **GGUF** file — the format llama.cpp and many local AI apps use. The label is the metadata, the list is the tensor table, and the bundles with their sticky notes are **quantization blocks**: 32 numbers stored in 4 bits each, with their scale right next to them.

<div class="rung" data-r="1" data-t="The file and the block, at a glance"></div>

## A GGUF file, top to bottom

<div class="stack">
<div class="c1"><b>Header</b><span>"GGUF" · version 3 · tensor count · metadata count</span></div>
<div class="c2"><b>Metadata key–values</b><span>general.* · llama.* (hyperparameters) · tokenizer.* (vocab, merges, chat template)</span></div>
<div class="c4"><b>Tensor infos</b><span>name · dimensions · ggml type · offset — one per tensor</span></div>
<div class="c6"><b>Padding</b><span>to general.alignment (32 bytes by default)</span></div>
<div class="c5"><b>Tensor data</b><span>every tensor's blocks, each tensor aligned</span></div>
</div>

One file carries everything needed to run the model: the architecture name and hyperparameters, the full tokenizer (tokens, scores, merges, special token ids, the chat template) and the weights, each tensor in its own quantization type. The file can be memory-mapped: the loader reads the header and tensor table, then points directly into the data.

## A Q4_0 block

<div class="bitfield">
<div class="bf-seg scale w2">d<small>FP16 · 2 B</small></div>
<div class="bf-seg payload w16">qs[16]<small>32 × 4-bit codes · 16 B</small></div>
</div>
<div class="bitfield-label">block_q4_0: 18 bytes per 32 weights = 4.5 bits per weight · y = d · (q − 8)</div>

<div class="lab" data-lab="gguf"><noscript>Interactive: real GGUF block bytes for Q4_0 through Q6_K, MXFP4 and NVFP4, with a hex dump and a nibble locator.</noscript></div>

The lab's encoders and decoders are checked against gguf-py, llama.cpp's own Python package: dequantization matches exactly for every type shown, and quantization produces identical bytes wherever gguf-py implements it.

<div class="rung" data-r="2" data-t="The container in detail, and why blocks"></div>

## The header and metadata

| Field | Type | Contents | Choose this when |
|---|---|---|---|
| `magic` | 4 bytes | `GGUF` (0x47 0x47 0x55 0x46) | — |
| `version` | uint32 | 3 (current) | — |
| `tensor_count` | uint64 | number of tensors | — |
| `metadata_kv_count` | uint64 | number of key–value pairs | — |
| key–value pairs | string key, uint32 type, value | typed metadata | — |
| tensor infos | name, n_dims, ne[n_dims], type, offset | one per tensor | — |

Strings are a uint64 length followed by UTF-8 bytes. Values are typed: 0 UINT8, 1 INT8, 2 UINT16, 3 INT16, 4 UINT32, 5 INT32, 6 FLOAT32, 7 BOOL, 8 STRING, 9 ARRAY (element type, count, elements), 10 UINT64, 11 INT64, 12 FLOAT64. Everything is little-endian.

The keys follow conventions:

- **`general.*`** — `general.architecture` (e.g. `llama`, `qwen3`, `gemma3`), `general.name`, `general.file_type` (the overall quantization "ftype"), `general.quantization_version`, `general.alignment`.
- **`<arch>.*`** — hyperparameters under the architecture's prefix: `llama.context_length`, `llama.embedding_length`, `llama.block_count`, `llama.feed_forward_length`, `llama.attention.head_count`, `llama.attention.head_count_kv`, `llama.rope.freq_base`, `llama.attention.layer_norm_rms_epsilon`.
- **`tokenizer.*`** — `tokenizer.ggml.model`, `tokenizer.ggml.tokens`, `tokenizer.ggml.scores`, `tokenizer.ggml.token_type`, `tokenizer.ggml.merges`, the special-token ids, and `tokenizer.chat_template`.

Tensor names are architecture-neutral: `token_embd.weight`, `blk.N.attn_q.weight`, `blk.N.attn_k.weight`, `blk.N.attn_v.weight`, `blk.N.attn_output.weight`, `blk.N.ffn_gate.weight`, `blk.N.ffn_up.weight`, `blk.N.ffn_down.weight`, the norms, `output_norm.weight` and `output.weight`. Dimensions are listed **innermost first** (`ne[0]` varies fastest), the reverse of PyTorch's shape: a `[4096, 14336]` PyTorch `down_proj` weight is `ne = [14336, 4096]`. Each tensor's offset is relative to the start of the data section and a multiple of the alignment.

## Why blocks, not channels

GPU weight-only formats ([Chapter 23](./23_weight_only_baselines.md)) keep scales in a separate tensor, one per group of 128 along each output channel. llama.cpp was built for CPUs first, and its matrix–vector kernel works differently:

1. **The activations are quantized too.** For each matmul, llama.cpp quantizes the activation vector on the fly into a matching block format (Q8_0 for the legacy types, Q8_K for K-quants), so the inner loop is an **integer** dot product of a weight block with an activation block.
2. **The kernel streams weights sequentially** and dequantizes in SIMD registers. A block's 16 bytes of nibbles and 32 int8 activations fit one 256-bit register's worth of lanes; the integer dot product of 32 pairs is computed with a few instructions, and the result is multiplied once by $d_w \cdot d_x$.
3. **So the scale must be adjacent to its values.** Stapling the FP16 scale to its 32 codes keeps everything the inner loop needs in the same cache line — no second memory stream for scales, no index arithmetic.

The block size of 32 is the compromise: small enough for good 4-bit accuracy (it is group size 32, [Chapter 4](./04_granularity.md)), large enough that a 2-byte scale costs only 0.5 bits per weight, and matched to SIMD register widths. Per-channel scales would make 4-bit weights far too coarse (one scale per thousands of weights) and per-weight scales would waste the bits.

<div class="lab" data-lab="blockmem"><noscript>Interactive: GGUF's inline block scales against GPTQ's separate scale tensor, as a kernel streams them.</noscript></div>

## The legacy types

All five use blocks of 32 weights. The structs are verbatim from `ggml-common.h`.

```c
typedef struct { ggml_half d; uint8_t qs[QK4_0 / 2]; } block_q4_0;                       // 18 bytes
typedef struct { ggml_half d; ggml_half m; uint8_t qs[QK4_1 / 2]; } block_q4_1;          // 20 bytes (d, m as a union)
typedef struct { ggml_half d; uint8_t qh[4]; uint8_t qs[QK5_0 / 2]; } block_q5_0;        // 22 bytes
typedef struct { ggml_half d; ggml_half m; uint8_t qh[4]; uint8_t qs[QK5_1 / 2]; } block_q5_1;   // 24 bytes
typedef struct { ggml_half d; int8_t qs[QK8_0]; } block_q8_0;                             // 34 bytes
```

| Type | Codes | Dequantization | Bytes / 32 weights | Bits / weight | Choose this when |
|---|---|---|---|---|---|
| **Q4_0** | 4-bit, 0–15 | $y = d\,(q - 8)$ | 2 + 16 = 18 | 4.50 | Fast paths on ARM; otherwise prefer K-quants |
| **Q4_1** | 4-bit, 0–15 | $y = d\,q + m$ | 2 + 2 + 16 = 20 | 5.00 | Rarely: Q4_K is better at 4.5 bits |
| **Q5_0** | 5-bit, 0–31 | $y = d\,(q - 16)$ | 2 + 4 + 16 = 22 | 5.50 | Legacy; Q5_K preferred |
| **Q5_1** | 5-bit, 0–31 | $y = d\,q + m$ | 2 + 2 + 4 + 16 = 24 | 6.00 | Legacy |
| **Q8_0** | int8 | $y = d\,q$ | 2 + 32 = 34 | 8.50 | Near-lossless storage; reference quality |

**Nibble order.** In Q4_0/Q4_1, byte $j$ of `qs` holds element $j$ in its low nibble and element $j + 16$ in its high nibble — the first half of the block in the low nibbles, the second half in the high ones, so that one mask and one shift produce two contiguous 16-element vectors.

**The fifth bit.** Q5_0/Q5_1 store the low four bits exactly like Q4 and the fifth bits of all 32 weights in a 32-bit mask `qh`: bit $j$ belongs to element $j$.

**Q4_0's quantizer** is "symmetric" with a twist. The reference code finds the signed value with the largest magnitude, `max`, and sets `d = max / -8`, so that value maps exactly to code 0, i.e. $-8d$. The block uses all sixteen levels $-8 \ldots 7$, with the extra level on the side of the extreme value. Q4_1 stores a minimum instead and uses $d = (\max - \min)/15$.

<div class="rung" data-r="3" data-t="A codec and a file, from scratch"></div>

## Bytes-per-block arithmetic

For a block of $n$ weights with $b$-bit codes and scale fields totalling $S$ bits:

$$\text{bits per weight} = b + \frac{S}{n}.$$

Q4_0: $4 + 16/32 = 4.5$. Q4_1: $4 + 32/32 = 5$. Q5_0: $5 + 16/32 = 5.5$. Q8_0: $8 + 16/32 = 8.5$. The scale overhead of a 32-weight block is half a bit per FP16 field — which is why the K-quants of [Chapter 36](./36_gguf_part2.md) move to 256-weight superblocks with quantized sub-block scales.

## The code

The snippet implements Q4_0 exactly as `quantize_row_q4_0_ref` and `dequantize_row_q4_0` do, checks the decoder on a hand-built block whose answer is known, quantizes a real block, then writes a complete GGUF v3 file — header, four metadata keys, one Q4_0 tensor, alignment padding — and reads it back with a from-scratch parser.

<details class="code-fold" markdown="1">
<summary>Q4_0 and a GGUF file, byte by byte (64 lines)</summary>

```python
import struct, numpy as np
rng = np.random.default_rng(0)

# --- Q4_0 exactly as ggml's reference code: 32 weights, one FP16 d, 16 bytes of nibbles (18 bytes per block)
def quantize_q4_0(x):
    out = bytearray()
    for blk in x.reshape(-1, 32).astype(np.float32):
        mx = blk[np.argmax(np.abs(blk))]                        # the signed value with the largest magnitude
        d = np.float32(mx / -8); idd = np.float32(1 / d) if d else np.float32(0)
        q = np.minimum(15, (blk * idd + np.float32(8.5)).astype(np.int8)).astype(np.uint8)   # (int8_t) truncates
        out += np.float16(d).tobytes() + (q[:16] | (q[16:] << 4)).astype(np.uint8).tobytes()
    return bytes(out)
def dequantize_q4_0(buf):
    b = np.frombuffer(buf, np.uint8).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)     # little-endian FP16 scale
    qs = b[:, 2:]
    q = np.concatenate([qs & 0x0F, qs >> 4], axis=1).astype(np.int32) - 8   # low nibbles = elements 0..15, high = 16..31
    return (q * d).ravel()

# A known block: d = 0.5 (FP16 0x3800), byte j holds element j = j and element j+16 = 15 - j
known = bytes([0x00, 0x38]) + bytes(j | ((15 - j) << 4) for j in range(16))
expect = np.r_[(np.arange(16) - 8) * 0.5, (15 - np.arange(16) - 8) * 0.5]
print("known block:", known.hex(" "), "->", "OK" if np.array_equal(dequantize_q4_0(known), expect) else "MISMATCH")
w = rng.standard_normal(32).astype(np.float32) * 0.02
blk = quantize_q4_0(w)
print(f"one real block ({len(blk)} bytes = 4.5 bits/weight): {blk.hex(' ')}")
print(f"largest-magnitude weight {w[np.argmax(np.abs(w))]:+.6f} -> code {(blk[2 + np.argmax(np.abs(w)) % 16] >> (4 * (np.argmax(np.abs(w)) >= 16))) & 15}"
      f", reconstructed {dequantize_q4_0(blk)[np.argmax(np.abs(w))]:+.6f}  (the extreme sits exactly on code 0)")

# --- A GGUF v3 file from scratch: header, metadata key-values, tensor infos, alignment padding, tensor data
def gstr(s): b = s.encode(); return struct.pack("<Q", len(b)) + b
kv = [("general.architecture", 8, gstr("llama")), ("general.name", 8, gstr("toy")), ("general.alignment", 4, struct.pack("<I", 32)),
      ("llama.block_count", 4, struct.pack("<I", 1))]
W = rng.standard_normal((4, 64)).astype(np.float32) * 0.02     # PyTorch shape [out=4, in=64]; GGUF ne = [64, 4]
data = quantize_q4_0(W)
head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
head += b"".join(gstr(k) + struct.pack("<I", t) + v for k, t, v in kv)
head += gstr("blk.0.ffn_down.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 64, 4) + struct.pack("<IQ", 2, 0)  # type 2 = Q4_0
pad = (-len(head)) % 32
gguf = head + b"\0" * pad + data
print(f"GGUF file: {len(head)} header bytes + {pad} padding + {len(data)} tensor bytes = {len(gguf)} bytes")

# --- ...and a reader for it
def read(buf):
    o = 0
    def take(fmt):
        nonlocal o; v = struct.unpack_from(fmt, buf, o); o += struct.calcsize(fmt); return v
    def string():
        nonlocal o; n, = take("<Q"); s = buf[o:o + n].decode(); o += n; return s
    magic = buf[:4]; o = 4; version, n_t, n_kv = take("<IQQ"); meta = {}
    for _ in range(n_kv):
        k = string(); t, = take("<I"); meta[k] = string() if t == 8 else take({4: "<I", 5: "<i", 6: "<f", 10: "<Q"}[t])[0]
    infos = []
    for _ in range(n_t):
        name = string(); nd, = take("<I"); ne = take("<" + "Q" * nd); typ, off = take("<IQ"); infos.append((name, ne, typ, off))
    start = o + (-o) % meta.get("general.alignment", 32)
    return magic, version, meta, infos, start
magic, version, meta, infos, start = read(gguf)
name, ne, typ, off = infos[0]
deq = dequantize_q4_0(gguf[start + off:start + off + ne[0] * ne[1] // 32 * 18]).reshape(ne[1], ne[0])
print(f"read back: magic {magic!r}, version {version}, metadata {meta}")
print(f"tensor {name}: ne = {ne} (innermost first), ggml type {typ}, data at byte {start + off}; "
      f"dequantized == quantized-then-dequantized original: {np.array_equal(deq, dequantize_q4_0(data).reshape(4, 64))}, "
      f"SQNR vs float {10 * np.log10((W ** 2).mean() / ((W - deq) ** 2).mean()):.2f} dB")
```

```text
known block: 00 38 f0 e1 d2 c3 b4 a5 96 87 78 69 5a 4b 3c 2d 1e 0f -> OK
one real block (18 bytes = 4.5 bits/weight): f4 1d 68 78 9a c8 86 d9 6c 9b b6 84 56 58 60 97 54 75
largest-magnitude weight -0.046501 -> code 0, reconstructed -0.046509  (the extreme sits exactly on code 0)
GGUF file: 231 header bytes + 25 padding + 144 tensor bytes = 400 bytes
read back: magic b'GGUF', version 3, metadata {'general.architecture': 'llama', 'general.name': 'toy', 'general.alignment': 32, 'llama.block_count': 1}
tensor blk.0.ffn_down.weight: ne = (64, 4) (innermost first), ggml type 2, data at byte 256; dequantized == quantized-then-dequantized original: True, SQNR vs float 21.32 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>The hand-built block (d = 0x3800 = 0.5; byte j = j | (15 − j) ≪ 4) decodes to exactly the expected 32 values. A real block is 18 bytes, and its largest-magnitude weight lands on code 0 and reconstructs to within FP16 rounding of its true value. The written file has a 231-byte header, 25 bytes of padding to the 32-byte alignment and 144 bytes of tensor data (8 blocks); the reader recovers the metadata, the tensor's innermost-first shape (64, 4) and type 2 (Q4_0), and the dequantized tensor at 21.3 dB SQNR. Separately, these Q4_0 bytes are identical to gguf-py's, and gguf-py's <code>GGUFReader</code> opens the generated file and reads the same tensor.</div>

### Why the extreme value lands on code 0

With $d = \text{max}/{-8}$, the extreme value maps to $\text{max}/d + 8.5 = -8 + 8.5 = 0.5$, which truncates to 0, and dequantizes to $(0 - 8)\,d = \text{max}$ — exact up to the FP16 rounding of $d$. Every other value lies within $[-8d, 8d]$ in magnitude terms and rounds to one of the 16 codes. Choosing the sign of $d$ by the extreme's sign means the asymmetric code range $-8 \ldots 7$ always has its longer side where the extreme is, so no level is wasted.

<div class="rung" data-r="4" data-t="Making, inspecting and reading GGUF files"></div>

## The tools

```bash
# no-run — convert a Hugging Face checkpoint, quantize it, inspect it
python convert_hf_to_gguf.py ./Llama-3.1-8B-Instruct --outtype f16 --outfile llama-f16.gguf
./llama-quantize llama-f16.gguf llama-Q8_0.gguf Q8_0
gguf-dump llama-Q8_0.gguf | head -60          # from `pip install gguf`: metadata and tensor table
```

```python
# no-run — read any GGUF file in Python with gguf-py
from gguf import GGUFReader, quants
r = GGUFReader("llama-Q8_0.gguf")
print(r.fields["general.architecture"].contents(), len(r.tensors))
t = next(t for t in r.tensors if t.name == "blk.0.attn_q.weight")
w = quants.dequantize(t.data, t.tensor_type)          # back to float32, innermost dimension last
```

## When to use the legacy types today

- **Q8_0** is the near-lossless reference: use it to check whether a problem is quantization at all.
- **Q4_0** remains useful on ARM CPUs, where llama.cpp repacks Q4_0 weights at load time into interleaved layouts for fast SIMD and matrix-instruction kernels; elsewhere **Q4_K_M** is better at a similar size ([Chapter 36](./36_gguf_part2.md)).
- **Q4_1, Q5_0, Q5_1** are superseded by the K-quants and kept for compatibility.

<div class="callout pitfall"><span class="ct">GGUF pitfalls</span><ul><li><b>Shape order.</b> GGUF lists dimensions innermost first; reading <code>ne</code> as a PyTorch shape transposes every matrix.</li><li><b>Assuming one type per file.</b> <code>general.file_type</code> names the mix; individual tensors (embeddings, output, norms) often use other types.</li><li><b>Re-quantizing a quantized GGUF.</b> Quantize from F16/BF16/F32, never from another quantized type — errors compound (<code>llama-quantize</code> warns and needs <code>--allow-requantize</code>).</li><li><b>Outdated tokenizer metadata.</b> A file converted with an old script can carry a stale chat template; check <code>tokenizer.chat_template</code>.</li></ul></div>

<div class="rung" data-r="5" data-t="Where the format is going"></div>

## GGUF as a living format

The ggml type enum keeps growing: K-quants, I-quants and ternary types ([Chapter 36](./36_gguf_part2.md)), **MXFP4** (added for gpt-oss's MXFP4 experts), **NVFP4**, and newer additions such as an FP8 E4M3 type. Old experiments are retired too — the Q4_0_4_4/4_8/8_8 repacked types were removed in favour of repacking at load time. GGUF's design choices — one self-describing file, per-tensor types, block-local scales, memory mapping — have made it the de-facto interchange format for local inference across llama.cpp, Ollama, LM Studio and others.

<div class="callout frontier"><span class="ct">Open question</span>Block-local scales were chosen for CPU SIMD; GPU kernels prefer separate scale tensors and wider groups. As llama.cpp's GPU backends grow and hardware block-scaled formats (MXFP4, NVFP4) arrive, whether GGUF's block layout converges with the GPU world's layouts — or keeps both — is still being worked out in the code.</div>

<div class="rung-end"></div>

## Key Takeaways

- A GGUF file is header → typed metadata → tensor infos → padding → aligned tensor data; it carries architecture, hyperparameters, tokenizer and weights.
- Dimensions are innermost first; tensor offsets are relative to the data section and aligned (32 bytes by default).
- llama.cpp quantizes in blocks with the scale stored next to its values because its kernels stream weights and compute integer dot products against block-quantized activations.
- Legacy types: Q4_0 (18 B / 32 w, y = d(q − 8)), Q4_1 (20 B, y = dq + m), Q5_0/Q5_1 (fifth bits in a 32-bit mask), Q8_0 (34 B) — 4.5 to 8.5 bits per weight.
- Q4_0 maps the block's largest-magnitude value exactly to code 0 by choosing d = max/−8.

## Check yourself

<details class="check"><summary>A PyTorch weight has shape [4096, 11008]. What is its <code>ne</code> in GGUF, and how many Q4_0 blocks does it occupy?</summary><p>ne = [11008, 4096]. Each row of 11008 weights is 344 blocks of 32, so 344 × 4096 = 1,409,024 blocks, 18 bytes each.</p></details>

<details class="check"><summary>Where in a Q4_0 block is element 21 stored?</summary><p>In the high nibble of qs[5] (byte 7 of the block, after the 2-byte d), since elements 16–31 occupy the high nibbles of bytes 0–15 of qs.</p></details>

<details class="check"><summary>Why does llama.cpp put the scale inside each block instead of in a separate tensor?</summary><p>Its kernels stream each weight row sequentially and compute integer dot products block by block against block-quantized activations; keeping the scale adjacent to its codes keeps everything for one block in one cache line and one register load sequence.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| GGUF specification | ggml-org | [github.com/ggml-org/ggml/blob/master/docs/gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | Header, value types, alignment, naming conventions |
| `ggml-common.h` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) | Block structs |
| `ggml-quants.c` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) | Reference quantize and dequantize routines |
| `ggml.h` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) | The ggml type enum |
| gguf-py | ggml-org | [pypi.org/project/gguf](https://pypi.org/project/gguf/) | `GGUFReader`, NumPy quantize/dequantize used for cross-checking |
| llama.cpp | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | `convert_hf_to_gguf.py`, `llama-quantize` |
