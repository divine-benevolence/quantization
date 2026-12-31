---
title: "Chapter 37 — Every Other Format"
description: "How quantized models are stored outside GGUF: safetensors and the compressed-tensors schema used by vLLM and llm-compressor; GPTQ's packed INT4 layout, qzeros, g_idx and quantize_config.json; AWQ's interleaved packing; EXL2/EXL3; ONNX QDQ and MatMulNBits; TFLite flatbuffers' per-axis parameters; TensorRT engines and calibration caches; MLX; Core ML; Qualcomm DLC — and one master table showing that granularity is a format-level decision made by kernels. With a from-scratch safetensors writer, GPTQ/AWQ packers and the loader bugs they cause."
related:
  - { id: mo-tools, why: "The toolchains that produce these formats." }
  - { id: mo-stack, why: "Where formats sit in the deployment stack." }
  - { id: langmod-serve, why: "Serving engines and the formats they load." }
---

[← Back to Table of Contents](./README.md)

# Chapter 37 — Every Other Format

> *"Every format is a promise to some kernel about where the bits and the scales are. Break the promise and the model still loads — it just computes nonsense."*

<div class="rung" data-r="0" data-t="Same message, different envelopes"></div>

## Different envelopes

You can send the same letter in many envelopes: a postcard, a parcel, a sealed tube. The words are the same, but each post office only knows how to open certain envelopes. Send a tube to an office that only handles postcards and it either gets returned — or someone cuts it open the wrong way and reads the letter in the wrong order.

Quantized models are the same. The numbers inside — 4-bit codes and their scales — are much the same everywhere. But each tool packs them differently: which 8 numbers share one 32-bit word, where the scales go, whether the zero-points are stored "minus one". Each engine that runs models knows how to open certain formats. If an engine reads a file with the wrong unpacking rule, the model still loads without any error message, and then talks nonsense.

<div class="rung" data-r="1" data-t="The landscape in one view"></div>

## Formats by who runs them

<div class="cards">
<div class="card c1"><span class="k">GPU serving</span><h4>safetensors + compressed-tensors, GPTQ, AWQ</h4><p>vLLM, SGLang, TensorRT-LLM, transformers. Separate scale tensors, groups along the input dimension.</p></div>
<div class="card c4"><span class="k">local</span><h4>GGUF, EXL2/EXL3, MLX</h4><p>llama.cpp, ExLlama, Apple silicon. Block-local scales, mixed bits per tensor.</p></div>
<div class="card c2"><span class="k">edge &amp; graph</span><h4>ONNX QDQ, TFLite, Core ML, QNN DLC</h4><p>Graph formats with quantization parameters attached to tensors; compiled by a runtime for its hardware.</p></div>
<div class="card c5"><span class="k">compiled</span><h4>TensorRT engines</h4><p>Not a model format but a compiled plan for one GPU and one TensorRT version.</p></div>
</div>

<div class="lab" data-lab="packing"><noscript>Interactive: packing eight 4-bit codes into an int32 in GPTQ's sequential and AWQ's interleaved nibble orders.</noscript></div>

<div class="rung" data-r="2" data-t="Each format on disk"></div>

## safetensors and compressed-tensors

**safetensors** is the container: an 8-byte little-endian header length, a JSON header mapping each tensor name to `{"dtype", "shape", "data_offsets"}` (plus an optional `__metadata__` string map), then the raw bytes. It cannot execute code (unlike pickle), and it memory-maps. It has no notion of quantization — quantized checkpoints are conventions about **tensor names and dtypes** inside it, plus a `quantization_config` in `config.json`.

**compressed-tensors** is the convention used by llm-compressor and read by vLLM. `config.json` carries:

```json
{"quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
  "config_groups": {"group_0": {"targets": ["Linear"],
     "weights": {"num_bits": 4, "type": "int", "symmetric": true, "strategy": "group", "group_size": 128},
     "input_activations": null}},
  "ignore": ["lm_head"], "kv_cache_scheme": null}}
```

and each quantized linear layer stores tensors named after the weight: `weight_packed` (INT4 codes packed into int32), `weight_scale`, `weight_zero_point` (if asymmetric), `weight_shape`, and `weight_g_idx` with activation ordering. FP8 checkpoints (`format: float-quantized`) store `weight` as `float8_e4m3fn` with `weight_scale` (and `input_scale` for static activations); NVFP4 checkpoints store packed FP4 codes with FP8 block scales and a global scale. The `strategy` field names the granularity — `tensor`, `channel`, `group`, `block`, `token` — which is how one schema covers W4A16, W8A8, FP8 and FP4.

## GPTQ on disk

The classic GPTQ checkpoint (AutoGPTQ, GPTQModel, `quant_method: "gptq"`) stores per linear layer:

| Tensor | Shape | Contents |
|---|---|---|
| `qweight` | int32 `[K/8, N]` | eight 4-bit codes of **consecutive input rows** per word; row $8r+i$ in bits $4i \ldots 4i+3$ |
| `qzeros` | int32 `[K/g, N/8]` | per-group zero-points, eight **output columns** per word; classic ("v1") checkpoints store **zero − 1** |
| `scales` | fp16 `[K/g, N]` | per-group, per-output-column scales |
| `g_idx` | int32 `[K]` | the group of each input row — non-trivial when act-order permuted the groups |

`quantize_config.json` (and `config.json`'s `quantization_config`) records `bits`, `group_size`, `desc_act`, `sym`, `damp_percent`, `static_groups`, `true_sequential` and a checkpoint-format tag. Dequantization is

$$W_{kn} = \text{scales}_{g(k),\,n}\,\big(q_{kn} - z_{g(k),\,n}\big), \qquad g(k) = \texttt{g\_idx}[k].$$

The "zero − 1" convention was a historical quirk: a zero-point of 0 underflows to 15 in its nibble. GPTQModel's newer format stores the true zero-point; loaders must know which they are reading.

## AWQ on disk

AWQ checkpoints (`quant_method: "awq"`, `version: "gemm"` or `"gemv"`) pack along the **output** dimension instead: `qweight` is int32 `[K, N/8]`, `qzeros` int32 `[K/g, N/8]`, `scales` fp16 `[K/g, N]`. Within each word, the eight columns are stored in the **interleaved order 0, 2, 4, 6, 1, 3, 5, 7** — so column $j$ sits at nibble position $[0, 4, 1, 5, 2, 6, 3, 7]_j$. The reason is the kernel: a fast INT4→FP16 conversion turns a word into pairs of half-precision values with a few bitwise operations (`lop3` on NVIDIA GPUs), and the interleaving puts each pair's elements where that trick produces them in order. Same bits as GPTQ; a different promise to a different kernel.

## EXL2 and EXL3

**EXL2** (ExLlamaV2) quantizes each layer with a GPTQ-style procedure at a **mix of bit-widths** chosen to hit a target average (e.g. 4.65 bpw): a measurement pass estimates each layer's error at several settings, and an optimizer assigns bits where they matter. Weights are stored in safetensors with ExLlama-specific tensors (codes, scales, group maps and row permutations). **EXL3** (ExLlamaV3) replaces the scalar grid with trellis-coded quantization in the style of QTIP ([Chapter 30](./30_extreme_low_bit.md)), reaching good quality at 2–4 bits. Both are read by the ExLlama runtimes (and frontends built on them).

## ONNX QDQ on disk

ONNX represents quantization in the graph ([Chapter 5](./05_graph_representation.md)): `QuantizeLinear` / `DequantizeLinear` nodes whose **scale** and **zero_point** are initializer tensors. A scalar scale is per-tensor; a 1-D scale with the `axis` attribute is per-axis (per-channel); since opset 21, a `block_size` attribute gives **blocked** quantization, and INT4/UINT4 tensor types exist. ONNX Runtime also defines the contrib operator **`MatMulNBits`** for weight-only 4-bit (block-wise scales, optional zero-points and `g_idx`), which is how onnxruntime-genai runs 4-bit LLMs.

## TFLite flatbuffers

Every TFLite tensor can carry `QuantizationParameters`: arrays `scale[]` and `zero_point[]`, `min`/`max`, and **`quantized_dimension`**, the axis along which the arrays apply. A single entry means per-tensor; one entry per channel along `quantized_dimension` (0 for conv and fully connected weights, 3 for depthwise) means per-axis. Tensor types include int8, uint8, int16 and int4. The flatbuffer is the deployable model; LiteRT, Edge TPU and Ethos-U toolchains read it directly ([Chapter 18](./18_cnn_ptq_practice.md)).

## TensorRT engines and calibration caches

A TensorRT **engine** (plan) is compiled for one GPU architecture and one TensorRT version; it is not portable and not a model format. Quantization reaches it either through **explicit Q/DQ** in the ONNX graph (the modern path, via ModelOpt) or, in the deprecated implicit mode, through a **calibration cache**: a text file whose first line names the calibrator (e.g. `TRT-…-EntropyCalibration2`) followed by one `tensor_name: <hex-encoded float32 scale>` line per tensor. The cache lets an engine be rebuilt without re-running calibration.

## MLX

Apple's MLX quantizes linear and embedding layers **affinely per group** (64 weights by default): each group stores a scale and a **bias** (not a zero-point), $w = s\,q + b$, with codes packed into uint32 words. A quantized layer's safetensors entries are `weight` (packed), `scales` and `biases`; `config.json` records `group_size` and `bits`. `mlx_lm.convert -q` produces them; recent MLX releases add microscaling modes alongside the affine one.

## Core ML

Core ML packages (`.mlpackage`) store compressed weights produced by `coremltools.optimize`: **linear quantization** (int8 or int4, per-tensor, per-channel or — on iOS 18 / macOS 15 and later — per-block), **palettization** (a lookup table of 2^n values per tensor or per channel group, i.e. k-means codebooks — [Chapter 16](./16_nonuniform_and_codebook.md)) and pruning, which can be combined. The runtime decompresses on the fly for the Neural Engine, GPU or CPU.

## Qualcomm QNN DLC

Qualcomm's converters (QNN / QAIRT, the successor of SNPE) produce a **DLC** container with the graph and its quantization **encodings**: scale and offset per tensor or per channel, at 4, 8 or 16 bits. AIMET exports encodings as JSON that the converter consumes, so calibration and AdaRound/CLE results flow into the DLC; recent toolchains add block-wise INT4 weight encodings for LLMs on the Hexagon NPU.

## The master table

| Format | Scale granularity | Zero-point | Where the quantization metadata lives | Executed by | Choose this when |
|---|---|---|---|---|---|
| **GGUF** | blocks of 32 / superblocks of 256 (two-level) | min per (sub)block in some types | inside each block, next to the codes | llama.cpp and its ecosystem | Local CPU/GPU, one-file distribution |
| **compressed-tensors** | tensor, channel, group, block, token | optional | `config.json` + `weight_scale`/`weight_zero_point` tensors | vLLM, SGLang, transformers | GPU serving |
| **GPTQ** | group along K (often 128), per output column | yes (v1: stored −1) | `quantize_config.json` + `scales`/`qzeros`/`g_idx` | vLLM, TGI, transformers, ExLlama, Marlin kernels | W4A16 on GPUs |
| **AWQ** | group along K, per output column | yes | `config.json` + `scales`/`qzeros` | vLLM, transformers, TensorRT-LLM | W4A16 on GPUs |
| **EXL2 / EXL3** | group (EXL2), trellis codes (EXL3); mixed bits per layer | EXL2: per group | ExLlama tensors in safetensors | ExLlamaV2 / V3 | Single-GPU local inference |
| **ONNX QDQ** | tensor, axis, block (opset 21) | yes | Q/DQ node initializers | ONNX Runtime, TensorRT, OpenVINO, NPU EPs | Cross-platform graphs |
| **ONNX MatMulNBits** | block along K | optional | contrib op inputs | ONNX Runtime (GenAI) | 4-bit LLMs via ONNX |
| **TFLite** | tensor or per axis (`quantized_dimension`) | yes | per-tensor `QuantizationParameters` | LiteRT, Edge TPU, Ethos-U | Mobile and microcontrollers |
| **TensorRT engine** | per tensor / per channel (+ FP8, FP4 block) | symmetric | compiled into the plan (or a calibration cache) | TensorRT only | NVIDIA deployment |
| **MLX** | group of 64 (affine) | bias instead of zero | `config.json` + `scales`/`biases` | MLX on Apple silicon | Macs |
| **Core ML** | tensor, channel, block; LUT palettes | yes (linear) | inside the `.mlpackage` weights | Core ML (ANE/GPU/CPU) | Apple devices |
| **QNN DLC** | tensor, channel, block | offset | encodings inside the DLC | Qualcomm runtimes | Snapdragon NPUs |

The table makes one point unavoidable: **"channel-wise vs block-wise" is not an algorithmic preference — it is a format decision, and formats follow kernels.** CPU SIMD kernels wanted scales inside the stream (GGUF blocks); GPU mixed-input GEMMs wanted a separate scale tile per group (GPTQ/AWQ); NPUs wanted per-channel scales folded into fixed-point requantization (TFLite, DLC); block-scaled tensor cores now want hardware block formats (MXFP4/NVFP4 in compressed-tensors and GGUF alike).

<div class="rung" data-r="3" data-t="Packing, unpacking, and the bugs in between"></div>

## The experiment

The code quantizes one layer to INT4 with groups of 64 and act-order, packs it as a GPTQ checkpoint (`qweight`, `qzeros` stored minus one, `scales`, `g_idx`) and as an AWQ `qweight`, writes the GPTQ tensors into a safetensors file from scratch and loads them back, unpacks both layouts, and then makes the two classic loader mistakes on purpose.

<details class="code-fold" markdown="1">
<summary>safetensors, GPTQ and AWQ layouts from scratch (61 lines)</summary>

```python
import json, struct, numpy as np
rng = np.random.default_rng(0)
K, N, G = 256, 64, 64                                           # in_features, out_features, group size

# Quantize one linear layer (W is [K, N] here: input rows, output columns) to INT4, asymmetric, groups of G,
# with act-order: input rows are processed in a permuted order, so group membership follows g_idx
W = rng.standard_normal((K, N)).astype(np.float32) * 0.02
perm = np.argsort(-np.abs(W).mean(1))                           # stand-in for descending Hessian diagonal
g_idx = np.empty(K, np.int32); g_idx[perm] = np.arange(K) // G  # group of each ORIGINAL input row
scales = np.zeros((K // G, N), np.float16); zeros = np.zeros((K // G, N), np.int32); Q = np.zeros((K, N), np.int32)
for g in range(K // G):
    rows = np.where(g_idx == g)[0]; lo, hi = W[rows].min(0), W[rows].max(0)
    s = (hi - lo) / 15; z = np.round(-lo / s); scales[g] = s; zeros[g] = z
    Q[rows] = np.clip(np.round(W[rows] / s) + z, 0, 15)

# GPTQ layout: qweight [K/8, N] packs 8 consecutive INPUT rows per int32 (element 8r+i at bits 4i);
# qzeros [K/G, N/8] packs 8 output columns; the classic "v1" checkpoints store zero - 1
def pack_rows(q): return sum(((q[i::8] & 15).astype(np.uint32) << (4 * i)) for i in range(8)).view(np.int32)
def pack_cols(q, order=range(8)): return sum(((q[:, j::8] & 15).astype(np.uint32) << (4 * i)) for i, j in enumerate(order)).view(np.int32)
gptq = {"qweight": pack_rows(Q), "qzeros": pack_cols(zeros - 1), "scales": scales, "g_idx": g_idx}
# AWQ layout: qweight [K, N/8] packs 8 OUTPUT columns per int32 in the interleaved order 0,2,4,6,1,3,5,7
AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]
awq_qweight = pack_cols(Q, AWQ_ORDER)
print({k: (v.dtype.name, list(v.shape)) for k, v in gptq.items()}, "| AWQ qweight", awq_qweight.dtype.name, list(awq_qweight.shape))

# safetensors from scratch: 8-byte little-endian header length, a JSON header, then raw little-endian tensor bytes
def save_safetensors(tensors, meta):
    dt = {"int32": "I32", "float16": "F16", "float32": "F32", "uint8": "U8"}; header, blob = {"__metadata__": meta}, b""
    for name, a in tensors.items():
        b = np.ascontiguousarray(a).tobytes(); header[name] = {"dtype": dt[a.dtype.name], "shape": list(a.shape), "data_offsets": [len(blob), len(blob) + len(b)]}; blob += b
    h = json.dumps(header, separators=(",", ":")).encode(); h += b" " * ((-len(h)) % 8)    # pad the header to 8 bytes
    return struct.pack("<Q", len(h)) + h + blob
def load_safetensors(buf):
    n, = struct.unpack_from("<Q", buf); header = json.loads(buf[8:8 + n]); base = 8 + n
    np_dt = {"I32": np.int32, "F16": np.float16, "F32": np.float32, "U8": np.uint8}
    return {k: np.frombuffer(buf[base + v["data_offsets"][0]:base + v["data_offsets"][1]], np_dt[v["dtype"]]).reshape(v["shape"])
            for k, v in header.items() if k != "__metadata__"}, header["__metadata__"]
blob = save_safetensors({f"model.layers.0.mlp.down_proj.{k}": v for k, v in gptq.items()}, {"format": "pt"})
loaded, meta = load_safetensors(blob)
print(f"safetensors file: {len(blob)} bytes, header {struct.unpack_from('<Q', blob)[0]} bytes, metadata {meta}")

# Loaders must know the layout: unpack each and dequantize W[k, n] = scale[g_idx[k], n] * (q[k, n] - zero[g_idx[k], n])
L = {k.split(".")[-1]: v for k, v in loaded.items()}
q_g = np.stack([(L["qweight"].view(np.uint32) >> (4 * i)) & 15 for i in range(8)], 1).reshape(K, N).astype(np.int32)
z_g = np.stack([(L["qzeros"].view(np.uint32) >> (4 * i)) & 15 for i in range(8)], 2).reshape(K // G, N).astype(np.int32) + 1
W_gptq = L["scales"].astype(np.float32)[L["g_idx"]] * (q_g - z_g[L["g_idx"]])
pos = np.argsort(AWQ_ORDER)                                      # where column j sits inside its int32: [0, 4, 1, 5, 2, 6, 3, 7]
q_a = np.stack([(awq_qweight.view(np.uint32) >> (4 * pos[j])) & 15 for j in range(8)], 2).reshape(K, N)
print(f"GPTQ unpack == codes: {np.array_equal(q_g, Q)} | AWQ unpack == codes: {np.array_equal(q_a, Q)} | "
      f"dequantized SQNR {10 * np.log10(np.mean(W ** 2) / np.mean((W - W_gptq) ** 2)):.2f} dB")
wrong = np.stack([(awq_qweight.view(np.uint32) >> (4 * j)) & 15 for j in range(8)], 2).reshape(K, N)   # AWQ bits read as GPTQ order
print(f"reading AWQ words with the sequential nibble order: {np.mean(wrong != Q):.0%} of codes wrong")
no_gidx = scales.astype(np.float32)[np.arange(K) // G] * (q_g - z_g[np.arange(K) // G])
print(f"ignoring g_idx (assuming contiguous groups) on an act-order checkpoint: SQNR {10 * np.log10(np.mean(W ** 2) / np.mean((W - no_gidx) ** 2)):.2f} dB")

# The compressed-tensors config that would describe the same layer to vLLM
cfg = {"quant_method": "compressed-tensors", "format": "pack-quantized",
       "config_groups": {"group_0": {"targets": ["Linear"], "weights": {"num_bits": 4, "type": "int", "symmetric": False,
                                                                       "strategy": "group", "group_size": G, "actorder": "group"},
                                     "input_activations": None}}, "ignore": ["lm_head"]}
print("compressed-tensors quantization_config:", json.dumps(cfg)[:150] + "...")
```

```text
{'qweight': ('int32', [32, 64]), 'qzeros': ('int32', [4, 8]), 'scales': ('float16', [4, 64]), 'g_idx': ('int32', [256])} | AWQ qweight int32 [256, 8]
safetensors file: 10280 bytes, header 416 bytes, metadata {'format': 'pt'}
GPTQ unpack == codes: True | AWQ unpack == codes: True | dequantized SQNR 20.90 dB
reading AWQ words with the sequential nibble order: 69% of codes wrong
ignoring g_idx (assuming contiguous groups) on an act-order checkpoint: SQNR 6.81 dB
compressed-tensors quantization_config: {"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {"group_0": {"targets": ["Linear"], "weights": {"num_bits": 4, "ty...
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>GPTQ packing gives <code>qweight</code> [32, 64], <code>qzeros</code> [4, 8], <code>scales</code> [4, 64] and <code>g_idx</code> [256]; AWQ gives <code>qweight</code> [256, 8]. The safetensors file round-trips, and both layouts unpack to the original codes; dequantizing through <code>g_idx</code> gives 20.9 dB. Reading AWQ words with GPTQ's sequential nibble order corrupts 69% of the codes; ignoring <code>g_idx</code> on an act-order checkpoint drops the layer to 6.8 dB. Neither mistake raises an error.</div>

### Why each mistake fails silently

Both checkpoints contain only integers and scales of plausible magnitude. A loader that reads the wrong nibble order produces valid 4-bit codes — just assigned to the wrong columns (75% of positions move: only nibbles 0 and 7 coincide in the two orders). A loader that ignores `g_idx` applies each group's scale to contiguous rows, while act-order formed groups from scattered rows; most rows get a scale computed for other weights. In both cases every value is in range, so nothing crashes; the model's output is simply wrong. This is why format detection lives in metadata (`quant_method`, `version`, checkpoint-format tags) and why "it loaded" is never evidence that a quantized model is correct ([Chapter 47](./47_debugging_playbook.md)).

<div class="rung" data-r="4" data-t="Producing and checking each format"></div>

## Producing the common ones

```bash
# no-run — one model, several formats
python -m llmcompressor ...                         # compressed-tensors (W4A16, W8A8, FP8, NVFP4): see Chapters 24–29
mlx_lm.convert --hf-path meta-llama/Llama-3.1-8B-Instruct -q --q-bits 4 --q-group-size 64      # MLX
python convert_hf_to_gguf.py ./model --outtype f16 && ./llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M  # GGUF
```

```python
# no-run — Core ML: 4-bit per-block weights
import coremltools.optimize as cto
cfg = cto.coreml.OptimizationConfig(global_config=cto.coreml.OpLinearQuantizerConfig(
          mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=32))
mlmodel_4bit = cto.coreml.linear_quantize_weights(mlmodel, config=cfg)
```

## Checking a converted model

1. **Read the metadata first**: `quant_method`, `format`/`version`, bits, group size, act-order flags.
2. **Dequantize one layer** with the loader you will deploy and compare it with the original float weights (weight SQNR per layer).
3. **Run the same prompts** through the original and the converted model and compare logits (KL-divergence, top-1 agreement, [Chapter 48](./48_evaluating_quantized_models.md)).
4. **Check the kernel actually used** (vLLM logs the quantization method and kernel; llama.cpp prints tensor types).

<div class="callout pitfall"><span class="ct">Format pitfalls</span><ul><li><b>Wrong nibble order.</b> GPTQ (sequential, packed along K) and AWQ (interleaved, packed along N) look alike and are not interchangeable.</li><li><b>Ignoring <code>g_idx</code>.</b> Act-order checkpoints need it, or static groups.</li><li><b>Zero − 1.</b> Classic GPTQ checkpoints store zero-points minus one; newer formats don't.</li><li><b>Portable-looking engines.</b> TensorRT engines are tied to one GPU architecture and TensorRT version.</li><li><b>"Bits" in a name.</b> EXL2's 4.65 bpw, GGUF's Q4_K_M ≈ 4.9 bpw and GPTQ's 4-bit g128 ≈ 4.25 bpw are all "4-bit".</li></ul></div>

<div class="rung" data-r="5" data-t="Toward fewer formats"></div>

## Convergence, slowly

Formats are converging around a few ideas: **safetensors** as the container, a **declarative quantization schema** (compressed-tensors' `strategy` field, ONNX's `axis`/`block_size`), and **hardware block formats** (MXFP4, NVFP4) that every stack now has to represent identically because the tensor cores define them. GGUF stays distinct for local inference, and edge formats stay tied to their compilers.

<div class="callout frontier"><span class="ct">Open question</span>Will a single on-disk representation of "INT4/FP4 weights with group or block scales" emerge that every runtime reads, or will kernels keep demanding their own layouts — with conversion at load time (as vLLM already does from GPTQ/AWQ to Marlin)? Load-time repacking is winning in practice; whether it stays cheap enough as models grow is the open part.</div>

<div class="rung-end"></div>

## Key Takeaways

- safetensors is a container; quantization lives in tensor naming conventions plus a `quantization_config`.
- compressed-tensors declares granularity (`strategy`: tensor/channel/group/block/token), bits, symmetry and act-order, and stores `weight_packed`/`weight_scale`/`weight_zero_point`/`weight_g_idx`.
- GPTQ packs 8 input rows per int32 with separate `qzeros` (classically zero − 1), `scales` and `g_idx`; AWQ packs 8 output columns per int32 in the interleaved order 0,2,4,6,1,3,5,7 for a fast INT4→FP16 trick.
- ONNX (Q/DQ, axis, block_size, MatMulNBits), TFLite (`quantized_dimension`), TensorRT (engines, calibration caches), MLX (affine scale + bias), Core ML (linear, palettized) and QNN DLC (encodings) each encode granularity their own way.
- Granularity is a format decision driven by kernels; wrong layouts fail silently.

## Check yourself

<details class="check"><summary>A GPTQ layer has K = 4096, N = 11008, group size 128. Give the shapes of qweight, qzeros, scales and g_idx.</summary><p>qweight [512, 11008] int32; qzeros [32, 1376] int32; scales [32, 11008] fp16; g_idx [4096] int32.</p></details>

<details class="check"><summary>In an AWQ word, at which nibble position is column 3 of its group of 8 stored?</summary><p>The order is 0,2,4,6,1,3,5,7, so column 3 is at position 5.</p></details>

<details class="check"><summary>Why can loading a GPTQ checkpoint as AWQ produce garbage without any error?</summary><p>Both are int32 words of valid 4-bit codes with plausible scales; reading with the wrong packing axis and nibble order assigns codes to the wrong weights, which no shape or range check detects.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| safetensors | Hugging Face | [github.com/huggingface/safetensors](https://github.com/huggingface/safetensors) | File layout |
| compressed-tensors | Neural Magic / vLLM project | [github.com/neuralmagic/compressed-tensors](https://github.com/neuralmagic/compressed-tensors) | Quantization schema and tensor naming |
| GPTQModel | ModelCloud | [github.com/ModelCloud/GPTQModel](https://github.com/ModelCloud/GPTQModel) | GPTQ checkpoint layout and formats |
| AutoAWQ | casper-hansen | [github.com/casper-hansen/AutoAWQ](https://github.com/casper-hansen/AutoAWQ) | AWQ packing order |
| ExLlamaV2 / ExLlamaV3 | turboderp | [github.com/turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | EXL2 and EXL3 |
| ONNX operators: QuantizeLinear, DequantizeLinear | ONNX | [onnx.ai/onnx/operators](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) | axis and block_size |
| ONNX Runtime contrib ops: MatMulNBits | Microsoft | [github.com/microsoft/onnxruntime](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md) | 4-bit weight-only operator |
| LiteRT (TFLite) schema | Google | [github.com/google-ai-edge/LiteRT](https://github.com/google-ai-edge/LiteRT) | QuantizationParameters, quantized_dimension |
| MLX | Apple | [ml-explore.github.io/mlx](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html) | Affine group quantization |
| coremltools optimization | Apple | [apple.github.io/coremltools](https://apple.github.io/coremltools/docs-guides/source/opt-overview.html) | Linear quantization, palettization |
