---
title: "Chapter 46 — Hands-On: GGUF From Conversion to Benchmark"
description: "The llama.cpp pipeline end to end — convert_hf_to_gguf.py, llama-imatrix, llama-quantize across a ladder of types, llama-perplexity with KL divergence, llama-bench — and the file-size/quality curve with and without an importance matrix, then one block read back out of the file with Chapter 35's NumPy dequantizer. And, runnable anywhere, the same pipeline on Chapter 45's language model: an F16 GGUF written from scratch, an imatrix computed as llama-imatrix does, Q8_0, Q4_0 and Q4_K files evaluated straight from their bytes (and verified against gguf-py), where Q4_K without an imatrix loses to Q4_0 at the same size and wins with one."
related:
  - { id: mo-formats, why: "Number formats, including the block formats GGUF stores." }
  - { id: mo-llm, why: "Weight-only LLM quantization, which GGUF's K- and I-quants implement." }
  - { id: inference, why: "Running quantized models locally." }
---

[← Back to Table of Contents](./README.md)

# Chapter 46 — Hands-On: GGUF From Conversion to Benchmark

> *"Same size, same bits per weight — and the one with the importance matrix wins by a mile."*

<div class="rung" data-r="0" data-t="Packing a suitcase with a list"></div>

## Packing with a list of what matters

Two people pack the same suitcase, the same size, the same rules. One packs everything with equal care. The other has a list from the trip: "you'll wear the blue jacket every day; the socks hardly matter." She folds the jacket perfectly and stuffs the socks in a corner. Same suitcase — but she arrives with what she needs in good shape.

A GGUF file is the suitcase. The **importance matrix** is the list: it records which inputs of each layer are loud and busy on real text, so the quantizer can spend its precision where the model will feel it. This chapter packs the same model several ways, weighs every suitcase, and checks what arrived.

<div class="rung" data-r="1" data-t="The pipeline"></div>

## Five tools, one model

<div class="flow">
<div class="fn c1"><span class="k">1 · convert</span><b>convert_hf_to_gguf.py</b>Hugging Face checkpoint → BF16/F16 GGUF with tokenizer and metadata.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">2 · imatrix</span><b>llama-imatrix</b>Mean squared activation per input column of every matrix, on calibration text.</div>
<div class="fa">→</div>
<div class="fn c3"><span class="k">3 · quantize</span><b>llama-quantize</b>One file per type: Q8_0 … Q4_K_M … IQ2_XS; I-quants require the imatrix.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">4 · evaluate</span><b>llama-perplexity</b>Perplexity, and KL divergence and top-token agreement against stored base logits.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">5 · benchmark</span><b>llama-bench</b>Prompt processing and generation speed on your hardware.</div>
</div>

<div class="lab" data-lab="ggufmix"><noscript>Interactive: per-tensor type maps reproduced from llama-quant.cpp, with average bits.</noscript></div>

<div class="rung" data-r="2" data-t="Track A: llama.cpp, step by step"></div>

## Convert, calibrate, quantize

<details class="code-fold" markdown="1">
<summary>Conversion, importance matrix and a ladder of types</summary>

```bash
# no-run — from a llama.cpp checkout and build; any small open model (Qwen3-1.7B shown)
python convert_hf_to_gguf.py ./Qwen3-1.7B --outtype bf16 --outfile qwen3-1.7b-bf16.gguf
./llama-imatrix -m qwen3-1.7b-bf16.gguf -f calibration.txt -o imatrix.gguf -c 512 --chunks 200 -ngl 99
for t in Q8_0 Q6_K Q5_K_M Q4_K_M Q4_0 IQ4_XS Q3_K_M IQ3_XXS Q2_K IQ2_XS; do
  ./llama-quantize --imatrix imatrix.gguf qwen3-1.7b-bf16.gguf qwen3-1.7b-$t.gguf $t        # with the imatrix
done
for t in Q6_K Q4_K_M Q4_0 Q3_K_M Q2_K; do
  ./llama-quantize qwen3-1.7b-bf16.gguf qwen3-1.7b-$t-noimat.gguf $t                         # without (I-quants refuse)
done
```

</details>

Use calibration text unlike the evaluation text (a mix of prose, code and chat transcripts is common); `--chunks` × `-c` sets how many tokens the importance matrix sees.

## Evaluate against the BF16 model

`llama-perplexity` can store the base model's full logits once (`--kl-divergence-base`) and then, for each quantized file, report perplexity, the KL divergence from the base distribution, and how often the top token agrees ("Same top p") — the metrics of [Chapter 48](./48_evaluating_quantized_models.md).

<details class="code-fold" markdown="1">
<summary>Perplexity, KL divergence, speed — and a table</summary>

```bash
# no-run
./llama-perplexity -m qwen3-1.7b-bf16.gguf -f wiki.test.raw -c 512 -ngl 99 --kl-divergence-base base.kld
for f in qwen3-1.7b-*.gguf; do
  ./llama-perplexity -m $f --kl-divergence-base base.kld --kl-divergence -ngl 99 > ${f%.gguf}.ppl.log 2>&1
  ./llama-bench -m $f -p 512 -n 128 -ngl 99 -o md >> bench.md
done
```

```python
# no-run — collect the logs into the size/quality table
import glob, os, re
rows = []
for log in sorted(glob.glob("qwen3-1.7b-*.ppl.log")):
    s = open(log).read(); g = lambda pat: float(re.search(pat, s).group(1)) if re.search(pat, s) else float("nan")
    f = log.replace(".ppl.log", ".gguf")
    rows.append((os.path.basename(f), os.path.getsize(f) / 2 ** 30, g(r"Mean PPL\(Q\)\s*:\s*([\d.]+)"), g(r"Mean\s+KLD:\s+([\d.]+)"), g(r"Same top p:\s+([\d.]+)")))
for r in sorted(rows, key=lambda r: -r[1]): print("%-34s %6.2f GiB  PPL %8.4f  KLD %.5f  same top %6.2f%%" % r)
```

</details>

## Read one block back out of the file

The last step closes the loop with [Chapter 35](./35_gguf_part1.md): open the file with gguf-py, take the first block of a Q4_0 tensor as raw bytes, decode it with the chapter's twenty-line NumPy dequantizer, and check it against gguf-py's own decoder.

<details class="code-fold" markdown="1">
<summary>One Q4_0 block, decoded by hand</summary>

```python
# no-run — pip install gguf; dequantize_q4_0 is the function from Chapter 35
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
r = GGUFReader("qwen3-1.7b-Q4_0.gguf")
t = next(t for t in r.tensors if t.name == "blk.0.ffn_down.weight")
raw = bytes(np.asarray(t.data).reshape(-1)[:18])                         # the first 18-byte block: FP16 d + 16 bytes of nibbles
print(t.tensor_type.name, "ne =", list(t.shape), "first block:", raw.hex(" "))
mine = dequantize_q4_0(raw)
ref = dequantize(t.data, t.tensor_type).reshape(-1)[:32]
print("hand-decoded == gguf-py:", np.array_equal(mine, ref.astype(np.float32)))
```

</details>

<div class="callout practice"><span class="ct">Checkpoints for Track A</span><ul><li><b>Q8_0 and Q6_K</b> should be nearly indistinguishable from BF16 in KL and top-token agreement.</li><li><b>Q4_K_M</b> is the knee of the curve on most models: about a third of BF16's size with a KL an order of magnitude above Q6_K's ([Chapter 36](./36_gguf_part2.md)).</li><li><b>Below four bits</b> KL climbs steeply, and the imatrix becomes the difference between usable and not — the I-quants will not even quantize without one.</li><li><b>File sizes</b> should match the type's bits per weight times the parameter count, plus the higher-precision tensors the type mix keeps (embeddings, output, some attention tensors).</li><li><b>The hand-decoded block</b> must match gguf-py exactly. If it doesn't, check nibble order: element j and j + 16 share byte j.</li></ul></div>

<details class="walk" id="walk-gguf" data-walk="llmq/gguf"><summary>GGUF Q4_K: scales that are quantized themselves</summary></details>

<div class="rung" data-r="3" data-t="Track B: the pipeline on a model you can read"></div>

## Writing and reading the files yourself

The code retrains Chapter 45's character-level language model — with a 16-character context so that every weight row is exactly one 256-element Q4_K super-block — and gives it the same three outlier channels. Then it runs the whole pipeline without llama.cpp:

1. **Convert**: write an F16 GGUF v3 file from scratch — header, metadata, tensor infos with ggml's innermost-first dimensions, 32-byte alignment.
2. **Importance matrix**: the mean squared activation of every input column of every matrix, over 8,192 calibration positions — what `llama-imatrix` accumulates.
3. **Quantize**: Q8_0, Q4_0 and Q4_K files with Chapters 35–36's codecs, and a Q4_K file whose sub-block scale search is weighted by the imatrix.
4. **Evaluate from the bytes**: parse each file, dequantize each tensor out of it, run the model, and report perplexity, KL divergence from the F16 file's model and top-token agreement on held-out text.
5. **Read one block by hand** and check it against the loader.

<details class="code-fold" markdown="1">
<summary>Track B: convert, imatrix, quantize, evaluate, read back (187 lines)</summary>

```python
import struct, numpy as np
rng = np.random.default_rng(0)

# ---- a corpus with real structure: 400 made-up words (Zipfian frequencies), each with its own likely successors
r0 = np.random.default_rng(7); SYL = [c + v for c in "bdfgklmnprstvz" for v in "aeiou"]
WORDS = sorted({"".join(r0.choice(SYL, r0.integers(1, 4))) for _ in range(600)})[:400]
zipf = 1 / np.arange(1, 401); zipf /= zipf.sum()
NEXT = [r0.choice(400, 6, replace=False) for _ in range(400)]          # each word's six favourite successors
def text(n, seed):
    r = np.random.default_rng(seed); w = r.choice(400, p=zipf); out = []
    for _ in range(n):
        out.append(WORDS[w]); w = r.choice(NEXT[w]) if r.random() < 0.7 else r.choice(400, p=zipf)
        if r.random() < 0.12: out.append(".")
    return " ".join(out) + " "
train_txt, test_txt = text(60000, 1), text(4000, 2)
chars = sorted(set(train_txt + test_txt)); V = len(chars); ix = {c: i for i, c in enumerate(chars)}
CTX, E, Hd = 16, 16, 256                                         # every linear layer has 256 inputs: whole Q4_K super-blocks
def windows(t):
    ids = np.array([ix[c] for c in t]); X = np.lib.stride_tricks.sliding_window_view(ids[:-1], CTX); return X, ids[CTX:]
Xtr, ytr = windows(train_txt); Xte, yte = windows(test_txt)

# ---- the model: embedding -> fc1 -> ReLU -> fc2 -> ReLU -> head  (three linear layers, like one MLP-only "LLM" block stack)
p = {"emb": rng.normal(0, 0.5, (V, E)), "W1": rng.normal(0, np.sqrt(2 / (CTX * E)), (CTX * E, Hd)), "b1": np.zeros(Hd),
     "W2": rng.normal(0, np.sqrt(2 / Hd), (Hd, Hd)), "b2": np.zeros(Hd), "W3": rng.normal(0, np.sqrt(1 / Hd), (Hd, V)), "b3": np.zeros(V)}
def forward(X, p, fq=None):                                       # fq(name, x, W) -> (x_hat, W_hat): where quantization happens
    fq = fq or (lambda n, x, W: (x, W)); acts = {}
    x0 = p["emb"][X].reshape(len(X), -1); a, W = fq("fc1", x0, p["W1"]); acts["fc1"] = x0; h1 = np.maximum(a @ W + p["b1"], 0)
    a, W = fq("fc2", h1, p["W2"]); acts["fc2"] = h1; h2 = np.maximum(a @ W + p["b2"], 0)
    a, W = fq("head", h2, p["W3"]); acts["head"] = h2; return a @ W + p["b3"], (x0, h1, h2), acts
opt = {}
for step in range(4000):
    idx = rng.integers(0, len(Xtr), 256); z, (x0, h1, h2), _ = forward(Xtr[idx], p)
    pr = np.exp(z - z.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); g = pr; g[np.arange(256), ytr[idx]] -= 1; g /= 256
    gr = {"W3": h2.T @ g, "b3": g.sum(0)}; g2 = (g @ p["W3"].T) * (h2 > 0)
    gr["W2"] = h1.T @ g2; gr["b2"] = g2.sum(0); g1 = (g2 @ p["W2"].T) * (h1 > 0)
    gr["W1"] = x0.T @ g1; gr["b1"] = g1.sum(0); ge = (g1 @ p["W1"].T).reshape(256, CTX, E)
    gr["emb"] = np.zeros_like(p["emb"]); np.add.at(gr["emb"], Xtr[idx], ge)
    lr = 3e-3 * 0.5 * (1 + np.cos(np.pi * step / 4000))
    for k in p:
        m, v = opt.setdefault(k, (np.zeros_like(p[k]), np.zeros_like(p[k])))
        m[...] = 0.9 * m + 0.1 * gr[k]; v[...] = 0.999 * v + 0.001 * gr[k] ** 2; p[k] -= lr * m / (np.sqrt(v) + 1e-8)

# ---- give it an LLM's activation outliers without changing its function: three hidden channels x30 in, /30 out
OUT = [7, 81, 190]
p["W1"][:, OUT] *= 30; p["b1"][OUT] *= 30; p["W2"][OUT, :] /= 30          # ReLU(30u) = 30 ReLU(u): an exact reparameterization

# ---- the codecs of Chapters 35-36: Q8_0, Q4_0, Q4_K (with optional importance weights)
def quantize_q8_0(x):
    b = x.reshape(-1, 32).astype(np.float32); d = np.abs(b).max(1) / 127; idd = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0)
    q = np.round(b * idd[:, None]).astype(np.int8)
    return b"".join(np.float16(di).tobytes() + qi.tobytes() for di, qi in zip(d, q))
def dequantize_q8_0(buf):
    a = np.frombuffer(buf, np.uint8).reshape(-1, 34); d = a[:, :2].copy().view(np.float16).astype(np.float32)
    return (a[:, 2:].view(np.int8).astype(np.float32) * d).ravel()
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

def quantize_q4_k(x, imp=None): return b"".join(quant_q4_k(x[i:i + 256], None if imp is None else imp[i % len(imp):i % len(imp) + 256]) for i in range(0, len(x), 256))
def dequantize_q4_k(buf): return np.concatenate([dequant_q4_k(buf[i:i + 144]) for i in range(0, len(buf), 144)])

# ---- step 1, "convert": write the trained model as an F16 GGUF (weights stored [out rows] x [in], i.e. ne = [in, out])
TYPES = {"F32": (0, 4, 1), "F16": (1, 2, 1), "Q4_0": (2, 18, 32), "Q8_0": (8, 34, 32), "Q4_K": (12, 144, 256)}   # id, bytes, elements per block
def gstr(s): b = s.encode(); return struct.pack("<Q", len(b)) + b
def write_gguf(tensors, meta):                                    # tensors: name -> (ggml type, bytes, ne)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items(): head += gstr(k) + (struct.pack("<I", 8) + gstr(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    blob, offs = b"", []
    for name, (typ, data, ne) in tensors.items():
        offs.append(len(blob)); blob += data + b"\0" * ((-len(data)) % 32)
    for (name, (typ, data, ne)), off in zip(tensors.items(), offs):
        head += gstr(name) + struct.pack("<I", len(ne)) + struct.pack("<" + "Q" * len(ne), *ne) + struct.pack("<IQ", TYPES[typ][0], off)
    return head + b"\0" * ((-len(head)) % 32) + blob
def read_gguf(buf):
    o = 4; version, n_t, n_kv = struct.unpack_from("<IQQ", buf, o); o += 20; meta = {}
    def string(o): n, = struct.unpack_from("<Q", buf, o); return buf[o + 8:o + 8 + n].decode(), o + 8 + n
    for _ in range(n_kv):
        k, o = string(o); t, = struct.unpack_from("<I", buf, o); o += 4
        if t == 8: meta[k], o = string(o)
        else: meta[k], = struct.unpack_from("<I", buf, o); o += 4
    infos = []
    for _ in range(n_t):
        name, o = string(o); nd, = struct.unpack_from("<I", buf, o); ne = struct.unpack_from("<" + "Q" * nd, buf, o + 4); o += 4 + 8 * nd
        typ, off = struct.unpack_from("<IQ", buf, o); o += 12; infos.append((name, ne, typ, off))
    start = o + (-o) % 32; return meta, {n: (ne, typ, start + off) for n, ne, typ, off in infos}
LAYERS = {"blk.0.ffn_up.weight": "W1", "blk.0.ffn_down.weight": "W2", "output.weight": "W3"}
def model_file(qtype, imatrix=None):
    T = {"token_embd.weight": ("F16", p["emb"].astype(np.float16).tobytes(), (E, V))}
    for name, key in LAYERS.items():
        rows = p[key].T.astype(np.float32)                         # [out, in]: each row is quantized independently
        enc = {"F16": lambda r: r.astype(np.float16).tobytes(), "Q8_0": quantize_q8_0, "Q4_0": quantize_q4_0,
               "Q4_K": lambda r: quantize_q4_k(r, None if imatrix is None else imatrix[name])}[qtype]
        T[name] = (qtype, b"".join(enc(r) for r in rows), rows.shape[::-1])
        T[name.replace("weight", "bias")] = ("F32", p["b" + key[1]].astype(np.float32).tobytes(), (rows.shape[0],))
    return write_gguf(T, {"general.architecture": "toy-charlm", "general.name": f"char-LM {qtype}", "toy-charlm.context_length": CTX})
def load(buf):                                                    # dequantize every tensor straight out of the file bytes
    meta, info = read_gguf(buf); out = {}
    dec = {0: lambda b: np.frombuffer(b, np.float32), 1: lambda b: np.frombuffer(b, np.float16).astype(np.float32),
           2: dequantize_q4_0, 8: dequantize_q8_0, 12: dequantize_q4_k}
    for name, (ne, typ, off) in info.items():
        tid = [v for v in TYPES.values() if v[0] == typ][0]; n = int(np.prod(ne)); nbytes = n // tid[2] * tid[1]
        out[name] = dec[typ](buf[off:off + nbytes]).reshape(ne[::-1])
    q = {"emb": out["token_embd.weight"]}
    for name, key in LAYERS.items(): q[key] = out[name].T; q["b" + key[1]] = out[name.replace("weight", "bias")]
    return meta, q

f16 = model_file("F16"); _, pf = load(f16)
z_ref = forward(Xte, pf)[0]
def metrics(z):
    lp = z - z.max(1, keepdims=True); lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    lr_ = z_ref - z_ref.max(1, keepdims=True); lr_ -= np.log(np.exp(lr_).sum(1, keepdims=True))
    return np.exp(-lp[np.arange(len(yte)), yte].mean()), (np.exp(lr_) * (lr_ - lp)).sum(1).mean(), (z.argmax(1) == z_ref.argmax(1)).mean()
print(f"F16 GGUF: {len(f16):,} bytes; perplexity {metrics(z_ref)[0]:.3f}")

# ---- step 2, "llama-imatrix": mean squared activation per input column of each matrix, over calibration text
_, _, acts = forward(Xtr[:8192], pf)
imat = {"blk.0.ffn_up.weight": (acts["fc1"] ** 2).mean(0), "blk.0.ffn_down.weight": (acts["fc2"] ** 2).mean(0), "output.weight": (acts["head"] ** 2).mean(0)}
print("imatrix of ffn_down: top-3 / median column =", np.round(np.sort(imat["blk.0.ffn_down.weight"])[-3:] / np.median(imat["blk.0.ffn_down.weight"]), 0))

# ---- step 3, "llama-quantize", and step 4, "llama-perplexity --kl-divergence", from the files themselves
n_w = sum(p[k].size for k in LAYERS.values())
print(f"{'type':16s} {'file bytes':>10s} {'bits/weight':>12s} {'perplexity':>11s} {'KL(F16||q)':>11s} {'same top':>9s}")
files = {}
for qt, im in (("Q8_0", None), ("Q4_0", None), ("Q4_K", None), ("Q4_K", imat)):
    label = qt + (" + imatrix" if im else ""); files[label] = model_file(qt, im); _, pq = load(files[label])
    bpw = 8 * (len(files[label]) - len(f16) + 2 * n_w) / n_w      # weight bytes only: the rest of the file is the same as F16's
    ppl, kl, top = metrics(forward(Xte, pq)[0])
    print(f"{label:16s} {len(files[label]):10,d} {bpw:12.2f} {ppl:11.3f} {kl:11.4f} {top:9.1%}")

# ---- step 5: read one block out of the Q4_K file by hand
buf = files["Q4_K + imatrix"]; meta, info = read_gguf(buf); ne, typ, off = info["blk.0.ffn_down.weight"]
blk = buf[off:off + 144]; d, dmin = np.frombuffer(blk[:4], np.float16)
print(f"{meta['general.name']}: ffn_down ne = {ne}, ggml type {typ}, first block at byte {off}: d = {d:.4e}, dmin = {dmin:.4e}, "
      f"(scale, min) of sub-block 0 = {scale_min_k4(0, blk[4:16])}, first nibbles {[b & 15 for b in blk[16:20]]}")
x0 = dequant_q4_k(blk)
print(f"  hand-decoded block == loader's row 0: {np.array_equal(x0, load(buf)[1]['W2'][:, 0])}; block SQNR vs float {10 * np.log10(np.mean(p['W2'][:, 0] ** 2) / np.mean((p['W2'][:, 0] - x0) ** 2)):.2f} dB")
```

```text
F16 GGUF: 276,256 bytes; perplexity 2.317
imatrix of ffn_down: top-3 / median column = [1466. 1972. 1977.]
type             file bytes  bits/weight  perplexity  KL(F16||q)  same top
Q8_0                148,352         8.50       2.319      0.0008     98.8%
Q4_0                 80,128         4.50       2.433      0.0527     85.7%
Q4_K                 80,128         4.50       2.692      0.1565     86.1%
Q4_K + imatrix       80,128         4.50       2.367      0.0223     91.1%
char-LM Q4_K: ffn_down ne = (256, 256), ggml type 12, first block at byte 39104: d = 1.2760e-03, dmin = 9.8190e-03, (scale, min) of sub-block 0 = (63, 40), first nibbles [1, 2, 0, 5]
  hand-decoded block == loader's row 0: True; block SQNR vs float 22.69 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>The F16 file is 276,256 bytes; Q8_0 is 8.50 and Q4_0 and Q4_K are both 4.50 bits per weight. Q8_0 is near-lossless (KL 0.0008, same top token 98.8%). At the same 4.50 bits, Q4_0 reaches perplexity 2.433 (KL 0.053), plain Q4_K only 2.692 (KL 0.157), and Q4_K with the importance matrix 2.367 (KL 0.022, 91.1% same top token) — against 2.317 for F16. The imatrix weights ffn_down's three outlier columns about 1,500–2,000× the median column. The hand-decoded first block of ffn_down equals the loader's row exactly. Separately, all three files open in gguf-py's <code>GGUFReader</code> and its <code>dequantize</code> returns the same values as this loader.</div>

## Why Q4_K loses without the list and wins with it

**Zero is not on Q4_K's grid.** Q4_K stores each 32-weight sub-block as d·sc·q − dmin·m: an offset grid fitted to the sub-block's range. Q4_0's grid is symmetric, with q = 8 decoding to exactly zero. In this model, the weights that multiply the three 30× outlier channels are tiny (they were divided by 30), so they sit near zero. Q4_0 rounds them to exactly zero — losing their contribution but adding no error beyond it — while Q4_K rounds them to the nearest offset level, up to half a step away from zero, and that error is then multiplied by an activation thirty times larger than its neighbours'.

**The importance matrix tells the search where errors are expensive.** With imatrix weights, Q4_K's scale-and-min search for each sub-block minimizes Σ<sub>j</sub> w<sub>j</sub>(x<sub>j</sub> − x̂<sub>j</sub>)² with w<sub>j</sub> proportional to E[a<sub>j</sub>²] — the expected squared activation that will multiply weight j. Errors on the outlier columns now cost ~2,000× more, so the fit places a level near their value. Without it, the search weights all 32 positions alike (by magnitude), and the cheap-to-fit bulk wins.

**Same size, different answer.** Both files are 80,128 bytes. Supplying an imatrix moved Q4_K's perplexity from 2.692 to 2.367 — 87% of the way to Q8_0's 2.319, at a little over half Q8_0's size. That is why every serious GGUF publisher computes an imatrix, and why the evaluation must be KL against the base model rather than a glance at perplexity ([Chapter 48](./48_evaluating_quantized_models.md)).

<div class="rung" data-r="4" data-t="Publishing GGUF files people can trust"></div>

## A checklist for GGUF quantizations

| Step | Do | Why |
|---|---|---|
| Convert | From the original BF16/FP16 weights, with the matching tokenizer | Converting from an already-quantized checkpoint stacks errors |
| imatrix | On diverse text unlike the evaluation set; record its size | Below 5 bits it decides quality; I-quants require it |
| Types | A ladder (Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M, IQ2…) | Users pick by memory; give them the curve |
| Evaluate | KL vs BF16 and same-top-token on fixed text, plus perplexity | Perplexity alone hides damage |
| Benchmark | `llama-bench` on CPU, Metal and CUDA where relevant | I-quants and K-quants rank differently by backend |
| Document | Type mix, imatrix data, llama.cpp commit | Reproducibility; mixes change between versions |

<div class="callout pitfall"><span class="ct">GGUF pitfalls</span><ul><li><b>Calibration and evaluation on the same text</b>: an imatrix tuned to wiki.test.raw flatters its perplexity there.</li><li><b>Comparing files from different llama.cpp versions</b>: type mixes and quantizers change; record the commit.</li><li><b>Ignoring the output tensor</b>: Q4_K_M keeps <code>output.weight</code> at Q6_K for a reason ([Chapter 36](./36_gguf_part2.md)).</li><li><b>Speed claims from one backend</b>: an I-quant fast on CUDA can be slow on a CPU.</li></ul></div>

<div class="rung" data-r="5" data-t="Where GGUF is going"></div>

## Beyond the importance matrix

The importance matrix is a diagonal approximation of each layer's input statistics — the same quantity AWQ uses, and the diagonal of the Hessian GPTQ uses in full. Natural next steps are visible in llama.cpp's development: per-tensor type selection driven by measured sensitivity rather than fixed rules, and quantizers that use more than the diagonal.

<div class="callout frontier"><span class="ct">Open question</span>How much of GPTQ's advantage over importance-weighted rounding would a GGUF quantizer gain by using the full input covariance — and is it worth the cost when the type mix already spends bits where the model is sensitive?</div>

<div class="rung-end"></div>

## Key Takeaways

- The GGUF pipeline is convert → imatrix → quantize → perplexity with KL → bench; evaluate against stored base logits.
- An importance matrix is the mean squared activation per input column; it weights each block's scale search by how much its errors will cost.
- At identical size, plain Q4_K lost to Q4_0 on a model with outlier channels — and Q4_K with an imatrix beat both.
- Read one block back with your own dequantizer and check it against gguf-py: the layout is what the format chapters say.
- Publish a ladder of types with KL, same-top-token and speed, and record the imatrix data and llama.cpp version.

## Check yourself

<details class="check"><summary>What does llama-imatrix store for each weight matrix?</summary><p>For every input column j, the mean over calibration tokens of the squared activation a<sub>j</sub>² — the expected weight that column's quantization errors carry in the layer's output.</p></details>

<details class="check"><summary>Why can an asymmetric block format with a min (Q4_K) be worse than a symmetric one (Q4_0) for near-zero weights?</summary><p>Its grid is offset to fit the block's range, so zero is generally not a level; near-zero weights round to a level up to half a step away. A symmetric grid represents zero exactly. If those weights multiply very large activations, the offset error is amplified.</p></details>

<details class="check"><summary>Two GGUF files are the same size. One has perplexity 1% lower. Which do you ship?</summary><p>Check KL divergence and same-top-token against the base model on held-out text, and speed on the target backend, before deciding; perplexity differences of 1% can hide larger distribution changes in either direction.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| llama.cpp | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | convert, imatrix, quantize, perplexity, bench |
| GGUF specification | ggml-org | [github.com/ggml-org/ggml/blob/master/docs/gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | File layout written and read in Track B |
| gguf-py | ggml-org | [github.com/ggml-org/llama.cpp/tree/master/gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) | `GGUFReader`, `quants.dequantize` |
| llama-perplexity README | ggml-org | [github.com/ggml-org/llama.cpp/tree/master/tools/perplexity](https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity) | KL-divergence mode and its statistics |
| llama-imatrix README | ggml-org | [github.com/ggml-org/llama.cpp/tree/master/tools/imatrix](https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix) | What the importance matrix accumulates |
