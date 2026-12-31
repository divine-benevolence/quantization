---
title: "Chapter 45 — Hands-On: Quantizing an LLM"
description: "One small open model, four treatments — GPTQ and AWQ W4A16, SmoothQuant W8A8 and FP8 — produced with llm-compressor, served with vLLM, and measured by perplexity, KL divergence to the BF16 model, top-token agreement and decode throughput, in a script you can rerun. And, runnable anywhere, the same study on a character-level language model trained in NumPy and given an LLM's outlier channels by an exact reparameterization: RTN, GPTQ and AWQ at 4 and 3 bits, static and dynamic INT8, SmoothQuant and FP8, every number computed."
related:
  - { id: mo-llm, why: "LLM weight-only PTQ methods from the optimization-workflow side." }
  - { id: mo-outliers, why: "Outliers, rotations and W4A4 — what comes after this chapter's treatments." }
  - { id: langmod-qtech, why: "Quantization techniques in the context of language modelling." }
  - { id: evals, why: "Evaluating models beyond perplexity." }
---

[← Back to Table of Contents](./README.md)

# Chapter 45 — Hands-On: Quantizing an LLM

> *"Four checkpoints, one table, and the discipline to compare them on the same tokens."*

<div class="rung" data-r="0" data-t="Four ways to pack the same suitcase"></div>

## Four suitcases

You can pack for a trip four ways. Roll everything tight and hope nothing important creases. Pack carefully, checking after each item whether the ones already packed shifted (that is GPTQ). Put the delicate things in a padded corner first (that is AWQ). Or move some of the weight from the overstuffed bag into the empty one before closing both (that is SmoothQuant). And then there is buying a bag in a different shape entirely (FP8).

The only fair way to compare them is to unpack each suitcase at the other end and check the same clothes — every shirt, not just the one on top. For a language model, "every shirt" means comparing its predictions with the original model's on the same text, word by word.

<div class="rung" data-r="1" data-t="The study design"></div>

## One model, four treatments, one table

<div class="flow">
<div class="fn c1"><span class="k">1 · baseline</span><b>BF16 model</b>Perplexity, a stored set of reference logits, throughput.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">2 · produce</span><b>llm-compressor recipes</b>GPTQ W4A16, AWQ W4A16, SmoothQuant + GPTQ W8A8, FP8 dynamic.</div>
<div class="fa">→</div>
<div class="fn c3"><span class="k">3 · quality</span><b>Same tokens, every model</b>Perplexity, KL to BF16, top-token agreement.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">4 · speed</span><b>vLLM</b>Decode throughput at batch 1 and at a serving batch.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">5 · decide</span><b>The table</b>Quality against bytes and speed on <em>your</em> GPU.</div>
</div>

| Treatment | What it changes | Calibration | Expect |
|---|---|---|---|
| **GPTQ W4A16** (g128) | 4-bit weights, error pushed into unquantized columns ([Chapter 24](./24_gptq.md)) | ~512 sequences | Small quality loss, best batch-1 speed |
| **AWQ W4A16** (g128, asymmetric) | 4-bit weights after activation-aware channel scaling ([Chapter 25](./25_awq.md)) | ~512 sequences | Similar to GPTQ, sometimes better on instruction tasks |
| **SmoothQuant + GPTQ W8A8** (INT8) | Outliers migrated into weights, then INT8 weights and per-token activations ([Chapter 26](./26_smoothquant.md)) | ~512 sequences | Near-lossless; INT8 tensor-core speed at large batch |
| **FP8 dynamic** (W8A8) | FP8 E4M3 weights per channel, activations per token at run time ([Chapter 29](./29_fp8_and_fp4.md)) | none | Near-lossless; FP8 speed on Ada/Hopper/Blackwell |

<div class="lab" data-lab="smooth"><noscript>Interactive: per-channel activation and weight ranges and W8A8 SQNR as SmoothQuant's α moves.</noscript></div>

<div class="rung" data-r="2" data-t="Track A: llm-compressor, vLLM and an honest evaluation"></div>

## Produce the four checkpoints

<details class="code-fold" markdown="1">
<summary>Four llm-compressor recipes</summary>

```python
# no-run — needs a GPU and llm-compressor; any small open model works (Qwen3-1.7B shown)
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
BASE = "Qwen/Qwen3-1.7B"
RECIPES = {
    "gptq-w4a16": GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
    "awq-w4a16": AWQModifier(targets=["Linear"], scheme="W4A16_ASYM", ignore=["lm_head"]),
    "sq-gptq-w8a8": [SmoothQuantModifier(smoothing_strength=0.8), GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"])],
    "fp8-dynamic": QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]),
}
for name, recipe in RECIPES.items():
    kw = {} if name == "fp8-dynamic" else dict(dataset="open_platypus", num_calibration_samples=512, max_seq_length=2048)
    oneshot(model=BASE, recipe=recipe, output_dir=f"ckpt/{name}", **kw)
```

</details>

<details class="walk" id="walk-gptq" data-walk="llmq/gptq"><summary>GPTQ: round one column, let the others absorb the error</summary></details>

<details class="walk" id="walk-awq" data-walk="llmq/awq"><summary>AWQ: scale up the columns that see large activations</summary></details>

## Measure quality on the same tokens

Perplexity alone is not enough ([Chapter 48](./48_evaluating_quantized_models.md)): compute it, but also the **KL divergence** from the BF16 model's next-token distribution to the quantized model's, and how often their top tokens agree — on exactly the same token positions, with both models loaded side by side so no distribution ever needs storing.

<details class="code-fold" markdown="1">
<summary>Perplexity, KL and top-token agreement against BF16</summary>

```python
# no-run — loads each checkpoint with transformers (compressed-tensors decompresses on load) next to the BF16 model
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(BASE)
text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids[0]
chunks = [ids[i:i + 1024] for i in range(0, 256 * 1024, 1024)]           # 256 sequences of 1,024 tokens
load = lambda d: AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.bfloat16, device_map="cuda").eval()
ref = load(BASE)

@torch.no_grad()
def compare(model):
    nll = kl = agree = n = 0.0
    for c in chunks:
        x = c[None].cuda(); lp_r = torch.log_softmax(ref(x).logits.float(), -1)[0, :-1]
        lp_q = torch.log_softmax(model(x).logits.float(), -1)[0, :-1]; y = x[0, 1:]
        nll += -lp_q.gather(1, y[:, None]).sum().item()
        kl += (lp_r.exp() * (lp_r - lp_q)).sum().item()
        agree += (lp_r.argmax(-1) == lp_q.argmax(-1)).sum().item(); n += len(y)
    return {"ppl": float(torch.exp(torch.tensor(nll / n))), "kl": kl / n, "top1_agree": agree / n}

print("bf16", compare(ref))
for name in RECIPES:
    m = load(f"ckpt/{name}"); print(name, compare(m)); del m; torch.cuda.empty_cache()
```

</details>

## Measure speed where it will be served

<details class="code-fold" markdown="1">
<summary>Decode throughput with vLLM</summary>

```bash
# no-run — same prompts and lengths for every checkpoint; batch 1 (latency) and a serving batch (throughput)
for m in Qwen/Qwen3-1.7B ckpt/gptq-w4a16 ckpt/awq-w4a16 ckpt/sq-gptq-w8a8 ckpt/fp8-dynamic; do
  vllm bench throughput --model $m --input-len 512 --output-len 256 --num-prompts 1   --max-num-seqs 1
  vllm bench throughput --model $m --input-len 512 --output-len 256 --num-prompts 256 --max-num-seqs 64
done
# Check the startup log of each run for the kernel vLLM chose (Marlin/Machete, CUTLASS INT8, FP8) — Chapter 40.
```

</details>

<div class="callout practice"><span class="ct">Checkpoints for Track A</span><ul><li><b>FP8 dynamic</b> should be the closest to BF16 — KL an order of magnitude below the 4-bit checkpoints, perplexity within a fraction of a percent.</li><li><b>SmoothQuant W8A8</b> should be close behind; without the smoothing step, INT8 activations on a model with outlier features degrade visibly.</li><li><b>GPTQ and AWQ W4A16</b> cost more, and small models (1–2B parameters) feel 4 bits more than large ones; expect a few percent of perplexity and a top-token disagreement rate several times that of the 8-bit checkpoints.</li><li><b>Speed</b>: at batch 1 the W4A16 checkpoints decode fastest; at a serving batch on Hopper or Ada, FP8 and INT8 W8A8 catch up or pass them ([Chapters 40](./40_llm_serving_stacks.md)–[41](./41_quantized_kernels.md)). On Ampere there is no FP8 math, and FP8 runs weight-only.</li></ul></div>

<div class="rung" data-r="3" data-t="Track B: the same study, every number computed"></div>

## A language model in miniature

The code builds a corpus with real structure — 400 made-up words with Zipfian frequencies, each with six favourite successors — and trains a character-level language model on it: ten characters of context, embeddings, two 256-wide ReLU layers and an output head, three linear layers in all. It then gives the model an LLM's **activation outliers** without changing its function: three hidden channels are multiplied by 30 on the way in and divided by 30 on the way out, which ReLU makes exact. Then come the treatments, all on the same held-out text:

- weight-only RTN, GPTQ and AWQ, asymmetric with groups of 32, at 4 and 3 bits;
- INT8 W8A8 with static per-tensor activations, with dynamic per-token activations, and with SmoothQuant (α = 0.5) before static per-tensor activations;
- FP8 E4M3 with per-channel weights and per-token activations.

<details class="code-fold" markdown="1">
<summary>Track B: train, add outliers, quantize seven ways, evaluate (102 lines)</summary>

```python
import numpy as np, ml_dtypes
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
CTX, E, Hd = 10, 12, 256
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
ref, _, acts_cal = forward(Xtr[:4096], p)
logit_ref = forward(Xte, p)[0]
def metrics(z):
    lp = z - z.max(1, keepdims=True); lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    lr_ = logit_ref - logit_ref.max(1, keepdims=True); lr_ -= np.log(np.exp(lr_).sum(1, keepdims=True))
    return np.exp(-lp[np.arange(len(yte)), yte].mean()), (np.exp(lr_) * (lr_ - lp)).sum(1).mean(), (z.argmax(1) == logit_ref.argmax(1)).mean()
ppl0 = metrics(logit_ref)[0]
print(f"float model: {V} characters, perplexity {ppl0:.3f} per character | fc2 input: channel max {acts_cal['fc2'].max(0)[OUT].round(1)} vs median {np.median(acts_cal['fc2'].max(0)):.1f}")

# ---- the treatments (weights are [in, out]; groups of G along the input dimension)
G = 32
def q_asym(W, bits):                                              # per (group, output column): asymmetric RTN
    lo, hi = W.min(0), W.max(0); s = np.maximum(hi - lo, 1e-12) / (2 ** bits - 1); z = np.round(-lo / s)
    return (np.clip(np.round(W / s) + z, 0, 2 ** bits - 1) - z) * s
def rtn(W, bits=4): return np.concatenate([q_asym(W[i:i + G], bits) for i in range(0, len(W), G)])
def gptq(W, X, bits=4, damp=0.01):                                # Chapter 24, natural order, groups of G
    W = W.T.copy(); H = X.T @ X / len(X); dead = np.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    H += damp * np.mean(np.diag(H)) * np.eye(len(H)); U = np.linalg.cholesky(np.linalg.inv(H)).T; Q = np.zeros_like(W)
    for i in range(W.shape[1]):
        if i % G == 0: Wg = W[:, i:i + G]; lo, hi = Wg.min(1), Wg.max(1); s = np.maximum(hi - lo, 1e-12) / (2 ** bits - 1); z = np.round(-lo / s)
        Q[:, i] = (np.clip(np.round(W[:, i] / s) + z, 0, 2 ** bits - 1) - z) * s
        W[:, i + 1:] -= np.outer((W[:, i] - Q[:, i]) / U[i, i], U[i, i + 1:])
    return Q.T
def awq(W, X, bits=4):                                            # Chapter 25: scale inputs by mean|x|^alpha, grid-search alpha
    m = np.abs(X).mean(0) + 1e-8; Y = X @ W; best = None
    for al in np.linspace(0, 1, 11):
        s = m ** al; s /= np.sqrt(s.max() * s.min()); Wq = rtn(W * s[:, None], bits) / s[:, None]
        err = ((X @ Wq - Y) ** 2).mean()
        if best is None or err < best[0]: best = (err, Wq, al)
    return best[1], best[2]
def q_act_tensor(x, lo, hi): s = (hi - lo) / 255; z = np.round(-lo / s); return (np.clip(np.round(x / s) + z, 0, 255) - z) * s
def q_act_token(x): a = np.abs(x).max(1, keepdims=True) / 127 + 1e-12; return np.clip(np.round(x / a), -127, 127) * a
def q_w8(W): s = np.abs(W).max(0) / 127 + 1e-12; return np.clip(np.round(W / s), -127, 127) * s
def fp8(x, axis): s = np.abs(x).max(axis, keepdims=True) / 448 + 1e-12; return (x / s).astype(ml_dtypes.float8_e4m3fn).astype(np.float64) * s

names = ("fc1", "fc2", "head"); Ws = {"fc1": p["W1"], "fc2": p["W2"], "head": p["W3"]}
Wq, aw = {}, {}
for b in (4, 3):
    Wq[f"RTN W{b} g32"] = {n: rtn(Ws[n], b) for n in names}; Wq[f"GPTQ W{b} g32"] = {n: gptq(Ws[n], acts_cal[n], b) for n in names}
    aw[b] = {n: awq(Ws[n], acts_cal[n], b) for n in names}; Wq[f"AWQ W{b} g32"] = {n: aw[b][n][0] for n in names}
rng_cal = {n: (min(acts_cal[n].min(), 0), acts_cal[n].max()) for n in names}
sm = {}
for n in names:                                                   # SmoothQuant, alpha = 0.5: s_j = sqrt(max|x_j| / max|w_j|)
    s = np.sqrt(np.abs(acts_cal[n]).max(0) / (np.abs(Ws[n]).max(1) + 1e-12)) + 1e-12; s[np.abs(acts_cal[n]).max(0) == 0] = 1
    xs = acts_cal[n] / s; sm[n] = (s, q_w8(Ws[n] * s[:, None]), (min(xs.min(), 0), xs.max()))
T = {k: (lambda n, x, W, k=k: (x, Wq[k][n])) for k in ("RTN W4 g32", "GPTQ W4 g32", "AWQ W4 g32", "RTN W3 g32", "GPTQ W3 g32", "AWQ W3 g32")}
T.update({
    "W8A8 INT8, static per-tensor": lambda n, x, W: (q_act_tensor(x, *rng_cal[n]), q_w8(W)),
    "W8A8 INT8, dynamic per-token": lambda n, x, W: (q_act_token(x), q_w8(W)),
    "SmoothQuant W8A8, static": lambda n, x, W: (q_act_tensor(x / sm[n][0], *sm[n][2]), sm[n][1]),
    "FP8 W8A8 (E4M3, per-token)": lambda n, x, W: (fp8(x, 1), fp8(W, 0)),
})
print(f"{'treatment':30s} {'perplexity':>10s} {'Δ PPL':>7s} {'KL(fp||q)':>10s} {'top-1 agree':>12s}")
for name, f in T.items():
    ppl, kl, agree = metrics(forward(Xte, p, f)[0])
    print(f"{name:30s} {ppl:10.3f} {100 * (ppl / ppl0 - 1):+6.1f}% {kl:10.4f} {agree:12.1%}")
print("AWQ's alpha per layer at 4 / 3 bits:", {n: (float(aw[4][n][1]), float(aw[3][n][1])) for n in names})
```

```text
float model: 21 characters, perplexity 2.206 per character | fc2 input: channel max [140.5 179.2 196.1] vs median 5.5
treatment                      perplexity   Δ PPL  KL(fp||q)  top-1 agree
RTN W4 g32                          2.296   +4.1%     0.0425        86.2%
GPTQ W4 g32                         2.259   +2.4%     0.0213        91.4%
AWQ W4 g32                          2.267   +2.8%     0.0263        89.7%
RTN W3 g32                          2.515  +14.0%     0.1314        83.2%
GPTQ W3 g32                         2.401   +8.8%     0.0798        84.0%
AWQ W3 g32                          2.479  +12.4%     0.1158        82.9%
W8A8 INT8, static per-tensor        2.249   +1.9%     0.0164        93.3%
W8A8 INT8, dynamic per-token        2.211   +0.2%     0.0018        98.4%
SmoothQuant W8A8, static            2.207   +0.1%     0.0006        98.4%
FP8 W8A8 (E4M3, per-token)          2.214   +0.3%     0.0035        96.4%
AWQ's alpha per layer at 4 / 3 bits: {'fc1': (1.0, 0.1), 'fc2': (0.6000000000000001, 0.1), 'head': (0.2, 0.1)}
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>The float model reaches a perplexity of 2.206 per character over a 21-symbol alphabet; its three outlier channels peak at 140–196 against a median channel maximum of 5.5. At W4 g32, RTN costs 4.1% perplexity, AWQ 2.8% and GPTQ 2.4%; at W3, 14.0%, 12.4% and 8.8%. INT8 with static per-tensor activations costs 1.9%; dynamic per-token 0.2%; SmoothQuant brings static per-tensor to 0.1%; FP8 costs 0.3%. KL to the float model ranks the treatments the same way, from 0.0006 (SmoothQuant) to 0.131 (RTN W3).</div>

## Reading the table

**The ordering is the LLM ordering.** 8-bit formats with sensible activation handling are close to lossless; 4-bit weights cost a few percent; 3-bit weights cost several times more; and GPTQ's error feedback beats RTN by a wide margin at both widths, with AWQ in between here. These are the same relationships the large-model literature reports, reproduced in a model small enough to read every line of.

**Outliers punish static per-tensor activations.** One scale for the whole tensor must cover channels 30× larger than the rest, so the bulk gets few levels: +1.9%. Per-token dynamic scales recover most of it at run-time cost; SmoothQuant moves the outlier magnitude into the weights *before* quantization and recovers all of it with static scales — the reason it exists ([Chapter 26](./26_smoothquant.md)).

**Top-token agreement moves faster than perplexity.** RTN W4 changes the top prediction at 13.8% of positions for a 4.1% perplexity change: most flips happen where the two best candidates were nearly tied, which perplexity barely registers — the theme of [Chapter 48](./48_evaluating_quantized_models.md).

**AWQ's α tells you what it found.** The grid search picks a different exponent per layer and per bit-width; at 3 bits it barely scales at all (α = 0.1), a sign that equalization stops helping when the grid is this coarse — where GPTQ's error feedback still does.

<div class="rung" data-r="4" data-t="Making the comparison trustworthy"></div>

## Rules for an LLM quantization study

| Rule | Why |
|---|---|
| Same tokens, same template, same sampling for every model | Differences in prompts dwarf quantization effects |
| Report KL to the BF16 model and top-token agreement, not only perplexity | Perplexity averages away errors among unobserved tokens |
| Calibrate and evaluate on different text | Otherwise the numbers are optimistic |
| Fix and report the calibration set size, sequence length and seed | GPTQ and AWQ results move with them |
| Measure speed on the deployment engine and GPU, at the deployment batch | W4A16 wins at batch 1 and can lose at batch 64 |
| Keep `lm_head` (and usually embeddings) in high precision, and say so | Common practice; it changes both quality and size |

<div class="callout pitfall"><span class="ct">LLM quantization pitfalls</span><ul><li><b>Evaluating a dequantized model in transformers and assuming vLLM matches</b>: kernels differ in accumulation and rounding; spot-check outputs in the serving engine.</li><li><b>Calibrating with a chat model on raw text</b> or vice versa: use data that looks like deployment traffic, template included.</li><li><b>Comparing to published numbers</b> from a different evaluation harness: re-run the BF16 baseline yourself.</li><li><b>Ignoring MoE routers and attention sinks</b>: keep routers in high precision and check long-context behaviour separately.</li></ul></div>

<div class="rung" data-r="5" data-t="Beyond the four treatments"></div>

## What comes next

The four treatments here are the 2023–2024 baseline. The frontier adds rotations for W4A4 ([Chapter 27](./27_rotation_methods.md)), NVFP4 with distillation on Blackwell ([Chapters 29](./29_fp8_and_fp4.md) and [13](./13_quantization_aware_distillation.md)), sub-3-bit codebooks and trellises ([Chapter 30](./30_extreme_low_bit.md)), and quantized KV caches ([Chapter 31](./31_kv_cache_quantization.md)) — each evaluated with exactly this harness.

<div class="callout frontier"><span class="ct">Open question</span>Which evaluation predicts what users notice? KL to the BF16 model is a sensitive and stable proxy, but long-form generation, tool use and reasoning chains compound small per-token differences in ways no single next-token metric captures.</div>

<div class="rung-end"></div>

## Key Takeaways

- Produce GPTQ, AWQ, SmoothQuant W8A8 and FP8 checkpoints with one tool, and compare them on the same tokens.
- Measure perplexity, KL to the BF16 model and top-token agreement together; measure speed on the serving engine at the serving batch.
- 8-bit treatments with proper activation handling are near-lossless; 4-bit weights cost a few percent, 3-bit several times more; GPTQ's error feedback beats RTN.
- Channel outliers break static per-tensor INT8 activations; SmoothQuant or per-token scales fix them.
- Top-token agreement and KL reveal damage that perplexity understates.

## Check yourself

<details class="check"><summary>Why does multiplying three hidden channels by 30 before a ReLU and dividing the next layer's weights by 30 leave the float model unchanged?</summary><p>ReLU is positively homogeneous: ReLU(30u) = 30·ReLU(u). The next layer multiplies that channel by weights divided by 30, so the product — and the whole function — is unchanged. Only the activation statistics change.</p></details>

<details class="check"><summary>Static per-tensor INT8 activations cost 1.9% perplexity; SmoothQuant with the same static per-tensor activations costs 0.1%. What did SmoothQuant change?</summary><p>It divided each input channel by s<sub>j</sub> = √(max|x<sub>j</sub>| / max|w<sub>j</sub>|) and multiplied the matching weight row by s<sub>j</sub>, shrinking the outlier channels before activation quantization and moving their magnitude into the weights, where per-channel weight scales absorb it.</p></details>

<details class="check"><summary>A 4-bit checkpoint changes perplexity by 1% but its top token differs from BF16's at 10% of positions. Is it good enough?</summary><p>Not by perplexity alone. Check KL and task evaluations: many flips may be harmless near-ties, but some may be decisive tokens in reasoning or code. Decide on the metric closest to the deployment's use.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers | Frantar et al., 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | The GPTQ treatment |
| AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration | Lin et al., 2023 | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) | The AWQ treatment |
| SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models | Xiao et al., 2022 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | The SmoothQuant treatment, α |
| FP8 Formats for Deep Learning | Micikevicius et al., 2022 | [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) | E4M3 for inference |
| llm-compressor | vLLM project | [github.com/vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | Recipes and modifiers |
| vLLM | vLLM project | [github.com/vllm-project/vllm](https://github.com/vllm-project/vllm) | Serving and `vllm bench` |
| Accuracy is Not All You Need | Dutta et al., 2024 | [arXiv:2407.09141](https://arxiv.org/abs/2407.09141) | Flips and KL as quantization metrics beyond accuracy |
