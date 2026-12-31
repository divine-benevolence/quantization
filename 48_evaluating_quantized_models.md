---
title: "Chapter 48 — Evaluating Quantized Models Honestly"
description: "Why perplexity is a weak signal for quantization damage and KL divergence to the full-precision model a much better one; top-token flips; downstream evaluations and their variance, with paired comparisons and McNemar's test; mAP and IoU for vision; time to first token, inter-token latency, throughput at a stated batch, and energy; the serving-memory formula worked for real configurations; and a checklist for reporting a quantization result someone else could reproduce — with the common ways published comparisons mislead. Every claim is computed on Chapter 45's language model."
related:
  - { id: evals, why: "Evaluation methodology beyond quantization." }
  - { id: mo-eval, why: "Evaluating compressed models from the optimization-workflow side." }
  - { id: langmod-serve, why: "Serving metrics: TTFT, ITL, throughput." }
---

[← Back to Table of Contents](./README.md)

# Chapter 48 — Evaluating Quantized Models Honestly

> *"Perplexity is an average of gains and losses. KL divergence only counts losses."*

<div class="rung" data-r="0" data-t="Tasting the whole pot"></div>

## One spoonful, or the whole pot

You changed a soup recipe and want to know if it's as good. You taste one spoonful: fine. But the salt might have sunk to the bottom, or one side of the pot might have burnt. A careful cook tastes from several places — and compares each spoonful with the old soup, not with her memory of it.

Evaluating a quantized model is the same. A single average number — perplexity, or one benchmark score — can stay flat while the model changes underneath: better on some inputs, worse on others, the two cancelling out. The honest way is to compare the quantized model with the original on the same inputs, item by item, and to measure the speed and memory that motivated quantizing in the first place.

<div class="rung" data-r="1" data-t="What to measure"></div>

## Two families of metrics

<div class="compare">
<div><h4>Quality — against the full-precision model</h4><ul><li><b>KL divergence</b> between the two next-token distributions, per position</li><li><b>Top-token agreement</b> (or flips) on the same positions</li><li>Downstream tasks with <b>paired</b> statistics</li><li>Perplexity — reported, but not trusted alone</li><li>Vision: top-1 agreement, mAP and IoU on the same images</li></ul></div>
<div><h4>System — on the deployment stack</h4><ul><li><b>TTFT</b>: time to first token (prefill)</li><li><b>ITL / TPOT</b>: time per output token (decode)</li><li><b>Throughput</b> at a stated batch or request rate</li><li><b>Memory</b>: weights + KV cache + activations + overhead</li><li><b>Energy</b> per token</li></ul></div>
</div>

<div class="lab" data-lab="klppl"><noscript>Interactive: how perplexity hides damage that KL divergence and top-1 flips reveal.</noscript></div>

<div class="rung" data-r="2" data-t="Each metric, and how to compute it"></div>

## Perplexity, and why it is weak

Perplexity is exp of the mean negative log-probability of the **observed** next token:

$$\text{PPL} = \exp\!\Big(-\frac{1}{N}\sum_t \log q(y_t \mid y_{<t})\Big).$$

A quantized model changes these log-probabilities in both directions: at some positions the observed token becomes more likely, at others less. Perplexity reports the net. It also ignores everything the model believes about tokens that did not occur, and it is dominated by easy, high-probability tokens. A quantized model can match the original's perplexity while answering differently.

## KL divergence to the full-precision model

At every position, compare the whole distribution:

$$\mathrm{KL}(P\,\|\,Q) = \sum_v P(v)\,\big(\log P(v) - \log Q(v)\big) \;\ge 0,$$

with P the full-precision model and Q the quantized one, averaged over positions. Every term of the outer average is non-negative, so nothing cancels; it is zero only if the two models agree exactly; and it needs no labels. Report it with **top-token agreement** — how often the two models' most likely tokens differ — which counts the changes users see in greedy decoding. llama.cpp's `llama-perplexity --kl-divergence` reports both ("Mean KLD", "Same top p"), and Dutta et al. (2024) argue for flips as a standard quantization metric for the same reason.

## Downstream tasks and their variance

A benchmark of n items with accuracy a has a standard error of √(a(1 − a)/n): about 2 points at n = 500 and a = 75%. Two models' scores are strongly correlated — they get mostly the same items right — so their **difference** must be estimated on the same items (paired bootstrap), and tested with **McNemar's test** on the items exactly one of them gets right. Fix the harness version, prompt template, few-shot examples and decoding settings, and run several seeds where generation is sampled.

## Vision: top-1, mAP and IoU

For classifiers, report top-1 and top-1 **agreement** with the float model. For detectors and segmenters, quantization damages localization before classification: report mAP over IoU 0.5:0.95, AP<sub>75</sub> and AP for small objects, not only AP<sub>50</sub>, and mean IoU per class for segmentation ([Chapter 20](./20_detection_and_dense_prediction.md)).

## Speed, memory and energy

- **TTFT** is dominated by prefill, which is compute-bound: formats that change the math (W8A8, W4A4) help; W4A16 can hurt ([Chapter 41](./41_quantized_kernels.md)).
- **ITL** (inter-token latency, also TPOT) is a decode step: memory-bound at small batch, where fewer weight and KV bytes help.
- **Throughput** must name the batch, request rate, input and output lengths, and percentile (p50, p99).
- **Memory** = weights + KV cache + activations + runtime overhead, where KV = 2·L·n<sub>kv</sub>·d<sub>h</sub>·(b<sub>kv</sub>/8)·context·batch ([Chapter 40](./40_llm_serving_stacks.md)).
- **Energy per token** = average power × time / tokens generated, measured at the wall or with NVML on the same workload.

<details class="code-fold" markdown="1">
<summary>Track A: tasks, serving metrics and energy for a quantized checkpoint</summary>

```bash
# no-run — downstream tasks with lm-evaluation-harness on vLLM, same settings for every checkpoint
lm_eval --model vllm --model_args pretrained=ckpt/gptq-w4a16,dtype=auto,gpu_memory_utilization=0.85 \
        --tasks gsm8k,arc_challenge,hellaswag,mmlu --num_fewshot 5 --batch_size auto --seed 0 \
        --log_samples --output_path results/gptq-w4a16          # per-item samples enable paired statistics
# serving metrics: TTFT, TPOT/ITL percentiles and throughput at a fixed request rate
vllm serve ckpt/gptq-w4a16 &
vllm bench serve --model ckpt/gptq-w4a16 --dataset-name random --random-input-len 1024 --random-output-len 256 \
                 --request-rate 8 --num-prompts 500 --percentile-metrics ttft,tpot,itl --metric-percentiles 50,99
# energy: sample board power while the benchmark runs, then joules / generated tokens
nvidia-smi --query-gpu=timestamp,power.draw --format=csv,noheader,nounits -lms 100 > power.csv
```

```python
# no-run — paired comparison of two lm-eval runs from their per-item samples
import json, glob, numpy as np
def per_item(run, task):
    f = glob.glob(f"results/{run}/**/samples_{task}_*.jsonl", recursive=True)[0]
    rows = [json.loads(l) for l in open(f)]; return {r["doc_id"]: r["acc"] if "acc" in r else r["exact_match"] for r in rows}
a, b = per_item("bf16", "arc_challenge"), per_item("gptq-w4a16", "arc_challenge"); ids = sorted(a)
x, y = np.array([a[i] for i in ids], float), np.array([b[i] for i in ids], float)
boot = np.random.default_rng(0).integers(0, len(ids), (10000, len(ids)))
print("difference", x.mean() - y.mean(), "paired 95% CI", np.percentile(x[boot].mean(1) - y[boot].mean(1), [2.5, 97.5]))
```

</details>

<div class="rung" data-r="3" data-t="Every claim, computed"></div>

## The evidence, on a model you can read

The code retrains Chapter 45's character-level language model (without the injected outliers) and measures three things. First, a bit-width sweep of round-to-nearest weights from 8 down to 3 bits, reporting perplexity, mean KL to the float model, top-token flips, and at how many positions each token's loss went up or down. Second, a 500-item "benchmark" (next-character accuracy at 500 random positions) comparing the float and 3-bit models with unpaired and paired bootstrap intervals and McNemar's exact test. Third, latency and memory for real model configurations from the roofline formulas of Chapters 22 and 40.

<details class="code-fold" markdown="1">
<summary>Perplexity vs KL, paired statistics, latency and memory (98 lines)</summary>

```python
import numpy as np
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

# ---- 1. perplexity, KL and top-token flips across bit-widths (RTN, groups of 32, all three layers)
G = 32
def rtn(W, bits):
    out = np.empty_like(W)
    for i in range(0, len(W), G):
        g = W[i:i + G]; lo, hi = g.min(0), g.max(0); s = np.maximum(hi - lo, 1e-12) / (2 ** bits - 1); z = np.round(-lo / s)
        out[i:i + G] = (np.clip(np.round(g / s) + z, 0, 2 ** bits - 1) - z) * s
    return out
def logp(z): z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
lp_f = logp(forward(Xte, p)[0]); nll_f = -lp_f[np.arange(len(yte)), yte]; n = len(yte)
print(f"float: perplexity {np.exp(nll_f.mean()):.4f} per character on {n:,} positions")
print(f"{'weights':9s} {'Δ perplexity':>13s} {'mean KL':>9s} {'top-1 flips':>12s} {'NLL better at':>14s} {'NLL worse at':>13s}")
q_models = {}
for b in (8, 6, 5, 4, 3):
    q = dict(p); q.update({k: rtn(p[k], b) for k in ("W1", "W2", "W3")}); lp_q = logp(forward(Xte, q)[0]); q_models[b] = lp_q
    nll_q = -lp_q[np.arange(n), yte]; kl = (np.exp(lp_f) * (lp_f - lp_q)).sum(1)
    print(f"RTN W{b}    {100 * (np.exp(nll_q.mean() - nll_f.mean()) - 1):+12.2f}% {kl.mean():9.4f} {np.mean(lp_q.argmax(1) != lp_f.argmax(1)):12.1%} "
          f"{np.mean(nll_q < nll_f - 1e-9):14.1%} {np.mean(nll_q > nll_f + 1e-9):13.1%}")
lp4 = q_models[4]; d = (-lp4[np.arange(n), yte]) - nll_f; kl4 = (np.exp(lp_f) * (lp_f - lp4)).sum(1)
print(f"W4: per-position NLL changes sum to {d.sum():+.1f} nats from +{d[d > 0].sum():.1f} and {d[d < 0].sum():.1f} (cancellation {1 - abs(d.sum()) / np.abs(d).sum():.0%}); "
      f"KL terms are all >= 0 and sum to {kl4.sum():.1f}")

# ---- 2. is the difference real? unpaired vs paired confidence intervals on a 500-item "benchmark"
rb = np.random.default_rng(3); items = rb.choice(n, 500, replace=False)
cf = (lp_f.argmax(1) == yte)[items]; cq = (q_models[3].argmax(1) == yte)[items]
B = 4000; idx = rb.integers(0, 500, (B, 500)); idx2 = rb.integers(0, 500, (B, 500))
unpaired = cf[idx].mean(1) - cq[idx2].mean(1)       # each model resampled on its own
paired = cf[idx].mean(1) - cq[idx].mean(1)            # both models resampled on the same items
lo_u, hi_u = np.percentile(unpaired, [2.5, 97.5]); lo_p, hi_p = np.percentile(paired, [2.5, 97.5])
b01, b10 = int(np.sum(cf & ~cq)), int(np.sum(~cf & cq))           # discordant pairs: float right / quantized right
from math import comb
pval = min(1.0, 2 * sum(comb(b01 + b10, k) for k in range(min(b01, b10) + 1)) / 2 ** (b01 + b10))
print(f"\n500 items: float {cf.mean():.1%}, W3 {cq.mean():.1%}, difference {cf.mean() - cq.mean():+.1%}")
print(f"  unpaired 95% interval [{lo_u:+.1%}, {hi_u:+.1%}]  |  paired 95% interval [{lo_p:+.1%}, {hi_p:+.1%}]  |  "
      f"McNemar: {b01} items only float got right, {b10} only W3 got right, exact p = {pval:.3f}")

# ---- 3. latency and memory, worked (H100 SXM: 989 dense BF16 TFLOPS, 1979 FP8, 3.35 TB/s; the roofline of Chapters 22 and 40)
F = {"bf16": 989e12, "fp8": 1979e12}; BW = 3.35e12
def lat(P, wbits, math, eta, prompt, batch, ctx, kv_tok):
    W = P * wbits / 8; ttft = max(2 * P * prompt / (F[math] * eta), W / BW)                      # prefill: compute-bound
    itl = max(W / BW, 2 * P * batch / (F[math] * eta)) + batch * ctx * kv_tok / BW             # one decode step
    return ttft * 1e3, itl * 1e3, batch / itl
kv8b = 2 * 32 * 8 * 128 * 2                                                                    # Llama-3.1-8B, BF16 KV: 128 KiB/token
print("\nLlama-3.1-8B on one H100, 2,048-token prompt, 4K context:")
for name, wb, m, eta in (("BF16", 16, "bf16", 1.0), ("FP8 W8A8", 8, "fp8", 1.0), ("W4A16", 4.25, "bf16", 0.85)):
    t1, i1, _ = lat(8.03e9, wb, m, eta, 2048, 1, 4096, kv8b); _, i32, th = lat(8.03e9, wb, m, eta, 2048, 32, 4096, kv8b)
    print(f"  {name:9s} TTFT {t1:6.1f} ms | ITL batch 1 {i1:5.2f} ms | ITL batch 32 {i32:5.2f} ms -> {th:6.0f} tokens/s")
def mem(P, wbits, L, kvh, hd, kvbits, ctx, batch, d):      # activations: ~4 hidden-size BF16 tensors per in-flight token, 8K chunks
    w = P * wbits / 8; kv = 2 * L * kvh * hd * kvbits / 8 * ctx * batch; act = batch * min(ctx, 8192) * d * 2 * 4
    return w / 1e9, kv / 1e9, act / 1e9
print("Serving memory = weights + KV cache + activations (+ ~1-2 GB runtime overhead):")
for name, args in (("Llama-3.1-8B BF16, 8K x 16 seqs, BF16 KV", (8.03e9, 16, 32, 8, 128, 16, 8192, 16, 4096)),
                   ("Llama-3.1-8B W4A16, 8K x 16 seqs, FP8 KV", (8.03e9, 4.25, 32, 8, 128, 8, 8192, 16, 4096)),
                   ("Llama-3.1-70B FP8, 32K x 8 seqs, FP8 KV", (70.6e9, 8, 80, 8, 128, 8, 32768, 8, 8192)),
                   ("Llama-3.1-70B W4A16, 128K x 1 seq, BF16 KV", (70.6e9, 4.25, 80, 8, 128, 16, 131072, 1, 8192))):
    w, kv, a = mem(*args); print(f"  {name:44s} weights {w:6.1f} + KV {kv:6.1f} + activations {a:4.1f} = {w + kv + a:6.1f} GB")
```

```text
float: perplexity 2.2060 per character on 23,266 positions
weights    Δ perplexity   mean KL  top-1 flips  NLL better at  NLL worse at
RTN W8           +0.00%    0.0001         0.7%          48.7%         43.9%
RTN W6           +0.11%    0.0016         2.6%          46.5%         47.4%
RTN W5           +0.84%    0.0059         5.4%          45.1%         49.7%
RTN W4           +3.10%    0.0312        12.9%          39.8%         56.0%
RTN W3          +13.36%    0.1241        16.2%          38.2%         58.4%
W4: per-position NLL changes sum to +711.1 nats from +1887.8 and -1176.7 (cancellation 77%); KL terms are all >= 0 and sum to 725.4

500 items: float 75.6%, W3 70.2%, difference +5.4%
  unpaired 95% interval [+0.0%, +10.8%]  |  paired 95% interval [+2.8%, +8.0%]  |  McNemar: 37 items only float got right, 10 only W3 got right, exact p = 0.000

Llama-3.1-8B on one H100, 2,048-token prompt, 4K context:
  BF16      TTFT   33.3 ms | ITL batch 1  4.95 ms | ITL batch 32  9.92 ms ->   3225 tokens/s
  FP8 W8A8  TTFT   16.6 ms | ITL batch 1  2.56 ms | ITL batch 32  7.53 ms ->   4252 tokens/s
  W4A16     TTFT   39.1 ms | ITL batch 1  1.43 ms | ITL batch 32  6.40 ms ->   4999 tokens/s
Serving memory = weights + KV cache + activations (+ ~1-2 GB runtime overhead):
  Llama-3.1-8B BF16, 8K x 16 seqs, BF16 KV     weights   16.1 + KV   17.2 + activations  4.3 =   37.5 GB
  Llama-3.1-8B W4A16, 8K x 16 seqs, FP8 KV     weights    4.3 + KV    8.6 + activations  4.3 =   17.2 GB
  Llama-3.1-70B FP8, 32K x 8 seqs, FP8 KV      weights   70.6 + KV   42.9 + activations  4.3 =  117.8 GB
  Llama-3.1-70B W4A16, 128K x 1 seq, BF16 KV   weights   37.5 + KV   42.9 + activations  0.5 =   81.0 GB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>At 6-bit weights perplexity moves +0.11% while the top token changes at 2.6% of positions; at 4 bits, +3.10% against 12.9% flips. Under 4-bit weights the observed token's loss improves at 39.8% of positions and worsens at 56.0%: +1,887.8 and −1,176.7 nats net to +711.1 — 77% cancellation — while the KL terms, all non-negative, sum to 725.4. On 500 items the float model scores 75.6% and the 3-bit model 70.2%: the unpaired 95% interval for the difference, [+0.0%, +10.8%], cannot exclude zero; the paired one, [+2.8%, +8.0%], can, and McNemar's test (37 items against 10) gives p < 0.001. On an H100, Llama-3.1-8B's TTFT for a 2,048-token prompt is 33.3 ms in BF16, 16.6 ms in FP8 and 39.1 ms in W4A16, while the batch-1 inter-token latency is 4.95, 2.56 and 1.43 ms.</div>

## What the numbers say

**Perplexity is a net of large opposing changes.** The 711-nat increase at 4 bits is what remains of 3,064 nats of movement in both directions. In this model the net happens to track the KL total — the expected increase in loss under the float model's own predictions *is* the KL divergence — but perplexity measures it against the observed tokens only, so it is noisier, label-dependent, and blind to changes among the tokens that weren't observed. Flips show the user-visible change: 2.6% at 6 bits where perplexity reports essentially nothing.

**Paired statistics turn noise into evidence.** The two models answer most items the same way, so their scores are strongly correlated and the variance of the difference, Var(a) + Var(b) − 2 Cov(a, b), is much smaller than the unpaired Var(a) + Var(b). The same 5.4-point gap is inconclusive unpaired and decisive paired. McNemar's test uses only the discordant items — here 37 against 10 — which is where all the information about the difference lives.

**Latency depends on which phase you measure.** W4A16 is the fastest per output token at batch 1 (1.43 ms) and the slowest to the first token (39.1 ms, a compute-bound prefill with dequantization in the inner loop); FP8 halves TTFT and is in between for decoding. A single "speed-up" number without the phase, batch and lengths is meaningless.

**The KV cache is not a rounding error.** Llama-3.1-70B serving 8 sequences of 32K tokens needs 42.9 GB of FP8 KV cache next to 70.6 GB of FP8 weights; a single 128K-token sequence needs as much KV (in BF16) as the W4A16 weights themselves.

<div class="rung" data-r="4" data-t="Reporting a result someone else can reproduce"></div>

## The reporting checklist

| Report | Because |
|---|---|
| Exact base model, revision and the BF16 baseline **you** ran | Published baselines use other harnesses and settings |
| Format details: bits, group size, symmetry, scale dtype, effective bits per weight including metadata | "4-bit" ranges from 4.0 to 5.0 bits per weight ([Chapter 4](./04_granularity.md)) |
| What stayed in high precision (embeddings, lm_head, routers, first/last layers) | It changes both size and quality |
| Calibration data: source, size, sequence length, seed — and that it is disjoint from evaluation data | GPTQ/AWQ/imatrix results move with it |
| KL to BF16 and top-token agreement on fixed text, plus perplexity | Perplexity alone hides damage |
| Task results with harness version, prompts, few-shot setting, decoding, and paired confidence intervals | Differences of a point are usually noise |
| Hardware, engine and version, kernels used, batch, input/output lengths, percentiles | Speed claims don't transfer otherwise |
| Memory at the stated context and batch, KV dtype included | The KV cache often dominates |

## How published comparisons mislead

| Pattern | What to check |
|---|---|
| Comparing against someone else's baseline numbers | Re-run the baseline in the same harness |
| Bits that exclude scales, zero-points or high-precision layers | Compute effective bits per weight for the whole file |
| Perplexity on the calibration distribution (or the calibration text itself) | Disjoint data; KL on held-out text |
| Only perplexity, or only one easy task | KL, flips and harder tasks (math, code, long context) |
| Batch-1 latency as "the" speed-up | Throughput at serving batch, and TTFT |
| Different group sizes compared as if equal | g32 vs g128 is a different bit budget |
| Single-seed sampled generation | Several seeds, or greedy with paired statistics |

<div class="callout pitfall"><span class="ct">Evaluation pitfalls</span><ul><li><b>Evaluating in a different engine than you serve with</b>: kernels change numerics; spot-check in the serving engine.</li><li><b>Mixed chat templates</b> between baseline and quantized runs: an apparent quality change that is really a prompt change.</li><li><b>Truncated contexts</b> in long-context tasks after quantizing the KV cache: measure at the context you deploy.</li><li><b>Reporting the best of several calibration seeds</b> without saying so.</li></ul></div>

<div class="rung" data-r="5" data-t="Where evaluation is going"></div>

## Beyond next-token metrics

Next-token KL is sensitive and cheap, but users experience long generations: errors compound over hundreds of tokens, change reasoning paths, break tool calls and drift in long contexts. Evaluation is moving toward generation-level comparisons with the full-precision model — agreement of final answers on reasoning tasks, edit distance between greedy continuations, success rates on agentic tasks — and toward reporting quality and cost on one curve.

<div class="callout frontier"><span class="ct">Open question</span>Which cheap, label-free measurement best predicts the user-visible difference between a quantized model and its original over long, multi-step interactions — and how many tokens of comparison does it need?</div>

<div class="rung-end"></div>

## Key Takeaways

- Perplexity nets gains against losses over observed tokens; KL to the full-precision model counts every divergence and needs no labels.
- Report top-token agreement too: at 6 bits it moved 2.6% while perplexity moved 0.11%.
- Compare models on the same items with paired statistics; McNemar's test uses the discordant items.
- State the phase, batch and lengths with every speed number; W4A16 can be fastest per token and slowest to the first token.
- Memory is weights + KV + activations + overhead; the KV cache can rival the weights.
- Follow the reporting checklist; distrust comparisons that don't.

## Check yourself

<details class="check"><summary>Why can perplexity stay unchanged while a quantized model's top token changes at 5% of positions?</summary><p>Perplexity averages the change in log-probability of the observed token. Gains at some positions offset losses at others, and changes in the ranking of near-tied candidates barely move the observed token's probability. Flips and KL measure those changes directly.</p></details>

<details class="check"><summary>Two models score 72.0% and 70.8% on 1,000 items. How do you decide whether the difference is real?</summary><p>Pair the items: bootstrap the per-item difference on the same resampled items, and run McNemar's test on the items exactly one model got right. Unpaired intervals (about ±2.8 points each) would almost always be inconclusive.</p></details>

<details class="check"><summary>How much FP8 KV cache does Llama-3.1-70B need for 8 sequences of 32,768 tokens?</summary><p>2 × 80 layers × 8 KV heads × 128 dims × 1 byte = 160 KiB per token; × 32,768 × 8 = 42.9 GB.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Accuracy is Not All You Need | Dutta et al., 2024 | [arXiv:2407.09141](https://arxiv.org/abs/2407.09141) | Flips and KL as quantization metrics |
| llama-perplexity (KL-divergence mode) | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity) | Mean KLD and same-top-token statistics |
| lm-evaluation-harness | EleutherAI | [github.com/EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Downstream tasks with per-item samples |
| Note on the sampling error of the difference between correlated proportions | McNemar, 1947 | [doi:10.1007/BF02295996](https://doi.org/10.1007/BF02295996) | The paired test for two classifiers |
| An Introduction to the Bootstrap | Efron & Tibshirani, 1993 | [doi:10.1201/9780429246593](https://doi.org/10.1201/9780429246593) | Bootstrap confidence intervals |
| vLLM benchmarks | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/en/latest/contributing/benchmarks.html) | TTFT, TPOT and ITL measurement |
| Efficient Memory Management for LLM Serving with PagedAttention | Kwon et al., 2023 | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | KV-cache memory accounting |
