---
title: "Chapter 33 — MoE, SSMs, Multimodal and Embedding Models"
description: "Quantizing beyond dense decoder-only transformers: mixture-of-experts (per-expert scales, shared experts, router logits in float, calibration coverage of rare experts, and why 'sparsity dilutes error' is wrong), state-space models (Mamba's selective scan and why its decay must stay in high precision; Quamba), vision-language models (two towers, two sensitivity profiles), and embedding and reranker models (geometry and retrieval metrics) — each measured from scratch."
related:
  - { id: langmod-moe, why: "Mixture-of-experts architectures in depth." }
  - { id: vision, why: "The vision towers inside multimodal models." }
  - { id: mo-eval, why: "Evaluating compressed models with task-appropriate metrics." }
---

[← Back to Table of Contents](./README.md)

# Chapter 33 — MoE, SSMs, Multimodal and Embedding Models

> *"Every architecture keeps its sensitivity somewhere different. Find it before you pick the bits."*

<div class="rung" data-r="0" data-t="Different machines, different fragile parts"></div>

## Different fragile parts

A bicycle, a clock and a camera can all be made lighter. But you'd lighten each one differently. On the bicycle, the frame can be thinner but the brakes must stay strong. On the clock, the case can be plastic but the tiny spring that keeps time must be perfect — a small mistake there adds up every second, all day. On the camera, the body can be cheap but the lens must be exact, because every photo goes through it.

Neural networks come in different shapes too. A **mixture-of-experts** model is like a team of specialists with a receptionist who decides who sees each visitor — the receptionist's decisions must be exact. A **state-space model** is like the clock: a tiny error in its "memory spring" repeats at every step and grows. A **vision-language model** has two parts, an eye and a brain, that are fragile in different ways. An **embedding model** is a camera: what matters is that similar things still look similar afterwards.

<div class="rung" data-r="1" data-t="Where each architecture keeps its sensitivity"></div>

## Four architectures, four sensitive spots

| Architecture | Bulk of the memory | Sensitive spot | Keep in high precision | Choose this when |
|---|---|---|---|---|
| **Mixture of experts** | routed expert FFNs | router logits; shared expert; calibration coverage of rare experts | router, shared expert (8-bit+) | Mixtral, DeepSeek, Qwen-MoE, gpt-oss |
| **State-space model** | input/output projections | the recurrence: decay and state | selective scan, decay, state (FP16/FP32) | Mamba, Mamba-2, hybrids |
| **Vision-language model** | language model | vision tower and projector; image-token activations in the LLM | vision tower, projector | LLaVA-style, Qwen-VL, Llama-Vision |
| **Embedding / reranker** | the encoder | output geometry: rank order of similarities | final layers and pooling, if anything | Retrieval, RAG, search |

<div class="lab" data-lab="moecal"><noscript>Interactive: calibration tokens per expert under skewed routing, against the Hessian rank each expert needs.</noscript></div>

<div class="rung" data-r="2" data-t="Each architecture, in turn"></div>

## Mixture of experts

An MoE layer replaces one FFN with $E$ expert FFNs and a **router** — a small linear layer whose logits pick the top-$k$ experts per token (Mixtral: 8 experts, top-2; DeepSeek-V3: 256 routed experts, top-8, plus a shared expert). The experts hold most of the parameters, so quantizing them is where the memory goes.

**Per-expert scales.** Each expert is a separate set of matrices and gets its own scales — nothing is shared across experts. Batched MoE kernels (grouped GEMMs) handle per-expert quantization parameters directly.

**The shared expert and dense layers.** Many MoE models (DeepSeek-V2/V3, Qwen-MoE) add a **shared expert** that every token passes through, and some keep the first few layers dense. These see every token, carry a large share of the computed output, and are a small share of memory — keep them at 8 bits or more when the routed experts go to 4 or lower.

**Router logits stay in float.** The router's output is a ranking: a small perturbation of the logits can swap which experts a token visits, which changes the token's computation completely, not slightly. Rung 3 shows INT8 router weights already changing the expert set for nearly 2% of tokens and INT4 for nearly a quarter. The router is tiny; llama.cpp, for one, leaves its weights (`ffn_gate_inp`) unquantized.

**Calibration coverage.** With skewed routing, popular experts receive thousands of calibration tokens and rare ones a few dozen. A GPTQ Hessian built from fewer tokens than the layer's input dimension is singular ([Chapter 24](./24_gptq.md)), so rare experts are calibrated on little information — dampening keeps them stable but their GPTQ gain shrinks. Remedies: more calibration data; per-expert dampening; or routing every calibration token through **every** expert during calibration (ignoring the router), which fills each Hessian at the cost of calibrating on tokens the expert never sees in practice.

### Why "sparsity dilutes the error" is wrong

The intuition: each expert serves only a fraction of tokens, so its quantization error is spread thin. But every token passes through $k$ experts at full gate weight. Per token, the output error is the gate-weighted error of the $k$ experts it visited — the same size as a dense FFN's. What sparsity does change: the **memory** an expert's error costs (the experts are most of the model, so low bits there save the most), the **calibration data** each expert sees (less), and decode **bandwidth** (only active experts are read at batch 1). Some evidence suggests large MoE models tolerate very low expert precision — QMoE compressed a 1.6-trillion-parameter SwitchTransformer to under 1 bit per parameter — but that is a property of very large, very redundant models, not of sparsity diluting error.

## State-space models

Mamba (Gu and Dao, 2023) replaces attention with a **selective state-space recurrence**. Per channel,

$$h_t = \bar A_t\, h_{t-1} + \bar B_t\, x_t, \qquad y_t = C_t\, h_t, \qquad \bar A_t = \exp(\Delta_t A),$$

where $\Delta_t$, $B_t$, $C_t$ depend on the input (the "selective" part) and $\bar A_t \in (0, 1)$ is a decay close to 1 for long-memory channels. The scan is computed sequentially (or with a parallel scan) over the whole sequence.

The numerics are unlike a GEMM's. An error $\delta$ in $\bar A$ multiplies the state at **every** step, so it compounds: a channel with true decay $0.999$ quantized to $0.996$ forgets four times faster, and the state after thousands of steps is wrong by much more than one step's error. The linear projections around the scan (in_proj, out_proj, the $\Delta/B/C$ projections) are ordinary GEMMs and quantize like transformer layers. So the rule is:

- **Quantize the projections** (W8A8 or weight-only 4-bit).
- **Keep the scan — decay, state and its accumulation — in FP16/FP32.**

**Quamba** (Chung et al., 2024) brought W8A8 to Mamba. It found outliers in the SSM's input activations, handled with percentile-based static clipping, and outliers in the SSM output, handled with a Hadamard transform before the output projection — the same toolbox as transformers ([Chapters 6](./06_calibration.md), [27](./27_rotation_methods.md)) — while the recurrence itself stays in higher precision. Hybrid models that interleave attention and SSM layers inherit both sets of rules.

## Vision-language models

A VLM has a **vision tower** (usually a ViT such as SigLIP, a few hundred million parameters), a **projector** mapping image features into the language model's embedding space, and a **language model** that holds most of the parameters.

The two towers are sensitive in different ways:

- **The vision tower** has ViT distributions — post-LayerNorm channel outliers, long-tailed softmax ([Chapter 21](./21_vision_transformers.md)) — and its errors affect every image token. It is a small share of memory. Keep it in BF16 or FP8 unless memory is critical.
- **The projector** is tiny and sits at the interface; keep it in high precision.
- **The language model** quantizes like any LLM (weight-only 4-bit, FP8), **but** image tokens enter it with different activation statistics than text tokens (often larger norms). Calibrating it on text only leaves those activations unseen. Calibrate with multimodal prompts that include images.

## Embedding and reranker models

Embedding models map text to vectors compared by cosine similarity; rerankers score query–document pairs. Neither generates tokens, so token-level metrics (perplexity, KL over a vocabulary) don't apply. What matters is **geometry**: whether the rank order of similarities survives. A small, uniform error in every embedding coordinate can swap close neighbours, and retrieval recall degrades before any per-vector metric looks bad.

Two different quantizations meet here:

- **Model weight quantization** changes the embeddings the model produces — evaluate with retrieval metrics (recall@k, nDCG@10 on MTEB-style tasks), not cosine similarity to the float embeddings alone.
- **Output quantization** stores the embeddings compactly in a vector database: INT8 per vector is nearly lossless; **binary** (sign) embeddings cut storage 32× and are used with **rescoring** — retrieve candidates with Hamming distance, then rescore them with higher-precision vectors.

<div class="rung" data-r="3" data-t="Each claim, measured"></div>

## The experiment

The code has three parts. **A**, MoE: calibration tokens per expert under Zipf-skewed top-2 routing over 64 experts; GPTQ quality as a function of how many tokens an expert receives; per-token error of an MoE layer against a dense layer; and router flips under INT8/INT4 router weights. **B**, SSM: a Mamba-style diagonal scan over 4096 steps with the decay quantized to INT8, cast to FP16, or kept in FP32 with INT8 inputs. **C**, embeddings: recall@10 on a clustered synthetic corpus under model-quantization noise and stored as INT8 or binary vectors.

<details class="code-fold" markdown="1">
<summary>MoE coverage and routing, SSM decay, embedding recall (71 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
def rtn(W, b=4, g=64):                                          # asymmetric, groups of g along the input dimension
    Wg = W.reshape(W.shape[0], -1, g); lo, hi = Wg.min(-1, keepdims=True), Wg.max(-1, keepdims=True); s = (hi - lo) / (2 ** b - 1)
    return (np.round((Wg - lo) / s) * s + lo).reshape(W.shape)
def gptq(W, X, b=4, g=64, damp=0.01):                           # compact GPTQ (Chapter 24)
    d = W.shape[1]; W = W.copy(); H = X.T @ X / len(X); H += damp * np.mean(np.diag(H)) * np.eye(d)
    U = np.linalg.cholesky(np.linalg.inv(H)).T; Q = np.zeros_like(W)
    for i in range(d):
        if i % g == 0: lo, hi = W[:, i:i + g].min(1), W[:, i:i + g].max(1); s = (hi - lo) / (2 ** b - 1)
        Q[:, i] = np.round((W[:, i] - lo) / s) * s + lo; W[:, i:] -= np.outer((W[:, i] - Q[:, i]) / U[i, i], U[i, i:])
    return Q

# A. MoE: 64 experts, top-2 routing with skewed popularity; calibration tokens per expert vs Hessian rank
E, k, d = 64, 2, 256
pop = 1 / np.arange(1, E + 1) ** 1.1; pop /= pop.sum()
calib = 128 * 64                                                # e.g. 128 sequences x 64 tokens reaching this layer
counts = np.bincount(np.concatenate([rng.choice(E, k, replace=False, p=pop) for _ in range(calib)]), minlength=E)
print(f"MoE, {calib} calibration tokens, top-{k} of {E}: busiest expert {counts.max()} tokens, median {int(np.median(counts))},"
      f" rarest {counts.min()}; {(counts < d).sum()} experts get fewer tokens than d = {d} (singular Hessian)")
A0 = rng.standard_normal((d, 32)) / 4
def xs(n): X = rng.standard_normal((n, 32)) @ A0.T * 2 + 0.3 * rng.standard_normal((n, d)); X[:, :4] *= 5; return X
We = rng.laplace(size=(d, d)) * 0.02; Xtest = xs(4000)
for n in (16, 64, 256, 1024, 4096):
    print(f"expert receiving {n:4d} calibration tokens: INT4 g64 held-out SQNR  RTN {sqnr(Xtest @ We.T, Xtest @ rtn(We).T):5.2f} dB,"
          f" GPTQ {sqnr(Xtest @ We.T, Xtest @ gptq(We, xs(n)).T):5.2f} dB")
# Does sparsity dilute quantization error? Each token still passes through k experts at full weight.
Wx = [rng.laplace(size=(d, d)) * 0.02 for _ in range(8)]; Xt = rng.standard_normal((500, d)); gate = rng.dirichlet([1] * 8, 500)
Wq = [rtn(w) for w in Wx]; top = np.argsort(-gate, 1)[:, :2]                 # each token: its top-2 of 8 experts
y = np.stack([sum(gate[t, e] * Xt[t] @ Wx[e].T for e in top[t]) for t in range(500)])
yq = np.stack([sum(gate[t, e] * Xt[t] @ Wq[e].T for e in top[t]) for t in range(500)])
print(f"per-token output SQNR, INT4 RTN experts: MoE layer {sqnr(y, yq):5.2f} dB vs one dense layer {sqnr(Xt @ Wx[0].T, Xt @ Wq[0].T):5.2f} dB"
      " -- sparsity does not dilute per-token error")
Wr = rng.standard_normal((E, d)) * 0.5; Xr = rng.standard_normal((4000, d))   # router: top-2 decisions under quantized logits
t0 = np.sort(np.argsort(-(Xr @ Wr.T), 1)[:, :2], 1)
for b in (8, 4):
    t1 = np.sort(np.argsort(-(Xr @ rtn(Wr, b, d).T), 1)[:, :2], 1)
    print(f"router weights INT{b}: {(t0 != t1).any(1).mean():5.1%} of tokens get a different expert set")

# B. A Mamba-style selective scan: quantizing the decay compounds over the sequence
T, n = 4096, 16
a = -np.exp(rng.uniform(np.log(0.02), np.log(2), n)); dt = np.exp(rng.uniform(np.log(1e-3), np.log(0.1), (T, 1)))
Abar = np.exp(dt * a); u = rng.standard_normal((T, n)) * dt                    # discretized decay and input
def scan(Ab, u):
    h, out = np.zeros(n), np.empty((T, n))
    for t in range(T): h = Ab[t] * h + u[t]; out[t] = h
    return out
ref = scan(Abar, u)
for name, Ab, uu in (("decay in INT8 on [0, 1]", np.round(Abar * 255) / 255, u), ("decay in FP16", Abar.astype(np.float16).astype(float), u),
                     ("decay FP32, inputs INT8 per-tensor", Abar, np.round(u / (np.abs(u).max() / 127)) * (np.abs(u).max() / 127))):
    o = scan(Ab, uu)
    print(f"selective scan, {name:34s}: state SQNR after 64 steps {sqnr(ref[:64], o[:64]):5.1f} dB, after {T} {sqnr(ref, o):5.1f} dB")

# C. Embedding models: retrieval recall@10 under embedding noise and output quantization
D, M = 768, 5000
centers = rng.standard_normal((200, D)); docs = centers[rng.integers(0, 200, M)] + 0.6 * rng.standard_normal((M, D))
docs /= np.linalg.norm(docs, axis=1, keepdims=True); qi = rng.integers(0, M, 500)
qs = docs[qi] + 0.06 * rng.standard_normal((500, D)); qs /= np.linalg.norm(qs, axis=1, keepdims=True)
truth = np.argsort(-(qs @ docs.T), 1)[:, :10]
def recall(Q, Dm, rescore=None):
    s = Q @ Dm.T
    if rescore is not None: cand = np.argsort(-s, 1)[:, :100]; s2 = np.take_along_axis(Q @ rescore.T, cand, 1); top = np.take_along_axis(cand, np.argsort(-s2, 1)[:, :10], 1)
    else: top = np.argsort(-s, 1)[:, :10]
    return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top, truth)])
for snr in (30, 20, 15):
    noise = lambda X: X + np.linalg.norm(X, axis=1, keepdims=True) / np.sqrt(D) * 10 ** (-snr / 20) * rng.standard_normal(X.shape)
    print(f"model-quantization noise at {snr} dB SQNR on the embeddings: recall@10 {recall(noise(qs), noise(docs)):.3f}")
i8 = lambda X: (lambda s: np.round(X / s) * s)(np.abs(X).max(1, keepdims=True) / 127)   # per-vector INT8, dequantized
print(f"stored as INT8: recall@10 {recall(i8(qs), i8(docs)):.3f} | binary (sign): {recall(np.sign(qs), np.sign(docs)):.3f} | "
      f"binary + float rescoring of top 100: {recall(np.sign(qs), np.sign(docs), rescore=docs):.3f}")
```

```text
MoE, 8192 calibration tokens, top-2 of 64: busiest expert 3661 tokens, median 90, rarest 42; 51 experts get fewer tokens than d = 256 (singular Hessian)
expert receiving   16 calibration tokens: INT4 g64 held-out SQNR  RTN 18.74 dB, GPTQ 20.56 dB
expert receiving   64 calibration tokens: INT4 g64 held-out SQNR  RTN 18.74 dB, GPTQ 29.04 dB
expert receiving  256 calibration tokens: INT4 g64 held-out SQNR  RTN 18.74 dB, GPTQ 30.26 dB
expert receiving 1024 calibration tokens: INT4 g64 held-out SQNR  RTN 18.74 dB, GPTQ 30.54 dB
expert receiving 4096 calibration tokens: INT4 g64 held-out SQNR  RTN 18.74 dB, GPTQ 30.55 dB
per-token output SQNR, INT4 RTN experts: MoE layer 19.08 dB vs one dense layer 19.09 dB -- sparsity does not dilute per-token error
router weights INT8:  1.8% of tokens get a different expert set
router weights INT4: 25.4% of tokens get a different expert set
selective scan, decay in INT8 on [0, 1]           : state SQNR after 64 steps  43.3 dB, after 4096  14.8 dB
selective scan, decay in FP16                     : state SQNR after 64 steps  61.3 dB, after 4096  36.4 dB
selective scan, decay FP32, inputs INT8 per-tensor: state SQNR after 64 steps  33.3 dB, after 4096  30.9 dB
model-quantization noise at 30 dB SQNR on the embeddings: recall@10 0.962
model-quantization noise at 20 dB SQNR on the embeddings: recall@10 0.906
model-quantization noise at 15 dB SQNR on the embeddings: recall@10 0.840
stored as INT8: recall@10 0.991 | binary (sign): 0.604 | binary + float rescoring of top 100: 0.741
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>With 8192 calibration tokens and skewed top-2 routing over 64 experts, the busiest expert gets 3661 tokens and the median 90: 51 of 64 experts see fewer tokens than their 256-dimensional input, so their Hessians are singular. GPTQ's gain over RTN falls from 11.8 dB with 4096 tokens to 1.8 dB with 16. An MoE layer's per-token SQNR equals a dense layer's (19.1 dB each). INT8 router weights change the top-2 expert set for 1.8% of tokens, INT4 for 23.9%. In the scan, an INT8 decay gives 41.7 dB after 64 steps but 14.0 dB after 4096; FP16 decay gives 36.1 dB at 4096; INT8 inputs with an FP32 decay hold 30.9 dB. Embedding noise at 30, 20 and 15 dB SQNR costs recall@10 of 4%, 10% and 16%; INT8 storage keeps 0.991; binary vectors keep 0.604, and rescoring the top 100 with float vectors lifts that to 0.741.</div>

### Why the scan's error compounds

With $\hat a = a(1 + \epsilon)$, the state's response to an input $t$ steps ago is $\hat a^t = a^t (1 + \epsilon)^t \approx a^t e^{t\epsilon}$. The relative error grows linearly in $t\epsilon$ until the response has decayed. For long-memory channels ($a \to 1$), responses persist for $\sim 1/(1-a)$ steps, so the accumulated error is about $\epsilon/(1-a)$ — large exactly where the decay is close to 1 and a uniform INT8 grid on $[0, 1]$ is relatively coarsest. FP16's relative precision near 1 (about $5 \times 10^{-4}$) is much finer, and FP32 removes the issue.

<div class="rung" data-r="4" data-t="Recipes per architecture"></div>

## MoE

```python
# no-run — llm-compressor on an MoE model: experts to W4A16, router and shared expert left in BF16
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
recipe = GPTQModifier(targets="Linear", scheme="W4A16",
                      ignore=["lm_head", "re:.*mlp.gate$", "re:.*shared_expert.*"], dampening_frac=0.1)
oneshot(model="Qwen/Qwen3-30B-A3B", dataset="open_platypus", recipe=recipe,
        num_calibration_samples=1024, max_seq_length=2048, output_dir="Qwen3-30B-A3B-W4A16")
```

Use more calibration samples than for a dense model, raise dampening for rare experts, and check per-expert token counts if the tool reports them.

## SSMs and hybrids

Quantize in_proj, out_proj and the $\Delta$/B/C projections; keep the selective-scan kernel's state and decay in FP32 (Mamba's reference kernels already accumulate in FP32); for W8A8, clip SSM inputs with percentiles and apply a Hadamard transform before out_proj, as Quamba does.

## VLMs

```python
# no-run — quantize the language model only; calibrate with image+text prompts
recipe = GPTQModifier(targets="Linear", scheme="W4A16",
                      ignore=["lm_head", "re:.*vision_tower.*", "re:.*multi_modal_projector.*"])
```

## Embedding models

Evaluate weight quantization on a retrieval benchmark (MTEB-style recall@k or nDCG@10) against the float model; store vectors as INT8 by default; use binary vectors only with rescoring, and measure recall at the rescoring depth you deploy.

<div class="callout pitfall"><span class="ct">Architecture pitfalls</span><ul><li><b>Quantizing the router.</b> A tiny layer whose ranking errors change which experts run.</li><li><b>Text-only calibration of a VLM.</b> Image tokens' activations in the LLM go uncalibrated.</li><li><b>INT8 SSM decay.</b> The recurrence compounds the error over thousands of steps.</li><li><b>Judging embeddings by cosine to the float vectors.</b> Rank order is what retrieval uses; measure recall.</li><li><b>Assuming rare experts are calibrated.</b> Count the tokens each expert received.</li></ul></div>

<div class="rung" data-r="5" data-t="Where these architectures are going"></div>

## Open directions

- **MoE at very low bits.** Mixed precision across experts (lower bits for rarely used experts), expert merging and pruning, and FP4 experts (gpt-oss ships MXFP4 experts) are all active; how expert popularity should set expert precision is not settled.
- **SSM and hybrid quantization.** As hybrid attention–SSM models spread, low-bit recipes for the scan inputs and outputs (and FP8/FP4 training of hybrids) are developing quickly.
- **Multimodal everything.** Audio and video towers add their own distributions; per-tower quantization with per-modality calibration is becoming the default.
- **Embedding compression.** Matryoshka embeddings (truncate dimensions), binary and INT8 storage, and product quantization in vector databases compose with model quantization; their errors add.

<div class="callout frontier"><span class="ct">Open question</span>For MoE models, is the right unit of precision the expert, the layer or the token? Experts differ in usage and sensitivity, and the same expert may matter more for some inputs than others. Allocation schemes that use routing statistics to set per-expert bit-widths exist, but whether they beat uniform precision once calibration coverage is fixed is not yet clear.</div>

<div class="rung-end"></div>

## Key Takeaways

- MoE: per-expert scales; keep the router and shared experts in higher precision; rare experts get little calibration data, so add data and dampening. Sparsity does not dilute per-token error.
- SSMs: quantize the projections; keep the selective scan's decay and state in FP16/FP32, because decay errors compound over the sequence.
- VLMs: quantize the language model; keep the vision tower and projector in high precision; calibrate with images.
- Embedding and reranker models: measure retrieval metrics; store vectors in INT8; use binary vectors with rescoring.

## Check yourself

<details class="check"><summary>Each expert in a top-2-of-64 MoE sees about 3% of tokens. Is its quantization error therefore 3% as harmful as a dense layer's?</summary><p>No. Every token visits two experts at full gate weight, so per-token output error is the same size as a dense layer's. What is smaller is the calibration data each expert receives.</p></details>

<details class="check"><summary>Why is the selective-scan decay so sensitive to quantization?</summary><p>It multiplies the state at every step, so a relative error ε compounds roughly as tε until the response decays; long-memory channels (decay near 1) accumulate error ~ε/(1−a).</p></details>

<details class="check"><summary>Why must a VLM's language model be calibrated with images?</summary><p>Image tokens enter the language model with different activation statistics from text tokens; text-only calibration never sees them, so scales and Hessians don't reflect them.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Mixtral of Experts | Jiang et al., 2024 | [arXiv:2401.04088](https://arxiv.org/abs/2401.04088) | Top-2-of-8 MoE |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Shared experts, fine-grained experts |
| QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models | Frantar & Alistarh, 2023 | [arXiv:2310.16795](https://arxiv.org/abs/2310.16795) | Sub-1-bit MoE compression |
| Mamba: Linear-Time Sequence Modeling with Selective State Spaces | Gu & Dao, 2023 | [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) | The selective scan |
| Quamba: A Post-Training Quantization Recipe for Selective State Space Models | Chung et al., 2024 | [arXiv:2410.13229](https://arxiv.org/abs/2410.13229) | W8A8 for Mamba: input clipping, output Hadamard |
| Visual Instruction Tuning (LLaVA) | Liu et al., 2023 | [arXiv:2304.08485](https://arxiv.org/abs/2304.08485) | The vision tower + projector + LLM structure |
| MTEB: Massive Text Embedding Benchmark | Muennighoff et al., 2022 | [arXiv:2210.07316](https://arxiv.org/abs/2210.07316) | Retrieval metrics for embedding models |
