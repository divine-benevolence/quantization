---
title: "Chapter 14 — Mixed Precision and Bit Allocation"
description: "Not every layer deserves the same bits. Per-layer sensitivity analysis, HAWQ's Hessian eigenvalue and trace proxies with Hutchinson estimation, bit allocation as a knapsack and an integer program, HAQ's reinforcement-learning search, Pareto frontiers, and how shipped systems — EXL2, GGUF type mixes, ModelOpt AutoQuantize — allocate bits, with an experiment showing where the additive model holds and where it misleads."
related:
  - { id: mo-mixed, why: "Mixed precision in the optimization atlas." }
  - { id: mo-tools, why: "AutoQuantize and other toolkit searches." }
---

[← Back to Table of Contents](./README.md)

# Chapter 14 — Mixed Precision and Bit Allocation

> *"Bits are a budget. Spend them where the network is listening."*

<div class="rung" data-r="0" data-t="Packing the suitcase by what matters most"></div>

## Who gets the good crayons?

A class has a box of crayons: a few fancy ones with fine points and a lot of thick, blunt ones. They're drawing a big picture together. Who should get the fine-point crayons?

Not everyone needs them. The child colouring the sky is fine with a fat blue crayon — a smudge here or there won't show. The child drawing the faces needs the fine point, because one wobbly line ruins the smile.

**Mixed precision** is handing out the fine-point crayons — the extra bits — to the parts of the network where a small mistake makes the biggest difference, and giving the blunt crayons to the parts that don't mind. The trick is figuring out who's drawing the faces.

<div class="rung" data-r="1" data-t="Sensitivity, budgets and frontiers"></div>

## The picture

Each layer has a **sensitivity**: how much the model's output degrades when that layer is quantized. Each layer has a **size**: how many bits it costs to give it one more bit per weight. Mixed precision chooses a bit-width per layer to minimize the total degradation within a total size budget.

Plot every possible assignment as a point: model size on one axis, error on the other. The best assignments trace a curve — the **Pareto frontier** — below which nothing exists. Uniform bit-widths are a handful of points on or above that frontier; mixed precision finds the rest.

<div class="lab" data-lab="mixed"><noscript>Interactive: 24 layers with different sensitivities and sizes; bits allocated under an average budget, against the uniform-bit-width points and the mixed-precision Pareto frontier.</noscript></div>

<div class="rung" data-r="2" data-t="Measuring sensitivity, and searching"></div>

## Measuring sensitivity

### The practical way: quantize one layer at a time

Quantize only layer $\ell$ at bit-width $b$, keep everything else in full precision, and measure the model's output degradation on a calibration set — KL to the float model for an LLM, task accuracy or output SQNR for a CNN. Repeat for every layer and candidate bit-width. It is embarrassingly parallel, needs no gradients, and measures exactly what you care about. Its cost is $L \times |B|$ evaluations, which for an LLM with hundreds of linear layers is still only minutes per evaluation set.

### HAWQ: second-order proxies

HAWQ replaces measurement with the loss curvature. Under the second-order expansion of [Chapter 8](./08_method_taxonomy.md), quantizing layer $\ell$ increases the loss by about $\tfrac12 \Delta w_\ell^\top \mathbf{H}_\ell \Delta w_\ell$. Three generations:

| Version | Sensitivity proxy | Allocation | Notes | Choose this when |
|---|---|---|---|---|
| **HAWQ** ([2019](https://arxiv.org/abs/1905.03696)) | top Hessian eigenvalue of each block | ordering heuristic | power iteration on Hessian-vector products | Ranking layers quickly |
| **HAWQ-V2** ([2020](https://arxiv.org/abs/1911.03852)) | average Hessian trace × $\|\hat{W} - W\|^2$ | Pareto frontier | trace via Hutchinson; handles activations | You want a principled per-layer error |
| **HAWQ-V3** ([2021](https://arxiv.org/abs/2011.10680)) | same | integer linear program with size, latency or BOPS constraints | integer-only inference, hardware-aware | The constraint is latency on a specific device |

<details class="walk" id="walk-hawq" data-walk="ptq/hawq"><summary>Hessian-aware bit allocation: spend bits where the loss is curved</summary></details>

### HAQ: search with the hardware in the loop

HAQ ([Wang et al., 2019](https://arxiv.org/abs/1811.08886)) trains a reinforcement-learning agent to pick per-layer bit-widths, rewarding accuracy and penalizing *measured* latency or energy from a hardware simulator or the device itself. It captures what proxies miss — real kernels are faster at some widths than others — at the cost of a search that is far more expensive than a proxy.

<details class="walk" id="walk-autoq" data-walk="ptq/autoq"><summary>Searching for bit-widths: propose, measure, reward</summary></details>

## Mixed precision in shipped systems

| System | What varies | How it is chosen | Choose this when |
|---|---|---|---|
| **GGUF `_S` / `_M` / `_L` mixes** | block type per tensor category and layer | hand-written rules in `llama-quant.cpp`: `attn_v` and `ffn_down` get more bits in the first and last eighth of layers and every third layer between; `output.weight` gets Q6_K | Local inference; you pick a file, not a search |
| **EXL2** | bits per layer (and per group within it) to hit any average, e.g. 4.65 | measured per-layer error at candidate widths, then an allocation to the target average | NVIDIA GPU local serving with an exact size target |
| **ModelOpt AutoQuantize** | format per layer (e.g. NVFP4 vs FP8 vs BF16) | gradient-based sensitivity scores, then an effective-bits search | Production NVIDIA deployments |
| **Keep-these-high rules** | lm_head, embeddings, first/last blocks, routers | fixed policy | Everywhere, as a baseline |

<div class="lab" data-lab="ggufmix"><noscript>Interactive: per-tensor GGUF type maps for Q2_K through Q8_0 reproduced from llama-quant.cpp, with average bits.</noscript></div>

<div class="rung" data-r="3" data-t="Hessian traces, and a knapsack"></div>

## The Hessian-weighted error, derived

Model each weight's quantization error as independent uniform noise with variance $s_\ell^2/12$ ([Chapter 3](./03_the_quantization_formula.md)). Then the expected loss increase from quantizing layer $\ell$ at $b$ bits is

$$\mathbb{E}[\Delta\mathcal{L}_\ell] \approx \tfrac12\,\mathbb{E}\left[\Delta w_\ell^\top \mathbf{H}_\ell \Delta w_\ell\right] = \tfrac12 \operatorname{tr}(\mathbf{H}_\ell)\,\frac{s_\ell(b)^2}{12}, \qquad s_\ell(b) \propto 2^{-b},$$

because $\mathbb{E}[\Delta w^\top \mathbf{H} \Delta w] = \operatorname{tr}(\mathbf{H}\,\mathbb{E}[\Delta w \Delta w^\top]) = \sigma^2 \operatorname{tr}(\mathbf{H})$ for independent errors of variance $\sigma^2$. So a layer's sensitivity is its **Hessian trace** times its rounding noise — the HAWQ-V2 proxy — and each extra bit cuts it by a factor of 4.

The trace is computed without forming $\mathbf{H}$, by **Hutchinson's estimator**: for random vectors $v$ with i.i.d. $\pm1$ entries, $\mathbb{E}[v^\top \mathbf{H} v] = \operatorname{tr}(\mathbf{H})$, and $\mathbf{H}v$ is a Hessian-vector product — one extra backward pass through the gradient. A few hundred samples give a stable estimate.

## Allocation is a knapsack

With per-layer errors $\Omega_\ell(b)$ and sizes $n_\ell$, choose $b_\ell \in B$ to

$$\min_{\{b_\ell\}} \sum_\ell \Omega_\ell(b_\ell) \quad \text{subject to} \quad \sum_\ell n_\ell\, b_\ell \le \bar{b} \sum_\ell n_\ell.$$

This is a multiple-choice knapsack problem: NP-hard in general, but with a few dozen layers and five bit-widths it is solved exactly by dynamic programming over the budget, or by an integer linear program (HAWQ-V3). A Lagrangian relaxation — minimize $\Omega_\ell(b) + \lambda n_\ell b$ independently per layer and sweep $\lambda$ — traces the convex hull of the frontier exactly and is what the lab above uses. A greedy "upgrade the best marginal layer" pass is common and not optimal.

<details class="walk" id="walk-exl" data-walk="llmq/exl"><summary>EXL2 and EXL3: any average bit-rate</summary></details>

## Where the additive model holds, and where it misleads

The allocation above assumes errors **add**: that quantizing several layers costs the sum of what each costs alone. The experiment below tests that. It measures one-layer-at-a-time sensitivities in an 8-layer network whose layers have different weight distributions (heavy-tailed layers are harder to quantize), solves the knapsack exactly, and compares the predicted and actual end-to-end SQNR of the uniform and mixed assignments.

<details class="code-fold" markdown="1">
<summary>Sensitivity sweep and exact knapsack bit allocation (43 lines)</summary>

```python
import numpy as np, itertools
rng = np.random.default_rng(0)
widths = [64, 256, 256, 128, 512, 128, 256, 64, 32]               # 8 linear layers with uneven sizes
nus = [30, 3, 30, 4, 30, 30, 2.5, 30]                             # heavy-tailed weights (small nu) are harder to quantize
Ws = [rng.standard_t(nu, (o, i)) / np.sqrt(i) for nu, i, o in zip(nus, widths[:-1], widths[1:])]
X = rng.standard_normal((widths[0], 2048))
def net(Ws, X):
    h = X
    for k, W in enumerate(Ws): h = W @ h if k == len(Ws) - 1 else np.maximum(0, W @ h)
    return h
def q(W, b):                                                       # per-row symmetric, MSE-free min-max
    s = np.abs(W).max(1, keepdims=True) / (2 ** (b - 1) - 1)
    return np.clip(np.round(W / s), -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1) * s
def sqnr(a, ah): return 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
Y = net(Ws, X); sizes = np.array([W.size for W in Ws]); BITS = (3, 4, 5, 6, 8)

# 1. sensitivity: quantize one layer at a time, measure the end-to-end output error power
err = {(l, b): np.mean((Y - net([q(W, b) if k == l else W for k, W in enumerate(Ws)], X)) ** 2)
       for l in range(len(Ws)) for b in BITS}
print("one-layer-at-a-time output SQNR at 4 bits:", " ".join(f"L{l}:{10*np.log10((Y**2).mean()/err[l, 4]):.1f}" for l in range(len(Ws))))

# 2. allocate bits exactly: a knapsack DP over (layer, bit-budget used) minimizing the summed errors
#    — the additive model HAWQ-v3 solves as an integer program
unit = np.gcd.reduce(sizes); cost = sizes // unit
def allocate(budget):
    cap = int(budget * cost.sum()); best = {0: (0.0, [])}
    for l in range(len(Ws)):
        nxt = {}
        for used, (e, bits) in best.items():
            for b in BITS:
                u = used + cost[l] * b
                if u <= cap and (u not in nxt or e + err[l, b] < nxt[u][0]): nxt[u] = (e + err[l, b], bits + [b])
        best = nxt
    e, bits = min(best.values(), key=lambda v: v[0])
    return bits, np.dot(bits, sizes) / sizes.sum()

P = (Y ** 2).mean()
for budget in (4, 5, 6):
    bits, avg = allocate(budget)
    for name, bb in ((f"uniform {budget}-bit", [budget] * len(Ws)), (f"mixed (avg {avg:.2f})", bits)):
        pred = 10 * np.log10(P / sum(err[l, b] for l, b in enumerate(bb)))
        act = sqnr(Y, net([q(W, b) for W, b in zip(Ws, bb)], X))
        print(f"{name:20s} {str(bb):26s} predicted {pred:5.2f} dB   actual {act:5.2f} dB")
```

```text
one-layer-at-a-time output SQNR at 4 bits: L0:21.1 L1:13.8 L2:18.1 L3:15.0 L4:17.6 L5:19.1 L6:11.9 L7:19.5
uniform 4-bit        [4, 4, 4, 4, 4, 4, 4, 4]   predicted  6.96 dB   actual  5.09 dB
mixed (avg 3.97)     [5, 4, 4, 4, 3, 4, 6, 8]   predicted  7.77 dB   actual  7.93 dB
uniform 5-bit        [5, 5, 5, 5, 5, 5, 5, 5]   predicted 12.33 dB   actual 13.30 dB
mixed (avg 4.97)     [5, 5, 5, 5, 4, 5, 8, 8]   predicted 13.40 dB   actual 12.20 dB
uniform 6-bit        [6, 6, 6, 6, 6, 6, 6, 6]   predicted 19.20 dB   actual 19.23 dB
mixed (avg 6.00)     [6, 6, 5, 6, 6, 6, 8, 6]   predicted 19.79 dB   actual 20.23 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>The exact allocation improves the <em>predicted</em> SQNR at every budget (by 0.8, 1.1 and 0.6 dB). The <em>actual</em> results: +2.8 dB at 4 bits, +1.0 dB at 6 bits, but −1.1 dB at 5 bits. The additive model's prediction is off by 1–2 dB in both directions — the same size as the gains it promises when bits are plentiful. Mixed precision pays reliably when sensitivities differ a lot and bits are scarce; at comfortable bit-widths, verify the chosen assignment end to end, and compare it with uniform, before shipping it.</div>

<div class="rung" data-r="4" data-t="Doing a sensitivity sweep"></div>

## A sensitivity sweep in practice

<div class="flow v">
<div class="fn ca"><span class="k">1</span><b>Pick the metric</b>KL to the float model on a few hundred calibration sequences (LLMs); output SQNR or accuracy on a held-out slice (vision).</div>
<div class="fa">→</div>
<div class="fn c1"><span class="k">2</span><b>Sweep layers × bit-widths</b>Quantize one layer (or one tensor category) at a time; record the metric. Parallelize across GPUs.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">3</span><b>Allocate</b>Knapsack/ILP under the size or latency budget; only allow widths your kernels support.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">4</span><b>Verify end to end</b>Quantize with the allocation, measure the real metric, compare against uniform at the same size.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">5</span><b>Refine</b>Swap the worst-measured layers up one width; re-measure. Stop when the gain is within noise.</div>
</div>

```python
# no-run — NVIDIA ModelOpt AutoQuantize: search per-layer formats under an effective-bits budget
import modelopt.torch.quantization as mtq
model, search_state = mtq.auto_quantize(
    model,
    constraints={"effective_bits": 4.8},
    quantization_formats=[mtq.NVFP4_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG],
    data_loader=calib_loader, forward_step=lambda m, b: m(**b), loss_func=lambda out, b: out.loss,
)
```

<div class="callout pitfall"><span class="ct">Mixed-precision pitfalls</span><ul><li><b>Widths without kernels.</b> A 5-bit layer stored as 5 bits but executed by a dequantize-to-FP16 fallback can be slower than a uniform 4-bit model. Allocate only over widths your runtime executes natively.</li><li><b>Sensitivity measured with the wrong metric.</b> Perplexity-based sweeps under-weight layers whose damage shows up as KL or task errors (Chapter 48).</li><li><b>Interaction effects.</b> Errors are not additive; always verify the final assignment end to end.</li></ul></div>

<div class="rung" data-r="5" data-t="Allocation beyond per-layer bits"></div>

## Where allocation is heading

- **Format allocation, not just bits.** On Blackwell the choice is NVFP4 vs FP8 vs BF16 per layer, with very different kernel speeds; AutoQuantize-style searches optimize accuracy against effective bits and measured speed together.
- **Finer than layers.** EXL2 varies bits within a layer; IQ-quants with an importance matrix weight error per input column; MoE models allocate per expert by routing frequency.
- **Nested precisions.** Matryoshka quantization trains one checkpoint whose most-significant bits form good 4- and 2-bit models, so precision can be chosen per layer at load time without re-quantizing ([arXiv:2502.06786](https://arxiv.org/abs/2502.06786); [MatGPTQ](https://arxiv.org/abs/2602.03537)).

<div class="callout frontier"><span class="ct">Open question</span>The additive, independent-error model behind every allocator is visibly wrong by a decibel or two — enough to reverse small gains. Cheap models of how quantization errors in different layers interact would make allocation reliable at the bit-widths where most deployments live.</div>

<div class="rung-end"></div>

## Key Takeaways

- Mixed precision minimizes total degradation under a size or latency budget by giving sensitive layers more bits.
- Sensitivity can be measured directly (quantize one layer at a time) or estimated by the Hessian trace times rounding noise, computed with Hutchinson's estimator.
- Allocation is a multiple-choice knapsack: exact by DP or ILP for realistic sizes; greedy is not optimal.
- The additive error model is accurate to only a decibel or two; gains are reliable when bits are scarce and sensitivities uneven, and must be verified end to end otherwise.
- Shipped systems allocate coarsely and well: GGUF's type mixes, EXL2's bit search, ModelOpt's AutoQuantize, and keep-these-high rules for embeddings, lm_head and routers.

## Check yourself

<details class="check"><summary>Why does Hutchinson's estimator give the Hessian trace?</summary><p>For $v$ with i.i.d. zero-mean, unit-variance entries, $\mathbb{E}[v^\top H v] = \sum_{ij} H_{ij}\mathbb{E}[v_i v_j] = \sum_i H_{ii} = \operatorname{tr}(H)$.</p></details>

<details class="check"><summary>A layer's sensitivity at 4 bits is 0.02 and the model allows 3–8 bits. What does the uniform-noise model predict at 3 and 5 bits?</summary><p>Each bit scales the noise power by 4: about 0.08 at 3 bits and 0.005 at 5 bits.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| HAWQ: Hessian AWare Quantization | Dong et al., 2019 | [arXiv:1905.03696](https://arxiv.org/abs/1905.03696) | Top-eigenvalue sensitivity |
| HAWQ-V2: Hessian Aware trace-Weighted Quantization | Dong et al., 2020 | [arXiv:1911.03852](https://arxiv.org/abs/1911.03852) | Trace-based sensitivity, Hutchinson, Pareto frontier |
| HAWQ-V3: Dyadic Neural Network Quantization | Yao et al., 2021 | [arXiv:2011.10680](https://arxiv.org/abs/2011.10680) | ILP bit allocation with hardware constraints |
| HAQ: Hardware-Aware Automated Quantization | Wang et al., 2019 | [arXiv:1811.08886](https://arxiv.org/abs/1811.08886) | RL search with hardware feedback |
| A stochastic estimator of the trace of the influence matrix | Hutchinson, 1990 | [doi:10.1080/03610919008812866](https://doi.org/10.1080/03610919008812866) | Trace estimation from matrix-vector products |
| llama.cpp `src/llama-quant.cpp` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp) | GGUF type-mix rules |
| ExLlamaV2 / V3 | turboderp | [github.com/turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | Per-layer bit allocation to a target average |
| TensorRT Model Optimizer: AutoQuantize | NVIDIA | [nvidia.github.io/Model-Optimizer](https://nvidia.github.io/Model-Optimizer/) | Format search under an effective-bits constraint |
| Matryoshka Quantization | Nair et al., 2025 | [arXiv:2502.06786](https://arxiv.org/abs/2502.06786) | Nested precisions in one checkpoint |
| MatGPTQ: Post-Training Matryoshka Quantization | 2026 | [arXiv:2602.03537](https://arxiv.org/abs/2602.03537) | One-shot nested PTQ |
