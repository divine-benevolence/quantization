---
title: "Chapter 25 — AWQ"
description: "Activation-aware weight quantization: why protecting the ~1% of weight channels with the largest activations recovers most of the 4-bit loss, why per-channel scaling is an exact similarity transform that folds into the previous layer, the error analysis behind the scale-exponent search and the clipping search, why AWQ needs no backward pass or Hessian, GEMM vs GEMV kernels, AutoAWQ and llm-compressor, and where AWQ and GPTQ disagree — reproduced from scratch."
related:
  - { id: mo-ptq, why: "AWQ in the model-optimization guide's PTQ chapter." }
  - { id: mo-outliers, why: "The activation outliers AWQ exploits." }
  - { id: langmod-qtech, why: "AWQ among LLM quantization techniques." }
---

[← Back to Table of Contents](./README.md)

# Chapter 25 — AWQ

> *"The important weights are the ones that meet the loudest inputs — and you can protect them without storing a single extra bit."*

<div class="rung" data-r="0" data-t="Write the important words bigger"></div>

## The smudgy copier

You are copying a recipe on an old, smudgy copier. Every word comes out a little blurred. Most words survive — "stir", "bowl", "oven" are still readable. But one word matters enormously: the amount of salt. If "1 teaspoon" smudges into "7 teaspoons", the cake is ruined.

You can't fix the copier. But you can **write the important words bigger before copying**. A big "1 teaspoon" survives the same smudge that wrecks a small one. Then, when you read the copy, you remember that those words were written big and read them at normal size.

How do you know which words matter? You watch how the recipe is *used*: the words the cook reads most often and most carefully are the important ones.

AWQ does exactly this. A layer's weights get blurred by rounding. A few weights matter far more than the others — the ones multiplied by the **loudest inputs**. AWQ makes those weights bigger before rounding, so the rounding barely hurts them, and shrinks their inputs by the same amount, so the answer doesn't change. It finds them by watching real inputs flow through the layer.

<div class="rung" data-r="1" data-t="Salient channels and the scaling trick"></div>

## The observation

Lin et al. (2023) observed that in an LLM's linear layers, keeping just **~1% of the weight channels** in FP16 recovers most of the loss of 4-bit round-to-nearest — **if** those channels are chosen by the magnitude of their **input activations**. Choosing them by weight magnitude, or at random, does almost nothing. The reason: a weight's contribution to the output error is its rounding error *times its input*; the channels that see the largest inputs amplify their rounding errors the most.

Keeping a mixed-precision 1% is awkward for kernels. AWQ's contribution is a way to get the same protection **without mixed precision**: scale those channels up before quantization.

<div class="mapping">
<div class="m-h"><span>In the story</span><span></span><span>In the layer</span></div>
<div><span class="m-s">the smudge</span><span class="m-a">→</span><span class="m-t">rounding error, about half a quantization step</span></div>
<div><span class="m-s">the important words</span><span class="m-a">→</span><span class="m-t">weight columns that multiply the largest-magnitude input channels</span></div>
<div><span class="m-s">writing them bigger</span><span class="m-a">→</span><span class="m-t">multiplying those columns by $s_j > 1$ before quantization</span></div>
<div><span class="m-s">reading them at normal size</span><span class="m-a">→</span><span class="m-t">dividing the inputs by $s_j$ — folded into the previous layer, free</span></div>
<div><span class="m-s">watching the cook</span><span class="m-a">→</span><span class="m-t">average activation magnitudes from a small calibration set</span></div>
</div>

<div class="lab" data-lab="awq"><noscript>Interactive: AWQ's output error against the scaling exponent α, against keeping the top 1% of channels in FP16.</noscript></div>

<div class="rung" data-r="2" data-t="Why scaling works, and how AWQ searches"></div>

## Per-channel scaling is an exact similarity transform

For any positive vector $s$ over input channels,

$$Y = W X = \big(W \operatorname{diag}(s)\big)\big(\operatorname{diag}(s)^{-1} X\big).$$

In float, nothing changes. AWQ quantizes the scaled weight $W\operatorname{diag}(s)$ and feeds it the scaled input $\operatorname{diag}(s)^{-1} X$. The division by $s$ is **folded into whatever produces $X$**:

| Layer being quantized | Its input comes from | Where $1/s$ is folded | Choose this when |
|---|---|---|---|
| `q_proj`, `k_proj`, `v_proj` | the attention RMSNorm/LayerNorm | the norm's weight $\gamma$ | Always available |
| `gate_proj`, `up_proj` | the MLP RMSNorm/LayerNorm | the norm's weight $\gamma$ | Always available |
| `down_proj` | $\operatorname{act}(\text{gate}) \odot \text{up}$ | `up_proj`'s output rows | Gated MLPs (the product is linear in `up`) |
| `o_proj` | attention output, i.e. `v_proj`'s output mixed by attention | `v_proj`'s output rows | Only when head dimensions line up (no GQA mismatch) |

So the protection costs **nothing at inference**: no extra bits, no mixed-precision kernel, no extra operation.

## The error analysis

Consider one group of weights sharing a step $\Delta = \max|w|/2^{b-1}$. Rounding leaves each weight with an error of up to $\Delta/2$, and weight $w_j$ contributes $\Delta \cdot \text{RE}_j \cdot x_j$ to the output error, where $\text{RE}_j$ is its rounding error in units of the step. Scale channel $j$ by $s_j > 1$:

$$\underbrace{Q(w_j s_j)}_{\text{step } \Delta'}\cdot \frac{x_j}{s_j} \;\Rightarrow\; \text{error} \approx \Delta' \cdot \text{RE}_j \cdot \frac{x_j}{s_j}.$$

The error ratio against unscaled RTN is $\dfrac{\Delta'}{\Delta} \cdot \dfrac{1}{s_j}$. If the scaled weight does not become the group's maximum, $\Delta' = \Delta$ and channel $j$'s error falls by $s_j$. Push $s_j$ too far and $w_j s_j$ **becomes** the group maximum: $\Delta'$ grows, and every other weight in the group gets coarser. There is an optimum between "scale nothing" and "scale everything" — which is why AWQ searches.

## The search

AWQ parameterizes the scales by one exponent per layer:

$$s_j = \big(\overline{|x_j|}\big)^{\alpha}, \qquad \alpha \in [0, 1],$$

where $\overline{|x_j|}$ is channel $j$'s mean activation magnitude on the calibration set ($\alpha = 0$ is plain RTN; $\alpha = 1$ scales by the full activation magnitude). It evaluates a grid of about 20 values of $\alpha$, quantizes the scaled weights for each, measures the output error on the calibration activations, and keeps the best. A second search then shrinks each group's clipping range (AutoAWQ's "auto-clip"), again minimizing the output error.

Both searches need only **forward passes** of one layer or block on cached calibration activations: no gradients, no Hessian, no matrix inverse. That is why AWQ quantizes a model faster than GPTQ and is less prone to overfitting its calibration set — it fits about $d_\text{in}$ numbers (one statistic per channel, one exponent per layer) rather than adjusting every weight.

<details class="walk" id="walk-awq" data-walk="llmq/awq"><summary>AWQ: scale up the columns that see large activations</summary></details>

## Kernels: GEMM and GEMV

AWQ checkpoints store INT4 weights with asymmetric zero-points per group of 128, packed into 32-bit words in an **interleaved nibble order** chosen so the dequantization can be done with a few bit operations ([Chapter 37](./37_other_formats.md)). AutoAWQ shipped two kernels: **GEMM**, for batched prefill and larger batches, and **GEMV**, faster at batch 1 and slower beyond it. Serving engines such as vLLM convert AWQ checkpoints to Marlin-family kernels (`awq_marlin`) when the GPU supports them ([Chapter 41](./41_quantized_kernels.md)).

## AWQ vs GPTQ

| Property | AWQ | GPTQ | Choose this when |
|---|---|---|---|
| What it fits | per-channel scales (one exponent per layer) + per-group clip | every weight, via OBS updates | — |
| Uses | mean activation magnitude per channel | full input covariance $XX^\top$ | — |
| Backward pass / Hessian inverse | no / no | no / yes (Cholesky) | — |
| Quantization time | fast | slower | AWQ when iterating |
| In-domain accuracy | good | often better when inputs are strongly anisotropic | GPTQ when calibration matches deployment |
| Out-of-domain robustness | better: fits less | can push error into directions calibration never excited | AWQ for general-purpose models |
| Combines with the other | yes — scale first, then GPTQ | yes | Best of both at 3 bits |

<div class="rung" data-r="3" data-t="The observation and the search, reproduced"></div>

## Reproducing AWQ

The code builds a layer with 1024 inputs, 1% of which carry activations 12× larger than the rest, and correlated inputs as in Chapter 24. It reproduces the observation (keeping 1% of channels in FP16, chosen three ways), runs AWQ's scale search and clipping search, compares with GPTQ, and then calibrates both on data that never excites half of the input directions.

<details class="code-fold" markdown="1">
<summary>AWQ from scratch, against RTN and GPTQ (71 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
dout, din, G = 512, 1024, 128
W = rng.laplace(size=(dout, din)) * 0.02
A0 = rng.standard_normal((din, 64)) / 8
loud = rng.choice(din, 10, replace=False)                      # ~1% of input channels carry large activations
def inputs(n, mix):
    X = (rng.standard_normal((n, 64)) * mix) @ A0.T + 0.5 * rng.standard_normal((n, din))
    X[:, loud] *= 12; return X
decay = 8 * 0.93 ** np.arange(64)
mixA = decay * rng.uniform(0.5, 1.5, 64)
mixC, mixD = decay * np.where(np.arange(64) % 2, 1, 0.02), decay * np.where(np.arange(64) % 2, 0.02, 1)
Xa, Xt = inputs(1024, mixA), inputs(4096, mixA)
def sqnr(X, Wq, Wref=W): return 10 * np.log10(((X @ Wref.T) ** 2).mean() / ((X @ (Wref - Wq).T) ** 2).mean())

def rtn(W, bits, g=G, shrink=None):                            # asymmetric, groups along the input dimension
    Wg = W.reshape(dout, -1, g); lo, hi = Wg.min(-1, keepdims=True), Wg.max(-1, keepdims=True)
    if shrink is not None: lo, hi = lo * shrink, hi * shrink    # AWQ's clipping search shrinks each group's range
    s = (hi - lo) / (2 ** bits - 1); z = np.round(-lo / s)
    return ((np.clip(np.round(Wg / s) + z, 0, 2 ** bits - 1) - z) * s).reshape(dout, din)

# 1. The observation: keep 1% of input channels in FP16 -- chosen by activation vs weight magnitude vs at random
for bits in (4, 3):
    base = rtn(W, bits); row = []
    for how, idx in (("activation", np.argsort(-np.abs(Xa).mean(0))[:10]), ("weight", np.argsort(-np.abs(W).mean(0))[:10]),
                     ("random", rng.choice(din, 10, replace=False))):
        Wk = base.copy(); Wk[:, idx] = W[:, idx]; row.append(f"{how} {sqnr(Xt, Wk):5.2f}")
    print(f"INT{bits} g128: RTN {sqnr(Xt, base):5.2f} dB | 1% of channels kept in FP16, chosen by " + ", ".join(row))

# 2. AWQ: scale input channel j by s_j = mean|x_j|^alpha (W' = W diag(s), X' = X diag(s)^-1), search alpha
def awq(W, X, bits, grid=20, clip=True):
    xm = np.abs(X).mean(0); best = (-np.inf, 0, None)
    for a in np.arange(grid) / grid:
        s = xm ** a; s = s / np.sqrt(s.max() * s.min())           # normalized as in the reference implementation
        Wq = rtn(W * s, bits) / s                                  # quantize the scaled weight, fold 1/s back
        best = max(best, (sqnr(X, Wq, W), a, s), key=lambda t: t[0])
    _, a, s = best; Ws = W * s
    if clip:                                                       # then search a per-group range shrink on the output error
        Wg, Xg = Ws.reshape(dout, -1, G), (X / s).reshape(len(X), -1, G)
        sh = np.ones((dout, din // G, 1))
        for k in range(din // G):
            errs = [((Xg[:, k] @ (Wg[:, k] - rtn(Ws, bits, shrink=f).reshape(dout, -1, G)[:, k]).T) ** 2).mean(0) for f in np.linspace(1, 0.5, 11)]
            sh[:, k, 0] = np.linspace(1, 0.5, 11)[np.argmin(errs, 0)]
        return rtn(Ws, bits, shrink=sh) / s, a
    return rtn(Ws, bits) / s, a

def gptq(W, X, bits, damp=0.01, block=128):                     # compact GPTQ (Chapter 24), groups of G, natural order
    W = W.copy(); H = 2 * X.T @ X / len(X); H += damp * np.mean(np.diag(H)) * np.eye(din)
    U = np.linalg.cholesky(np.linalg.inv(H)).T; Q = np.zeros_like(W)
    for i1 in range(0, din, block):
        W1, E1 = W[:, i1:i1 + block].copy(), np.zeros((dout, block))
        for i in range(block):
            if i % G == 0:
                lo, hi = W1[:, i:i + G].min(1), W1[:, i:i + G].max(1); s = (hi - lo) / (2 ** bits - 1); z = np.round(-lo / s)
            Q[:, i1 + i] = (np.clip(np.round(W1[:, i] / s) + z, 0, 2 ** bits - 1) - z) * s
            E1[:, i] = (W1[:, i] - Q[:, i1 + i]) / U[i1 + i, i1 + i]; W1[:, i:] -= np.outer(E1[:, i], U[i1 + i, i1 + i:i1 + block])
        W[:, i1 + block:] -= E1 @ U[i1:i1 + block, i1 + block:]
    return Q

print(f"{'held-out output SQNR (dB)':28s}{'RTN':>7s}{'AWQ scale':>11s}{'AWQ +clip':>11s}{'GPTQ':>7s}  best alpha")
for bits in (4, 3):
    s_only, a = awq(W, Xa, bits, clip=False); full, _ = awq(W, Xa, bits)
    print(f"{f'INT{bits} g128':28s}{sqnr(Xt, rtn(W, bits)):7.2f}{sqnr(Xt, s_only):11.2f}{sqnr(Xt, full):11.2f}"
          f"{sqnr(Xt, gptq(W, Xa, bits)):7.2f}  {a:.2f}")

# 3. Where they disagree: calibration that never excites half the input directions
Xc, Xd = inputs(1024, mixC), inputs(4096, mixD)
for bits in (4, 3):
    wa, wg = awq(W, Xc, bits)[0], gptq(W, Xc, bits)
    print(f"INT{bits} g128, calibrated on C: in-domain C  AWQ {sqnr(inputs(4096, mixC), wa):5.2f} / GPTQ {sqnr(inputs(4096, mixC), wg):5.2f} dB"
          f" | unseen directions D  AWQ {sqnr(Xd, wa):5.2f} / GPTQ {sqnr(Xd, wg):5.2f} / RTN {sqnr(Xd, rtn(W, bits)):5.2f} dB")
```

```text
INT4 g128: RTN 17.64 dB | 1% of channels kept in FP16, chosen by activation 21.62, weight 17.65, random 17.66
INT3 g128: RTN 11.23 dB | 1% of channels kept in FP16, chosen by activation 15.23, weight 11.25, random 11.24
held-out output SQNR (dB)       RTN  AWQ scale  AWQ +clip   GPTQ  best alpha
INT4 g128                     17.64      20.52      22.05  30.44  0.40
INT3 g128                     11.23      13.92      16.25  23.89  0.40
INT4 g128, calibrated on C: in-domain C  AWQ 22.37 / GPTQ 27.85 dB | unseen directions D  AWQ 20.20 / GPTQ 18.01 / RTN 17.54 dB
INT3 g128, calibrated on C: in-domain C  AWQ 16.58 / GPTQ 21.31 dB | unseen directions D  AWQ 14.16 / GPTQ 11.47 / RTN 11.36 dB
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>Keeping the top 1% of channels by activation magnitude in FP16 lifts INT4 g128 from 17.6 to 21.6 dB (and INT3 from 11.2 to 15.2 dB); choosing by weight magnitude or at random changes nothing. AWQ's scaling alone recovers 2.9 dB at INT4 (best α = 0.40), its clipping search another 1.5 dB — 22.1 dB in total, slightly better than the FP16 oracle, with no extra bits. GPTQ reaches 30.4 dB in-domain on this strongly anisotropic layer. Calibrated on data that excites only half the input directions, GPTQ is far better in-domain (27.9 vs 22.4 dB) and worse on the unseen directions (18.0 vs 20.2 dB at INT4, 11.5 vs 14.2 dB at INT3), where it is barely above RTN.</div>

The two methods are good at different things. GPTQ uses the full input covariance and exploits it; when calibration matches deployment and the inputs are strongly correlated, it wins by a wide margin. AWQ uses only per-channel magnitudes, a summary that transfers to new inputs because the loud channels are a property of the **model**, not the data. Published comparisons on real LLMs at INT4 g128 put the two close to each other, with AWQ's authors reporting better generalization across domains and to instruction-tuned and multimodal models — consistent with this mechanism.

### Why α ≈ 0.4–0.5

The optimum balances two effects. Scaling a salient channel by $s$ divides its error by $s$; but once $w_j s_j$ exceeds the group's other weights, the step grows and every other weight in the group pays. With the scale tied to $\overline{|x|}^\alpha$, $\alpha = 1$ makes the salient channels dominate their groups' ranges; $\alpha = 0$ protects nothing. The search lands in between, and on real models the reported optima cluster around the middle of the range.

<div class="rung" data-r="4" data-t="Running AWQ"></div>

## llm-compressor

```python
# no-run — AWQ in llm-compressor, saved for vLLM
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
recipe = [AWQModifier(targets=["Linear"], scheme="W4A16_ASYM", ignore=["lm_head"])]
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", dataset="open_platypus", recipe=recipe,
        max_seq_length=2048, num_calibration_samples=256, output_dir="Llama-3.1-8B-Instruct-AWQ")
```

## AutoAWQ

```python
# no-run — AutoAWQ (archived; its maintainers point to llm-compressor), GEMM kernel layout
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
path = "meta-llama/Llama-3.1-8B-Instruct"
model, tok = AutoAWQForCausalLM.from_pretrained(path), AutoTokenizer.from_pretrained(path)
model.quantize(tok, quant_config={"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"})
model.save_quantized("Llama-3.1-8B-Instruct-AWQ")
```

```bash
# no-run — serve it; vLLM picks the Marlin AWQ kernel on supported GPUs
vllm serve ./Llama-3.1-8B-Instruct-AWQ --quantization awq_marlin
```

## Failure modes

| Symptom | Cause | Fix | Choose this when |
|---|---|---|---|
| AWQ ≈ RTN | no salient channels (activations already flat, e.g. after rotation) | use GPTQ or accept RTN | Rotated or smoothed models |
| Poor result on a model with unusual blocks | scales can't be folded (no preceding norm, mismatched shapes) | skip those layers or quantize them with RTN/GPTQ | Non-standard architectures |
| Loss at 3 bits | scaling cannot fix grid coarseness | smaller groups, AWQ + GPTQ, or codebooks | Below 4 bits |
| Degraded `o_proj` under GQA | the $1/s$ fold into `v_proj` is invalid when heads are shared | don't scale `o_proj` | GQA/MQA models |

<div class="callout pitfall"><span class="ct">AWQ pitfalls</span><ul><li><b>Scaling without folding.</b> If $1/s$ isn't folded into the previous layer, the "free" protection becomes an extra elementwise multiply per layer — or worse, is forgotten and the model breaks.</li><li><b>Calibrating with too few tokens.</b> Mean activation magnitudes are robust, but a few dozen tokens can still mis-rank channels.</li><li><b>Choosing GEMV for serving.</b> It is the batch-1 kernel; under load use GEMM or Marlin.</li></ul></div>

<div class="rung" data-r="5" data-t="After AWQ"></div>

## Where the idea went

- **Equivalent transformations, generalized.** SmoothQuant ([Chapter 26](./26_smoothquant.md)) uses the same diagonal scaling to move difficulty from activations to weights; OmniQuant learns those scales (and clipping) by gradient ([Chapter 28](./28_w4a8_and_fullstack.md)); rotations replace the diagonal with an orthogonal matrix ([Chapter 27](./27_rotation_methods.md)).
- **Stacking with GPTQ.** Scaling salient channels first and then running GPTQ on the scaled weights is a common recipe at 3 bits.
- **Beyond text.** AWQ's reliance on a per-channel statistic made it the first widely used 4-bit method for multimodal and instruction-tuned models, where calibration data is hard to match.

<div class="callout frontier"><span class="ct">Open question</span>Rotation methods flatten activation outliers — and with them the salient channels AWQ relies on. On a rotated model, AWQ's search has nothing to find. Which combination of rotation, scaling and Hessian-based rounding is best at each bit-width is an active comparison, not a settled answer.</div>

<div class="rung-end"></div>

## Key Takeaways

- About 1% of weight channels — those meeting the largest activations — carry most of the 4-bit error; protecting them by activation magnitude works, by weight magnitude doesn't.
- AWQ protects them by scaling: $W\operatorname{diag}(s)$ with $\operatorname{diag}(s)^{-1}$ folded into the previous norm or linear layer — exact and free at inference.
- Scaling divides a salient channel's error by $s$ until it becomes its group's maximum; the optimum is found by a grid search over $s = \overline{|x|}^\alpha$, then a per-group clipping search.
- No backward pass and no Hessian: AWQ is fast and fits few parameters, so it generalizes well beyond its calibration data; GPTQ can win in-domain.
- AWQ checkpoints are INT4 g128 asymmetric with interleaved packing; serve them with Marlin-family kernels.

## Check yourself

<details class="check"><summary>Why does choosing the 1% of channels by weight magnitude fail?</summary><p>A weight's output error is its rounding error times its input. Large weights don't have larger rounding errors (the step is shared), and they don't necessarily meet large inputs; the channels with large activations are the ones that amplify error.</p></details>

<details class="check"><summary>Where does AWQ put the 1/s for a down_proj layer, and why is that legal?</summary><p>Into the output rows of up_proj. The down_proj input is act(gate) ⊙ up, which is linear in up's output, so dividing up's output channels by s divides the down_proj input channels by s.</p></details>

<details class="check"><summary>Why can AWQ be more robust than GPTQ to a calibration-domain mismatch?</summary><p>AWQ fits one exponent per layer from per-channel activation magnitudes, a property of the model that transfers across inputs. GPTQ adjusts every weight using the full input covariance and pushes error into directions the calibration set didn't excite, which deployment data may use.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration | Lin et al., 2023 | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) | The salient-channel observation, scaling, search, kernels |
| AutoAWQ | casper-hansen | [github.com/casper-hansen/AutoAWQ](https://github.com/casper-hansen/AutoAWQ) | GEMM/GEMV kernels, `quant_config` |
| llm-compressor | vLLM project | [github.com/vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | `AWQModifier` |
| GPTQ | Frantar et al., 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | The comparison method |
| SmoothQuant | Xiao et al., 2022 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | The same equivalent transformation, for activations |
