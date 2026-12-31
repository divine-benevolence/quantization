---
title: "Chapter 24 — GPTQ"
description: "GPTQ from first principles: Optimal Brain Damage, Optimal Brain Surgeon, OBQ/OBC and GPTQ; the layer-wise objective and its Hessian H = 2XXᵀ; the closed-form update after quantizing one column; the Cholesky identity that makes it stable; lazy batch updates; why one column order for all rows works; the knobs (group size, act-order and its kernel cost, dampening, symmetry, bits); GPTQModel and llm-compressor; and the failure modes, all checked by a from-scratch implementation that matches textbook OBS exactly."
related:
  - { id: mo-ptq, why: "GPTQ in the model-optimization guide's PTQ chapter." }
  - { id: math, why: "The linear algebra behind Hessians and Cholesky factorizations." }
  - { id: langmod-qtech, why: "GPTQ among LLM quantization techniques." }
---

[← Back to Table of Contents](./README.md)

# Chapter 24 — GPTQ

> *"Round one weight, then let all the weights you haven't rounded yet fix the mistake."*

<div class="rung" data-r="0" data-t="Fixing each mistake with the numbers that are left"></div>

## Sharing out the rounding error

You and your friends are splitting a bag of 100 sweets into jars, but the jars only take sweets in tens — 10, 20, 30. The first jar should get 34 sweets. You round it to 30. Four sweets are left over from that jar's share.

The lazy way is to round every jar on its own and accept that the total ends up wrong. The clever way: **give those four extra sweets to the jars you haven't filled yet**. The next jar should have had 22; now it should have 26, and when you round it you pick 30, which happens to absorb the error almost perfectly. Each time you round a jar, you pass the mistake forward to the jars still waiting.

GPTQ does this with a layer's weights. It rounds one column of weights, measures the mistake, and nudges all the columns it hasn't rounded yet so that the layer's *output* stays as close as possible to the original. It knows exactly how much to nudge each one because it has measured — on real example inputs — which weights work together. By the end every weight is rounded, and most of the mistakes have cancelled out.

<div class="rung" data-r="1" data-t="The idea and its lineage"></div>

## What GPTQ optimizes

Round-to-nearest minimizes the error in each **weight**. GPTQ minimizes the error in each layer's **output** on real inputs: it chooses quantized weights $\widehat W$ to make $\widehat W X$ close to $W X$, where $X$ holds a few hundred thousand calibration tokens' activations. Weight errors that point in directions the inputs rarely use cost almost nothing; GPTQ pushes the unavoidable error there.

<div class="facts">
<div><b>~4 GPU-hours</b><span>to quantize a 175B model (Frantar et al.)</span></div>
<div><b>3–4 bits</b><span>with small loss where RTN collapses at 3</span></div>
<div><b>128 × 2048</b><span>calibration sequences × tokens in the paper</span></div>
<div><b>1 Cholesky</b><span>per layer replaces thousands of matrix inverses</span></div>
</div>

## Thirty-three years from pruning to quantization

<div class="timeline">
<div class="tl c1"><span class="y">1989</span><b>Optimal Brain Damage</b> (LeCun, Denker, Solla). Prune the weights whose removal raises the loss least, using a diagonal approximation of the Hessian.</div>
<div class="tl c2"><span class="y">1993</span><b>Optimal Brain Surgeon</b> (Hassibi, Stork). Use the full inverse Hessian, and update the remaining weights to compensate for the removed one.</div>
<div class="tl c4"><span class="y">2022</span><b>OBC / OBQ</b> (Frantar, Alistarh). Apply OBS layer by layer, row by row, to pruning and to quantization — exact, but cubic in the layer width per row.</div>
<div class="tl c5"><span class="y">2022</span><b>GPTQ</b> (Frantar, Ashkboos, Hoefler, Alistarh). One column order for all rows, lazy batches and a Cholesky reformulation: OBQ fast enough for 175B-parameter models.</div>
</div>

<div class="lab" data-lab="gptq"><noscript>Interactive: step through GPTQ on a real layer, column by column, with act-order, groups, damping and lazy batch size; compare with RTN.</noscript></div>

<div class="rung" data-r="2" data-t="The algorithm, piece by piece"></div>

## The layer-wise objective

Quantizing a whole LLM end to end is intractable, so GPTQ quantizes one linear layer at a time, minimizing

$$\min_{\widehat W}\ \big\| W X - \widehat W X \big\|_F^2,$$

where $W \in \mathbb{R}^{d_\text{out} \times d_\text{in}}$ and $X \in \mathbb{R}^{d_\text{in} \times N}$ holds the layer's inputs for $N$ calibration tokens. The objective splits into independent problems, one per output row $w$:

$$\big\| (w - \hat w) X \big\|^2 = (w - \hat w)\, X X^\top (w - \hat w)^\top = \tfrac12\,\delta w\, H\, \delta w^\top, \qquad H = 2 X X^\top.$$

Two facts make GPTQ possible. The error is **exactly quadratic** in $\delta w$ — no Taylor approximation is needed, unlike OBD/OBS on a network's loss. And **every row has the same Hessian** $H$, because it depends only on the inputs.

## The closed-form update after quantizing one weight

Suppose we quantize weight $q$ of a row: $\delta w_q = \operatorname{quant}(w_q) - w_q$ is forced. Which change to the other, not-yet-quantized weights minimizes the quadratic error? Solve

$$\min_{\delta w}\ \tfrac12\, \delta w\, H\, \delta w^\top \quad\text{s.t.}\quad \delta w\, e_q^\top = \operatorname{quant}(w_q) - w_q.$$

With a Lagrange multiplier, the optimum is (rung 3 derives it)

$$\delta w = -\,\frac{w_q - \operatorname{quant}(w_q)}{[H^{-1}]_{qq}}\; H^{-1}_{q,:}, \qquad \Delta E = \frac{\big(w_q - \operatorname{quant}(w_q)\big)^2}{2\,[H^{-1}]_{qq}}.$$

The first formula moves every other weight to compensate; the second is the error that remains. Then weight $q$ is fixed, and the problem continues over the remaining weights with $H^{-1}$ restricted to them — obtained from the full $H^{-1}$ by one step of Gaussian elimination:

$$H^{-1}_{-q} = \Big(H^{-1} - \frac{H^{-1}_{:,q}\, H^{-1}_{q,:}}{[H^{-1}]_{qq}}\Big)_{-q}.$$

## From OBQ to GPTQ: three changes

**OBQ** applies this greedily: in each row, quantize next the weight with the smallest $\Delta E$, update, eliminate, repeat. Every row follows its own order, so each row needs its own sequence of $H^{-1}$ eliminations — $O(d_\text{row} \cdot d_\text{col}^3)$ work. For a 12288-wide layer that is hours per layer.

**Change 1 — one order for all rows.** GPTQ quantizes **columns** in a fixed order, the same for every row. The Frantar et al. observation: on large layers, the greedy order is barely better than an arbitrary one, because the weights quantized late have the most freedom to absorb error and the order mostly changes *which* weights end up last. With a shared order, the $H^{-1}$ eliminations are shared by all rows: one sequence of updates per layer, $O(d_\text{col}^3 + d_\text{row} d_\text{col}^2)$.

**Change 2 — lazy batch updates.** Quantizing column $i$ changes only columns $> i$. Applying each rank-one update to the entire remaining matrix is memory-bound: a huge matrix is read and written for very little arithmetic. GPTQ processes columns in blocks of $B = 128$, applies updates inside the block immediately, accumulates the block's errors, and updates everything to the right **once per block** with a matrix multiplication. The result is identical; the arithmetic intensity is $B$ times higher.

**Change 3 — the Cholesky reformulation.** Repeating the elimination thousands of times accumulates rounding error, and for large models $H^{-1}$ becomes indefinite and the updates explode. GPTQ observes that the only rows of the eliminated inverses it ever needs — row $q$ of $H^{-1}$ after eliminating columns $0 \ldots q-1$ — are, up to a scale, the rows of the **upper Cholesky factor** $U$ of $H^{-1}$:

$$H^{-1} = U^\top U \;\Rightarrow\; \big[H^{-1}_{(q)}\big]_{q,\,q:} = U_{qq}\, U_{q,\,q:}, \qquad \big[H^{-1}_{(q)}\big]_{qq} = U_{qq}^2.$$

One numerically stable Cholesky decomposition, computed once, replaces all the eliminations. The update becomes $\delta w_{q:} = -\big((w_q - \operatorname{quant}(w_q))/U_{qq}\big)\, U_{q,\,q:}$.

<details class="walk" id="walk-obq" data-walk="ptq/obq"><summary>Optimal Brain Quantizer: fix the cheapest weight, repair the rest, repeat</summary></details>

## The algorithm

<figure class="algo" data-intro="GPTQ for one linear layer. Step through the lines: preparation of H, the Cholesky factor, then column-by-column quantization with lazy block updates.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">GPTQ for one linear layer</span><span class="algo-ctl"><button type="button" data-a="reset" aria-label="Reset">↺</button><button type="button" data-a="prev" aria-label="Previous step">‹</button><span class="algo-pos"></span><button type="button" data-a="next" aria-label="Next step">›</button><button type="button" data-a="play" aria-label="Play">▶</button></span></figcaption>
<div class="algo-body"><ol class="algo-lines">
<li data-note="Run the calibration tokens through the model up to this layer — through the already-quantized earlier layers — and accumulate H = 2 X Xᵀ over all tokens. H is d_in × d_in and shared by every output row."><b>H</b> ← 2·X·Xᵀ over calibration tokens</li>
<li data-note="Input features that were never active in calibration have H_jj = 0 and make H singular. Set H_jj = 1 and the weights in that column to 0. This assumes the feature is truly dead; if deployment activates it, those weights are lost."><b>dead</b>: H<sub>jj</sub> = 0 → H<sub>jj</sub> ← 1, W<sub>:,j</sub> ← 0</li>
<li data-note="Act-order (desc_act): permute columns so those with the largest Hessian diagonal — the inputs with the most energy — are quantized first, while the most columns remain to absorb their error."><b>act-order</b>: permute columns by descending diag(H)</li>
<li data-note="Dampening: add λ times the mean diagonal to the diagonal (damp_percent, 0.01 by default). It regularizes H when it is ill-conditioned or rank-deficient (fewer tokens than features) and keeps the Cholesky factorization positive definite."><b>damp</b>: H ← H + λ·mean(diag H)·I</li>
<li data-note="One Cholesky factorization of H⁻¹, upper triangular. Its rows are exactly the scaled rows of every eliminated inverse the algorithm will need."><b>U</b> ← Cholesky(H⁻¹), upper</li>
<li data-note="Process the columns in blocks of B = 128."><b>for</b> each block of B columns:</li>
<li data-i="1" data-note="Inside a block, go column by column."><b>for</b> each column i in the block:</li>
<li data-i="2" data-note="If column i starts a group, compute that group's scale and zero-point from the current, already-updated weights of columns i … i+g−1. Groups are formed in the processing order, which matters for act-order."><em>if i starts a group: scale, zero ← from W[:, i : i+g]</em></li>
<li data-i="2" data-note="Round the whole column — one weight per output row — to the grid."><b>q</b> ← quant(W[:, i])</li>
<li data-i="2" data-note="The scaled error: what the rest of the row must compensate for."><b>e</b> ← (W[:, i] − q) / U<sub>ii</sub></li>
<li data-i="2" data-note="Apply the OBS update to the remaining columns of this block immediately: a rank-one update with row i of U."><b>W</b>[:, i : end of block] −= e ⊗ U[i, i : end of block]</li>
<li data-i="1" data-note="Once the block is done, apply all its accumulated errors to every column to the right in one matrix multiplication: the lazy batch update."><b>W</b>[:, after block] −= E<sub>block</sub> · U[block, after block]</li>
<li data-note="Undo the act-order permutation, pack the integer codes, and store scales, zero-points and — if act-order changed the group membership — the per-column group index g_idx."><b>unpermute</b>; pack codes, scales, zeros (and g_idx)</li>
</ol><div class="algo-note"><span class="an-k">This step</span><span class="an-t">GPTQ for one linear layer. Step through the lines: preparation of H, the Cholesky factor, then column-by-column quantization with lazy block updates.</span></div></div>
<div class="algo-foot">Layers are processed in order through the model; each layer's calibration inputs come from the already-quantized layers before it ("true sequential").</div>
</figure>

<details class="walk" id="walk-gptq" data-walk="llmq/gptq"><summary>GPTQ: round one column, let the others absorb the error</summary></details>

## The knobs

| Knob | What it does | Typical values | Cost | Choose this when |
|---|---|---|---|---|
| **`bits`** | grid size | 4; 3 with small groups; 8 near-lossless | — | 4 for deployment, 3 only with g32–64 and evaluation |
| **`group_size`** | weights per scale along the input dimension | 128; 32–64 at 3 bits; −1 = per channel | +0.125 to +0.5 bits/weight | Smaller groups as bits drop |
| **`desc_act`** (act-order) | quantize high-energy input columns first | on for accuracy | with groups, non-contiguous group membership (`g_idx`); kernels must gather scales or reorder inputs | Accuracy-critical, kernels that support it |
| **`static_groups`** | compute group parameters before act-order | on with act-order | none at inference | Act-order without kernel overhead |
| **`damp_percent`** | diagonal regularization of H | 0.01; up to 0.1 if Cholesky fails | too large → GPTQ drifts toward RTN | Small or homogeneous calibration sets |
| **`sym`** | symmetric vs asymmetric grid | symmetric for many fast kernels | asymmetric costs a zero-point per group | Asymmetric when the kernel supports it |
| **`true_sequential`** | quantize sublayers in order within a block | on | slightly longer | Default |
| **calibration set** | the X that defines H | 128–1024 sequences × 2048 tokens of in-domain text | quantization time scales with it | Match the deployment domain |

### Act-order and its kernel cost

Act-order quantizes the columns with the largest $H_{jj}$ first, so the most important inputs are rounded while the most columns remain to compensate. With groups, the groups are formed **in the permuted order**: the 128 columns sharing a scale are no longer contiguous in the original layout, and each column needs a group index (`g_idx`). A kernel that reads weights in original order must then look up a scale per column instead of per 128 — slower. Two remedies are standard: **static groups** (compute group parameters in the original order before quantizing in act-order) and **reordering** (permute the weight's input dimension and the incoming activations once at load time so groups are contiguous again; ExLlamaV2 and Marlin-family kernels do this).

<div class="rung" data-r="3" data-t="The derivation, and an implementation that checks it"></div>

## Deriving the OBS update

Minimize $\tfrac12\,\delta w H \delta w^\top$ subject to $\delta w\, e_q^\top = c$, where $c = \operatorname{quant}(w_q) - w_q$. The Lagrangian is

$$\mathcal{L} = \tfrac12\, \delta w\, H\, \delta w^\top - \lambda\,(\delta w\, e_q^\top - c).$$

Setting $\partial \mathcal{L}/\partial \delta w = \delta w\, H - \lambda e_q = 0$ gives $\delta w = \lambda\, e_q H^{-1} = \lambda\, H^{-1}_{q,:}$. The constraint fixes $\lambda$: $\delta w_q = \lambda [H^{-1}]_{qq} = c$, so $\lambda = c / [H^{-1}]_{qq}$ and

$$\delta w = \frac{c}{[H^{-1}]_{qq}}\, H^{-1}_{q,:}, \qquad \tfrac12\,\delta w H \delta w^\top = \tfrac12 \lambda^2\, H^{-1}_{q,:} H H^{-1}_{:,q} = \frac{c^2}{2[H^{-1}]_{qq}}.$$

With $c = -(w_q - \operatorname{quant}(w_q))$ this is the update and error above. The error is smallest when $[H^{-1}]_{qq}$ is large — when weight $q$ is cheap to compensate — which is what OBQ's greedy order exploits.

## Deriving the Cholesky identity

Let $A = U^\top U$ with $U$ upper triangular. Row 0 of $A$ is $A_{0,:} = U_{00} U_{0,:}$, and $A_{00} = U_{00}^2$. One step of Gaussian elimination removes it:

$$A - \frac{A_{:,0} A_{0,:}}{A_{00}} = U^\top U - \frac{U_{0,:}^\top U_{00}\, U_{00}\, U_{0,:}}{U_{00}^2} = U^\top U - U_{0,:}^\top U_{0,:} = \sum_{k \ge 1} U_{k,:}^\top U_{k,:}.$$

That is the Gram matrix of $U$'s remaining rows: eliminating the first index of $U^\top U$ just deletes the first row of $U$. By induction, after eliminating indices $0 \ldots q-1$, the remaining inverse is $U_{q:,q:}^\top U_{q:,q:}$, whose row $q$ is $U_{qq}\, U_{q,q:}$. Substituting into the OBS update:

$$\delta w_{q:} = -\frac{w_q - \operatorname{quant}(w_q)}{U_{qq}^2}\; U_{qq}\, U_{q,q:} = -\frac{w_q - \operatorname{quant}(w_q)}{U_{qq}}\; U_{q,q:}.$$

## Why lazy batching changes nothing

Column $j$'s final value is its original value minus the sum of the updates from every column $i < j$. Within a block those updates are applied one by one; for columns after the block they are summed and applied at once as $E_\text{block}\, U_{\text{block},\,\text{after}}$. Addition is order-independent, and each column's quantization only reads its own value after all updates from columns before it have been applied — which lazy batching guarantees, because a block's columns are all updated before the next block starts. The implementation below confirms the results are bit-identical.

## A from-scratch GPTQ

The code implements GPTQ exactly as in the algorithm plate — Cholesky of $H^{-1}$, lazy blocks, groups, act-order, dampening, the dead-feature rule — and verifies it against the textbook OBS loop with explicit Gaussian elimination. The layer has 512 inputs driven by 64 latent factors with decaying strengths (as real activation spectra decay), a noise floor and eight high-variance features. Calibration uses 2048 tokens; SQNR is measured on 4096 held-out tokens.

<details class="code-fold" markdown="1">
<summary>GPTQ, verified, with its knobs and failure modes (80 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
dout, din = 256, 512
W = rng.standard_normal((dout, din)) * 0.02                     # rows = output channels, columns = input features

A0 = rng.standard_normal((din, 64)) / 8                         # fixed feature directions shared by every domain
def inputs(n, mix, noise=0.5):                                  # correlated inputs: 64 latent factors + noise + loud features
    X = (rng.standard_normal((n, 64)) * mix) @ A0.T + noise * rng.standard_normal((n, din))
    X[:, :8] *= 6                                               # eight high-variance features
    return X
decay = 8 * 0.93 ** np.arange(64)                               # factor strengths decay, as activation spectra do
mixA = decay * rng.uniform(0.5, 1.5, 64)                       # domain A
mixB = decay * rng.uniform(0.5, 1.5, 64)[::-1]                 # domain B: the same factors, re-weighted
mixC = decay * np.where(np.arange(64) % 2, 1.0, 0.02)          # domain C: factors that A's calibration...
mixD = decay * np.where(np.arange(64) % 2, 0.02, 1.0)          # ...never excited (D) vs did (C)
Xa, Xa_test, Xb_test = inputs(2048, mixA), inputs(4096, mixA), inputs(4096, mixB)
sqnr = lambda X, Wq: 10 * np.log10(((X @ W.T) ** 2).mean() / ((X @ (W - Wq).T) ** 2).mean())

def qparams(w, bits):                                           # asymmetric min-max over a set of weights (per row)
    lo, hi = np.minimum(w.min(1), 0), np.maximum(w.max(1), 0)
    s = np.maximum(hi - lo, 1e-12) / (2 ** bits - 1); return s, np.round(-lo / s)
def quant(w, s, z, bits): return (np.clip(np.round(w / s) + z, 0, 2 ** bits - 1) - z) * s

def rtn(W, bits, g=None):
    g = g or din; Q = np.empty_like(W)
    for j in range(0, din, g): s, z = qparams(W[:, j:j + g], bits); Q[:, j:j + g] = quant(W[:, j:j + g], s[:, None], z[:, None], bits)
    return Q

def gptq(W, X, bits, g=None, act_order=False, damp=0.01, block=128, fix_dead=True):
    W, H = W.copy(), 2 * X.T @ X / len(X)                        # H = 2 X^T X (averaged over tokens)
    if fix_dead: dead = np.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0   # never-active inputs: weight is free
    perm = np.argsort(-np.diag(H)) if act_order else np.arange(din)
    W, H = W[:, perm], H[perm][:, perm]
    H += damp * np.mean(np.diag(H)) * np.eye(din)                # dampening
    U = np.linalg.cholesky(np.linalg.inv(H)).T                   # upper Cholesky factor of H^-1
    Q, g = np.zeros_like(W), g or din
    for i1 in range(0, din, block):                              # lazy batches of `block` columns
        i2 = min(i1 + block, din); W1, E1 = W[:, i1:i2].copy(), np.zeros((dout, i2 - i1))
        for i in range(i2 - i1):
            if (i1 + i) % g == 0: s, z = qparams(W1[:, i:i + g] if i + g <= i2 - i1 else W[:, i1 + i:i1 + i + g], bits)
            q = quant(W1[:, i], s, z, bits); Q[:, i1 + i] = q
            E1[:, i] = (W1[:, i] - q) / U[i1 + i, i1 + i]
            W1[:, i:] -= np.outer(E1[:, i], U[i1 + i, i1 + i:i2])   # update the rest of this block now
        W[:, i2:] -= E1 @ U[i1:i2, i2:]                           # ...and everything after it once per block
    return Q[:, np.argsort(perm)]

def obs_naive(W, X, bits, damp=0.01):                            # the textbook OBS loop, for verification
    W, H = W.copy(), 2 * X.T @ X / len(X); H += damp * np.mean(np.diag(H)) * np.eye(din)
    Hi, Q = np.linalg.inv(H), np.zeros_like(W); s, z = qparams(W, bits)
    for q in range(din):
        Q[:, q] = quant(W[:, q], s, z, bits); err = (W[:, q] - Q[:, q]) / Hi[q, q]
        W -= np.outer(err, Hi[q]); Hi -= np.outer(Hi[:, q], Hi[q]) / Hi[q, q]   # update weights, then eliminate q
    return Q

print(f"Cholesky + lazy batches vs textbook OBS: max |difference| = {np.abs(gptq(W, Xa, 4) - obs_naive(W, Xa, 4)).max():.1e}")
print(f"lazy batch 128 vs 1: max |difference| = {np.abs(gptq(W, Xa, 4) - gptq(W, Xa, 4, block=1)).max():.1e}")
print(f"{'config':30s}{'RTN':>9s}{'GPTQ':>9s}{'GPTQ act-order':>16s}   (held-out output SQNR, dB)")
for bits, g in ((4, None), (4, 128), (3, 128), (3, 32), (2, 32)):
    print(f"{f'INT{bits} ' + (f'g{g}' if g else 'per-channel'):30s}{sqnr(Xa_test, rtn(W, bits, g)):9.2f}"
          f"{sqnr(Xa_test, gptq(W, Xa, bits, g)):9.2f}{sqnr(Xa_test, gptq(W, Xa, bits, g, act_order=True)):16.2f}")
for d in (1e-4, 1e-2, 1e-1, 1.0):
    print(f"damp_percent {d:6.4f}: INT3 g128 GPTQ {sqnr(Xa_test, gptq(W, Xa, 3, 128, damp=d)):6.2f} dB")
for n in (64, 256, 2048):
    print(f"{n:5d} calibration tokens: INT3 g128 GPTQ {sqnr(Xa_test, gptq(W, Xa[:n], 3, 128)):6.2f} dB"
          f"{'  (H has rank <= %d of %d: dampening required)' % (n, din) if n < din else ''}")
print(f"domain shift, INT3 g128 (RTN on B {sqnr(Xb_test, rtn(W, 3, 128)):5.2f} dB): calibrated on A -> test A "
      f"{sqnr(Xa_test, gptq(W, Xa, 3, 128)):5.2f}, test B {sqnr(Xb_test, gptq(W, Xa, 3, 128)):5.2f} | calibrated on B -> test B "
      f"{sqnr(Xb_test, gptq(W, inputs(2048, mixB), 3, 128)):5.2f}")
Wc = gptq(W, inputs(2048, mixC), 3, 128); Xd_test = inputs(4096, mixD)
print(f"unseen directions, INT3 g128: calibrated on C -> test C {sqnr(inputs(4096, mixC), Wc):5.2f} dB, "
      f"test D {sqnr(Xd_test, Wc):5.2f} dB (RTN on D {sqnr(Xd_test, rtn(W, 3, 128)):5.2f} dB)")
for noise in (0.25, 1.0, 4.0):                                  # GPTQ's gain depends on how uneven H's spectrum is
    Xn, Xn_test = inputs(2048, mixA, noise), inputs(4096, mixA, noise); ev = np.linalg.eigvalsh(Xn.T @ Xn)
    print(f"noise floor {noise:4.2f} (H eigenvalue spread {ev[-1] / ev[0]:9.0f}x): INT4 g128 RTN "
          f"{sqnr(Xn_test, rtn(W, 4, 128)):5.2f} dB, GPTQ {sqnr(Xn_test, gptq(W, Xn, 4, 128)):5.2f} dB")
Xd = Xa.copy(); Xd[:, 100:110] = 0                              # ten input features never active in calibration
try: gptq(W, Xd, 4, 128, damp=0, fix_dead=False); print("dead features, no fix, no damping: ran")
except np.linalg.LinAlgError as e: print(f"dead features, no fix, no damping: {type(e).__name__} ({e})")
print(f"with the fix (H_jj := 1, W_j := 0) it runs -- but if those features ARE active at test time: "
      f"INT4 g128 {sqnr(Xa_test, gptq(W, Xd, 4, 128, damp=0)):.2f} dB instead of {sqnr(Xa_test, gptq(W, Xa, 4, 128)):.2f}")
```

```text
Cholesky + lazy batches vs textbook OBS: max |difference| = 0.0e+00
lazy batch 128 vs 1: max |difference| = 0.0e+00
config                              RTN     GPTQ  GPTQ act-order   (held-out output SQNR, dB)
INT4 per-channel                  18.31    30.63           31.29
INT4 g128                         19.78    32.05           32.65
INT3 g128                         12.94    25.39           26.05
INT3 g32                          15.00    27.27           27.97
INT2 g32                           7.50    19.45           20.22
damp_percent 0.0001: INT3 g128 GPTQ  25.03 dB
damp_percent 0.0100: INT3 g128 GPTQ  25.39 dB
damp_percent 0.1000: INT3 g128 GPTQ  25.19 dB
damp_percent 1.0000: INT3 g128 GPTQ  22.89 dB
   64 calibration tokens: INT3 g128 GPTQ  23.11 dB  (H has rank <= 64 of 512: dampening required)
  256 calibration tokens: INT3 g128 GPTQ  24.36 dB  (H has rank <= 256 of 512: dampening required)
 2048 calibration tokens: INT3 g128 GPTQ  25.39 dB
domain shift, INT3 g128 (RTN on B 12.90 dB): calibrated on A -> test A 25.39, test B 24.45 | calibrated on B -> test B 24.68
unseen directions, INT3 g128: calibrated on C -> test C 22.98 dB, test D 13.29 dB (RTN on D 13.07 dB)
noise floor 0.25 (H eigenvalue spread     83812x): INT4 g128 RTN 19.78 dB, GPTQ 35.16 dB
noise floor 1.00 (H eigenvalue spread      5380x): INT4 g128 RTN 19.81 dB, GPTQ 27.53 dB
noise floor 4.00 (H eigenvalue spread       434x): INT4 g128 RTN 19.97 dB, GPTQ 20.60 dB
dead features, no fix, no damping: LinAlgError (Singular matrix)
with the fix (H_jj := 1, W_j := 0) it runs -- but if those features ARE active at test time: INT4 g128 17.94 dB instead of 32.05
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>The Cholesky formulation with lazy batches reproduces the textbook OBS loop exactly, and block size 128 gives the same result as block size 1. On held-out tokens GPTQ improves INT4 g128 from 19.8 to 32.1 dB and INT3 g128 from 12.9 to 25.4 dB; act-order adds 0.6–0.8 dB. Dampening is flat from 0.01% to 10% and hurts at 100%. With 64 or 256 calibration tokens (fewer than the 512 features) H is singular and dampening carries it, at a 1–2 dB cost. Re-weighting the input factors (domain B) costs about 1 dB, but calibrating on data that never excites half the factors leaves those directions at RTN quality: 23.0 dB in-domain, 13.3 dB on the unseen directions, against 13.1 dB for RTN. GPTQ's gain shrinks from 15.4 dB to 0.6 dB as the input spectrum becomes flatter. Without the dead-feature rule and dampening, the factorization fails; with the rule, the never-calibrated features' weights are zeroed and the layer loses 14 dB where they are active.</div>

Two of these results explain most real-world GPTQ behaviour:

- **The gain is a property of the inputs, not the weights.** GPTQ trades weight error for output error by pushing error into low-energy input directions. If the input covariance is nearly isotropic, there is nowhere to push it and GPTQ ≈ RTN. LLM activations are strongly anisotropic (a few outlier features, a decaying spectrum), which is why GPTQ helps them so much.
- **Calibration defines which directions are "low-energy".** Directions the calibration set never excites look free, so GPTQ dumps error there. If deployment uses them, that error comes back. This is the mechanism behind GPTQ's calibration-domain sensitivity — and why calibrating a code model on web text, or a multilingual model on English, can underperform RTN on the neglected domain.

<div class="rung" data-r="4" data-t="Running GPTQ on a real model"></div>

## GPTQModel

```python
# no-run — GPTQModel: W4A16 g128 with act-order
from datasets import load_dataset
from gptqmodel import GPTQModel, QuantizeConfig
calib = load_dataset("allenai/c4", data_files="en/c4-train.00001-of-01024.json.gz", split="train").select(range(1024))["text"]
cfg = QuantizeConfig(bits=4, group_size=128, desc_act=True, damp_percent=0.01, sym=True)
model = GPTQModel.load("meta-llama/Llama-3.1-8B-Instruct", cfg)
model.quantize(calib, batch_size=4)
model.save("Llama-3.1-8B-Instruct-GPTQ-4bit")
```

GPTQModel is the maintained successor of AutoGPTQ; its checkpoints load in transformers, vLLM and SGLang, which pick Marlin-family kernels when the GPU supports them ([Chapter 41](./41_quantized_kernels.md)).

## llm-compressor

```python
# no-run — llm-compressor: GPTQ in a recipe, saved in compressed-tensors format for vLLM
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"], dampening_frac=0.01)
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", dataset="open_platypus", recipe=recipe,
        max_seq_length=2048, num_calibration_samples=512, output_dir="Llama-3.1-8B-Instruct-W4A16")
```

llm-compressor composes GPTQ with other modifiers in one recipe — SmoothQuant before a W8A8 GPTQ pass, for example ([Chapter 26](./26_smoothquant.md)).

## Failure modes and what to do

| Symptom | Cause | Fix | Choose this when |
|---|---|---|---|
| Good perplexity, poor on the target task | calibration domain doesn't excite the task's directions | calibrate on in-domain data (code, other languages, chat format) | Any specialized deployment |
| Cholesky fails / NaNs | H singular: dead features, too few tokens, FP16 accumulation | raise `damp_percent` to 0.1; more tokens; accumulate H in FP32 | Small calibration sets, MoE experts |
| Large loss at 3 bits | groups too large | g32–g64; act-order; or move to AWQ/codebooks | Below 4 bits |
| Collapse at 2 bits | uniform grid too coarse | vector or trellis codebooks with incoherence ([Chapter 30](./30_extreme_low_bit.md)) | 2 bits and below |
| Slow inference with act-order | non-contiguous groups (`g_idx`) | `static_groups`, or kernels that reorder | Throughput-critical serving |
| MoE experts degraded | few calibration tokens routed to some experts | more data; per-expert dampening ([Chapter 33](./33_moe_ssm_multimodal.md)) | Mixture-of-experts |

<div class="callout pitfall"><span class="ct">GPTQ pitfalls</span><ul><li><b>Quantizing <code>lm_head</code> and embeddings with the body.</b> Usually kept at higher precision; they are large in memory but sensitive.</li><li><b>Calibrating on the wrong chat template.</b> Instruction-tuned models should see calibration text in their chat format.</li><li><b>Comparing against per-channel RTN.</b> Compare against INT4 g128 RTN at the same bits per weight (Chapter 23).</li><li><b>Trusting perplexity alone.</b> Use KL-divergence to the BF16 model and a task benchmark (Chapter 48).</li></ul></div>

<div class="rung" data-r="5" data-t="After GPTQ"></div>

## Where the GPTQ idea went next

- **GPTQ inside other pipelines.** Rotation methods (QuaRot, SpinQuant — [Chapter 27](./27_rotation_methods.md)) apply GPTQ to rotated weights; codebook methods (QuIP#, AQLM, QTIP — [Chapter 30](./30_extreme_low_bit.md)) use the same Hessian-weighted error with vector or trellis codebooks in place of the scalar grid.
- **Beyond the layer-wise objective.** The layer-wise loss ignores how errors propagate; methods that weight it by downstream sensitivity, or fine-tune scales end to end after GPTQ, recover more at 2–3 bits.
- **GPTQ for other architectures.** The same derivation applies to convolutions written as GEMMs ([Chapter 34](./34_cross_pollination.md)) and to ViT linear layers — with the caveats about depthwise layers and calibration coverage.
- **Pruning.** SparseGPT (Frantar & Alistarh, 2023) applies the same machinery to pruning, and joint sparsity + quantization uses one pass for both.

<div class="callout frontier"><span class="ct">Open question</span>GPTQ's quality depends on its calibration set, yet there is no principled way to choose one: published practice ranges from random web text to task data, and the optimal amount and mixture for a general-purpose chat model is unsettled. The mechanism measured above — error pushed into unexcited directions — suggests that coverage matters more than size, but how to measure coverage for an LLM is open.</div>

<details class="walk" id="walk-gptaq" data-walk="llmq/gptaq"><summary>GPTAQ: aim at the output of the original model</summary></details>

<details class="walk" id="walk-sparsegpt" data-walk="prune/sparsegpt"><summary>SparseGPT: prune a column and repair the rest</summary></details>

<div class="rung-end"></div>

## Key Takeaways

- GPTQ minimizes each layer's output error $\|WX - \widehat W X\|^2$; the Hessian $H = 2XX^\top$ is exact and shared by all rows.
- After quantizing one weight, the optimal correction to the others is $-\frac{w_q - \operatorname{quant}(w_q)}{[H^{-1}]_{qq}} H^{-1}_{q,:}$ (OBS).
- GPTQ makes OBQ fast with one column order for all rows, lazy block updates, and a Cholesky factor of $H^{-1}$ whose rows are exactly the eliminated inverses' rows.
- Knobs: g128 at 4 bits, g32–64 at 3; act-order for accuracy (with static groups or reordering kernels); dampening 0.01–0.1.
- The gain comes from anisotropic inputs and vanishes in directions calibration never excites — calibrate in-domain.

## Check yourself

<details class="check"><summary>Why does every row of W share the same Hessian in GPTQ's objective?</summary><p>Each row's output error is $(w - \hat w) X X^\top (w - \hat w)^\top$, which depends on the inputs $X$ only. All rows see the same inputs, so $H = 2XX^\top$ is the same.</p></details>

<details class="check"><summary>What does the Cholesky reformulation compute once, and what does it replace?</summary><p>The upper Cholesky factor $U$ of $H^{-1}$. Row $q$ of $U$ (times $U_{qq}$) equals row $q$ of the inverse Hessian after eliminating the first $q$ columns, so it replaces $d_\text{in}$ successive, numerically fragile Gaussian eliminations.</p></details>

<details class="check"><summary>GPTQ gives a large gain over RTN on one model and almost none on another. What property of the activations explains it?</summary><p>How anisotropic the input covariance is. GPTQ pushes error into low-energy input directions; if the spectrum is flat there is nowhere to push it.</p></details>

<details class="check"><summary>Why does act-order make grouped kernels slower, and how is that avoided?</summary><p>Groups are formed in the permuted order, so a group's columns are scattered in the original layout and each column needs its own group index. Static groups (parameters computed in the original order) or reordering the weights and activations once at load time restore contiguous groups.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Optimal Brain Damage | LeCun, Denker, Solla, 1989 | [NeurIPS 1989](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html) | Second-order saliency with a diagonal Hessian |
| Second order derivatives for network pruning: Optimal Brain Surgeon | Hassibi & Stork, 1993 | [NeurIPS 1992](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html) | Full inverse-Hessian update of the remaining weights |
| Optimal Brain Compression | Frantar & Alistarh, 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) | OBC/OBQ: layer-wise exact OBS for pruning and quantization |
| GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers | Frantar, Ashkboos, Hoefler, Alistarh, 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | The algorithm, Cholesky reformulation, lazy batches, results at 175B |
| SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot | Frantar & Alistarh, 2023 | [arXiv:2301.00774](https://arxiv.org/abs/2301.00774) | The same machinery applied to pruning |
| GPTQModel | ModelCloud | [github.com/ModelCloud/GPTQModel](https://github.com/ModelCloud/GPTQModel) | `QuantizeConfig`, act-order, static groups |
| llm-compressor | vLLM project | [github.com/vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | `GPTQModifier` recipes, compressed-tensors output |
| ExLlamaV2 | turboderp | [github.com/turboderp/exllamav2](https://github.com/turboderp/exllamav2) | Act-order with reordering kernels |
