---
title: "Chapter 27 — Rotation and Incoherence"
description: "Why an orthogonal transform on the weights and its inverse on the activations leaves a transformer exactly invariant while spreading outlier energy across every channel; computational invariance and RMSNorm; randomized Hadamard transforms; QuaRot's fused and online rotations; SpinQuant's Cayley optimization on the Stiefel manifold; FlatQuant's learned affine transforms; DuQuant's rotation plus permutation; the cost of each rotation; and why this family defines W4A4 — measured from scratch, including a learned rotation."
related:
  - { id: mo-outliers, why: "The outlier problem and the transform family that solves it." }
  - { id: math, why: "Orthogonal matrices, Hadamard transforms and manifolds." }
  - { id: langmod-qtech, why: "Rotation-based LLM quantization." }
---

[← Back to Table of Contents](./README.md)

# Chapter 27 — Rotation and Incoherence

> *"You cannot shrink an outlier without changing the model. You can spread it so thin it stops being one — and then un-spread it for free."*

<div class="rung" data-r="0" data-t="Spreading the butter"></div>

## The lump of butter

You drop a big lump of butter on one corner of your toast. The rest of the toast is dry. If you had to describe the toast with only a few words per square — "no butter", "a bit", "lots" — you'd have to use "lots" for the corner and "no butter" everywhere else, and you'd lose all the detail.

So you **spread it**. Now every square has about the same amount, and "a bit, a bit, a bit" describes the whole toast pretty well.

With real butter you can't un-spread. With numbers you can: spreading is a kind of **rotation** — a careful mixing of all the channels — and every rotation has an exact opposite. A rotation-based method spreads a layer's loud channels into all the others before quantizing, so no channel is extreme any more, and puts the opposite rotation on the weights, so the layer computes exactly the same thing. The outlier hasn't gone anywhere — it has been spread so thin that the coarse 4-bit grid fits everything.

<div class="rung" data-r="1" data-t="Rotate, quantize, and the model doesn't notice"></div>

## The invariance

For any orthogonal matrix $Q$ ($QQ^\top = I$):

$$Y = XW = (XQ)(Q^\top W).$$

In float, nothing changes. But $XQ$ mixes every activation channel into every other, so a few huge channels become many moderate ones; and $Q^\top W$ does the same to the weights. Both become **incoherent** — no entry is much larger than a typical one — which is exactly what a uniform low-bit grid needs.

<div class="cards">
<div class="card c5"><span class="k">before</span><h4>A few channels at 40×</h4><p>Per-token scales are set by the outliers; at 4 bits every other channel rounds to a handful of levels.</p></div>
<div class="card c2"><span class="k">after</span><h4>Every channel moderate</h4><p>The outlier energy is spread over all channels; per-token max/rms falls to that of Gaussian noise.</p></div>
<div class="card c4"><span class="k">cost</span><h4>Mostly free</h4><p>Most rotations fold into adjacent weights offline; a few run online as fast Hadamard transforms.</p></div>
</div>

<div class="lab" data-lab="rotate"><noscript>Interactive: a 2-D rotation and a 256-D randomized Hadamard spreading outlier channels, against INT4, NVFP4 and MXFP4.</noscript></div>

Unlike SmoothQuant's diagonal scaling ([Chapter 26](./26_smoothquant.md)), which *moves* difficulty from activations to weights, a rotation *dissolves* it on both sides at once. That is why rotation is the family that makes **W4A4** work.

<div class="rung" data-r="2" data-t="How rotation is made exact and cheap in a transformer"></div>

## Why a random rotation flattens magnitudes

Take a vector $x$ with one huge entry, $x = M e_i$. Multiply by a random orthogonal $Q$: $(xQ)_j = M\, Q_{ij}$, and the entries of a random orthogonal row are all about $\pm 1/\sqrt{n}$. The spike becomes $n$ entries of size $M/\sqrt n$ — perfectly flat. For a general vector, each rotated coordinate is a random combination of all inputs, approximately Gaussian with variance $\|x\|^2/n$ by the central limit theorem; the maximum over $n$ coordinates is then a few standard deviations, about $\sqrt{2\ln n}$ times the RMS, **regardless of how spiky $x$ was**. Rotation trades "one coordinate carries the energy" for "every coordinate carries a little".

## Randomized Hadamard transforms

A dense random orthogonal matrix costs $O(n^2)$ to apply. A **Hadamard matrix** $H_n$ (entries $\pm 1/\sqrt n$, $H H^\top = I$) has the same flattening effect on spikes and applies in $O(n \log n)$ with the fast Walsh–Hadamard transform — a butterfly of additions and subtractions. Multiplying by a random diagonal of signs first, $Q = D H$, randomizes it so that no fixed input pattern can stay concentrated. For dimensions that are not powers of two (Llama's 14336-wide MLP), Kronecker products of a small known Hadamard matrix and a power-of-two one are used.

## Computational invariance in transformers

Rotating one linear layer is easy. Rotating the **residual stream** — the hidden state every block reads and writes — requires that everything touching it commutes with the rotation. Two things do not, by default:

- **LayerNorm's mean subtraction and its learned $\gamma, \beta$.** SliceGPT's observation (Ashkboos et al., 2024): RMSNorm without its per-channel $\gamma$ commutes with orthogonal matrices, because $\|xQ\| = \|x\|$, so $\operatorname{RMSNorm}(xQ) = \operatorname{RMSNorm}(x)\,Q$. Fold $\gamma$ into the next linear layers' weights first (and convert LayerNorm to RMSNorm by absorbing the mean subtraction into the preceding weights), and the residual stream can be rotated freely.
- **Nonlinearities** (SiLU, softmax) do not commute with rotations — so rotations are placed only where they meet linear maps on both sides, or applied online right before a linear layer.

## QuaRot: where the rotations go

QuaRot (Ashkboos et al., 2024) inserts randomized Hadamard rotations at four kinds of places in a Llama-style block:

| Rotation | Where | Dimension | How it's applied | Runtime cost | Choose this when |
|---|---|---|---|---|---|
| **R1** | residual stream | hidden size (4096) | folded into embeddings, every weight that reads the residual (q, k, v, gate, up) and writes it (o, down), and `lm_head` | none | Always — the main outlier fix |
| **R2** | inside attention, per head: values → `o_proj` | head dim (128) | folded into `v_proj` outputs and `o_proj` inputs | none | Always |
| **R3** | queries and keys after RoPE | head dim (128) | online Hadamard on Q and K (cancels in $QK^\top$) | small: $O(d \log d)$ per head per token | Quantizing the KV cache |
| **R4** | input of `down_proj` | intermediate size (14336) | online Hadamard; its transpose folded into `down_proj` | moderate: a Kronecker Hadamard per token | Quantizing `down_proj`'s activations to 4 bits |

R1 and R2 are free because a linear map sits on both sides of them. R3 and R4 sit after nonlinearities (RoPE, the SwiGLU product) and must run online; QuaRot implements them as fused fast Hadamard kernels. With these four, every activation that enters a 4-bit GEMM — and the KV cache — is incoherent, and QuaRot ran Llama-2 models end to end at W4A4KV4 with a small perplexity increase.

<details class="walk" id="walk-quarot" data-walk="llmq/quarot"><summary>QuaRot: rotate the hidden states so that no channel stands out</summary></details>

## SpinQuant: learning the rotation

SpinQuant (Liu et al., 2024) observed that **different random rotations give noticeably different quantized accuracy**, so the choice of rotation is worth optimizing. It keeps R3 and R4 as online Hadamards and **learns R1 and R2** — the free, fused ones — by minimizing the quantized network's loss on calibration data.

The rotation must stay orthogonal during training. SpinQuant uses **Cayley SGD** on the Stiefel manifold: from the Euclidean gradient $G$ of the loss with respect to $R$, form the skew-symmetric matrix $A = G R^\top - R G^\top$ and update

$$R \leftarrow \Big(I + \tfrac{\eta}{2} A\Big)^{-1}\Big(I - \tfrac{\eta}{2} A\Big) R,$$

which is exactly orthogonal for any step size (rung 3 proves it). Gradients pass through the quantizers with the straight-through estimator. After training, the learned R1 and R2 are folded into the weights like random ones — learning costs calibration time, not inference time.

<details class="walk" id="walk-spin" data-walk="llmq/spin"><summary>SpinQuant: learn the rotation</summary></details>

## FlatQuant and DuQuant

- **FlatQuant** (Sun et al., 2024) drops orthogonality: it learns an invertible **affine** transform per linear layer, $Y = (XP)(P^{-1}W)$, with $P$ structured as a Kronecker product of two small matrices so applying it online is cheap, plus learnable clipping. Not being restricted to rotations lets it flatten more aggressively; it reports W4A4 results within about a point of FP16 accuracy on Llama-3-70B.
- **DuQuant** (Lin et al., 2024) uses outlier-aware **block-diagonal rotations**, then a **zigzag permutation** that distributes the outlier channels evenly across blocks, then another block rotation — so small, cheap rotations achieve what one large rotation would.

<details class="walk" id="walk-flat" data-walk="llmq/flat"><summary>DuQuant, FlatQuant, OSTQuant: transforms with more freedom</summary></details>

## The cost question

| Transform | Applied at inference as | Extra work per token | Accuracy at W4A4 | Choose this when |
|---|---|---|---|---|
| SmoothQuant scaling | folded | none | insufficient alone | W8A8 INT8 |
| Random R1/R2 (QuaRot) | folded | none | good | Baseline rotation |
| Learned R1/R2 (SpinQuant) | folded | none | better; depends on calibration | Accuracy without runtime cost |
| Online Hadamard R3/R4 | fast Hadamard kernel | $O(d \log d)$ per token | needed for KV4 and 4-bit `down_proj` inputs | Full W4A4KV4 |
| Learned affine (FlatQuant) | Kronecker matmul per layer | small matmuls per token | strongest reported | Best W4A4 accuracy, custom kernels |
| Block rotation + permutation (DuQuant) | block matmuls + gather | small | strong | When large online rotations are too slow |

The rotation family defines the state of the art at W4A4 because it is the only family that fixes activation outliers **without moving them anywhere**: there is nowhere left for 4-bit activations to put a 40× channel, and rotation is the one transform that removes the channel as a concept. On GPUs, the 4-bit activation path needs hardware to match: INT4 tensor cores (Ampere and Ada, not Hopper) or FP4 (Blackwell, where rotation also helps MXFP4 and NVFP4 — [Chapter 29](./29_fp8_and_fp4.md)).

<div class="rung" data-r="3" data-t="Rotations, measured and learned"></div>

## The experiment

The code builds a 1024 × 1024 layer with 12 outlier activation channels at 40× and four massive tokens at 8×. It verifies the invariance and RMSNorm's commutation with a randomized Hadamard rotation, measures incoherence (per-token max/rms), and compares W8A8, W4A8, W4A4 and W4A4 + GPTQ with no transform, SmoothQuant, a dense random orthogonal matrix and a randomized Hadamard. It then measures how much 20 random rotations differ and learns one with Cayley SGD.

<details class="code-fold" markdown="1">
<summary>Hadamard, random and learned rotations at W4A4 (61 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
K, N, T = 1024, 1024, 512
sqnr = lambda a, ah: 10 * np.log10((a ** 2).mean() / ((a - ah) ** 2).mean())
def fwht(x):                                                   # fast Walsh-Hadamard transform along the last axis, orthonormal
    x = x.copy(); h, n = 1, x.shape[-1]
    while h < n:
        x = x.reshape(*x.shape[:-1], -1, 2, h); a, b = x[..., 0, :].copy(), x[..., 1, :].copy()
        x[..., 0, :], x[..., 1, :] = a + b, a - b; x = x.reshape(*x.shape[:-3], n); h *= 2
    return x / np.sqrt(n)
signs = rng.choice([-1.0, 1.0], K)
hadamard = lambda X: fwht(X * signs)                          # X -> X D H : a randomized Hadamard rotation
Qrand = np.linalg.qr(rng.standard_normal((K, K)))[0]           # a dense random orthogonal matrix, for comparison

X = rng.standard_normal((T, K)); X[:, rng.choice(K, 12, replace=False)] *= 40          # outlier channels
X[rng.choice(T, 4, replace=False)] *= 8                                                # a few massive tokens
W = rng.laplace(size=(K, N)) * 0.02; Y = X @ W
R = hadamard(np.eye(K))                                        # the rotation as an explicit matrix: R = D H
print(f"R orthogonal: max |R R^T - I| = {np.abs(R @ R.T - np.eye(K)).max():.1e};  (XR)(R^T W) = XW to {np.abs((X @ R) @ (R.T @ W) - Y).max():.1e}")
rms = lambda v: v / np.sqrt((v ** 2).mean(-1, keepdims=True))
print(f"RMSNorm commutes with R: max |rms(xR) - rms(x)R| = {np.abs(rms(X @ R) - rms(X) @ R).max():.1e}")
peak = lambda M: np.mean(np.abs(M).max(1) / np.sqrt((M ** 2).mean(1)))                  # mean per-token max/rms
print(f"per-token max/rms: original {peak(X):5.1f} | Hadamard {peak(X @ R):4.2f} | random orthogonal {peak(X @ Qrand):4.2f}"
      f" | i.i.d. Gaussian reference {peak(rng.standard_normal((T, K))):4.2f}")

def qa(A, b): s = np.abs(A).max(1, keepdims=True) / (2 ** (b - 1) - 1); return np.clip(np.round(A / s), -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1) * s
def qw(B, b): return qa(B.T, b).T                               # per-output-channel weight scales
def gptq(B, A, b, damp=0.01):                                  # compact GPTQ on B (K x N) with inputs A (T x K), per-channel
    Wt = B.T.copy(); H = 2 * A.T @ A / len(A); H += damp * np.mean(np.diag(H)) * np.eye(K)
    U = np.linalg.cholesky(np.linalg.inv(H)).T; s = np.abs(Wt).max(1) / (2 ** (b - 1) - 1); Q = np.zeros_like(Wt)
    for i in range(K):
        Q[:, i] = np.clip(np.round(Wt[:, i] / s), -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1) * s
        Wt[:, i:] -= np.outer((Wt[:, i] - Q[:, i]) / U[i, i], U[i, i:])
    return Q.T
sm = np.sqrt(np.abs(X).max(0) / np.abs(W).max(1))              # SmoothQuant, alpha = 0.5, for comparison
cases = {"none": (X, W), "SmoothQuant a=0.5": (X / sm, W * sm[:, None]),
         "random orthogonal": (X @ Qrand, Qrand.T @ W), "randomized Hadamard": (X @ R, R.T @ W)}
print(f"{'transform':22s}" + "".join(f"{c:>12s}" for c in ("W8A8", "W4A8", "W4A4", "W4A4+GPTQ")) + "   (output SQNR, dB)")
for name, (A, B) in cases.items():
    r = [sqnr(Y, qa(A, ab) @ qw(B, wb)) for wb, ab in ((8, 8), (4, 8), (4, 4))]
    r.append(sqnr(Y, qa(A, 4) @ gptq(B, qa(A, 4), 4)))
    print(f"{name:22s}" + "".join(f"{v:12.2f}" for v in r))

# SpinQuant in miniature (K = 128): random rotations differ; learn one with Cayley SGD on the Stiefel manifold
k = 128; hot = rng.choice(k, 3, replace=False); Ws = W[:k, :256]
def mk(n): A = rng.standard_normal((n, k)); A[:, hot] *= 40; return A
Xs, Xh = mk(512), mk(2048); Ys, Yh = Xs @ Ws, Xh @ Ws        # calibration tokens, held-out tokens
def w4a4(Rm, A, Yr): return sqnr(Yr, qa(A @ Rm, 4) @ qw(Rm.T @ Ws, 4))
had = [fwht(np.eye(k) * rng.choice([-1.0, 1.0], k)) for _ in range(20)]
orth = [np.linalg.qr(rng.standard_normal((k, k)))[0] for _ in range(20)]
for name, Rs in (("randomized Hadamard", had), ("random orthogonal", orth)):
    v = [w4a4(Rm, Xh, Yh) for Rm in Rs]
    print(f"W4A4, 20 {name} draws: held-out {min(v):5.2f} .. {max(v):5.2f} dB (identity {w4a4(np.eye(k), Xh, Yh):5.2f} dB)")
Rk = had[int(np.argmin([w4a4(Rm, Xs, Ys) for Rm in had]))]; start = (w4a4(Rk, Xs, Ys), w4a4(Rk, Xh, Yh))
for step in range(300):
    Ah, Bh = qa(Xs @ Rk, 4), qw(Rk.T @ Ws, 4); G = 2 * (Ah @ Bh - Ys) / Ys.size     # dL/dY_hat
    gR = Xs.T @ (G @ Bh.T) + Ws @ (Ah.T @ G).T                                       # straight-through gradient w.r.t. R
    S = gR @ Rk.T - Rk @ gR.T                                                        # skew-symmetric tangent direction
    Rk = np.linalg.solve(np.eye(k) + 0.025 * S, (np.eye(k) - 0.025 * S) @ Rk)        # Cayley step (lr 0.05): stays orthogonal
print(f"learned from the worst Hadamard draw: calibration {start[0]:5.2f} -> {w4a4(Rk, Xs, Ys):5.2f} dB, held-out "
      f"{start[1]:5.2f} -> {w4a4(Rk, Xh, Yh):5.2f} dB; orthogonality error {np.abs(Rk @ Rk.T - np.eye(k)).max():.1e}")
```

```text
R orthogonal: max |R R^T - I| = 0.0e+00;  (XR)(R^T W) = XW to 1.7e-13
RMSNorm commutes with R: max |rms(xR) - rms(x)R| = 6.2e-15
per-token max/rms: original  17.9 | Hadamard 2.88 | random orthogonal 3.43 | i.i.d. Gaussian reference 3.44
transform                     W8A8        W4A8        W4A4   W4A4+GPTQ   (output SQNR, dB)
none                         26.90       12.93        9.76        9.92
SmoothQuant a=0.5            37.69       16.29       13.18       15.35
random orthogonal            39.18       16.95       13.94       16.92
randomized Hadamard          39.83       16.77       14.58       18.54
W4A4, 20 randomized Hadamard draws: held-out 17.27 .. 17.66 dB (identity 13.19 dB)
W4A4, 20 random orthogonal draws: held-out 15.15 .. 16.24 dB (identity 13.19 dB)
learned from the worst Hadamard draw: calibration 17.23 -> 17.93 dB, held-out 17.27 -> 17.92 dB; orthogonality error 1.8e-14
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>The rotated layer reproduces the float output to 1e−13, and RMSNorm commutes with the rotation to 1e−15. Per-token max/rms falls from 17.9 to 2.9 (Hadamard) and 3.4 (random orthogonal) — at or below i.i.d. Gaussian noise. At W4A4 the unrotated layer gives 9.8 dB, SmoothQuant 13.2, random orthogonal 13.9 and Hadamard 14.6; adding GPTQ on the rotated weights lifts Hadamard to 18.5 dB, while GPTQ does almost nothing without rotation (9.9 dB). Twenty randomized-Hadamard draws span 17.3–17.7 dB and beat every random orthogonal draw (15.2–16.2 dB). Cayley SGD starting from the worst Hadamard draw reaches 17.9 dB on held-out tokens — above the best random draw — and stays orthogonal to 1e−14.</div>

Three observations generalize. **Rotation and GPTQ compose**: rotation removes the activation outliers, which makes 4-bit activations possible, and incoherent weights are exactly what GPTQ's Hessian-weighted rounding works best on. **Hadamard beats dense random orthogonal** on spiky data: its rows have equal-magnitude entries, so a spike is spread exactly evenly, while a random orthogonal row spreads it unevenly. **Learning helps, modestly**: on one layer with a proxy loss the gain over a good random draw is under a dB; SpinQuant's larger reported gains come from optimizing the whole network's loss, where poor random draws are much worse.

### The Cayley transform keeps $R$ orthogonal

Let $B = \frac{\eta}{2} A$ with $A^\top = -A$, and $C = (I + B)^{-1}(I - B)$. Since $(I + B)$ and $(I - B)$ commute, and $(I \pm B)^\top = I \mp B$,

$$C^\top C = (I + B)(I - B)^{-1}(I + B)^{-1}(I - B) = (I + B)(I + B)^{-1}(I - B)^{-1}(I - B) = I.$$

So $C$ is orthogonal for any $\eta$, and $R \leftarrow C R$ stays on the Stiefel manifold exactly. The skew-symmetric $A = GR^\top - RG^\top$ is the projection of the Euclidean gradient onto the tangent space, so for small $\eta$ the step follows the steepest descent direction among orthogonal matrices.

### Why a spike becomes perfectly flat under Hadamard

For $x = M e_i$, $(x D H)_j = M\, d_i\, H_{ij} = \pm M/\sqrt n$ for every $j$: max/rms is exactly 1. For a sum of a few spikes, each coordinate is a signed sum of a few terms of equal size, so the result is bounded tightly — which is why Hadamard's max/rms (2.9) came out *below* the Gaussian reference (3.4) on data dominated by outlier channels.

<div class="rung" data-r="4" data-t="Rotating a real model"></div>

## Fusing R1 into a Llama checkpoint

The free rotation is a few lines of weight surgery. In PyTorch's `nn.Linear`, the weight is `[out, in]` and computes $y = x W^\top$, so a layer that *reads* the residual stream gets $W \leftarrow W R$ and a layer that *writes* it gets $W \leftarrow R^\top W$.

```python
# no-run — fold RMSNorm gammas, then rotate the residual stream of a Llama model by R (hidden x hidden)
import torch
@torch.no_grad()
def rotate_residual(model, R):
    def fold(norm, linears):                       # move gamma into the following linear layers
        for lin in linears: lin.weight.mul_(norm.weight[None, :])
        norm.weight.fill_(1.0)
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        fold(layer.input_layernorm, [a.q_proj, a.k_proj, a.v_proj])
        fold(layer.post_attention_layernorm, [m.gate_proj, m.up_proj])
        for lin in (a.q_proj, a.k_proj, a.v_proj, m.gate_proj, m.up_proj):   # read the residual
            lin.weight.copy_(lin.weight.double() @ R)
        for lin in (a.o_proj, m.down_proj):                                     # write the residual
            lin.weight.copy_(R.T @ lin.weight.double())
    fold(model.model.norm, [model.lm_head])
    model.model.embed_tokens.weight.copy_(model.model.embed_tokens.weight.double() @ R)
    model.lm_head.weight.copy_(model.lm_head.weight.double() @ R)
```

(For models with tied embeddings, untie them first; biases on writing layers rotate as $b \leftarrow bR$.) After this, quantize the weights with GPTQ and the activations per token at 4 bits; add the online R3/R4 Hadamards for a full W4A4KV4 model.

## Tools

- **QuaRot, SpinQuant, FlatQuant, DuQuant** each have a reference implementation with fused-Hadamard kernels for evaluation.
- **llm-compressor** includes Hadamard-transform modifiers (QuIP- and SpinQuant-style) that compose with its GPTQ modifier; vLLM runs the resulting checkpoints with online transforms where needed.
- **NVIDIA ModelOpt** applies rotations for NVFP4 and other low-bit formats.

<div class="callout pitfall"><span class="ct">Rotation pitfalls</span><ul><li><b>Rotating without folding γ.</b> RMSNorm with a per-channel γ does not commute with rotation; the model silently breaks.</li><li><b>Tied embeddings.</b> Rotating <code>embed_tokens</code> and <code>lm_head</code> differently requires untying them.</li><li><b>Rotating in low precision.</b> Do the weight surgery in FP64 or FP32 and cast afterwards; BF16 matmuls accumulate visible error.</li><li><b>Forgetting the online rotations at inference.</b> If calibration used R3/R4 but the serving kernel doesn't apply them, the quantized activations are wrong.</li><li><b>Expecting rotation to help W4A16.</b> Weight-only quantization doesn't see activation outliers; rotation helps it only through weight incoherence, which GPTQ/AWQ already exploit.</li></ul></div>

<div class="rung" data-r="5" data-t="Where rotation is going"></div>

## Open directions

- **Rotation for FP4 formats.** Block-scaled formats (MXFP4, NVFP4) already absorb some outliers per block; block-sized Hadamard rotations matched to the scaling block are the current recipe for MXFP4 in particular.
- **Rotation in training.** Hadamard transforms inside FP8 and FP4 training recipes spread outliers before low-precision GEMMs in the backward pass as well as the forward.
- **Rotation and codebooks.** QuIP and QuIP# introduced incoherence processing for 2-bit weights; combined with lattice codebooks it underpins today's best 2-bit results ([Chapter 30](./30_extreme_low_bit.md)).
- **How much to learn.** Random, learned-orthogonal (SpinQuant), learned-affine (FlatQuant) and block-structured (DuQuant) transforms trade calibration cost and runtime cost for accuracy; the frontier between them moves with every model generation.

<div class="callout frontier"><span class="ct">Open question</span>Rotation hides outliers rather than removing their cause — massive activations that act as attention sinks are a functional part of the model. Whether models trained with built-in rotations or outlier-suppressing architectures make post-hoc rotation unnecessary, or whether rotation becomes a permanent part of low-precision inference, is not yet clear.</div>

<div class="rung-end"></div>

## Key Takeaways

- $Y = (XQ)(Q^\top W)$ for orthogonal $Q$ is exact; rotation makes both activations and weights incoherent, which is what 4-bit grids need.
- Random rotations flatten spikes because each output coordinate mixes all inputs; randomized Hadamard transforms do it in $O(n \log n)$ and spread spikes exactly evenly.
- RMSNorm commutes with rotations once γ is folded into the next weights — computational invariance — so the residual stream can be rotated for free.
- QuaRot: R1 (residual) and R2 (per-head values) fold into weights; R3 (Q/K) and R4 (`down_proj` input) run online.
- SpinQuant learns R1/R2 with Cayley SGD on the Stiefel manifold; FlatQuant learns affine transforms; DuQuant uses block rotations with permutation.
- Rotation + GPTQ is the backbone of W4A4.

## Check yourself

<details class="check"><summary>Why must RMSNorm's γ be folded into the next layer before the residual stream is rotated?</summary><p>RMSNorm(xQ) = RMSNorm(x)Q only for the normalization part, since ‖xQ‖ = ‖x‖. A per-channel γ does not commute with Q (diag(γ)Q ≠ Q diag(γ) in general), so it must be moved into the following linear layer first.</p></details>

<details class="check"><summary>Which QuaRot rotations are free at inference, and why can't the others be?</summary><p>R1 and R2 are free because a linear map sits on both sides: the rotation folds into one weight and its transpose into the other. R3 follows RoPE and R4 follows the SwiGLU product — nonlinear operations — so they must be applied online before the next quantized GEMM.</p></details>

<details class="check"><summary>Why does the Cayley update keep R exactly orthogonal?</summary><p>For skew-symmetric A, (I + ηA/2)⁻¹(I − ηA/2) is orthogonal (the Cayley transform of a skew matrix), and a product of orthogonal matrices is orthogonal.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| QuIP: 2-Bit Quantization of Large Language Models With Guarantees | Chee et al., 2023 | [arXiv:2307.13304](https://arxiv.org/abs/2307.13304) | Incoherence processing with random orthogonal transforms |
| QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks | Tseng et al., 2024 | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) | Randomized Hadamard incoherence |
| SliceGPT: Compress Large Language Models by Deleting Rows and Columns | Ashkboos et al., 2024 | [arXiv:2401.15024](https://arxiv.org/abs/2401.15024) | Computational invariance; RMSNorm commuting with rotations |
| QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs | Ashkboos et al., 2024 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) | R1–R4 placement, fused and online Hadamards, W4A4KV4 |
| SpinQuant: LLM Quantization with Learned Rotations | Liu et al., 2024 | [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) | Variance across random rotations; learned R1/R2 with Cayley SGD |
| FlatQuant: Flatness Matters for LLM Quantization | Sun et al., 2024 | [arXiv:2410.09426](https://arxiv.org/abs/2410.09426) | Learned Kronecker-structured affine transforms |
| DuQuant: Distributing Outliers via Dual Transformation | Lin et al., 2024 | [arXiv:2406.01721](https://arxiv.org/abs/2406.01721) | Block rotations with zigzag permutation |
| Efficient Riemannian Optimization on the Stiefel Manifold via the Cayley Transform | Li, Fuxin, Todorovic, 2020 | [arXiv:2002.01113](https://arxiv.org/abs/2002.01113) | Cayley SGD |
