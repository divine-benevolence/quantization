---
title: "Chapter 32 — Fine-Tuning Quantized Models"
description: "Training on top of quantized weights: QLoRA's NF4 base, double quantization, paged optimizers and the gradient path through a frozen 4-bit base; LoftQ's SVD initialization; QA-LoRA's group-wise adapters that merge exactly into zero-points; EfficientQAT's block-wise then end-to-end training; BitDelta's 1-bit fine-tuning deltas; and the merge-time trap — merging a BF16 adapter into an NF4 base and re-quantizing rounds most of the update away. Measured from scratch."
related:
  - { id: mo-lora, why: "LoRA, QLoRA and parameter-efficient fine-tuning in depth." }
  - { id: mo-qat, why: "Quantization-aware training, the other way to train under a quantizer." }
  - { id: pytorch, why: "PyTorch training mechanics used here." }
---

[← Back to Table of Contents](./README.md)

# Chapter 32 — Fine-Tuning Quantized Models

> *"Train on a 4-bit model and you get a 4-bit model plus a 16-bit adapter. Squash them back into 4 bits and you may get the 4-bit model you started with."*

<div class="rung" data-r="0" data-t="Sticky notes on a printed book"></div>

## Sticky notes

You have a big textbook, printed in small, slightly blurry type to save paper. Your teacher wants you to update it for this year's class. Reprinting the whole book is expensive, so you put **sticky notes** on the pages instead — small, clear, handwritten corrections. The blurry book stays as it is; the notes carry everything new.

That works well — as long as you keep the notes. Suppose someone decides the notes are untidy and **reprints the book with the notes typed in, using the same blurry small type**. Many corrections are tiny: "1.03" instead of "1.02". In blurry print, both look like "1.0". The reprint looks exactly like the old book, and the year's work is gone.

That is fine-tuning a quantized model. QLoRA keeps the big model in 4 bits (the blurry book) and trains small 16-bit adapters (the sticky notes). Serving the model with its adapters works. "Merging" the adapters into the 4-bit weights and re-quantizing — the tidy reprint — can erase most of what was learned, because the changes are smaller than the 4-bit print can show.

<div class="rung" data-r="1" data-t="The family of quantized fine-tuning methods"></div>

## What each method keeps quantized

<div class="cards">
<div class="card c1"><span class="k">QLoRA</span><h4>Frozen NF4 base + BF16 adapters</h4><p>Fine-tune a 65B model on one 48 GB GPU. The result is base + adapter, not a single quantized model.</p></div>
<div class="card c2"><span class="k">LoftQ</span><h4>Initialize the adapter to undo quantization</h4><p>Choose the quantized base and the adapter's start together so base + adapter ≈ the original weights.</p></div>
<div class="card c4"><span class="k">QA-LoRA</span><h4>Adapters that merge into zero-points</h4><p>Constrain the adapter so the merged model is still exactly an INT4 model.</p></div>
<div class="card c5"><span class="k">EfficientQAT</span><h4>Train the quantized model itself</h4><p>Block-wise training of weights and scales, then end-to-end training of the scales only.</p></div>
<div class="card c6"><span class="k">BitDelta</span><h4>Quantize the fine-tune, not the base</h4><p>Store each fine-tuned model as a 1-bit delta on a shared base.</p></div>
</div>

<div class="lab" data-lab="qlora"><noscript>Interactive: how much of a LoRA adapter survives merging into its base and re-quantizing to NF4.</noscript></div>

<div class="rung" data-r="2" data-t="How each method works"></div>

## QLoRA

QLoRA (Dettmers et al., 2023) has four ingredients:

1. **NF4 base weights** with absmax blocks of 64 ([Chapter 23](./23_weight_only_baselines.md)), frozen.
2. **Double quantization** of the absmaxes, bringing storage to ~4.127 bits per weight.
3. **Paged optimizers:** optimizer states live in NVIDIA unified memory and are paged to CPU RAM when a long sequence causes a memory spike, avoiding out-of-memory crashes.
4. **BF16 LoRA adapters** on every linear layer: $y = \widehat W x + \tfrac{\alpha}{r} B A x$ with $A \in \mathbb{R}^{r \times K}$, $B \in \mathbb{R}^{N \times r}$, $B$ initialized to zero.

### The gradient path through a frozen 4-bit base

The base weights get no gradient, but the **activations** must still be back-propagated through them, because earlier layers' adapters need $\partial L / \partial x$. Each forward and backward pass dequantizes the NF4 block to BF16 on the fly:

$$\frac{\partial L}{\partial x} = \widehat W^\top \frac{\partial L}{\partial y} + \tfrac{\alpha}{r} A^\top B^\top \frac{\partial L}{\partial y}, \qquad \frac{\partial L}{\partial B} = \tfrac{\alpha}{r}\frac{\partial L}{\partial y}(Ax)^\top, \qquad \frac{\partial L}{\partial A} = \tfrac{\alpha}{r} B^\top \frac{\partial L}{\partial y} x^\top.$$

Memory holds 4-bit weights, BF16 adapters and their optimizer states, and the activations (with gradient checkpointing, a few per layer). That is how a 65B model fits on a 48 GB GPU, and the QLoRA paper reported matching 16-bit full fine-tuning and 16-bit LoRA on its benchmarks.

A subtle consequence, measured in rung 3: because the base is quantized, the best adapter does **two** jobs — learning the task and undoing the largest directions of the base's quantization error. With a fixed rank, those jobs share the budget.

<details class="walk" id="walk-qlora" data-walk="kd/qlora"><summary>QLoRA: a 4-bit base with a float adapter</summary></details>

## LoftQ: initialize to undo the quantization

QLoRA starts from $B = 0$, so training begins at the quantized model, not the original. LoftQ (Li et al., 2023) chooses the quantized base $Q$ and the adapter's initial $A_0, B_0$ **jointly** so that $Q + B_0 A_0 \approx W$, by alternating:

$$Q_t = \operatorname{quant}(W - B_{t-1}A_{t-1}), \qquad B_t A_t = \operatorname{SVD}_r(W - Q_t).$$

Fine-tuning then starts from a much better approximation of the original model. The gain is largest where quantization error is largest — at 2–3 bits, where QLoRA can fail to recover at all.

<details class="walk" id="walk-loftq" data-walk="kd/loftq"><summary>LoftQ and PiSSA: start the adapter with something useful</summary></details>

## QA-LoRA: adapters that merge exactly

A standard LoRA update $BA$ differs for every weight, so merging it into a quantized base needs re-quantization. QA-LoRA (Xu et al., 2023) restricts the adapter to act on **group-pooled inputs**: the input is averaged within each quantization group of $G$ channels before $A$, so $A$ has $K/G$ columns and the update $BA$, expanded back, is **constant within each group**. A per-group constant added to an asymmetric quantized group is exactly a shift of its zero-point:

$$s\,(q - z) + c = s\,\big(q - (z - c/s)\big).$$

So the fine-tuned model merges into an ordinary INT4 g$G$ model — same codes, new zero-points — with no re-quantization and no loss. The price is expressiveness: the adapter can only represent updates that are constant across each group's inputs, and QA-LoRA relies on training to find a task update of that form, which the paper reports it does on its benchmarks.

## EfficientQAT

EfficientQAT (Chen et al., 2024) trains the quantized model itself, in two stages that keep memory low:

1. **Block-AP:** for each transformer block in turn, train all its weights and quantization parameters (scales, zero-points) to reconstruct the float block's outputs — reconstruction-based PTQ ([Chapter 11](./11_reconstruction_ptq.md)) with full weight updates.
2. **E2E-QP:** freeze the quantized weights and train only the **step sizes** end to end on the task loss — a tiny number of parameters, so memory stays close to inference.

The output is a plain uniform-quantized model (GPTQ/AutoRound-compatible formats), with no adapter to merge. The authors reported a 2-bit Llama-2-70B trained on a single A100-80GB in about 41 hours, within 3 points of full-precision accuracy.

<details class="walk" id="walk-llmqat" data-walk="qat/llmqat"><summary>QAT for language models: block by block, then the steps alone</summary></details>

## BitDelta

BitDelta (Liu et al., 2024) attacks a different problem: serving **many** fine-tuned variants of one base model. It quantizes each fine-tune's **delta** $\Delta W = W_\text{ft} - W_\text{base}$ to its sign and one scale per matrix, $\Delta W \approx \alpha \operatorname{sign}(\Delta W)$, then calibrates the scales by distillation. Fine-tuning deltas are small and compressible; storing them at 1 bit lets many variants share one base in GPU memory.

## The merge-time trap

The standard deployment path for a QLoRA fine-tune is: dequantize the NF4 base to BF16, add $\tfrac{\alpha}{r}BA$, then quantize the merged weights again (to NF4, GPTQ or GGUF). The problem: the adapter's update is typically far **smaller than one quantization step** of the base. Re-quantizing a weight that moved by a fraction of a step usually returns the same code it had before. Most of the fine-tune rounds away, and the "merged 4-bit model" is close to the original 4-bit model.

| Deployment path | What survives | Cost | Choose this when |
|---|---|---|---|
| Serve base + adapter unmerged | everything | an extra small matmul per layer; multi-LoRA serving supports it | Default for QLoRA fine-tunes |
| Merge into the BF16 original, then re-run PTQ (GPTQ/AWQ) on the merged model | most of it, as a fresh quantization | a PTQ run; the adapter was trained against NF4, not the new grid | One fixed model to ship |
| Merge into the dequantized NF4 base, re-quantize to NF4 | little (rung 3) | none | Avoid |
| QA-LoRA | everything, exactly | constrained adapter | The output must be one INT4 model |
| QAT / EfficientQAT on the merged model | everything the grid can hold | a training run | Lowest bits, best quality |

<div class="rung" data-r="3" data-t="The trap, and the alternatives, measured"></div>

## The experiment

The code builds a 512 × 512 pretrained weight and a "full fine-tuning" target $W_\text{ft} = W + \Delta W$, where $\Delta W$ is mostly rank-8 plus a little dense signal — 1.5% of $W$'s norm, while NF4's error is 10%. LoRA is taken at convergence in closed form: with isotropic inputs, the best rank-$r$ adapter on a frozen base $B$ is the rank-$r$ SVD of $W_\text{ft} - B$. Two metrics: the **task update recovered** — the projection of the model's change onto $\Delta W$ — and the weight error to full fine-tuning. It compares LoRA on BF16 and NF4 bases, LoftQ, the merge trap, QA-LoRA's exact merge and BitDelta.

<details class="code-fold" markdown="1">
<summary>QLoRA, LoftQ, the merge trap, QA-LoRA and BitDelta (59 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
N, K, r, G = 512, 512, 16, 64
NF4 = np.array([-1, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                -0.18477343022823334, -0.09105003625154495, 0, 0.07958029955625534, 0.16093020141124725,
                0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1])
def nf4(W, g=64):                                               # bitsandbytes-style NF4, absmax blocks of 64
    b = W.reshape(-1, g); m = np.abs(b).max(1, keepdims=True)
    return (NF4[np.abs((b / m)[..., None] - NF4).argmin(-1)] * m).reshape(W.shape)
def svd_r(M, k): U, S, Vt = np.linalg.svd(M, full_matrices=False); return (U[:, :k] * S[:k]) @ Vt[:k]
def task(Wx): return np.sum((Wx - W) * dW) / np.sum(dW * dW)  # fraction of the task update dW present in Wx (projection)
def fid(Wx): return np.linalg.norm(Wx - Wft) / np.linalg.norm(Wft)   # relative weight error to full fine-tuning

W = rng.laplace(size=(N, K)) * 0.02                             # pretrained weight
dW = svd_r(rng.standard_normal((N, K)), 8) * 0.0015             # the task's update: low-rank ...
dW += rng.standard_normal((N, K)) * 0.0002                      # ... plus a little dense signal
Wft = W + dW                                                    # what full fine-tuning would reach
print(f"fine-tuning delta |dW| / |W| = {np.linalg.norm(dW) / np.linalg.norm(W):.3f}; NF4 error |W - Q| / |W| = "
      f"{np.linalg.norm(W - nf4(W)) / np.linalg.norm(W):.3f}  (the base's quantization error is larger than the task's update)")

# Converged LoRA on a frozen base B (isotropic inputs): the best rank-r correction of (Wft - B)
Q = nf4(W)
lora_bf16 = W + svd_r(Wft - W, r); qlora = Q + svd_r(Wft - Q, r)
print(f"task update recovered: LoRA on BF16 base {task(lora_bf16):.0%} | QLoRA on NF4 base {task(qlora):.0%} | NF4 base alone {task(Q):.0%}")

# LoftQ: alternate Q = NF4(W - AB), AB = SVD_r(W - Q) so that Q + AB starts close to W
AB = np.zeros_like(W)
for t in range(5): Ql = nf4(W - AB); AB = svd_r(W - Ql, r)
lq = Ql + svd_r(Wft - Ql, r)
print(f"start of fine-tuning, |W - (base + AB)| / |W|: QLoRA {np.linalg.norm(W - Q) / np.linalg.norm(W):.4f} | LoftQ "
      f"{np.linalg.norm(W - Ql - AB) / np.linalg.norm(W):.4f}; after: error to full fine-tuning QLoRA {fid(qlora):.4f}, LoftQ {fid(lq):.4f}"
      f"; task update QLoRA {task(qlora):.0%}, LoftQ {task(lq):.0%}")

# The merge trap: fold the adapter into the dequantized base, then re-quantize to NF4
ad = svd_r(Wft - Q, r); merged = Q + ad; requant = nf4(merged)
print(f"merge trap, task update present: adapter unmerged {task(Q + ad):.0%} | merged in BF16 {task(merged):.0%} | "
      f"merged then re-quantized to NF4 {task(requant):.0%}")
codes_changed = (np.abs((merged.reshape(-1, 64) / np.abs(merged.reshape(-1, 64)).max(1, keepdims=True))[..., None] - NF4).argmin(-1)
                 != np.abs((W.reshape(-1, 64) / np.abs(W.reshape(-1, 64)).max(1, keepdims=True))[..., None] - NF4).argmin(-1)).mean()
print(f"  re-quantizing changes the NF4 code of {codes_changed:.1%} of weights; the rest of the update is rounded away")

# QA-LoRA: the adapter acts on group-pooled inputs, so its update is constant within each quantization group of G inputs
def int4g(W):                                                   # asymmetric INT4, groups of G along the input dimension
    b = W.reshape(N, -1, G); lo, hi = b.min(2, keepdims=True), b.max(2, keepdims=True); s = (hi - lo) / 15; z = -lo / s
    return (np.clip(np.round(b / s + z), 0, 15) - z) * s, s, z
Wq, s, z = int4g(W); Wq = Wq.reshape(N, K)
gm = lambda M: M.reshape(N, -1, G).mean(2)                      # group mean: what a group-pooled adapter can express
D = svd_r(gm(Wft - Wq), r)                                      # converged QA-LoRA (rank r on the pooled inputs)
qa = Wq + np.repeat(D, G, axis=1)
z2 = z - D[..., None] / s                                       # merge exactly: shift each group's zero-point
merged_q = ((np.clip(np.round(W.reshape(N, -1, G) / s + z), 0, 15) - z2) * s).reshape(N, K)
lq = svd_r(Wft - Wq, r); lq_requant = int4g(Wq + lq)[0].reshape(N, K)  # standard LoRA on the same base
print(f"INT4 g{G} base, task update: LoRA {task(Wq + lq):.0%} -> merged + re-quantized {task(lq_requant):.0%} | QA-LoRA {task(qa):.0%}"
      f" -> merged into zero-points {task(merged_q):.0%} (exact: max diff {np.abs(merged_q - qa).max():.1e})")

# BitDelta: compress the full fine-tuning delta to its sign and one scale per matrix (1 bit per weight)
alpha = np.abs(dW).mean(); bd = W + alpha * np.sign(dW)
print(f"BitDelta 1-bit delta: task update {task(bd):.0%}, error to full fine-tuning {fid(bd):.4f} "
      f"(rank-{r} delta: {task(W + svd_r(dW, r)):.0%}, {fid(W + svd_r(dW, r)):.4f})")
```

```text
fine-tuning delta |dW| / |W| = 0.015; NF4 error |W - Q| / |W| = 0.104  (the base's quantization error is larger than the task's update)
task update recovered: LoRA on BF16 base 79% | QLoRA on NF4 base 37% | NF4 base alone -1%
start of fine-tuning, |W - (base + AB)| / |W|: QLoRA 0.1038 | LoftQ 0.0887; after: error to full fine-tuning QLoRA 0.0985, LoftQ 0.0898; task update QLoRA 37%, LoftQ 7%
merge trap, task update present: adapter unmerged 37% | merged in BF16 37% | merged then re-quantized to NF4 1%
  re-quantizing changes the NF4 code of 0.1% of weights; the rest of the update is rounded away
INT4 g64 base, task update: LoRA 30% -> merged + re-quantized 3% | QA-LoRA 3% -> merged into zero-points 3% (exact: max diff 5.6e-17)
BitDelta 1-bit delta: task update 61%, error to full fine-tuning 0.0091 (rank-16 delta: 79%, 0.0067)
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>NF4's quantization error (10.4% of the weight) is seven times the fine-tuning update (1.5%). A rank-16 LoRA on the BF16 base recovers 79% of the task update; on the NF4 base, 37% — the rest of its rank goes to undoing the largest quantization-error directions. LoftQ starts closer to the original weights (8.9% vs 10.4% error) and ends closer to full fine-tuning (0.090 vs 0.099), spending even more of its rank on fidelity. Merging the QLoRA adapter in BF16 keeps all 37%; re-quantizing the merge to NF4 keeps 1%, because only 0.1% of the codes change. On an INT4 g64 base, standard LoRA falls from 30% to 3% on merge and re-quantization; QA-LoRA's group-constant adapter merges into the zero-points exactly (to 1e−17), but in weight space it can express only 3% of this particular update. BitDelta's 1-bit delta keeps 61% of the update.</div>

### Why the update rounds away

A weight $w$ with NF4 block scale $m$ sits in a cell of width roughly $m \cdot \Delta_\text{NF4}$, where the NF4 level spacing near zero is about 0.08 of the block's absmax. An update $\delta w$ changes the code only if it crosses the cell boundary — with probability about $|\delta w| / (m\,\Delta_\text{NF4})$ for a uniformly placed weight. With $|\delta w|$ around 1–2% of $|w|$ and cells 8% of the block maximum wide, a fraction of a percent of codes change, and the expected surviving update is roughly that fraction times a full step in a random direction — not the update itself. The adapter carried information **below the grid's resolution**, which only survives if it stays in higher precision.

### Why QLoRA's adapter does LoftQ's job

The converged adapter minimizes $\|W_\text{ft} - (Q + BA)\|$ over rank-$r$ $BA$. Since $W_\text{ft} - Q = \Delta W + (W - Q)$ and the quantization error $W - Q$ has larger singular values than $\Delta W$ in its top directions, the best rank-$r$ approximation includes some of them. A real task loss weights directions by how much the task's inputs use them, so the split differs in practice — but the mechanism is the same, and it is why LoftQ's explicit initialization helps most when quantization error dwarfs the task update.

<div class="rung" data-r="4" data-t="Fine-tuning and shipping a quantized model"></div>

## QLoRA with PEFT and bitsandbytes

```python
# no-run — QLoRA: NF4 + double quantization base, BF16 LoRA on all linear layers, paged AdamW
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)                       # gradient checkpointing, norms in FP32
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                                         init_lora_weights=True))    # init_lora_weights="loftq" with a LoftQConfig for LoftQ
args = TrainingArguments(output_dir="out", optim="paged_adamw_8bit", bf16=True, learning_rate=2e-4)
```

## Shipping it

```python
# no-run — avoid the trap: merge into the BF16 original, then quantize the merged model afresh
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", torch_dtype="bfloat16")   # NOT the NF4 base
merged = PeftModel.from_pretrained(base, "out/adapter").merge_and_unload()
merged.save_pretrained("llama-ft-bf16")          # then GPTQ / AWQ / GGUF from this checkpoint, and evaluate again
```

```bash
# no-run — or keep the adapter separate: vLLM serves many LoRA adapters on one quantized base
vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --enable-lora --lora-modules myft=out/adapter
```

**Measure the merge.** Compute KL-divergence between the unmerged model (base + adapter) and the merged, re-quantized model on held-out task prompts ([Chapter 48](./48_evaluating_quantized_models.md)), and compare task metrics for both. If the merged model's KL to the *original* quantized model is near zero, the fine-tune was rounded away.

<div class="callout pitfall"><span class="ct">Quantized fine-tuning pitfalls</span><ul><li><b>Merging into the NF4 base and re-quantizing.</b> The update is below the grid's resolution and disappears.</li><li><b>Evaluating the adapter, shipping the merge.</b> Benchmark exactly the artifact you deploy.</li><li><b>Different base at inference.</b> An adapter trained against an NF4 base is best served with that base (or the BF16 original), not a different quantization of it.</li><li><b>Ignoring the rank budget.</b> On a heavily quantized base, a low-rank adapter spends capacity undoing quantization error; LoftQ initialization or a larger rank helps.</li></ul></div>

<div class="rung" data-r="5" data-t="Where quantized fine-tuning is going"></div>

## Open directions

- **Quantization-aware LoRA everywhere.** Methods that keep the adapter mergeable (QA-LoRA and successors) or train the quantized weights directly (EfficientQAT, low-bit QAT recipes released by model vendors) aim to make "fine-tuned and 4-bit" one artifact.
- **Fine-tuning in FP8/FP4.** Training with low-precision GEMMs ([Chapter 29](./29_fp8_and_fp4.md)) makes the base's precision during fine-tuning a hardware choice rather than a memory trick.
- **Multi-tenant deltas.** BitDelta-style compressed deltas and multi-LoRA serving let one base serve thousands of fine-tunes; the delta's precision becomes its own quantization problem.

<div class="callout frontier"><span class="ct">Open question</span>The merge trap shows that fine-tuning information can live entirely below a 4-bit grid's resolution. How much of what fine-tuning teaches is of that kind — and whether training directly under the deployment quantizer (QAT) is necessary to keep it — is not well measured across tasks.</div>

<div class="rung-end"></div>

## Key Takeaways

- QLoRA trains BF16 adapters on a frozen NF4 (double-quantized) base, back-propagating through dequantized weights; paged optimizers absorb memory spikes.
- On a quantized base, the adapter also learns to undo quantization error; LoftQ makes that explicit by initializing base and adapter jointly.
- Merging a BF16 adapter into an NF4 base and re-quantizing rounds most of the update away — serve the adapter unmerged, or merge into the BF16 original and quantize afresh.
- QA-LoRA's group-constant adapters merge exactly into INT4 zero-points; EfficientQAT trains the quantized model block-wise, then its step sizes end to end; BitDelta stores fine-tunes as 1-bit deltas.
- Always evaluate the artifact you ship.

## Check yourself

<details class="check"><summary>Why do the base weights in QLoRA need dequantizing in the backward pass, even though they are frozen?</summary><p>Earlier layers' adapters need the gradient with respect to this layer's input, ∂L/∂x = Ŵᵀ ∂L/∂y + …, which requires multiplying by the (dequantized) base weights.</p></details>

<details class="check"><summary>Why does merging a LoRA update into a 4-bit model and re-quantizing often change almost nothing?</summary><p>The update moves each weight by a fraction of a quantization step; re-quantization maps most weights back to the same code, so only a tiny fraction of the update survives.</p></details>

<details class="check"><summary>How can QA-LoRA merge into a quantized model with no error?</summary><p>Its adapter acts on group-pooled inputs, so its update is constant within each quantization group; a constant added to an asymmetrically quantized group is a zero-point shift, s(q − z) + c = s(q − (z − c/s)).</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4, double quantization, paged optimizers, results |
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al., 2021 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | The adapter |
| LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models | Li et al., 2023 | [arXiv:2310.08659](https://arxiv.org/abs/2310.08659) | Alternating quantization and SVD initialization |
| QA-LoRA: Quantization-Aware Low-Rank Adaptation of Large Language Models | Xu et al., 2023 | [arXiv:2309.14717](https://arxiv.org/abs/2309.14717) | Group-pooled adapters, exact merge into zero-points |
| EfficientQAT: Efficient Quantization-Aware Training for Large Language Models | Chen et al., 2024 | [arXiv:2407.11062](https://arxiv.org/abs/2407.11062) | Block-AP and E2E-QP |
| BitDelta: Your Fine-Tune May Only Be Worth One Bit | Liu et al., 2024 | [arXiv:2402.10193](https://arxiv.org/abs/2402.10193) | 1-bit fine-tuning deltas for multi-tenant serving |
| PEFT | Hugging Face | [github.com/huggingface/peft](https://github.com/huggingface/peft) | `LoraConfig`, `prepare_model_for_kbit_training`, LoftQ init |
