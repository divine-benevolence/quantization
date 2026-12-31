---
title: "Chapter 13 — Quantization-Aware Distillation"
description: "QAT with a better target: a quantized student trained to match its own full-precision self. Logit, feature and attention matching, temperature, forward vs reverse KL, self-distillation, where QAD beats task-loss QAT (low bits, little data, post-RL models), its cost, LLM-QAT's data-free variant, and the 2026 NVFP4 + QAD workflow — with a from-scratch comparison."
related:
  - { id: mo-kd, why: "Knowledge distillation in full, and the QAD algorithm plate." }
  - { id: langmod-qtech, why: "Where QAD sits in the 2026 NVFP4 checkpoint pipeline." }
---

[← Back to Table of Contents](./README.md)

# Chapter 13 — Quantization-Aware Distillation

> *"The best label for a quantized model is the full-precision model's opinion."*

<div class="rung" data-r="0" data-t="Learning from the master's whole opinion"></div>

## Copying the teacher, not the answer sheet

A student is learning to identify birds. One way to teach her: show a picture and say "robin". Right or wrong, that's all she gets.

A better way: show the picture and let her listen to an expert thinking out loud. "It's probably a robin — but it could almost be a thrush, see the chest? Definitely not a crow." Now every picture teaches her much more: not just the answer, but how close the other answers were.

Quantization-aware distillation is the second way. The student is the rounded, smaller model. The teacher is the **same model before rounding** — the full-precision original. Instead of training the rounded model on the right answers, you train it to give the **same opinion** as the original, with all its "probably this, maybe that" included. The original model knew exactly how to think; the rounded one just has to learn to think the same way with clumsier numbers.

<div class="rung" data-r="1" data-t="A soft target from your own former self"></div>

## The picture

In ordinary QAT ([Chapter 12](./12_qat_foundations.md)) the quantized model is trained on labels. In QAD the target is the full-precision model's output distribution on the same input. Three things make that target better:

- **It carries more information per example.** A one-hot label says one class is right. The teacher's distribution ranks every class — the "dark knowledge" of Hinton et al.
- **It is exactly achievable.** The student has the teacher's architecture and starts from its weights; there is a known solution (the teacher itself) close to where the student starts.
- **It preserves behaviour that no dataset encodes.** An LLM after instruction tuning and reinforcement learning sits at a point that is not the minimum of any loss you can reconstruct; matching the model's own outputs pulls the student back to that point, while re-training on task data pulls it somewhere else.

<div class="lab" data-lab="kd"><noscript>Interactive: teacher and quantized-student class probabilities at temperature T, with forward and reverse KL, the probability mass off the top class, and top-1 agreement over many inputs.</noscript></div>

<div class="rung" data-r="2" data-t="What to match, and how"></div>

## What the student matches

| Signal | Loss | Cost | Strength | Choose this when |
|---|---|---|---|---|
| **Logits** (response) | $T^2\,\mathrm{KL}(\operatorname{softmax}(z_t/T)\,\|\,\operatorname{softmax}(z_s/T))$ | one teacher forward per batch | the standard; works everywhere | Default for classifiers and LLMs |
| **Features** (hidden states) | $\|h_t - h_s\|^2$ per layer, or cosine | stores intermediate activations | denser signal per layer | Very low bits; deep CNNs |
| **Attention maps** | KL or MSE between attention probabilities | memory for $L \times L$ maps | preserves token mixing | ViTs and transformers at low bits |
| **Self-distillation** (teacher = FP copy of the student) | any of the above | the teacher costs a forward pass | target is exactly reachable | QAD — the usual setup |

The $T^2$ factor keeps gradient magnitudes comparable across temperatures. For QAD of LLMs, $T = 1$ is common, and storing the teacher's **top-$k$ logits** per token ($k$ = 64–128) instead of the full vocabulary makes offline distillation affordable.

<details class="walk" id="walk-qad" data-walk="kd/qad"><summary>Quantization-aware distillation: the float model teaches its quantized copy</summary></details>

<details class="walk" id="walk-kdlogit" data-walk="kd/kdlogit"><summary>Logit distillation: learn from the teacher’s doubts</summary></details>

## Forward or reverse KL?

**Forward** KL, $\mathrm{KL}(p_t \,\|\, p_s)$, penalizes the student for assigning low probability where the teacher assigns high probability: it is **mean-seeking** and makes the student cover all of the teacher's modes. **Reverse** KL, $\mathrm{KL}(p_s \,\|\, p_t)$, penalizes the student for putting mass where the teacher does not: **mode-seeking**. When the student has the same capacity as the teacher — the QAD case, where only precision differs — forward KL is the natural choice: the student can represent the teacher's whole distribution, and every token's full distribution carries signal. Reverse and on-policy variants matter more when a small student cannot cover a large teacher.

<details class="walk" id="walk-seqkd" data-walk="kd/seqkd"><summary>Distilling language models: whose text is graded?</summary></details>

## QAD versus task-loss QAT

| | Task-loss QAT | QAD |
|---|---|---|
| **Target** | labels | the FP model's distribution |
| **Information per token** | ~$\log_2 C$ bits (one class) | a full distribution |
| **Effect of label noise** | trains toward the noise | the teacher has already averaged it out |
| **Post-RL / post-SFT models** | drifts away from tuned behaviour | pulls back to it |
| **Data needed** | in-domain, labelled | any reasonably broad text; partial domains still help |
| **Extra cost** | none | one teacher forward (or cached logits) |
| **Choose this when** | the deployment task differs from the original model's | you want the quantized model to *be* the original |

NVIDIA's 2026 report on recovering NVFP4 accuracy found QAD decisively better than task-loss QAT for modern LLMs, robust to the choice and coverage of distillation data, and effective on reasoning models after RL, recovering close to BF16 accuracy where NVFP4 PTQ alone had lost a few points ([arXiv:2601.20088](https://arxiv.org/abs/2601.20088)). A later Nemotron 3.5 NVFP4 report describes median accuracy recovered from about 96% to over 99% of BF16 at identical memory ([NVIDIA, 2026](https://developer.nvidia.com/blog/developing-nemotron-3-5-lightning-nvfp4-with-qad-using-nvidia-model-optimizer/)).

### LLM-QAT: distillation without data

LLM-QAT ([Liu et al., 2023](https://arxiv.org/abs/2305.17888)) removed the data requirement altogether: the full-precision model **generates** its own training text (sampling the first few tokens stochastically, then decoding), and the quantized student is distilled on it. Because the text comes from the teacher, it covers the teacher's distribution better than an arbitrary corpus; LLM-QAT used it to quantize weights, activations and the KV cache together.

<div class="rung" data-r="3" data-t="Why the soft target wins, and a measurement"></div>

## The gradient tells the story

For logits $z_s$ and a target distribution $q$, cross-entropy $-\sum_c q_c \log \operatorname{softmax}(z_s)_c$ has gradient

$$\frac{\partial \mathcal{L}}{\partial z_s} = \operatorname{softmax}(z_s) - q.$$

With a one-hot label, $q = e_y$, every class except $y$ receives the gradient $p_{s,c}$: "less of this", whatever $c$ is. With the teacher's distribution, $q = p_t$, each class receives $p_{s,c} - p_{t,c}$: "exactly this much more or less". Forward KL to the teacher has the same gradient as this cross-entropy, because the two differ by the teacher's entropy, a constant. QAD therefore gives every class a specific target at every example, and once the student matches the teacher on an input the gradient is exactly zero — it cannot be pushed past the teacher toward noisy labels.

## QAT versus QAD, measured

The experiment trains a full-precision MLP classifier on noisy labels, quantizes it to 3 bits, and fine-tunes the quantized student on only 10% of the data with either the task loss or KL to the teacher — same optimizer, same steps, same straight-through gradients.

<details class="code-fold" markdown="1">
<summary>Task-loss QAT vs QAD for a 3-bit student, in NumPy (57 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(3)
D, Hd, C, N = 32, 128, 10, 20000
X = rng.standard_normal((N, D)); Wtrue = rng.standard_normal((D, C))
y = np.where(rng.random(N) < 0.15, rng.integers(0, C, N), (X @ Wtrue).argmax(1))   # 15% label noise
Xte = rng.standard_normal((4000, D))
softmax = lambda z: (e := np.exp(z - z.max(1, keepdims=True))) / e.sum(1, keepdims=True)

def forward(P, X, quant=None):
    W1, W2 = (quant(P[0]), quant(P[1])) if quant else (P[0], P[1])
    pre = X @ W1.T; h = np.maximum(0, pre)
    return h @ W2.T, (pre, h, W1, W2)

def backward(gz, X, cache, P, ste_masks=None):
    pre, h, W1, W2 = cache
    gW2 = gz.T @ h; gpre = (gz @ W2) * (pre > 0); gW1 = gpre.T @ X
    return [gW1, gW2]

def adam(P, G, st, lr, t):
    for i, (p, g) in enumerate(zip(P, G)):
        st[0][i] = 0.9 * st[0][i] + 0.1 * g; st[1][i] = 0.999 * st[1][i] + 0.001 * g * g
        p -= lr * (st[0][i] / (1 - 0.9 ** t)) / (np.sqrt(st[1][i] / (1 - 0.999 ** t)) + 1e-8)

# 1. train the full-precision teacher on all data (labels)
T = [rng.standard_normal((Hd, D)) / np.sqrt(D), rng.standard_normal((C, Hd)) / np.sqrt(Hd)]
st = [[np.zeros_like(p) for p in T], [np.zeros_like(p) for p in T]]
for t in range(1, 3001):
    i = rng.integers(0, N, 256); z, cache = forward(T, X[i])
    gz = (softmax(z) - np.eye(C)[y[i]]) / len(i)
    adam(T, backward(gz, X[i], cache, T), st, 2e-3, t)

# 2. a 3-bit student initialized from the teacher; per-row symmetric fake quant with the STE
def fq(W, b=3):
    s = np.abs(W).max(1, keepdims=True) / (2 ** (b - 1) - 1)
    return np.clip(np.round(W / s), -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1) * s

def finetune(objective, steps=600):
    S = [T[0].copy(), T[1].copy()]; st = [[np.zeros_like(p) for p in S], [np.zeros_like(p) for p in S]]
    for t in range(1, steps + 1):
        i = rng.integers(0, 2000, 256)                         # only a 10% slice of the data is available
        z, cache = forward(S, X[i], fq)
        if objective == "task": target = np.eye(C)[y[i]]      # noisy one-hot labels
        else: target = softmax(forward(T, X[i])[0])            # the teacher's full distribution
        gz = (softmax(z) - target) / len(i)                    # d/dz of CE(target, softmax(z)) == d/dz of KL(target || p)
        adam(S, backward(gz, X[i], cache, S), st, 3e-4, t)     # straight-through: gradients w.r.t. W_hat applied to W
    return S

def report(name, P, quant):
    pt = softmax(forward(T, Xte)[0]); ps = softmax(forward(P, Xte, quant)[0])
    kl = (pt * (np.log(pt + 1e-12) - np.log(ps + 1e-12))).sum(1).mean()
    print(f"{name:26s} KL to teacher {kl:.4f} | top-1 agreement {np.mean(pt.argmax(1) == ps.argmax(1)):.3f}"
          f" | accuracy on clean labels {np.mean(ps.argmax(1) == (Xte @ Wtrue).argmax(1)):.3f}")

report("BF16 teacher", T, None)
report("3-bit PTQ (no training)", T, fq)
report("3-bit QAT (task loss)", finetune("task"), fq)
report("3-bit QAD (KL to teacher)", finetune("kd"), fq)
```

```text
BF16 teacher               KL to teacher 0.0000 | top-1 agreement 1.000 | accuracy on clean labels 0.849
3-bit PTQ (no training)    KL to teacher 0.1712 | top-1 agreement 0.799 | accuracy on clean labels 0.753
3-bit QAT (task loss)      KL to teacher 0.1448 | top-1 agreement 0.821 | accuracy on clean labels 0.789
3-bit QAD (KL to teacher)  KL to teacher 0.0858 | top-1 agreement 0.857 | accuracy on clean labels 0.801
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>From the same 3-bit starting point and the same 10% slice of data, distilling against the teacher roughly halves the remaining KL that task-loss QAT leaves, and raises top-1 agreement with the teacher by about 3.5 points. It even ends slightly more accurate on clean labels: the teacher had already averaged away the 15% label noise that the task loss keeps training toward.</div>

<div class="rung" data-r="4" data-t="Running QAD"></div>

## QAD in practice

```python
# no-run — NVIDIA ModelOpt: NVFP4 PTQ, then QAD against the frozen BF16 model
import modelopt.torch.quantization as mtq
import modelopt.torch.distill as mtd

student = mtq.quantize(model, mtq.NVFP4_DEFAULT_CFG, forward_loop=calibrate)       # start from PTQ
config = {"teacher_model": teacher_bf16, "criterion": mtd.LogitsDistillationLoss(), "loss_balancer": None}
distill_model = mtd.convert(student, mode=[("kd_loss", config)])
# train distill_model with a low LR on a few billion tokens, then export the quantized checkpoint
```

| Knob | Typical setting | Why |
|---|---|---|
| **Start point** | the best PTQ you have (MSE block scales, sensitive layers in FP8) | QAD starts near the answer and converges fast |
| **Teacher** | the final BF16 model you validated (after SFT/RL) | the student should inherit exactly that behaviour |
| **Data** | a broad mix similar to post-training data; a few billion tokens | robust to coverage, but not to a completely foreign domain |
| **Loss** | forward KL on logits, $T = 1$; top-$k$ teacher logits if cached | same capacity student; full distribution |
| **Learning rate** | ~1% of pretraining LR | large steps cause oscillation (Chapter 12) |
| **Order** | fine-tune first, then QAD last | the quantized model should match the final behaviour |

| Situation | Choose | Why |
|---|---|---|
| **8-bit, PTQ within noise** | no training | nothing to recover |
| **NVFP4 / INT4 W4A4 LLM, a few points lost** | QAD | the 2026 default recovery step |
| **2–3-bit weights** | QAD or EfficientQAT-style block-then-global training | PTQ alone falls far short |
| **CNN at INT4/INT8 on an NPU** | QAT with KD from the FP model | task loss plus a soft target, cheap |
| **No training data at all** | LLM-QAT-style self-generated distillation data | the teacher writes its own data |

<div class="callout pitfall"><span class="ct">QAD pitfalls</span><ul><li><b>Distilling from the wrong teacher.</b> Using the base model as teacher for a quantized instruct model pulls it back toward base behaviour.</li><li><b>Teacher in low precision.</b> The teacher must be the full-precision model; a quantized teacher bakes its own error into the target.</li><li><b>Temperature without $T^2$.</b> Raising $T$ without the $T^2$ factor shrinks gradients and silently slows training.</li></ul></div>

<div class="rung" data-r="5" data-t="Distillation as the universal recovery step"></div>

## Where QAD is heading

- **The default last step.** For 4-bit W+A LLMs on Blackwell-class hardware, PTQ followed by QAD against the BF16 model has become the standard production pipeline.
- **On-policy QAD.** Distilling on text the *student* generates (as in on-policy distillation for small models) targets the student's own mistakes, and may matter more for long reasoning chains where errors compound.
- **Distillation for every compression.** The same teacher-matching objective recovers pruning and expert removal; QAD composes with them in one training run.

<div class="callout frontier"><span class="ct">Open question</span>How many distillation tokens a given model and format need — and whether that number scales with model size, training tokens or post-training intensity — has no predictive theory. Current practice tunes it empirically, in billions of tokens.</div>

<div class="rung-end"></div>

## Key Takeaways

- QAD is QAT whose loss is the KL divergence to the frozen full-precision version of the same model.
- The teacher's distribution gives every class a target at every example; the student's gradient is $p_s - p_t$, exactly zero when it matches.
- Forward KL suits QAD because student and teacher have the same capacity.
- QAD beats task-loss QAT at low bits, with little data, with noisy labels, and on post-SFT/RL models whose behaviour no dataset encodes.
- LLM-QAT distils on text the full-precision model generates, removing the data requirement.
- In 2026, NVFP4 PTQ followed by QAD is the standard recovery pipeline for 4-bit LLMs.

## Check yourself

<details class="check"><summary>Why does QAD not overfit label noise the way task-loss QAT can?</summary><p>Its target is the teacher's distribution, which already reflects whatever the teacher learned from noisy labels; the student has no gradient toward the noisy label once it matches the teacher.</p></details>

<details class="check"><summary>Why should QAD be the last step after fine-tuning, not the first?</summary><p>The quantized model should reproduce the exact behaviour you validated. Fine-tuning after QAD would change the model away from the teacher it was distilled to match.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Distilling the Knowledge in a Neural Network | Hinton, Vinyals, Dean, 2015 | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) | Temperature, dark knowledge, the $T^2$ factor |
| Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery | NVIDIA, 2026 | [arXiv:2601.20088](https://arxiv.org/abs/2601.20088) | QAD vs task-loss QAT for LLMs; robustness to data and post-RL models |
| Developing Nemotron 3.5 Lightning NVFP4 with QAD | NVIDIA, 2026 | [developer.nvidia.com](https://developer.nvidia.com/blog/developing-nemotron-3-5-lightning-nvfp4-with-qad-using-nvidia-model-optimizer/) | Recovery figures at identical memory |
| LLM-QAT: Data-Free Quantization Aware Training for Large Language Models | Liu et al., 2023 | [arXiv:2305.17888](https://arxiv.org/abs/2305.17888) | Self-generated distillation data |
| Apprentice: Using Knowledge Distillation Techniques to Improve Low-Precision Network Accuracy | Mishra & Marr, 2017 | [arXiv:1711.05852](https://arxiv.org/abs/1711.05852) | Early distillation for low-precision students |
| Model compression via distillation and quantization | Polino, Pascanu, Alistarh, 2018 | [arXiv:1802.05668](https://arxiv.org/abs/1802.05668) | Quantized distillation |
| TensorRT Model Optimizer: distillation | NVIDIA | [nvidia.github.io/Model-Optimizer](https://nvidia.github.io/Model-Optimizer/) | `mtd.convert` with a frozen teacher |
