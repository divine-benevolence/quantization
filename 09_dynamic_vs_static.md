---
title: "Chapter 9 — Dynamic vs Static Quantization"
description: "Static scales fixed at calibration versus dynamic scales computed per token or per batch at run time: the cost of the reduction, why it is nearly free in memory-bound LLM decode and expensive in latency-critical CNNs, which runtimes support it, hybrid schemes, the batch-coupling trap of per-batch scales, and what dynamic scaling can and cannot fix about outliers."
related:
  - { id: mo-fund, why: "Static and dynamic quantization in the optimization atlas." }
  - { id: langmod-serve, why: "How serving stacks run dynamic FP8 in production." }
---

[← Back to Table of Contents](./README.md)

# Chapter 9 — Dynamic vs Static Quantization

> *"A static scale is a guess made yesterday. A dynamic scale is a measurement made now — and measurements cost time."*

<div class="rung" data-r="0" data-t="A ruler picked in advance, or one for each visitor"></div>

## Two ways to welcome visitors

A tailor measures every customer who walks in. There are two ways to run the shop.

In the first shop, the tailor picks one measuring tape in the morning, sized for the customers who came in **yesterday**. It's quick: every customer is measured with the same tape, no thinking needed. But if a very tall basketball team walks in today, the tape is too short; if a group of small children comes, the marks are too far apart for them.

In the second shop, the tailor looks at each customer **as they walk in** and picks the right tape for them. Everyone is measured well, even surprise customers. But choosing a tape for every person takes a moment, and when the queue is long, those moments add up.

**Static** quantization is the first shop: scales chosen in advance from calibration data. **Dynamic** quantization is the second: scales computed for each input when it arrives.

<div class="rung" data-r="1" data-t="Where the scale comes from"></div>

## The picture

Weights never change after training, so their scales are always "static" — computed once, stored with the model. The question is only about **activations**, which change with every input.

- **Static:** run calibration data through the model, fix one scale per activation tensor, bake it into the model. At run time, nothing is computed.
- **Dynamic:** at run time, for each token (or each batch), find the largest absolute value, compute $s = \max|x| / q_{\max}$, quantize with it, and pass $s$ along to the next kernel.

Dynamic scales follow the data perfectly — every token uses its full range — at the price of a reduction (a max over a row) before every quantized matmul.

<div class="lab" data-lab="dynamic"><noscript>Interactive: per-token SQNR under one static per-tensor scale against dynamic per-token scales, with adjustable token-to-token magnitude spread, calibration method and deployment distribution shift.</noscript></div>

<div class="rung" data-r="2" data-t="Costs, runtimes and hybrids"></div>

## What the reduction costs

A dynamic per-token quantizer does three things before the matmul: read the activation row, reduce it to its absolute maximum, and write the quantized row (or quantize in registers inside the GEMM prologue). How much that costs depends on what else the layer is doing.

**In LLM decode it is nearly free.** A decode step multiplies a few token vectors (a $1 \times K$ row per sequence) by a $K \times N$ weight. The weights dominate the memory traffic; the activation is tiny. Reducing a 4096-element row is about $4096$ operations against the matmul's $2 \times 4096 \times N$; for $N = 4096$ that is under 0.02% of the work, and the reduction usually fuses into the preceding RMSNorm or the quantize kernel.

**In a latency-critical CNN it is not.** A convolution's activation can be far larger than its weights: a 56 × 56 × 64 feature map has 200,704 values against 36,864 weights in a 3 × 3 × 64 × 64 kernel. A separate reduction pass reads the whole feature map an extra time — more bytes than the weights. On NPUs the problem is worse: fixed-function pipelines expect requantization multipliers known at compile time and have no way to compute a scale on the fly.

<details class="walk" id="walk-dynamic" data-walk="calib/dynamic"><summary>Dynamic quantization: the scale is measured while the model runs</summary></details>

## Which runtimes support it

| Runtime | Dynamic activation quantization | Granularity | Notes | Choose this when |
|---|---|---|---|---|
| **vLLM / SGLang / TensorRT-LLM** | FP8 and INT8 dynamic | per-token | `FP8_DYNAMIC` checkpoints; `--quantization fp8` quantizes on the fly | LLM serving on Hopper/Ada/Blackwell |
| **TorchAO** | `Int8DynamicActivationInt8WeightConfig`, `Float8DynamicActivationFloat8WeightConfig` | per-token / per-tensor | `torch.compile` fuses the scale computation | PyTorch-native serving |
| **PyTorch (legacy) `quantize_dynamic`** | INT8 for `Linear`, `LSTM` | per-tensor | CPU (fbgemm/qnnpack); eager mode | Old CPU NLP models |
| **ONNX Runtime `quantize_dynamic`** | `DynamicQuantizeLinear` + `MatMulInteger` | per-tensor | CPU EP | Transformers on CPU |
| **TensorRT (vision)** | rarely; static is the norm | per-tensor | INT8 engines want calibrated scales | CNNs on GPU/Jetson |
| **Mobile / edge NPUs** | generally no | — | static scales are compiled into the graph | Must use static |

## Hybrid schemes

Real deployments mix the two:

- **Static weights, dynamic activations** (W8A8-dynamic) is the LLM default.
- **Static activations for most tensors, dynamic for a few** that vary wildly (e.g. the input to `down_proj` in some LLMs, which carries massive activations).
- **Dynamic per-tensor** (one scale per batch) — cheaper than per-token but with a hidden cost (below).
- **History-based scales.** FP8 training's *delayed scaling* uses the max over the last $N$ steps: computed from data, but from the past, so the current step needs no reduction before the matmul ([Chapter 29](./29_fp8_and_fp4.md)).
- **Block-scaled formats are dynamic by construction.** Quantizing activations to MXFP4 or NVFP4 computes each 16- or 32-element block's scale from its own max at run time — dynamic quantization at the finest granularity, with hardware that consumes the scales directly.

<div class="callout pitfall"><span class="ct">Per-batch dynamic scales couple your users</span>A dynamic <em>per-tensor</em> scale computed over the whole batch depends on every sequence in it. One request with a large activation coarsens the grid for everyone else in the batch, and the same prompt gives slightly different outputs depending on what it was batched with. Per-token scales avoid this: each row's scale depends only on that row. If you need batch-invariant outputs (reproducibility, caching, evals), do not use per-batch scales.</div>

## What dynamic scaling fixes, and what it cannot

Dynamic per-token scaling fixes **variation across tokens**: a token with 50× larger activations (an attention-sink token, a rare input) gets its own scale and does not degrade the others. It fixes **distribution shift** between calibration and deployment for free. It is why FP8 W8A8 with dynamic activations "just works" on most LLMs.

It cannot fix **variation across channels within a token**. LLM outlier channels appear in *every* token, so each token's maximum is set by the outlier channel, and the other channels in that same token are crushed. Per-token scaling leaves that problem exactly where it was; fixing it needs per-channel information, which an integer GEMM cannot use for activations — hence SmoothQuant, LLM.int8() and rotations ([Chapter 15](./15_outliers.md)).

<details class="walk" id="walk-ema" data-walk="calib/ema"><summary>Min–max with a moving average: an activation range from calibration batches</summary></details>

<div class="rung" data-r="3" data-t="The overhead and the SQNR cost, derived"></div>

## The overhead, as a ratio

Consider a layer computing $M$ tokens × $K$ inputs × $N$ outputs with $b_w$-bit weights. If the dynamic quantizer is a separate pass, it reads $MK$ activations at 2 bytes. In the memory-bound regime the GEMM's time is set by its weight bytes $KN\,b_w/8$, so the relative overhead is

$$\frac{\text{extra bytes}}{\text{GEMM bytes}} \approx \frac{2MK}{KN\,b_w/8} = \frac{16\,M}{N\,b_w}.$$

For decode ($M = 1$), $N = 4096$, $b_w = 8$: $16 / 32{,}768 \approx 0.05\%$. For a prefill of $M = 2048$ tokens it is 100% — but prefill is compute-bound, where the comparison is against $2MKN$ FLOPs instead, and the reduction (about $MK$ operations) is $1/(2N) \approx 0.01\%$ of the work. Either way, for an LLM linear layer the reduction is negligible *if it is fused*. An unfused reduction adds a kernel launch per layer, which matters at batch 1 when each kernel is microseconds long.

## The SQNR cost of a static scale

Let token $t$ have its own absolute maximum $m_t$, and let a static scale be fitted to $c \ge \max_t m_t$. Token $t$ is quantized with step $c / q_{\max}$ instead of $m_t / q_{\max}$; its noise power grows by $(c / m_t)^2$, so its SQNR falls by

$$\Delta\mathrm{SQNR}_t = 20 \log_{10} \frac{c}{m_t}\ \text{dB}.$$

A token ten times quieter than the loudest one in the calibration set loses 20 dB under a static scale — more than three bits of INT8 resolution.

<div class="callout check"><span class="ct">Numerical check</span>In the lab at INT8 with token magnitudes log-normally spread (σ = 1.4 in log space, 64 tokens), the quietest token is 250–1000× below the calibration maximum depending on the seed. The formula predicts a 48–60 dB loss; the measured loss saturates at about 44–45 dB, because those tokens round almost entirely to zero and lose all the SQNR their dynamic scale gave them. A token only 10× quieter loses the predicted 20 dB. Scale the deployment inputs by 3× with the shift slider and the static scale starts clipping, while the dynamic SQNR does not move.</div>

<div class="rung" data-r="4" data-t="Turning it on, and checking it"></div>

## Dynamic quantization in code

```python
# no-run
# vLLM: quantize an FP16/BF16 checkpoint to FP8 on the fly (static FP8 weights, dynamic per-token activations)
#   vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization fp8

# llm-compressor: produce an FP8-dynamic checkpoint (no calibration data needed for the activations)
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
oneshot(model=model, recipe=QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]))

# TorchAO: INT8 dynamic activations x INT8 weights, compiled
from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
quantize_(model, Int8DynamicActivationInt8WeightConfig())
model = torch.compile(model, mode="max-autotune")

# ONNX Runtime (CPU): dynamic INT8 for MatMul-heavy transformer graphs
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("model.onnx", "model_dyn.onnx", weight_type=QuantType.QInt8)
```

| Situation | Choose | Why |
|---|---|---|
| **LLM on GPU, W8A8 or FP8** | dynamic per-token | robust to outliers across tokens, nearly free |
| **CNN on NPU / MCU** | static per-tensor | the hardware requires it; no reduction in the critical path |
| **CNN on GPU with TensorRT** | static | INT8 engines are built around calibrated scales |
| **Transformer on CPU (ORT)** | dynamic per-tensor | simplest path to INT8 MatMul |
| **Reproducible / cached outputs** | static or per-token, not per-batch | per-batch scales couple requests |
| **Distribution shift expected** | dynamic | no calibration to go stale |

<div class="callout pitfall"><span class="ct">Dynamic-quantization pitfalls</span><ul><li><b>An unfused reduction at batch 1.</b> One extra kernel per layer can cost more than the matmul it feeds. Check the profiler for a separate <code>amax</code>/<code>abs_max</code> kernel before every GEMM.</li><li><b>Zero rows.</b> A row of exact zeros (padding) gives $s = 0$; implementations clamp the scale to a small epsilon. Custom kernels sometimes do not, and produce NaN.</li><li><b>Dynamic where the backend is static.</b> Exporting a dynamic-quantized model to an NPU toolchain silently falls back to float for those ops.</li></ul></div>

<div class="rung" data-r="5" data-t="Dynamic at every granularity"></div>

## The direction of travel

- **Dynamic and fine-grained.** Per-token dynamic was the LLM step; per-block dynamic (MX, NVFP4) is the next. Blackwell's tensor cores consume per-block activation scales computed by the preceding kernel, making the finest-grained dynamic scheme also the fastest.
- **Static where it counts.** For throughput-bound serving with known traffic, static FP8 activation scales remove even the fused reduction; some production recipes calibrate static scales for most layers and keep dynamic scales only where measured ranges vary.
- **Batch invariance as a requirement.** As evals, caching and reproducibility tighten, kernels whose numerics depend on batch composition (per-batch scales, split-K reductions) are being replaced by batch-invariant ones.

<div class="callout frontier"><span class="ct">Open question</span>Dynamic scales make quantization error input-dependent in a way that static scales do not. Whether that matters for safety-relevant consistency — the same prompt giving the same answer regardless of load — is only beginning to be studied.</div>

<div class="rung-end"></div>

## Key Takeaways

- Static scales are calibrated once and cost nothing at run time; dynamic scales are computed per token or per batch from the data and cost a reduction.
- The reduction is negligible in LLM linear layers when fused (≈ $16M/(N b_w)$ of the memory traffic in decode) and can exceed the weight traffic in CNNs with large feature maps.
- A static scale costs a quiet token $20\log_{10}(c/m_t)$ dB; dynamic per-token scaling removes that loss and any calibration drift.
- Dynamic per-token scaling cannot fix channel outliers inside a token; per-batch scaling couples requests and breaks batch invariance.
- NPUs and most edge toolchains require static scales; LLM GPU serving defaults to dynamic per-token; block-scaled FP4 formats are dynamic by construction.

## Check yourself

<details class="check"><summary>Why does dynamic per-token quantization not solve the LLM outlier problem?</summary><p>The outliers are in fixed channels present in every token. Each token's maximum is set by its outlier channel, so the other channels in the same token are still quantized with a coarse step.</p></details>

<details class="check"><summary>Your INT8 detector on an NPU runs slower after you enabled dynamic activation quantization in the exporter. Why?</summary><p>The NPU compiler cannot compute scales on the fly, so those ops fell back to the CPU or to float, adding Q/DQ boundaries and data movement.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| ONNX Runtime quantization: dynamic vs static | Microsoft | [onnxruntime.ai](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | `quantize_dynamic`, DynamicQuantizeLinear, when to use each |
| PyTorch dynamic quantization | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/quantization.html) | `quantize_dynamic` for Linear/LSTM |
| TorchAO API reference | PyTorch | [docs.pytorch.org/ao](https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html) | Dynamic INT8 and FP8 configs |
| vLLM FP8 quantization | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/en/latest/features/quantization/fp8.html) | Dynamic per-token FP8 serving |
| ZeroQuant | Yao et al., 2022 | [arXiv:2206.01861](https://arxiv.org/abs/2206.01861) | Token-wise dynamic activation quantization for LLMs |
| SmoothQuant | Xiao et al., 2022 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | Per-token dynamic vs per-tensor static; channel outliers |
| Massive Activations in Large Language Models | Sun et al., 2024 | [arXiv:2402.17762](https://arxiv.org/abs/2402.17762) | Token-specific extreme activations |
| FP8 Formats for Deep Learning | Micikevicius et al., 2022 | [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) | Delayed scaling in training |
