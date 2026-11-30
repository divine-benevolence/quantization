---
title: "Appendix A — Glossary & Symbols"
description: "Every symbol in the book's canonical notation and every term it uses, alphabetically, one definition each, with the chapter that explains it — from absmax and act-order to zero-point."
related:
  - { id: mo-fund, why: "Quantization fundamentals, with the companion guide's terminology." }
  - { id: langmod-dtypes, why: "Data types and precision in language modelling." }
---

[← Back to Table of Contents](./README.md)

# Appendix A — Glossary & Symbols

> *"One definition per term. Where the literature disagrees, this appendix picks one and says so."*

## Symbols

| Symbol | Meaning | First used |
|---|---|---|
| $x$ | a real-valued (FP32/BF16) element | [3](./03_the_quantization_formula.md) |
| $x_q$ | its integer code | [3](./03_the_quantization_formula.md) |
| $\hat x$ | the dequantized value, $s(x_q - z)$ | [3](./03_the_quantization_formula.md) |
| $s$ | scale (step size), a positive real | [3](./03_the_quantization_formula.md) |
| $z$ | zero-point, an integer in the code range | [3](./03_the_quantization_formula.md) |
| $b$ | bit-width | [2](./02_number_formats.md) |
| $q_{\min}, q_{\max}$ | code range, e.g. $[-128, 127]$ for signed INT8 | [3](./03_the_quantization_formula.md) |
| $Q_N, Q_P$ | the negative and positive code limits in LSQ's notation ($-q_{\min}$, $q_{\max}$) | [12](./12_qat_foundations.md) |
| $\Delta = x - \hat x$ | quantization error | [3](./03_the_quantization_formula.md) |
| $\lfloor\cdot\rceil$ | round half to even, unless a chapter says otherwise | [3](./03_the_quantization_formula.md) |
| $W, X, Y$ | weight, activation input, activation output | [3](./03_the_quantization_formula.md) |
| $g$ | group / block size: elements sharing one scale | [4](./04_granularity.md) |
| $H$ | the layer Hessian $2XX^\top$ of OBS-family methods | [11](./11_reconstruction_ptq.md) |
| $\alpha$ | migration strength (SmoothQuant) or scaling exponent (AWQ) | [25](./25_awq.md), [26](./26_smoothquant.md) |
| $R$ | a device's ridge point, peak FLOP/s ÷ bandwidth | [1](./01_hardware_and_the_qdq_contract.md) |
| $M^*$ | batch (tokens per GEMM) at which a GEMM turns compute-bound | [22](./22_why_llms_differ.md) |
| $\eta$ | efficiency of a mixed-input kernel relative to the native path | [41](./41_quantized_kernels.md) |
| $M_0, n$ | fixed-point requantization multiplier and shift, $M = M_0 2^{-n}$ | [1](./01_hardware_and_the_qdq_contract.md) |
| $b_\text{eff}$ | effective bits per weight, metadata included | [4](./04_granularity.md) |

## Terms

| Term | Definition | Chapter |
|---|---|---|
| **A16W8, W4A16, W8A8, W4A4** | Shorthand for activation and weight bit-widths: W4A16 = 4-bit weights with 16-bit activations. | [8](./08_method_taxonomy.md) |
| **Absmax** | Scale chosen from the largest absolute value in the group: $s = \max\lvert x\rvert / q_{\max}$. | [3](./03_the_quantization_formula.md) |
| **Accumulator** | The wider register (int32 for integer MMA, FP32 for floating point) that holds partial sums of a dot product. | [1](./01_hardware_and_the_qdq_contract.md) |
| **Act-order** | GPTQ's option to quantize columns in decreasing order of Hessian diagonal; requires `g_idx` to map groups back. | [24](./24_gptq.md) |
| **AdaRound** | Reconstruction PTQ that learns whether each weight rounds up or down to minimize layer-output error. | [11](./11_reconstruction_ptq.md) |
| **Affine (asymmetric) quantization** | Quantization with a zero-point, $\hat x = s(x_q - z)$, so the grid can cover an off-centre range. | [3](./03_the_quantization_formula.md) |
| **AIMET** | Qualcomm's quantization toolkit: simulation, CLE, AdaRound, QAT, encodings export for QNN. | [39](./39_deployment_toolchains.md) |
| **AQLM** | Additive vector quantization of LLM weights with learned multi-codebooks. | [30](./30_extreme_low_bit.md) |
| **AWQ** | Activation-aware weight quantization: scales salient input channels before weight-only quantization. | [25](./25_awq.md) |
| **Batch crossover** | The tokens-per-GEMM at which a weight-only format stops being faster than BF16 ($M^*$). | [41](./41_quantized_kernels.md) |
| **BatchNorm folding** | Merging a BatchNorm's affine transform into the preceding convolution's weights and bias before quantizing. | [5](./05_graph_representation.md) |
| **Bias correction** | Adjusting a layer's bias to cancel the expected shift its weight quantization causes in the output. | [10](./10_data_free_quantization.md) |
| **BitNet b1.58** | LLMs trained from scratch with ternary weights $\{-1, 0, 1\}$ and absmean scaling. | [30](./30_extreme_low_bit.md) |
| **Block (GGUF)** | The unit of a GGUF quantization type: a fixed number of weights with their scales stored inline. | [35](./35_gguf_part1.md) |
| **Block scaling / microscaling** | One scale per small block of elements (16 or 32), usually in a narrow format such as E8M0 or E4M3. | [29](./29_fp8_and_fp4.md) |
| **BRECQ** | Block-wise reconstruction PTQ, optimizing rounding per residual block rather than per layer. | [11](./11_reconstruction_ptq.md) |
| **Calibration** | Choosing scales and zero-points (ranges) from statistics of representative data. | [6](./06_calibration.md) |
| **Calibration set** | The few hundred to few thousand unlabeled samples used for calibration; disjoint from evaluation data. | [6](./06_calibration.md) |
| **Clipping** | Saturating values outside the chosen range to $q_{\min}$ or $q_{\max}$; trades large rare errors for finer steps. | [3](./03_the_quantization_formula.md) |
| **Clip rate** | The share of a tensor's values outside its calibrated range; a domain-mismatch diagnostic. | [47](./47_debugging_playbook.md) |
| **Codebook quantization** | Representing weights (or vectors of weights) by indices into a table of learned values. | [16](./16_nonuniform_and_codebook.md) |
| **Compressed-tensors** | The safetensors-based checkpoint format written by llm-compressor and read by vLLM and SGLang. | [37](./37_other_formats.md) |
| **Compute-bound** | Limited by arithmetic throughput rather than memory bandwidth; arithmetic intensity above the ridge point. | [1](./01_hardware_and_the_qdq_contract.md) |
| **Cross-layer equalization (CLE)** | Rescaling channels between consecutive layers (through a ReLU) to equalize their ranges without data. | [10](./10_data_free_quantization.md) |
| **Cumulative SQNR** | SQNR of each layer's output in the fully quantized network against the float network. | [47](./47_debugging_playbook.md) |
| **Data-free quantization** | Quantization that needs no calibration data: RTN, HQQ, CLE with bias correction, synthetic data. | [10](./10_data_free_quantization.md) |
| **Dead (switched-off) channel** | A channel whose activation is always zero; BatchNorm folding can make its filter huge. | [42](./42_handson_cnn_ptq.md) |
| **Dequantization** | Mapping a code back to a real value, $\hat x = s(x_q - z)$. | [3](./03_the_quantization_formula.md) |
| **Depthwise convolution** | One filter per channel; its folded per-channel ranges vary widely, the classic per-tensor failure. | [17](./17_cnn_quantization_anatomy.md) |
| **Double quantization** | Quantizing the scales themselves (QLoRA: FP8 block scales with an FP32 second level). | [32](./32_quantized_finetuning.md) |
| **dp4a** | A GPU instruction computing a four-element INT8 dot product into int32. | [41](./41_quantized_kernels.md) |
| **Dynamic quantization** | Activation scales computed at run time from each tensor (or token), not fixed by calibration. | [9](./09_dynamic_vs_static.md) |
| **E4M3, E5M2** | The two FP8 formats: 4 exponent and 3 mantissa bits (max 448), or 5 and 2 (max 57,344). | [2](./02_number_formats.md) |
| **E8M0** | An 8-bit exponent-only format representing powers of two; the scale of MX formats. | [2](./02_number_formats.md) |
| **Effective bits per weight** | Payload bits plus all metadata (scales, zero-points, second-level scales) divided by the number of weights. | [4](./04_granularity.md) |
| **Entropy (KL) calibration** | Choosing the clip threshold that minimizes KL divergence between a histogram and its quantized version. | [6](./06_calibration.md) |
| **Epilogue** | The final stage of a GEMM kernel: scales, bias, activation and requantization applied to the accumulator. | [41](./41_quantized_kernels.md) |
| **EXL2, EXL3** | ExLlama's formats: GPTQ-derived mixed bits per layer (EXL2), QTIP-derived trellis codes (EXL3). | [37](./37_other_formats.md) |
| **Explicit quantization** | A graph whose precision is set by Q/DQ nodes (TensorRT's current mode), as opposed to implicit, builder-chosen INT8. | [39](./39_deployment_toolchains.md) |
| **Fake quantization** | Quantize-then-dequantize in floating point, simulating the rounding of an integer model. | [5](./05_graph_representation.md) |
| **Flips (top-token disagreement)** | Positions where the quantized model's most likely output differs from the original's. | [48](./48_evaluating_quantized_models.md) |
| **FP4 (E2M1)** | A 4-bit float with values $\{0, \pm0.5, \pm1, \pm1.5, \pm2, \pm3, \pm4, \pm6\}$; the element of MXFP4 and NVFP4. | [2](./02_number_formats.md) |
| **FP8** | 8-bit floating point (E4M3 or E5M2), natively multiplied by Hopper, Ada, Blackwell, MI300 and Gaudi. | [29](./29_fp8_and_fp4.md) |
| **Fusion** | Replacing a pattern (DQ → op → Q, conv + bias + activation) with one kernel. | [43](./43_handson_export_and_deploy.md) |
| **g_idx** | GPTQ's per-input-row group index, needed when act-order permutes the quantization order. | [37](./37_other_formats.md) |
| **GEMV** | Matrix-vector product; the shape of a batch-1 decode step. | [41](./41_quantized_kernels.md) |
| **GGUF** | llama.cpp's single-file model format: metadata, tensor directory, aligned tensor data in block types. | [35](./35_gguf_part1.md) |
| **GPTQ** | Second-order weight-only PTQ that quantizes columns in sequence and pushes each error into the rest via $H^{-1}$. | [24](./24_gptq.md) |
| **Gradient scale (LSQ)** | The factor $1/\sqrt{N\,Q_P}$ applied to the step-size gradient in LSQ. | [12](./12_qat_foundations.md) |
| **Granularity** | Which elements share a scale: per tensor, per channel, per group, per block, per token. | [4](./04_granularity.md) |
| **Group size** | The number of consecutive elements (along the input dimension, for weights) sharing one scale. | [4](./04_granularity.md) |
| **Hadamard rotation** | Multiplication by a (randomized) Hadamard matrix to spread outliers across channels before quantizing. | [27](./27_rotation_methods.md) |
| **HQQ** | Half-quadratic quantization: data-free optimization of scale and zero-point per group. | [23](./23_weight_only_baselines.md) |
| **I-quants** | GGUF types (IQ1–IQ4) using lattice/codebook grids; need an importance matrix. | [36](./36_gguf_part2.md) |
| **Importance matrix (imatrix)** | Per-input-column mean squared activation, used to weight GGUF quantization error. | [36](./36_gguf_part2.md) |
| **Integer-only inference** | Inference with integer codes, int32 accumulation and fixed-point requantization — no floating point. | [3](./03_the_quantization_formula.md) |
| **K-quants** | GGUF types (Q2_K–Q6_K) with 256-weight super-blocks and quantized sub-block scales. | [36](./36_gguf_part2.md) |
| **KIVI** | 2-bit KV-cache quantization: keys per channel, values per token, recent tokens in full precision. | [31](./31_kv_cache_quantization.md) |
| **KL divergence (evaluation)** | $\sum_v P(v)\log(P(v)/Q(v))$ between the original and quantized next-token distributions, averaged over positions. | [48](./48_evaluating_quantized_models.md) |
| **KV cache** | Stored keys and values of past tokens; grows with context and batch and is often quantized. | [31](./31_kv_cache_quantization.md) |
| **Lazy batch updates** | GPTQ's trick of applying OBS updates to blocks of columns at once for GPU efficiency. | [24](./24_gptq.md) |
| **LLM.int8()** | INT8 matmul with outlier feature columns decomposed into FP16. | [23](./23_weight_only_baselines.md) |
| **Local SQNR** | SQNR of one layer quantized alone, fed the float model's inputs; isolates broken or sensitive layers. | [47](./47_debugging_playbook.md) |
| **LoRA, QLoRA** | Low-rank adapters; QLoRA trains them over a frozen NF4-quantized base model. | [32](./32_quantized_finetuning.md) |
| **LSQ** | Learned step size quantization: QAT that learns each scale by gradient descent. | [12](./12_qat_foundations.md) |
| **Machete** | A Hopper mixed-input GEMM kernel built on CUTLASS 3. | [41](./41_quantized_kernels.md) |
| **Marlin** | The mixed-input W4A16 GPU kernel used by most serving engines on Ampere and newer. | [41](./41_quantized_kernels.md) |
| **McNemar's test** | A paired test on the items exactly one of two models gets right. | [48](./48_evaluating_quantized_models.md) |
| **Memory-bound** | Limited by bytes moved rather than arithmetic; arithmetic intensity below the ridge point. | [1](./01_hardware_and_the_qdq_contract.md) |
| **Min–max calibration** | Range set by the observed minimum and maximum. | [6](./06_calibration.md) |
| **Mixed precision** | Different bit-widths for different layers or tensors, chosen by sensitivity. | [14](./14_mixed_precision_search.md) |
| **Mixed-input GEMM** | A GEMM whose operands have different types (e.g. INT4 weights, BF16 activations), dequantizing in registers. | [41](./41_quantized_kernels.md) |
| **MSE calibration** | Range chosen to minimize the mean squared quantization error of the tensor. | [6](./06_calibration.md) |
| **MXFP4, MXFP8** | OCP microscaling formats: FP4 or FP8 elements in blocks of 32 sharing an E8M0 scale. | [29](./29_fp8_and_fp4.md) |
| **NF4** | 4-bit NormalFloat: 16 levels at quantiles of a Gaussian, with block absmax scales. | [16](./16_nonuniform_and_codebook.md) |
| **NVFP4** | NVIDIA's FP4: E2M1 elements, an E4M3 scale per 16, and an FP32 scale per tensor. | [29](./29_fp8_and_fp4.md) |
| **OBS / OBQ** | Optimal Brain Surgeon / Quantizer: second-order updates that compensate the error of fixing one weight. | [11](./11_reconstruction_ptq.md) |
| **Observer** | A module that records tensor statistics during calibration and computes qparams (PyTorch). | [38](./38_pytorch_quantization.md) |
| **Outlier feature / channel** | A channel whose activations are consistently far larger than the rest, common in LLMs. | [15](./15_outliers.md) |
| **Overflow (saturation) fix** | Using 7-bit weights to avoid 16-bit intermediate overflow on pre-VNNI x86 CPUs. | [39](./39_deployment_toolchains.md) |
| **Paged KV cache** | KV storage in fixed-size pages allocated on demand (vLLM's PagedAttention). | [40](./40_llm_serving_stacks.md) |
| **Palettization** | Apple's term for look-up-table (codebook) weight compression. | [39](./39_deployment_toolchains.md) |
| **Per-channel quantization** | One scale per output channel of a weight (or per channel of an activation). | [4](./04_granularity.md) |
| **Per-tensor quantization** | One scale for the whole tensor. | [4](./04_granularity.md) |
| **Per-token quantization** | One scale per row (token) of an activation matrix, usually computed dynamically. | [9](./09_dynamic_vs_static.md) |
| **Percentile calibration** | Range set at a high percentile (e.g. 99.99%) of the observed values. | [6](./06_calibration.md) |
| **Perplexity** | exp of the mean negative log-likelihood of the observed tokens; a weak quantization metric alone. | [48](./48_evaluating_quantized_models.md) |
| **Power-of-two scale** | A scale restricted to $2^k$ so requantization is a shift; costs 3 dB on average. | [39](./39_deployment_toolchains.md) |
| **Prefill / decode** | Processing the prompt (compute-bound) vs generating one token per step (memory-bound at small batch). | [22](./22_why_llms_differ.md) |
| **PT2E** | PyTorch 2 Export quantization: `torch.export` plus a backend Quantizer, now in TorchAO. | [38](./38_pytorch_quantization.md) |
| **PTQ** | Post-training quantization: quantizing a trained model without (or with little) training. | [8](./08_method_taxonomy.md) |
| **Q/DQ pair** | QuantizeLinear followed by DequantizeLinear in a graph, marking a quantized tensor. | [5](./05_graph_representation.md) |
| **QAD** | Quantization-aware distillation: QAT with the original model as teacher. | [13](./13_quantization_aware_distillation.md) |
| **QAT** | Quantization-aware training: training with fake quantization in the forward pass and STE gradients. | [12](./12_qat_foundations.md) |
| **QDQ format** | ONNX quantized graphs expressed with Q/DQ pairs around float ops; runtimes fuse them. | [43](./43_handson_export_and_deploy.md) |
| **QTIP** | Trellis-coded quantization with incoherence processing for very low-bit weights. | [30](./30_extreme_low_bit.md) |
| **Quantization error** | $\Delta = x - \hat x$: rounding error inside the range, clipping error outside. | [3](./03_the_quantization_formula.md) |
| **Quantizer (PT2E)** | A backend-specific object that annotates an exported graph with quantization specs. | [38](./38_pytorch_quantization.md) |
| **QuaRot, SpinQuant** | Rotation methods for W4A4: random Hadamard (QuaRot) or learned (SpinQuant) rotations. | [27](./27_rotation_methods.md) |
| **QuIP#** | Hadamard incoherence plus E8 lattice codebooks for 2-bit weights. | [30](./30_extreme_low_bit.md) |
| **Reconstruction PTQ** | Optimizing quantized weights or rounding to reproduce layer or block outputs on calibration data. | [11](./11_reconstruction_ptq.md) |
| **reduce_range** | Using one bit less (7-bit) for activations or weights to avoid x86 overflow. | [38](./38_pytorch_quantization.md) |
| **Requantization** | Rescaling an int32 accumulator to the next layer's 8-bit codes with a fixed-point multiplier. | [1](./01_hardware_and_the_qdq_contract.md) |
| **Ridge point** | Peak FLOP/s ÷ memory bandwidth: the arithmetic intensity separating memory- and compute-bound. | [1](./01_hardware_and_the_qdq_contract.md) |
| **Round half to even** | Ties round to the even integer; the book's default rounding. | [3](./03_the_quantization_formula.md) |
| **RTN** | Round-to-nearest with scales from the tensor's range; the baseline. | [23](./23_weight_only_baselines.md) |
| **Scale** | The real step $s$ between adjacent codes. | [3](./03_the_quantization_formula.md) |
| **Sensitivity sweep** | Quantizing one layer at a time to rank layers by the damage they cause. | [47](./47_debugging_playbook.md) |
| **SmoothQuant** | Migrating activation outliers into weights with per-channel scales $s_j = \max\lvert X_j\rvert^\alpha / \max\lvert W_j\rvert^{1-\alpha}$. | [26](./26_smoothquant.md) |
| **SQNR** | Signal-to-quantization-noise ratio, $10\log_{10}(\mathbb{E}[x^2]/\mathbb{E}[\Delta^2])$ dB. | [3](./03_the_quantization_formula.md) |
| **Static quantization** | Activation scales fixed by calibration before deployment. | [9](./09_dynamic_vs_static.md) |
| **STE** | Straight-through estimator: treating rounding as the identity in the backward pass. | [12](./12_qat_foundations.md) |
| **Stochastic rounding** | Rounding up with probability equal to the fractional part; unbiased in expectation. | [3](./03_the_quantization_formula.md) |
| **Symmetric quantization** | Quantization with $z = 0$; signed grids are centred on zero. | [3](./03_the_quantization_formula.md) |
| **Tensor core** | A GPU matrix-multiply unit operating on small tiles in reduced precision. | [41](./41_quantized_kernels.md) |
| **Ternary quantization** | Weights in $\{-1, 0, 1\}$ times a scale (about 1.58 bits). | [30](./30_extreme_low_bit.md) |
| **TorchAO** | PyTorch's architecture-optimization library: `quantize_`, PT2E, QAT, low-precision training. | [38](./38_pytorch_quantization.md) |
| **TTFT, ITL, TPOT** | Time to first token; inter-token latency; time per output token. | [48](./48_evaluating_quantized_models.md) |
| **Unsigned symmetric** | A zero-point-0 grid over $[0, a]$ for non-negative tensors, using all $2^b$ codes. | [39](./39_deployment_toolchains.md) |
| **Weight-only quantization** | Quantizing weights while activations stay in 16-bit; saves memory and bandwidth, not arithmetic. | [23](./23_weight_only_baselines.md) |
| **Zero-point** | The integer code $z$ that represents the real value 0 exactly. | [3](./03_the_quantization_formula.md) |
