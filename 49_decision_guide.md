---
title: "Chapter 49 — The Decision Guide"
description: "The index into everything before it: seven decision trees by starting point — an NPU and a CNN, one GPU and a model that doesn't fit, serving at scale, a laptop, a hard latency target, no calibration data, maximum compression — each ending in a concrete recipe and the chapter that explains it, plus selection tables by hardware, model class and objective, and the rules that hold everywhere."
related:
  - { id: mo-stack, why: "Combining quantization with the other optimization techniques." }
  - { id: mo-atlas, why: "Every optimization technique in one table." }
  - { id: mo-landscape, why: "Where quantization sits among the optimization options." }
---

[← Back to Table of Contents](./README.md)

# Chapter 49 — The Decision Guide

> *"Nothing new here. This is the index into everything before it."*

<div class="rung" data-r="0" data-t="Which road to take"></div>

## Asking the right first question

When you arrive at a crossroads in a new town, a map with every street is too much. You want a signpost: where are you trying to go? The station — left. The beach — straight on. Each sign leads to the next, and after three or four you are there.

This chapter is the signposts. You tell it where you are — what hardware, what model, what data, what you care about — and it points you to a recipe and to the chapter that explains why the recipe works. Everything it says was shown, measured or derived earlier in the book.

<div class="rung" data-r="1" data-t="Where are you starting from?"></div>

## Seven starting points

<div class="cards">
<div class="card c1"><span class="k">edge</span><h4>An NPU and a CNN</h4><p>The SDK fixes the scheme; per-channel INT8 PTQ, then the escalation ladder.</p></div>
<div class="card c2"><span class="k">capacity</span><h4>One GPU, a model that doesn't fit</h4><p>Weight bytes first: FP8, W4A16, NVFP4 or GGUF by GPU generation.</p></div>
<div class="card c3"><span class="k">throughput</span><h4>Serving at scale</h4><p>Formats that change the math, plus a quantized KV cache.</p></div>
<div class="card c4"><span class="k">local</span><h4>A laptop</h4><p>GGUF or MLX at the type your RAM allows, with an imatrix.</p></div>
<div class="card c5"><span class="k">latency</span><h4>A hard latency target</h4><p>Know which phase you're bound by: prefill or decode.</p></div>
<div class="card c6"><span class="k">no data</span><h4>No calibration data</h4><p>Data-free methods and dynamic activations.</p></div>
<div class="card c1"><span class="k">compression</span><h4>Maximum compression</h4><p>Below 4 bits: codebooks, trellises, mixed precision, QAT.</p></div>
</div>

<div class="lab" data-lab="decide"><noscript>Interactive: model, hardware and data in; an ordered recipe and the chapters to read out.</noscript></div>

<div class="rung" data-r="2" data-t="The decision trees"></div>

## I have an NPU and a CNN

<div class="dtree">
<div class="dq"><b>Does the toolchain support per-channel weight scales?</b>
<div class="da"><span class="dl">yes — almost all do</span>
<div class="dq"><b>INT8 PTQ: per-channel symmetric weights, per-tensor activations, 500–1,000 calibration images, percentile/MSE calibration (entropy with zeros excluded). Within your accuracy budget?</b>
<div class="da"><span class="dl">yes</span><div class="dr c1"><b>Ship it</b> — after proving the integer kernels run and checking agreement with float on deployment-like data. <a href="./43_handson_export_and_deploy.html">Ch 43</a> · <a href="./42_handson_cnn_ptq.html">Ch 42</a></div></div>
<div class="da"><span class="dl">no</span><div class="dr c2"><b>Climb the ladder</b>: cross-layer equalization and bias correction → AdaRound / BRECQ → 16-bit activations on the sensitive layers (A16W8) → QAT for a few epochs at 1–10% of the original LR. <a href="./18_cnn_ptq_practice.html">Ch 18</a> · <a href="./10_data_free_quantization.html">Ch 10</a> · <a href="./11_reconstruction_ptq.html">Ch 11</a> · <a href="./19_cnn_qat_practice.html">Ch 19</a></div></div>
</div></div>
<div class="da"><span class="dl">no — per-tensor only</span><div class="dr c3"><b>Equalize first</b>: CLE before calibration, check depthwise layers for switched-off channels, and expect to need QAT on MobileNet-class models. <a href="./10_data_free_quantization.html">Ch 10</a> · <a href="./17_cnn_quantization_anatomy.html">Ch 17</a> · <a href="./42_handson_cnn_ptq.html">Ch 42</a></div></div>
<div class="da"><span class="dl">and in every case</span><div class="dr c4">Match the SDK's scheme in simulation — signed or unsigned, symmetric or not, power-of-two scales, shared-scale ops — or the simulated accuracy won't survive export. <a href="./39_deployment_toolchains.html">Ch 39</a></div></div>
</div>
</div>

## I have one GPU and a model that doesn't fit

<div class="dtree">
<div class="dq"><b>Which GPU generation?</b>
<div class="da"><span class="dl">Blackwell (B200, RTX 50)</span><div class="dr c1"><b>NVFP4</b> weights and activations via ModelOpt; FP8 for layers that need it; QAD if accuracy falls short. <a href="./29_fp8_and_fp4.html">Ch 29</a> · <a href="./13_quantization_aware_distillation.html">Ch 13</a></div></div>
<div class="da"><span class="dl">Hopper or Ada (H100, L40S, RTX 40)</span>
<div class="dq"><b>Do FP8 weights leave room for the KV cache at your context and batch?</b>
<div class="da"><span class="dl">yes</span><div class="dr c2"><b>FP8 W8A8</b> (per-channel weights, per-token dynamic activations) — near-lossless, no calibration needed. <a href="./29_fp8_and_fp4.html">Ch 29</a> · <a href="./40_llm_serving_stacks.html">Ch 40</a></div></div>
<div class="da"><span class="dl">no</span><div class="dr c3"><b>W4A16</b>, GPTQ (act-order, g128) or AWQ, served with Marlin/Machete kernels. <a href="./24_gptq.html">Ch 24</a> · <a href="./25_awq.html">Ch 25</a> · <a href="./41_quantized_kernels.html">Ch 41</a></div></div>
</div></div>
<div class="da"><span class="dl">Ampere (A100, RTX 30)</span><div class="dr c4"><b>W4A16</b> GPTQ/AWQ (no FP8 math; FP8 checkpoints run weight-only). INT8 SmoothQuant W8A8 if prefill throughput matters. <a href="./26_smoothquant.html">Ch 26</a> · <a href="./40_llm_serving_stacks.html">Ch 40</a></div></div>
<div class="da"><span class="dl">one consumer GPU, single user</span><div class="dr c5"><b>GGUF Q4_K_M</b> (or Q5_K_M if it fits) with an imatrix on llama.cpp, or <b>EXL3</b> at the bitrate that fills VRAM. <a href="./36_gguf_part2.html">Ch 36</a> · <a href="./46_handson_gguf.html">Ch 46</a></div></div>
<div class="da"><span class="dl">still doesn't fit</span><div class="dr c6">Quantize the <b>KV cache</b> (FP8 or INT8, or KIVI-style 2–4 bit) if context dominates; go below 4 bits with I-quants, EXL3 or QTIP-style codebooks; offload last. <a href="./31_kv_cache_quantization.html">Ch 31</a> · <a href="./30_extreme_low_bit.html">Ch 30</a></div></div>
</div>
</div>

## I serve at scale and care about throughput

<div class="dtree">
<div class="dq"><b>At your serving batch, are the GEMMs compute-bound (batch above the format's crossover)?</b>
<div class="da"><span class="dl">yes — large batches, long prompts</span><div class="dr c1">Formats that change the math: <b>FP8 W8A8</b> (Hopper/Ada), <b>NVFP4</b> (Blackwell), <b>INT8 SmoothQuant</b> (Ampere). W4A16 stops helping past ~67 tokens per GEMM on an H100. <a href="./41_quantized_kernels.html">Ch 41</a> · <a href="./26_smoothquant.html">Ch 26</a> · <a href="./29_fp8_and_fp4.html">Ch 29</a></div></div>
<div class="da"><span class="dl">no — small batches, long decodes</span><div class="dr c2"><b>W4A16</b> (GPTQ/AWQ, Marlin/Machete) for weight bandwidth, or FP8 if accuracy matters more. <a href="./40_llm_serving_stacks.html">Ch 40</a></div></div>
<div class="da"><span class="dl">always</span><div class="dr c3"><b>FP8 KV cache</b> with calibrated scales — it doubles concurrent sequences and cuts decode traffic. Keep MoE routers in high precision. <a href="./31_kv_cache_quantization.html">Ch 31</a> · <a href="./33_moe_ssm_multimodal.html">Ch 33</a></div></div>
<div class="da"><span class="dl">then</span><div class="dr c4">Prove the fast kernels ran, and measure throughput at the serving batch with TTFT and ITL percentiles. <a href="./48_evaluating_quantized_models.html">Ch 48</a></div></div>
</div>
</div>

## I have a laptop

<div class="dtree">
<div class="dq"><b>Which machine?</b>
<div class="da"><span class="dl">Apple silicon</span><div class="dr c1"><b>MLX 4-bit</b> (group 64) or <b>GGUF Q4_K_M</b> on llama.cpp's Metal backend; keep embeddings and the output head at higher precision. <a href="./37_other_formats.html">Ch 37</a> · <a href="./36_gguf_part2.html">Ch 36</a></div></div>
<div class="da"><span class="dl">x86 or Arm CPU</span><div class="dr c2"><b>GGUF Q4_K_M</b>, or Q4_0 where repacked CPU kernels make it faster; choose the type from the RAM budget, then check KL against the base model. <a href="./35_gguf_part1.html">Ch 35</a> · <a href="./46_handson_gguf.html">Ch 46</a></div></div>
<div class="da"><span class="dl">long conversations</span><div class="dr c3">Quantized KV cache (<code>q8_0</code>) with flash attention. <a href="./31_kv_cache_quantization.html">Ch 31</a> · <a href="./40_llm_serving_stacks.html">Ch 40</a></div></div>
</div>
</div>

## I have a hard latency target

<div class="dtree">
<div class="dq"><b>Which latency?</b>
<div class="da"><span class="dl">time to first token (prefill)</span><div class="dr c1">Compute-bound: <b>W8A8 FP8/INT8</b> or <b>W4A4</b>. Avoid W4A16 here — it can be slower than BF16. <a href="./41_quantized_kernels.html">Ch 41</a> · <a href="./48_evaluating_quantized_models.html">Ch 48</a></div></div>
<div class="da"><span class="dl">per-token latency at small batch (decode)</span><div class="dr c2">Memory-bound: <b>W4A16</b> or FP8, a quantized KV cache for long contexts, and a GEMV-friendly engine. <a href="./40_llm_serving_stacks.html">Ch 40</a></div></div>
<div class="da"><span class="dl">tail latency under load</span><div class="dr c3">Capacity: smaller weights and KV keep queues short. Measure p99 at the real request rate. <a href="./48_evaluating_quantized_models.html">Ch 48</a></div></div>
<div class="da"><span class="dl">a CNN on an edge device</span><div class="dr c4">Fully integer graph with no float fallbacks: check the SDK's CPU-fallback list. <a href="./39_deployment_toolchains.html">Ch 39</a> · <a href="./43_handson_export_and_deploy.html">Ch 43</a></div></div>
</div>
</div>

## I have no calibration data

<div class="dtree">
<div class="dq"><b>What needs ranges?</b>
<div class="da"><span class="dl">only weights</span><div class="dr c1"><b>RTN with small groups</b> or <b>HQQ</b> — both data-free; FP8 weights need nothing. For GGUF, stay at Q4_K or above without an imatrix. <a href="./23_weight_only_baselines.html">Ch 23</a> · <a href="./36_gguf_part2.html">Ch 36</a></div></div>
<div class="da"><span class="dl">activations too, hardware allows run-time scales</span><div class="dr c2"><b>Dynamic quantization</b>: per-token FP8 or INT8, computed at run time. <a href="./09_dynamic_vs_static.html">Ch 9</a> · <a href="./29_fp8_and_fp4.html">Ch 29</a></div></div>
<div class="da"><span class="dl">activations, static scales required (NPUs)</span><div class="dr c3">CNNs: <b>CLE + bias correction</b> from BatchNorm statistics, or synthetic calibration data distilled from BatchNorm (ZeroQ). <a href="./10_data_free_quantization.html">Ch 10</a></div></div>
<div class="da"><span class="dl">a few hundred real samples are obtainable</span><div class="dr c4">Get them — calibration rarely needs more, and it unlocks GPTQ, AWQ, SmoothQuant and imatrix. <a href="./06_calibration.html">Ch 6</a></div></div>
</div>
</div>

## I have accuracy headroom and want maximum compression

<div class="dtree">
<div class="dq"><b>How far below 4 bits?</b>
<div class="da"><span class="dl">3 bits</span><div class="dr c1">GPTQ at 3 bits with small groups, <b>I-quants with an imatrix</b>, or <b>EXL3</b>; mixed precision to protect sensitive layers. <a href="./30_extreme_low_bit.html">Ch 30</a> · <a href="./14_mixed_precision_search.html">Ch 14</a></div></div>
<div class="da"><span class="dl">2 bits</span><div class="dr c2">Vector and trellis codebooks (<b>QuIP#, AQLM, QTIP</b>) with incoherence processing, plus fine-tuning or <b>QAT/QAD</b>. <a href="./30_extreme_low_bit.html">Ch 30</a> · <a href="./44_handson_qat.html">Ch 44</a></div></div>
<div class="da"><span class="dl">ternary</span><div class="dr c3"><b>BitNet b1.58</b>-style models are trained ternary from the start; post-training ternarization of a normal model does not reach them. <a href="./30_extreme_low_bit.html">Ch 30</a></div></div>
<div class="da"><span class="dl">every time</span><div class="dr c4">Judge with KL to the original and task evaluations — not perplexity alone — and count every bit of metadata. <a href="./48_evaluating_quantized_models.html">Ch 48</a> · <a href="./04_granularity.html">Ch 4</a></div></div>
</div>
</div>

<div class="rung" data-r="3" data-t="Selection tables"></div>

## By hardware

| Hardware | Weights | Activations | KV cache | Toolchain | Read |
|---|---|---|---|---|---|
| NVIDIA Blackwell | NVFP4, FP8, W4A16 | NVFP4, FP8 | FP8, NVFP4 | ModelOpt → TensorRT-LLM, vLLM, SGLang | [29](./29_fp8_and_fp4.md), [40](./40_llm_serving_stacks.md) |
| NVIDIA Hopper / Ada | FP8, W4A16 | FP8 (dynamic per token) | FP8 | llm-compressor, ModelOpt → vLLM, SGLang, TRT-LLM | [29](./29_fp8_and_fp4.md), [24](./24_gptq.md) |
| NVIDIA Ampere | W4A16, INT8 | INT8 (SmoothQuant) | INT8, FP8 storage | llm-compressor → vLLM | [26](./26_smoothquant.md), [41](./41_quantized_kernels.md) |
| AMD Instinct | FP8 (MI300+), MXFP4 (MI355) | FP8 | FP8 | Quark → vLLM, SGLang | [37](./37_other_formats.md), [40](./40_llm_serving_stacks.md) |
| x86 / Arm CPU | GGUF K-quants, INT8 | INT8 (VNNI/AMX/dot-product) | q8_0 | llama.cpp, OpenVINO, ONNX Runtime | [35](./35_gguf_part1.md), [39](./39_deployment_toolchains.md) |
| Apple silicon | MLX 4-bit, GGUF; Core ML INT4/LUT | FP16 (W8A8 on A17 Pro / M4) | q8_0 | MLX, llama.cpp, Core ML | [37](./37_other_formats.md), [39](./39_deployment_toolchains.md) |
| Mobile and edge NPUs | INT8 per-channel, INT4 for LLMs | INT8, INT16 | — | QNN/AIMET, LiteRT, Core ML, Hailo | [39](./39_deployment_toolchains.md) |
| Microcontrollers | INT8 | INT8 (INT16 where needed) | — | LiteRT Micro, CMSIS-NN, Vela | [39](./39_deployment_toolchains.md) |

## By model class

| Model | Start with | Watch for | Read |
|---|---|---|---|
| Classification CNN | INT8 PTQ, per-channel weights | depthwise layers, BN folding, first/last layers | [17](./17_cnn_quantization_anatomy.md)–[19](./19_cnn_qat_practice.md) |
| Detector / segmenter | INT8 PTQ, then QAT | box regression, concat shared scales, small objects | [20](./20_detection_and_dense_prediction.md) |
| Vision transformer | INT8 with FP16 softmax/LayerNorm | post-LayerNorm activations, softmax tails | [21](./21_vision_transformers.md) |
| Dense LLM | FP8 or W4A16 | outlier channels, KV cache, evaluation by KL | [22](./22_why_llms_differ.md)–[31](./31_kv_cache_quantization.md) |
| Mixture of experts | expert weights at 4 bits, router in BF16 | calibration coverage of rare experts | [33](./33_moe_ssm_multimodal.md) |
| State-space / hybrid | weights as for LLMs | recurrent state precision | [33](./33_moe_ssm_multimodal.md) |
| Vision-language | language model as for LLMs, vision encoder at 8 bits | projector and image-token activations | [33](./33_moe_ssm_multimodal.md) |
| Fine-tuned on a quantized base | QLoRA / LoftQ, merge with care | the merge trap | [32](./32_quantized_finetuning.md) |

## By objective

| You want | Quantization that delivers it | What it doesn't do | Read |
|---|---|---|---|
| Fit in memory | Weight-only 4-bit; quantized KV cache | Speed at large batch | [7](./07_what_to_quantize.md), [31](./31_kv_cache_quantization.md) |
| Lower decode latency | W4A16, FP8 — fewer bytes per step | Prefill speed | [41](./41_quantized_kernels.md) |
| Lower prefill latency, higher throughput | W8A8 FP8/INT8, W4A4 NVFP4 — faster math | Free accuracy at 4-bit activations | [29](./29_fp8_and_fp4.md), [27](./27_rotation_methods.md) |
| More concurrent users | Smaller weights and KV | Anything if kernels fall back | [40](./40_llm_serving_stacks.md) |
| Lower energy per token | Fewer bytes moved, integer math | Help if the model stays memory-bound in float islands | [1](./01_hardware_and_the_qdq_contract.md), [43](./43_handson_export_and_deploy.md) |
| Run at all on an edge device | Full-integer INT8 (or A16W8) | Float operators on the accelerator | [39](./39_deployment_toolchains.md) |

<div class="rung" data-r="4" data-t="Rules that hold everywhere"></div>

## Ten rules

1. **The hardware chooses the format.** A format without native kernels on your device is compression, not acceleration ([Chapters 39](./39_deployment_toolchains.md)–[41](./41_quantized_kernels.md)).
2. **Start at 8 bits and step down.** FP8 or INT8 per-channel is the near-lossless baseline everything else is measured against.
3. **Per-channel weights, always** when the target allows them ([Chapter 4](./04_granularity.md)).
4. **Calibrate on data like deployment's**, a few hundred samples, disjoint from evaluation ([Chapter 6](./06_calibration.md)).
5. **Fix outliers before lowering bits**: SmoothQuant, rotations, per-token scales, or 16-bit for the few tensors that need it ([Chapter 15](./15_outliers.md)).
6. **Weight-only saves bytes; W8A8 and W4A4 save math.** Pick by which one your workload is bound by ([Chapter 41](./41_quantized_kernels.md)).
7. **Quantize the KV cache** whenever context or concurrency matters ([Chapter 31](./31_kv_cache_quantization.md)).
8. **Escalate in order**: better calibration → equalization → reconstruction (GPTQ, AdaRound) → mixed precision → QAT/QAD.
9. **Evaluate against the original model**: KL, top-token agreement, paired task statistics ([Chapter 48](./48_evaluating_quantized_models.md)).
10. **Prove it runs**: integer kernels in the profile, speed at your batch, memory at your context ([Chapter 43](./43_handson_export_and_deploy.md)).

<div class="rung" data-r="5" data-t="How this guide will age"></div>

## What will change

The trees encode late-2026 hardware: FP8 on Hopper and Ada, FP4 on Blackwell and newer accelerators, INT8 everywhere at the edge. As FP4 math spreads and block scales move into tensor cores, the "compute-bound vs memory-bound" branch matters less on the datacenter side and more on the edge, where 8-bit integer NPUs remain. The rules — the hardware chooses the format, measure against the original, prove the kernels run — will outlast every recipe.

<div class="callout frontier"><span class="ct">Open question</span>Will a single trained-in format (FP8 training, FP4 or ternary from scratch) make post-training quantization a niche — or will the gap between how models are trained and where they are deployed keep it central?</div>

<div class="rung-end"></div>

## Key Takeaways

- Start from your constraint: hardware, model, data and objective decide the recipe.
- FP8 (Hopper/Ada), NVFP4 (Blackwell), W4A16 (memory-bound or Ampere), GGUF/MLX (local), INT8 per-channel (edge) are the default starting points.
- No data: weight-only RTN/HQQ, FP8, dynamic activations, CLE + bias correction.
- Below 4 bits: codebooks, mixed precision, QAT — and evaluation by KL.
- Ten rules hold across every branch.

## Check yourself

<details class="check"><summary>A 70B model on one H100 for a chat service with long conversations. Where does the guide send you?</summary><p>FP8 weights don't leave room for a KV cache on 80 GB, so W4A16 (GPTQ/AWQ g128, Marlin) with an FP8 KV cache; evaluate by KL and task results; measure throughput at the serving batch (Chapters 24–25, 31, 40, 48).</p></details>

<details class="check"><summary>A MobileNetV2 for a phone NPU loses 4 points under INT8 PTQ. What are the next steps, in order?</summary><p>Check for switched-off depthwise channels and per-channel support; CLE and bias correction; AdaRound or BRECQ; 16-bit activations on the sensitive layers; then a few epochs of QAT (Chapters 10, 11, 18, 19, 42).</p></details>

<details class="check"><summary>Your service's p99 time to first token is too high after switching to W4A16. Why, and what do you try?</summary><p>Prefill is compute-bound and W4A16 still multiplies in BF16 after dequantizing, so it doesn't help and can hurt. Use a format that changes the math — FP8 W8A8 on Hopper/Ada, NVFP4 on Blackwell (Chapters 41, 48).</p></details>

## References

Every recommendation in this chapter is derived in the chapter it links to; the references are there. For the method index, see [Appendix C](./appendix_c_method_index.md); for hardware support, [Appendix D](./appendix_d_hardware_matrix.md); for the reading list, [Appendix E](./appendix_e_bibliography.md).
