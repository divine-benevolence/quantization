---
title: "Appendix E — Bibliography"
description: "Every source the book cites, assembled automatically from the chapters' reference tables — deduplicated, grouped by the part of the book that first cites it, with the reason it matters and every chapter that uses it — preceded by a four-stage reading order for someone entering the field."
related:
  - { id: mo-atlas, why: "The companion atlas's own reading lists by technique." }
  - { id: math, why: "The mathematical background the papers assume." }
---

[← Back to Table of Contents](./README.md)

# Appendix E — Bibliography

> *"Grouped by theme, with a one-line note on why each paper matters."*

## How this list is built

Each chapter ends with a table of the sources it uses and what it takes from each. `tools/build_bibliography.py` collects those tables, merges duplicates by link, files each source under the part of the book that cites it first, and lists every chapter that cites it — so this page never drifts from the chapters. The note shown is the first citing chapter's. The two Big Picture pages, [the scroll version](./big_picture.md) and [the narrated video](./big_picture_video.md), have reference tables too; sources that only they use, including the tools that made the video, are listed first, under *Start here*. This is the last page of the guide on purpose: every source the guide relies on ends up here.

## A reading order for entering the field

Twenty sources, in four stages. Each stage assumes the ones before it; the chapter in brackets explains the paper in this book's notation.

<div class="timeline">
<div class="tl c1"><span class="y">Stage 1</span><b>Foundations: the integer contract.</b> Jacob et al., 2018, integer-arithmetic-only inference (<a href="https://arxiv.org/abs/1712.05877">arXiv:1712.05877</a>) [<a href="./03_the_quantization_formula.html">Ch 3</a>]; Krishnamoorthi, 2018, the whitepaper (<a href="https://arxiv.org/abs/1806.08342">arXiv:1806.08342</a>) [<a href="./04_granularity.html">Ch 4</a>]; Nagel et al., 2021, <i>A White Paper on Neural Network Quantization</i> (<a href="https://arxiv.org/abs/2106.08295">arXiv:2106.08295</a>) [<a href="./18_cnn_ptq_practice.html">Ch 18</a>]; Wu et al., 2020, integer quantization principles and evaluation (<a href="https://arxiv.org/abs/2004.09602">arXiv:2004.09602</a>) [<a href="./06_calibration.html">Ch 6</a>]; Gholami et al., 2021, <i>A Survey of Quantization Methods</i> (<a href="https://arxiv.org/abs/2103.13630">arXiv:2103.13630</a>).</div>
<div class="tl c2"><span class="y">Stage 2</span><b>Making PTQ and QAT work.</b> Nagel et al., 2019, data-free quantization (<a href="https://arxiv.org/abs/1906.04721">arXiv:1906.04721</a>) [<a href="./10_data_free_quantization.html">Ch 10</a>]; Nagel et al., 2020, AdaRound (<a href="https://arxiv.org/abs/2004.10568">arXiv:2004.10568</a>) [<a href="./11_reconstruction_ptq.html">Ch 11</a>]; Esser et al., 2020, LSQ (<a href="https://arxiv.org/abs/1902.08153">arXiv:1902.08153</a>) [<a href="./12_qat_foundations.html">Ch 12</a>]; Frantar & Alistarh, 2022, Optimal Brain Compression (<a href="https://arxiv.org/abs/2208.11580">arXiv:2208.11580</a>) [<a href="./11_reconstruction_ptq.html">Ch 11</a>].</div>
<div class="tl c3"><span class="y">Stage 3</span><b>LLMs.</b> Dettmers et al., 2022, LLM.int8() (<a href="https://arxiv.org/abs/2208.07339">arXiv:2208.07339</a>) [<a href="./15_outliers.html">Ch 15</a>]; Frantar et al., 2022, GPTQ (<a href="https://arxiv.org/abs/2210.17323">arXiv:2210.17323</a>) [<a href="./24_gptq.html">Ch 24</a>]; Xiao et al., 2022, SmoothQuant (<a href="https://arxiv.org/abs/2211.10438">arXiv:2211.10438</a>) [<a href="./26_smoothquant.html">Ch 26</a>]; Lin et al., 2023, AWQ (<a href="https://arxiv.org/abs/2306.00978">arXiv:2306.00978</a>) [<a href="./25_awq.html">Ch 25</a>]; Ashkboos et al., 2024, QuaRot (<a href="https://arxiv.org/abs/2404.00456">arXiv:2404.00456</a>) [<a href="./27_rotation_methods.html">Ch 27</a>]; Liu et al., 2024, KIVI (<a href="https://arxiv.org/abs/2402.02750">arXiv:2402.02750</a>) [<a href="./31_kv_cache_quantization.html">Ch 31</a>]; Dettmers et al., 2023, QLoRA (<a href="https://arxiv.org/abs/2305.14314">arXiv:2305.14314</a>) [<a href="./32_quantized_finetuning.html">Ch 32</a>].</div>
<div class="tl c4"><span class="y">Stage 4</span><b>Formats, extremes and evaluation.</b> Micikevicius et al., 2022, FP8 formats (<a href="https://arxiv.org/abs/2209.05433">arXiv:2209.05433</a>) and Rouhani et al., 2023, Microscaling formats (<a href="https://arxiv.org/abs/2310.10537">arXiv:2310.10537</a>) [<a href="./29_fp8_and_fp4.html">Ch 29</a>]; Tseng et al., 2024, QuIP# (<a href="https://arxiv.org/abs/2402.04396">arXiv:2402.04396</a>) and QTIP (<a href="https://arxiv.org/abs/2406.11235">arXiv:2406.11235</a>) [<a href="./30_extreme_low_bit.html">Ch 30</a>]; Ma et al., 2024, BitNet b1.58 (<a href="https://arxiv.org/abs/2402.17764">arXiv:2402.17764</a>) [<a href="./30_extreme_low_bit.html">Ch 30</a>]; Dutta et al., 2024, <i>Accuracy is Not All You Need</i> (<a href="https://arxiv.org/abs/2407.09141">arXiv:2407.09141</a>) [<a href="./48_evaluating_quantized_models.html">Ch 48</a>].</div>
</div>

<!-- BEGIN GENERATED: do not edit by hand; run tools/build_bibliography.py -->

**251 sources**, cited 452 times across the chapters and the Big Picture.

## Start here — The Big Picture

| Source | Authors / Org, Year | Link | Why it matters | Cited in |
|---|---|---|---|---|
| CMU PocketSphinx | Carnegie Mellon University | [github.com/cmusphinx/pocketsphinx](https://github.com/cmusphinx/pocketsphinx) | The offline recognizer used to check that the narration is intelligible | [Video](./big_picture_video.md) |
| eSpeak NG | eSpeak NG contributors | [github.com/espeak-ng/espeak-ng](https://github.com/espeak-ng/espeak-ng) | Turns the script into phonemes for Kokoro | [Video](./big_picture_video.md) |
| FFmpeg | FFmpeg developers | [ffmpeg.org](https://ffmpeg.org/) | H.264 and AAC encoding, loudness normalization (EBU R128 `loudnorm`), muxing for streaming | [Video](./big_picture_video.md) |
| Hardware Engineering: The Big Picture | divine-benevolence, companion guide | [divine-benevolence.github.io/hardware/big_picture](https://divine-benevolence.github.io/hardware/big_picture) | The scroll-driven stage this page adapts | [BP](./big_picture.md) |
| Kokoro-82M | hexgrad, 2024 | [huggingface.co/hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | The text-to-speech model and the `am_michael` voice of the narration (Apache 2.0) | [Video](./big_picture_video.md) |
| kokoro-onnx | thewh1teagle | [github.com/thewh1teagle/kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) | Runs Kokoro on ONNX Runtime; source of the model files `kokoro-v1.0.onnx` and `voices-v1.0.bin` | [Video](./big_picture_video.md) |
| Playwright | Microsoft | [playwright.dev](https://playwright.dev/) | Drives headless Chromium to draw every frame | [Video](./big_picture_video.md) |
| WebVTT: The Web Video Text Tracks Format | W3C | [w3.org/TR/webvtt1](https://www.w3.org/TR/webvtt1/) | The caption and chapter tracks | [Video](./big_picture_video.md) |

## Orientation

| Source | Authors / Org, Year | Link | Why it matters | Cited in |
|---|---|---|---|---|
| A Survey of Quantization Methods for Efficient Neural Network Inference | Gholami et al., 2021 | [arXiv:2103.13630](https://arxiv.org/abs/2103.13630) | The classic taxonomy this chapter extends | [0](./00_grand_overview.md), [8](./08_method_taxonomy.md), [BP](./big_picture.md) |
| A White Paper on Neural Network Quantization | Nagel et al., 2021 | [arXiv:2106.08295](https://arxiv.org/abs/2106.08295) | Notation and the PTQ/QAT pipeline | [0](./00_grand_overview.md), [3](./03_the_quantization_formula.md), [4](./04_granularity.md), [5](./05_graph_representation.md), [6](./06_calibration.md), [10](./10_data_free_quantization.md), [17](./17_cnn_quantization_anatomy.md), [18](./18_cnn_ptq_practice.md), [47](./47_debugging_playbook.md), [BP](./big_picture.md) |
| ParetoQ | Liu et al., 2025 | [arXiv:2502.02631](https://arxiv.org/abs/2502.02631) | The sub-4-bit frontier | [0](./00_grand_overview.md) |
| QTIP | Tseng et al., 2024 | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) | Trellis codebooks at 2–3 bits | [0](./00_grand_overview.md), [16](./16_nonuniform_and_codebook.md), [30](./30_extreme_low_bit.md), [40](./40_llm_serving_stacks.md), [BP](./big_picture.md) |
| Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery | NVIDIA, 2026 | [arXiv:2601.20088](https://arxiv.org/abs/2601.20088) | NVFP4 + QAD as the 2026 default on Blackwell | [0](./00_grand_overview.md), [8](./08_method_taxonomy.md), [13](./13_quantization_aware_distillation.md) |
| Transforms for LLM Quantization: the Great Inversion | 2026 | [arXiv:2608.25188](https://arxiv.org/abs/2608.25188) | Block-scaled formats reduce the value of rotations | [0](./00_grand_overview.md), [1](./01_hardware_and_the_qdq_contract.md), [15](./15_outliers.md) |

## Part I — Foundations

| Source | Authors / Org, Year | Link | Why it matters | Cited in |
|---|---|---|---|---|
| AMD CDNA 3 Architecture Whitepaper | AMD, 2023 | [amd.com](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf) | MI300 FP8 (FNUZ) support | [1](./01_hardware_and_the_qdq_contract.md) |
| Arm Architecture Reference Manual (SDOT/UDOT, SMMLA) | Arm | [developer.arm.com](https://developer.arm.com/documentation/ddi0487/latest) | Arm int8 dot-product instructions | [1](./01_hardware_and_the_qdq_contract.md) |
| DeepSeek-V3 Technical Report | DeepSeek-AI, 2024 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | FP8 GEMM accumulation promotion | [1](./01_hardware_and_the_qdq_contract.md), [29](./29_fp8_and_fp4.md), [33](./33_moe_ssm_multimodal.md), [41](./41_quantized_kernels.md) |
| gemmlowp | Google | [github.com/google/gemmlowp](https://github.com/google/gemmlowp) | SaturatingRoundingDoublingHighMul, RoundingDivideByPOT | [1](./01_hardware_and_the_qdq_contract.md), [3](./03_the_quantization_formula.md), [43](./43_handson_export_and_deploy.md) |
| Intel 64 and IA-32 Architectures Software Developer's Manual (VPDPBUSD, VPMADDUBSW, AMX) | Intel | [intel.com](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html) | x86 integer dot-product semantics | [1](./01_hardware_and_the_qdq_contract.md) |
| NVIDIA A100 Tensor Core GPU Architecture | NVIDIA, 2020 | [nvidia.com](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) | A100 precisions, peaks, 2:4 sparsity | [1](./01_hardware_and_the_qdq_contract.md), [BP](./big_picture.md) |
| NVIDIA Ada GPU Architecture | NVIDIA, 2022 | [nvidia.com](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf) | FP8 on Ada; RTX 4090 tensor throughput | [1](./01_hardware_and_the_qdq_contract.md) |
| NVIDIA Blackwell Architecture Technical Brief | NVIDIA, 2024 | [nvidia.com](https://resources.nvidia.com/en-us-blackwell-architecture) | FP4/FP6, micro-tensor scaling, B200 peaks | [1](./01_hardware_and_the_qdq_contract.md), [BP](./big_picture.md) |
| NVIDIA H100 Tensor Core GPU Architecture | NVIDIA, 2022 | [nvidia.com](https://resources.nvidia.com/en-us-tensor-core) | FP8 tensor cores; H100 peaks; no INT4 MMA | [1](./01_hardware_and_the_qdq_contract.md), [BP](./big_picture.md) |
| NVIDIA Turing Architecture Whitepaper | NVIDIA, 2018 | [nvidia.com](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf) | INT8/INT4/INT1 tensor cores | [1](./01_hardware_and_the_qdq_contract.md) |
| ONNX QuantizeLinear / DequantizeLinear | ONNX | [onnx.ai](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) | Q/DQ semantics, axis and block_size | [1](./01_hardware_and_the_qdq_contract.md), [43](./43_handson_export_and_deploy.md) |
| PyTorch fbgemm observer `reduce_range` | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/stable/quantization.html) | 7-bit activations to avoid int16 saturation on x86 | [1](./01_hardware_and_the_qdq_contract.md), [6](./06_calibration.md), [9](./09_dynamic_vs_static.md) |
| Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference | Jacob et al., 2018 | [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | Fixed-point requantization; int32 accumulation | [1](./01_hardware_and_the_qdq_contract.md), [3](./03_the_quantization_formula.md), [5](./05_graph_representation.md), [12](./12_qat_foundations.md), [19](./19_cnn_qat_practice.md), [43](./43_handson_export_and_deploy.md), [44](./44_handson_qat.md), [BP](./big_picture.md) |
| Roofline: An Insightful Visual Performance Model | Williams, Waterman, Patterson, 2009 | [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785) | The roofline model | [1](./01_hardware_and_the_qdq_contract.md) |
| Adaptive Block-Scaled Data Types | 2026 | [arXiv:2603.28765](https://arxiv.org/abs/2603.28765) | Per-block choice of INT4 vs FP4 | [2](./02_number_formats.md) |
| Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling | Cook et al., 2025 | [arXiv:2512.02010](https://arxiv.org/abs/2512.02010) | Choosing the NVFP4 block scale between 4 and 6 | [2](./02_number_formats.md) |
| FP8 Formats for Deep Learning | Micikevicius et al., 2022 | [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) | E4M3 and E5M2 definitions, FN convention | [2](./02_number_formats.md), [9](./09_dynamic_vs_static.md), [29](./29_fp8_and_fp4.md), [45](./45_handson_llm.md), [BP](./big_picture.md) |
| FP8 versus INT8 for efficient deep learning inference | van Baalen et al., 2023 | [arXiv:2303.17951](https://arxiv.org/abs/2303.17951) | INT8 vs FP8 accuracy and hardware cost | [2](./02_number_formats.md) |
| IEEE Standard for Floating-Point Arithmetic (IEEE 754-2019) | IEEE | [doi:10.1109/IEEESTD.2019.8766229](https://doi.org/10.1109/IEEESTD.2019.8766229) | FP32/FP16 encodings, subnormals | [2](./02_number_formats.md), [3](./03_the_quantization_formula.md) |
| Introducing NVFP4 for Efficient and Accurate Low-Precision Inference | NVIDIA, 2025 | [developer.nvidia.com](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | NVFP4 two-level scaling | [2](./02_number_formats.md), [29](./29_fp8_and_fp4.md), [BP](./big_picture.md) |
| Microscaling Data Formats for Deep Learning | Rouhani et al., 2023 | [arXiv:2310.10537](https://arxiv.org/abs/2310.10537) | Empirical case for MX block scaling | [2](./02_number_formats.md), [29](./29_fp8_and_fp4.md) |
| ml_dtypes | Google / JAX | [github.com/jax-ml/ml_dtypes](https://github.com/jax-ml/ml_dtypes) | Reference implementations used to check every table entry | [2](./02_number_formats.md) |
| OCP Microscaling Formats (MX) Specification v1.0 | Open Compute Project, 2023 | [opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | MXFP8/6/4, MXINT8, E8M0, shared-exponent rule | [2](./02_number_formats.md), [4](./04_granularity.md), [29](./29_fp8_and_fp4.md), [BP](./big_picture.md) |
| Pretraining Large Language Models with NVFP4 | NVIDIA, 2025 | [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) | FP4 pretraining recipe | [2](./02_number_formats.md), [4](./04_granularity.md), [7](./07_what_to_quantize.md), [29](./29_fp8_and_fp4.md) |
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al., 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) | NF4 definition | [2](./02_number_formats.md), [4](./04_granularity.md), [7](./07_what_to_quantize.md), [16](./16_nonuniform_and_codebook.md), [23](./23_weight_only_baselines.md), [32](./32_quantized_finetuning.md), [BP](./big_picture.md) |
| Quartet: Native FP4 Training Can Be Optimal | Castro et al., 2025 | [arXiv:2505.14669](https://arxiv.org/abs/2505.14669) | MXFP4 training | [2](./02_number_formats.md) |
| RaZeR | 2025 | [arXiv:2501.04052](https://arxiv.org/abs/2501.04052) | Remapping the redundant zero of FP4 | [2](./02_number_formats.md) |
| Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation | Wu et al. (NVIDIA), 2020 | [arXiv:2004.09602](https://arxiv.org/abs/2004.09602) | Restricted range, calibration choices, empirical INT8 accuracy | [3](./03_the_quantization_formula.md), [6](./06_calibration.md), [18](./18_cnn_ptq_practice.md), [42](./42_handson_cnn_ptq.md), [47](./47_debugging_playbook.md) |
| LiteRT (TFLite) 8-bit quantization specification | Google | [ai.google.dev](https://ai.google.dev/edge/litert/models/quantization_spec) | int8 weights restricted to [−127, 127], zero-point conventions | [3](./03_the_quantization_formula.md), [5](./05_graph_representation.md), [18](./18_cnn_ptq_practice.md) |
| Post-training 4-bit quantization of convolution networks for rapid-deployment (ACIQ) | Banner, Nahshan, Soudry, 2019 | [arXiv:1810.05723](https://arxiv.org/abs/1810.05723) | MSE as clipping plus rounding; optimal clip ratios for Laplace and Gaussian priors | [3](./03_the_quantization_formula.md), [6](./06_calibration.md), [BP](./big_picture.md) |
| Quantization Noise: Roundoff Error in Digital Computation, Signal Processing, Control, and Communications | Widrow & Kollár, 2008 | [Cambridge UP](https://doi.org/10.1017/CBO9780511754661) | The quantization theorem: when the uniform-noise model is exact | [3](./03_the_quantization_formula.md) |
| compressed-tensors | Neural Magic / Red Hat | [github.com/neuralmagic/compressed-tensors](https://github.com/neuralmagic/compressed-tensors) | Quantization strategies tensor/channel/group/block/tensor_group | [4](./04_granularity.md), [37](./37_other_formats.md) |
| GPTQ | Frantar et al., 2022 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | Group-wise quantization along the input dimension | [4](./04_granularity.md), [6](./06_calibration.md), [8](./08_method_taxonomy.md), [11](./11_reconstruction_ptq.md), [24](./24_gptq.md), [25](./25_awq.md), [34](./34_cross_pollination.md), [45](./45_handson_llm.md), [BP](./big_picture.md) |
| llama.cpp `ggml-common.h` (block structs) | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) | Q4_0 and Q4_K byte layouts | [4](./04_granularity.md), [35](./35_gguf_part1.md), [BP](./big_picture.md) |
| llama.cpp k-quants PR | Kawrakow, 2023 | [PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684) | Two-level superblock scheme | [4](./04_granularity.md), [36](./36_gguf_part2.md) |
| ONNX DequantizeLinear (opset 21) | ONNX | [onnx.ai](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) | `axis` and `block_size` attributes | [4](./04_granularity.md), [5](./05_graph_representation.md), [37](./37_other_formats.md) |
| TorchAO API reference | PyTorch | [docs.pytorch.org/ao](https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html) | `quantize_` configs with `group_size` | [4](./04_granularity.md), [9](./09_dynamic_vs_static.md) |
| NVIDIA TensorRT Developer Guide: Working with Quantized Types | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) | Explicit vs implicit quantization, Q/DQ fusion rules | [5](./05_graph_representation.md), [6](./06_calibration.md), [18](./18_cnn_ptq_practice.md), [39](./39_deployment_toolchains.md), [43](./43_handson_export_and_deploy.md) |
| ONNX Runtime quantization guide | Microsoft | [onnxruntime.ai](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | QDQ vs QOperator, `quantize_static` API | [5](./05_graph_representation.md), [9](./09_dynamic_vs_static.md), [18](./18_cnn_ptq_practice.md), [39](./39_deployment_toolchains.md), [43](./43_handson_export_and_deploy.md) |
| PyTorch quantization overview | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/docs/main/quantization.html) | Migration of PT2E to TorchAO | [5](./05_graph_representation.md) |
| TorchAO PT2E quantization | PyTorch | [docs.pytorch.org/ao](https://docs.pytorch.org/ao/stable/pt2e_quantization/index.html) | `prepare_pt2e` / `convert_pt2e` flow | [5](./05_graph_representation.md) |
| 8-bit Inference with TensorRT | Migacz (NVIDIA), GTC 2017 | [slides](https://on-demand.gputechconf.com/gtc/2017/presentation/s7310-8-bit-inference-with-tensorrt.pdf) | The entropy calibration algorithm | [6](./06_calibration.md), [42](./42_handson_cnn_ptq.md) |
| AIMET quantization schemes | Qualcomm | [quic.github.io/aimet-pages](https://quic.github.io/aimet-pages/index.html) | tf, tf_enhanced, percentile | [6](./06_calibration.md), [10](./10_data_free_quantization.md), [11](./11_reconstruction_ptq.md) |
| llm-compressor `oneshot` | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/projects/llm-compressor/en/stable/guides/entrypoints/oneshot/) | Calibration arguments | [6](./06_calibration.md) |
| Massive Activations in Large Language Models | Sun et al., 2024 | [arXiv:2402.17762](https://arxiv.org/abs/2402.17762) | Position-dependent massive activations | [6](./06_calibration.md), [9](./09_dynamic_vs_static.md), [15](./15_outliers.md), [22](./22_why_llms_differ.md) |
| On the Impact of Calibration Data in Post-training Quantization and Pruning | Williams & Aletras, 2024 | [arXiv:2311.09755](https://arxiv.org/abs/2311.09755) | Calibration source changes quantized LLM accuracy | [6](./06_calibration.md) |
| TensorRT Model Optimizer | NVIDIA | [nvidia.github.io/Model-Optimizer](https://nvidia.github.io/Model-Optimizer/) | `mtq.quantize` with a forward loop | [6](./06_calibration.md), [13](./13_quantization_aware_distillation.md), [14](./14_mixed_precision_search.md) |
| 8-bit Optimizers via Block-wise Quantization | Dettmers et al., 2021 | [arXiv:2110.02861](https://arxiv.org/abs/2110.02861) | 8-bit Adam states, block-wise dynamic quantization | [7](./07_what_to_quantize.md) |
| DeepSeek-V2 (multi-head latent attention) | DeepSeek-AI, 2024 | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) | Latent KV cache | [7](./07_what_to_quantize.md), [31](./31_kv_cache_quantization.md) |
| Full-Stack FP4 | 2026 | [arXiv:2607.04422](https://arxiv.org/abs/2607.04422) | Extending FP4 to optimizers and attention | [7](./07_what_to_quantize.md) |
| Llama 3.1 model configurations | Meta, 2024 | [huggingface.co/meta-llama](https://huggingface.co/meta-llama/Llama-3.1-8B) | Layers, KV heads, head dim, vocabulary | [7](./07_what_to_quantize.md), [BP](./big_picture.md) |
| llm-compressor | vLLM project | [github.com/vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | Ignore lists and schemes | [7](./07_what_to_quantize.md), [24](./24_gptq.md), [25](./25_awq.md), [26](./26_smoothquant.md), [40](./40_llm_serving_stacks.md), [45](./45_handson_llm.md) |
| Memory Efficient Optimizers with 4-bit States | Li et al., 2023 | [arXiv:2309.01507](https://arxiv.org/abs/2309.01507) | 4-bit optimizer states | [7](./07_what_to_quantize.md) |
| Optimizing Inference for Long Context and Large Batch Sizes with NVFP4 KV Cache | NVIDIA, 2025 | [developer.nvidia.com](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/) | NVFP4 KV cache | [7](./07_what_to_quantize.md) |
| The Llama 3 Herd of Models | Llama Team, Meta, 2024 | [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) | Architecture and GQA details | [7](./07_what_to_quantize.md), [22](./22_why_llms_differ.md) |

## Part II — Methods and Regimes

| Source | Authors / Org, Year | Link | Why it matters | Cited in |
|---|---|---|---|---|
| BRECQ | Li et al., 2021 | [arXiv:2102.05426](https://arxiv.org/abs/2102.05426) | Block-wise reconstruction and the Fisher argument | [8](./08_method_taxonomy.md), [11](./11_reconstruction_ptq.md), [18](./18_cnn_ptq_practice.md), [34](./34_cross_pollination.md), [BP](./big_picture.md) |
| Low-Bit Quantization Favors Undertrained LLMs | Ouyang et al., 2024 | [arXiv:2411.17691](https://arxiv.org/abs/2411.17691) | Quantization-induced degradation vs training tokens | [8](./08_method_taxonomy.md) |
| Scaling Laws for Precision | Kumar et al., 2024 | [arXiv:2411.04330](https://arxiv.org/abs/2411.04330) | Post-training quantization degrades more with more training data | [8](./08_method_taxonomy.md) |
| Up or Down? Adaptive Rounding for Post-Training Quantization (AdaRound) | Nagel et al., 2020 | [arXiv:2004.10568](https://arxiv.org/abs/2004.10568) | The Taylor-expansion argument to layer-wise reconstruction | [8](./08_method_taxonomy.md), [11](./11_reconstruction_ptq.md), [18](./18_cnn_ptq_practice.md), [34](./34_cross_pollination.md), [BP](./big_picture.md) |
| SmoothQuant | Xiao et al., 2022 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | Per-token dynamic vs per-tensor static; channel outliers | [9](./09_dynamic_vs_static.md), [15](./15_outliers.md), [25](./25_awq.md), [26](./26_smoothquant.md), [34](./34_cross_pollination.md), [45](./45_handson_llm.md), [BP](./big_picture.md) |
| vLLM FP8 quantization | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/en/latest/features/quantization/fp8.html) | Dynamic per-token FP8 serving | [9](./09_dynamic_vs_static.md) |
| ZeroQuant | Yao et al., 2022 | [arXiv:2206.01861](https://arxiv.org/abs/2206.01861) | Token-wise dynamic activation quantization for LLMs | [9](./09_dynamic_vs_static.md), [28](./28_w4a8_and_fullstack.md) |
| Data-Free Quantization Through Weight Equalization and Bias Correction | Nagel et al., 2019 | [arXiv:1906.04721](https://arxiv.org/abs/1906.04721) | CLE, bias absorption, analytical bias correction | [10](./10_data_free_quantization.md), [17](./17_cnn_quantization_anatomy.md), [18](./18_cnn_ptq_practice.md), [26](./26_smoothquant.md), [34](./34_cross_pollination.md), [42](./42_handson_cnn_ptq.md), [BP](./big_picture.md) |
| Half-Quadratic Quantization of Large Machine Learning Models | Badri & Shaji (Mobius Labs), 2023 | [mobiusml.github.io](https://mobiusml.github.io/hqq_blog/) | HQQ's zero-point optimization | [10](./10_data_free_quantization.md), [23](./23_weight_only_baselines.md) |
| Quantizing deep convolutional networks for efficient inference: A whitepaper | Krishnamoorthi, 2018 | [arXiv:1806.08342](https://arxiv.org/abs/1806.08342) | MobileNetV2 failure under per-layer INT8 | [10](./10_data_free_quantization.md), [12](./12_qat_foundations.md), [17](./17_cnn_quantization_anatomy.md), [18](./18_cnn_ptq_practice.md), [19](./19_cnn_qat_practice.md), [38](./38_pytorch_quantization.md), [42](./42_handson_cnn_ptq.md) |
| SQuant | Guo et al., 2022 | [arXiv:2202.07471](https://arxiv.org/abs/2202.07471) | Data-free rounding via diagonal Hessian structure | [10](./10_data_free_quantization.md) |
| transformers HQQ integration | Hugging Face | [huggingface.co/docs](https://huggingface.co/docs/transformers/en/quantization/hqq) | `HqqConfig` | [10](./10_data_free_quantization.md) |
| ZeroQ | Cai et al., 2020 | [arXiv:2001.00281](https://arxiv.org/abs/2001.00281) | Distilled data from BatchNorm statistics | [10](./10_data_free_quantization.md) |
| Improving Post Training Neural Quantization: Layer-wise Calibration and Integer Programming | Hubara et al., 2021 | [arXiv:2006.10518](https://arxiv.org/abs/2006.10518) | AdaQuant | [11](./11_reconstruction_ptq.md) |
| Optimal Brain Compression | Frantar & Alistarh, 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) | OBQ | [11](./11_reconstruction_ptq.md), [24](./24_gptq.md), [34](./34_cross_pollination.md), [BP](./big_picture.md) |
| QDrop: Randomly Dropping Quantization for Extremely Low-bit Post-Training Quantization | Wei et al., 2022 | [arXiv:2203.05740](https://arxiv.org/abs/2203.05740) | Random activation-quantization dropping | [11](./11_reconstruction_ptq.md) |
| Second Order Derivatives for Network Pruning: Optimal Brain Surgeon | Hassibi & Stork, 1993 | [NeurIPS 1992](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html) | The OBS update and cost | [11](./11_reconstruction_ptq.md), [24](./24_gptq.md), [34](./34_cross_pollination.md) |
| Differentiable Soft Quantization | Gong et al., 2019 | [arXiv:1908.05033](https://arxiv.org/abs/1908.05033) | Soft staircase quantizer | [12](./12_qat_foundations.md) |
| Estimating or Propagating Gradients Through Stochastic Neurons | Bengio, Léonard, Courville, 2013 | [arXiv:1308.3432](https://arxiv.org/abs/1308.3432) | The straight-through estimator | [12](./12_qat_foundations.md), [44](./44_handson_qat.md) |
| Learned Step Size Quantization | Esser et al., 2020 | [arXiv:1902.08153](https://arxiv.org/abs/1902.08153) | LSQ gradient and gradient scale | [12](./12_qat_foundations.md), [19](./19_cnn_qat_practice.md), [44](./44_handson_qat.md) |
| LSQ+ | Bhalgat et al., 2020 | [arXiv:2004.09576](https://arxiv.org/abs/2004.09576) | Learned offsets, MSE initialization | [12](./12_qat_foundations.md), [44](./44_handson_qat.md) |
| Overcoming Oscillations in Quantization-Aware Training | Nagel et al., 2022 | [arXiv:2203.11086](https://arxiv.org/abs/2203.11086) | Oscillation analysis, dampening and freezing | [12](./12_qat_foundations.md), [19](./19_cnn_qat_practice.md) |
| PACT | Choi et al., 2018 | [arXiv:1805.06085](https://arxiv.org/abs/1805.06085) | Learned activation clipping | [12](./12_qat_foundations.md) |
| TorchAO QAT | PyTorch | [docs.pytorch.org/ao](https://docs.pytorch.org/ao/stable/) | QAT prepare/convert APIs | [12](./12_qat_foundations.md) |
| Trained Quantization Thresholds | Jain et al., 2020 | [arXiv:1903.08066](https://arxiv.org/abs/1903.08066) | Power-of-two thresholds trained in log space | [12](./12_qat_foundations.md) |
| Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets | Yin et al., 2019 | [arXiv:1903.05662](https://arxiv.org/abs/1903.05662) | Why the biased STE gradient still descends | [12](./12_qat_foundations.md) |
| Apprentice: Using Knowledge Distillation Techniques to Improve Low-Precision Network Accuracy | Mishra & Marr, 2017 | [arXiv:1711.05852](https://arxiv.org/abs/1711.05852) | Early distillation for low-precision students | [13](./13_quantization_aware_distillation.md) |
| Developing Nemotron 3.5 Lightning NVFP4 with QAD | NVIDIA, 2026 | [developer.nvidia.com](https://developer.nvidia.com/blog/developing-nemotron-3-5-lightning-nvfp4-with-qad-using-nvidia-model-optimizer/) | Recovery figures at identical memory | [13](./13_quantization_aware_distillation.md) |
| Distilling the Knowledge in a Neural Network | Hinton, Vinyals, Dean, 2015 | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) | Temperature, dark knowledge, the $T^2$ factor | [13](./13_quantization_aware_distillation.md) |
| LLM-QAT: Data-Free Quantization Aware Training for Large Language Models | Liu et al., 2023 | [arXiv:2305.17888](https://arxiv.org/abs/2305.17888) | Self-generated distillation data | [13](./13_quantization_aware_distillation.md) |
| Model compression via distillation and quantization | Polino, Pascanu, Alistarh, 2018 | [arXiv:1802.05668](https://arxiv.org/abs/1802.05668) | Quantized distillation | [13](./13_quantization_aware_distillation.md) |
| A stochastic estimator of the trace of the influence matrix | Hutchinson, 1990 | [doi:10.1080/03610919008812866](https://doi.org/10.1080/03610919008812866) | Trace estimation from matrix-vector products | [14](./14_mixed_precision_search.md) |
| ExLlamaV2 / V3 | turboderp | [github.com/turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | Per-layer bit allocation to a target average | [14](./14_mixed_precision_search.md), [16](./16_nonuniform_and_codebook.md), [37](./37_other_formats.md), [40](./40_llm_serving_stacks.md) |
| HAQ: Hardware-Aware Automated Quantization | Wang et al., 2019 | [arXiv:1811.08886](https://arxiv.org/abs/1811.08886) | RL search with hardware feedback | [14](./14_mixed_precision_search.md) |
| HAWQ-V2: Hessian Aware trace-Weighted Quantization | Dong et al., 2020 | [arXiv:1911.03852](https://arxiv.org/abs/1911.03852) | Trace-based sensitivity, Hutchinson, Pareto frontier | [14](./14_mixed_precision_search.md) |
| HAWQ-V3: Dyadic Neural Network Quantization | Yao et al., 2021 | [arXiv:2011.10680](https://arxiv.org/abs/2011.10680) | ILP bit allocation with hardware constraints | [14](./14_mixed_precision_search.md) |
| HAWQ: Hessian AWare Quantization | Dong et al., 2019 | [arXiv:1905.03696](https://arxiv.org/abs/1905.03696) | Top-eigenvalue sensitivity | [14](./14_mixed_precision_search.md), [34](./34_cross_pollination.md) |
| llama.cpp `src/llama-quant.cpp` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp) | GGUF type-mix rules | [14](./14_mixed_precision_search.md), [36](./36_gguf_part2.md) |
| MatGPTQ: Post-Training Matryoshka Quantization | 2026 | [arXiv:2602.03537](https://arxiv.org/abs/2602.03537) | One-shot nested PTQ | [14](./14_mixed_precision_search.md) |
| Matryoshka Quantization | Nair et al., 2025 | [arXiv:2502.06786](https://arxiv.org/abs/2502.06786) | Nested precisions in one checkpoint | [14](./14_mixed_precision_search.md) |
| Efficient Streaming Language Models with Attention Sinks | Xiao et al., 2023 | [arXiv:2309.17453](https://arxiv.org/abs/2309.17453) | Attention sinks | [15](./15_outliers.md), [31](./31_kv_cache_quantization.md) |
| LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale | Dettmers et al., 2022 | [arXiv:2208.07339](https://arxiv.org/abs/2208.07339) | Emergent outlier features; mixed-precision decomposition | [15](./15_outliers.md), [22](./22_why_llms_differ.md), [23](./23_weight_only_baselines.md), [26](./26_smoothquant.md), [BP](./big_picture.md) |
| Outlier-Safe Pre-Training for Robust 4-Bit Quantization of Large Language Models | Park et al., ACL 2025 | [arXiv:2506.19697](https://arxiv.org/abs/2506.19697) | Muon + single-scale RMSNorm + embedding projection; kurtosis and 4-bit results | [15](./15_outliers.md) |
| Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing | Bondarenko et al., 2023 | [arXiv:2306.12929](https://arxiv.org/abs/2306.12929) | Mechanism of outliers; clipped softmax, gated attention | [15](./15_outliers.md) |
| QuaRot | Ashkboos et al., 2024 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) | Rotations remove outliers end to end | [15](./15_outliers.md), [27](./27_rotation_methods.md), [31](./31_kv_cache_quantization.md), [34](./34_cross_pollination.md), [BP](./big_picture.md) |
| The Super Weight in Large Language Models | Yu et al., 2024 | [arXiv:2411.07191](https://arxiv.org/abs/2411.07191) | Single weights whose removal collapses a model | [15](./15_outliers.md) |
| Extreme Compression of Large Language Models via Additive Quantization (AQLM) | Egiazarian et al., 2024 | [arXiv:2401.06118](https://arxiv.org/abs/2401.06118) | Additive multi-codebook quantization | [16](./16_nonuniform_and_codebook.md), [30](./30_extreme_low_bit.md), [BP](./big_picture.md) |
| Least squares quantization in PCM | Lloyd, 1982 (1957 report) | [doi:10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489) | The Lloyd algorithm and optimality conditions | [16](./16_nonuniform_and_codebook.md) |
| llama.cpp i-quants and imatrix | Kawrakow, 2024 | [PR #4861](https://github.com/ggml-org/llama.cpp/pull/4861) | GGUF lattice-inspired grids | [16](./16_nonuniform_and_codebook.md) |
| Quantization (survey) | Gray & Neuhoff, 1998 | [doi:10.1109/18.720541](https://doi.org/10.1109/18.720541) | Panter–Dite, space-filling and shape gains | [16](./16_nonuniform_and_codebook.md) |
| Quantizing for minimum distortion | Max, 1960 | [doi:10.1109/TIT.1960.1057548](https://doi.org/10.1109/TIT.1960.1057548) | Lloyd–Max tables for the Gaussian | [16](./16_nonuniform_and_codebook.md) |
| QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks | Tseng et al., 2024 | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) | E8P lattice codebook, incoherence | [16](./16_nonuniform_and_codebook.md), [27](./27_rotation_methods.md), [30](./30_extreme_low_bit.md), [36](./36_gguf_part2.md), [BP](./big_picture.md) |
| SqueezeLLM: Dense-and-Sparse Quantization | Kim et al., 2023 | [arXiv:2306.07629](https://arxiv.org/abs/2306.07629) | Sensitivity-weighted k-means, dense-and-sparse split | [16](./16_nonuniform_and_codebook.md) |

## Part III — CNN and Vision Quantization

| Source | Authors / Org, Year | Link | Why it matters | Cited in |
|---|---|---|---|---|
| EfficientNet | Tan & Le, 2019 | [arXiv:1905.11946](https://arxiv.org/abs/1905.11946) | Swish, SE, depthwise | [17](./17_cnn_quantization_anatomy.md) |
| EfficientNet-Lite | Google / TensorFlow, 2020 | [blog.tensorflow.org](https://blog.tensorflow.org/2020/03/higher-accuracy-on-vision-models-with-efficientnet-lite.html) | Architecture changes for quantization | [17](./17_cnn_quantization_anatomy.md) |
| MobileNetV2: Inverted Residuals and Linear Bottlenecks | Sandler et al., 2018 | [arXiv:1801.04381](https://arxiv.org/abs/1801.04381) | Depthwise convs, linear bottlenecks, ReLU6 | [17](./17_cnn_quantization_anatomy.md), [42](./42_handson_cnn_ptq.md), [BP](./big_picture.md) |
| Searching for MobileNetV3 | Howard et al., 2019 | [arXiv:1905.02244](https://arxiv.org/abs/1905.02244) | Hardswish, SE blocks | [17](./17_cnn_quantization_anatomy.md), [19](./19_cnn_qat_practice.md) |
| AI Model Efficiency Toolkit (AIMET) | Qualcomm | [github.com/quic/aimet](https://github.com/quic/aimet) | CLE, bias correction, AdaRound and AutoQuant for QNN targets | [18](./18_cnn_ptq_practice.md), [39](./39_deployment_toolchains.md), [47](./47_debugging_playbook.md) |
| NVIDIA Model Optimizer | NVIDIA | [github.com/NVIDIA/TensorRT-Model-Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) | `mtq.quantize` and INT8 configs | [18](./18_cnn_ptq_practice.md), [21](./21_vision_transformers.md), [28](./28_w4a8_and_fullstack.md), [39](./39_deployment_toolchains.md) |
| Vela compiler | Arm | [review.mlplatform.org/ml/ethos-u/ethos-u-vela](https://review.mlplatform.org/plugins/gitiles/ml/ethos-u/ethos-u-vela) | Ethos-U compilation and CPU fallback | [18](./18_cnn_ptq_practice.md) |
| PyTorch 2 Export Quantization-Aware Training | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/tutorials/prototype/pt2e_quant_qat.html) | `prepare_qat_pt2e`, BN and observer freezing | [19](./19_cnn_qat_practice.md) |
| torchvision quantized MobileNetV3-Large | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.quantization.mobilenet_v3_large.html) | QAT-produced INT8 weights: 73.004% vs 74.042% float top-1 | [19](./19_cnn_qat_practice.md) |
| Boundary IoU: Improving Object-Centric Image Segmentation Evaluation | Cheng et al., 2021 | [arXiv:2103.16562](https://arxiv.org/abs/2103.16562) | Boundary-sensitive segmentation metrics | [20](./20_detection_and_dense_prediction.md) |
| DETRs Beat YOLOs on Real-time Object Detection (RT-DETR) | Zhao et al., 2023 | [arXiv:2304.08069](https://arxiv.org/abs/2304.08069) | Real-time DETR | [20](./20_detection_and_dense_prediction.md) |
| EfficientNMS plugin | NVIDIA | [github.com/NVIDIA/TensorRT](https://github.com/NVIDIA/TensorRT/tree/main/plugin/efficientNMSPlugin) | NMS as a float plugin in TensorRT | [20](./20_detection_and_dense_prediction.md) |
| End-to-End Object Detection with Transformers (DETR) | Carion et al., 2020 | [arXiv:2005.12872](https://arxiv.org/abs/2005.12872) | NMS-free transformer detection | [20](./20_detection_and_dense_prediction.md) |
| Feature Pyramid Networks for Object Detection | Lin et al., 2017 | [arXiv:1612.03144](https://arxiv.org/abs/1612.03144) | The multi-scale neck and its concatenations | [20](./20_detection_and_dense_prediction.md) |
| Generalized Focal Loss | Li et al., 2020 | [arXiv:2006.04388](https://arxiv.org/abs/2006.04388) | Distribution focal loss box heads (used by YOLOv8+) | [20](./20_detection_and_dense_prediction.md) |
| Microsoft COCO: Common Objects in Context | Lin et al., 2014 | [arXiv:1405.0312](https://arxiv.org/abs/1405.0312) | AP at IoU 0.50:0.95, size breakdowns | [20](./20_detection_and_dense_prediction.md) |
| SSD: Single Shot MultiBox Detector | Liu et al., 2016 | [arXiv:1512.02325](https://arxiv.org/abs/1512.02325) | Anchor-relative box encoding | [20](./20_detection_and_dense_prediction.md) |
| Ultralytics export modes | Ultralytics | [docs.ultralytics.com](https://docs.ultralytics.com/modes/export/) | INT8 export with calibration data | [20](./20_detection_and_dense_prediction.md) |
| An Image is Worth 16x16 Words (ViT) | Dosovitskiy et al., 2020 | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) | The architecture | [21](./21_vision_transformers.md) |
| FQ-ViT: Post-Training Quantization for Fully Quantized Vision Transformer | Lin et al., 2021 | [arXiv:2111.13824](https://arxiv.org/abs/2111.13824) | Power-of-two factors; Log-Int-Softmax | [21](./21_vision_transformers.md) |
| Post-Training Quantization for Vision Transformer | Liu et al., 2021 | [arXiv:2106.14156](https://arxiv.org/abs/2106.14156) | Early ViT PTQ with ranking-aware objectives | [21](./21_vision_transformers.md) |
| PTQ4ViT: Post-Training Quantization Framework for Vision Transformers with Twin Uniform Quantization | Yuan et al., 2021 | [arXiv:2111.12293](https://arxiv.org/abs/2111.12293) | Twin uniform quantization; Hessian-guided scale search | [21](./21_vision_transformers.md) |
| RepQ-ViT: Scale Reparameterization for Post-Training Quantization of Vision Transformers | Li et al., 2022 | [arXiv:2212.08254](https://arxiv.org/abs/2212.08254) | Per-channel to per-tensor reparameterization of post-LN activations | [21](./21_vision_transformers.md) |
| Training data-efficient image transformers (DeiT) | Touvron et al., 2020 | [arXiv:2012.12877](https://arxiv.org/abs/2012.12877) | The models most ViT quantization papers evaluate | [21](./21_vision_transformers.md) |

## Part IV — LLM Quantization

| Source | Authors / Org, Year | Link | Why it matters | Cited in |
|---|---|---|---|---|
| DistServe: Disaggregating Prefill and Decoding | Zhong et al., 2024 | [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) | Separate pools for prefill and decode | [22](./22_why_llms_differ.md) |
| Efficient Memory Management for Large Language Model Serving with PagedAttention | Kwon et al., 2023 | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | KV-cache capacity as the serving bottleneck | [22](./22_why_llms_differ.md), [31](./31_kv_cache_quantization.md), [40](./40_llm_serving_stacks.md), [48](./48_evaluating_quantized_models.md) |
| Efficiently Scaling Transformer Inference | Pope et al., 2022 | [arXiv:2211.05102](https://arxiv.org/abs/2211.05102) | Prefill vs decode cost analysis | [22](./22_why_llms_differ.md) |
| NVIDIA H100 Tensor Core GPU datasheet | NVIDIA | [nvidia.com](https://www.nvidia.com/en-us/data-center/h100/) | Bandwidth and dense peak throughput | [22](./22_why_llms_differ.md), [BP](./big_picture.md) |
| Roofline: An Insightful Visual Performance Model for Multicore Architectures | Williams, Waterman, Patterson, 2009 | [doi:10.1145/1498765.1498785](https://dl.acm.org/doi/10.1145/1498765.1498785) | The roofline model | [22](./22_why_llms_differ.md) |
| bitsandbytes | bitsandbytes maintainers | [github.com/bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | `Linear8bitLt`, `Linear4bit`, NF4 table | [23](./23_weight_only_baselines.md) |
| optimum-quanto | Hugging Face | [github.com/huggingface/optimum-quanto](https://github.com/huggingface/optimum-quanto) | Device-agnostic weight quantization | [23](./23_weight_only_baselines.md) |
| The case for 4-bit precision: k-bit Inference Scaling Laws | Dettmers & Zettlemoyer, 2022 | [arXiv:2212.09720](https://arxiv.org/abs/2212.09720) | Block size and data type trade-offs for zero-shot quantization | [23](./23_weight_only_baselines.md) |
| TorchAO | PyTorch | [github.com/pytorch/ao](https://github.com/pytorch/ao) | `Int4WeightOnlyConfig`, tinygemm layout | [23](./23_weight_only_baselines.md), [38](./38_pytorch_quantization.md) |
| ExLlamaV2 | turboderp | [github.com/turboderp/exllamav2](https://github.com/turboderp/exllamav2) | Act-order with reordering kernels | [24](./24_gptq.md) |
| GPTQModel | ModelCloud | [github.com/ModelCloud/GPTQModel](https://github.com/ModelCloud/GPTQModel) | `QuantizeConfig`, act-order, static groups | [24](./24_gptq.md), [37](./37_other_formats.md) |
| Optimal Brain Damage | LeCun, Denker, Solla, 1989 | [NeurIPS 1989](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html) | Second-order saliency with a diagonal Hessian | [24](./24_gptq.md), [34](./34_cross_pollination.md) |
| SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot | Frantar & Alistarh, 2023 | [arXiv:2301.00774](https://arxiv.org/abs/2301.00774) | The same machinery applied to pruning | [24](./24_gptq.md) |
| AutoAWQ | casper-hansen | [github.com/casper-hansen/AutoAWQ](https://github.com/casper-hansen/AutoAWQ) | GEMM/GEMV kernels, `quant_config` | [25](./25_awq.md), [37](./37_other_formats.md) |
| AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration | Lin et al., 2023 | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) | The salient-channel observation, scaling, search, kernels | [25](./25_awq.md), [34](./34_cross_pollination.md), [45](./45_handson_llm.md), [BP](./big_picture.md) |
| OmniQuant | Shao et al., 2023 | [arXiv:2308.13137](https://arxiv.org/abs/2308.13137) | Learnable equivalent transformation | [26](./26_smoothquant.md), [28](./28_w4a8_and_fullstack.md) |
| DuQuant: Distributing Outliers via Dual Transformation | Lin et al., 2024 | [arXiv:2406.01721](https://arxiv.org/abs/2406.01721) | Block rotations with zigzag permutation | [27](./27_rotation_methods.md) |
| Efficient Riemannian Optimization on the Stiefel Manifold via the Cayley Transform | Li, Fuxin, Todorovic, 2020 | [arXiv:2002.01113](https://arxiv.org/abs/2002.01113) | Cayley SGD | [27](./27_rotation_methods.md) |
| FlatQuant: Flatness Matters for LLM Quantization | Sun et al., 2024 | [arXiv:2410.09426](https://arxiv.org/abs/2410.09426) | Learned Kronecker-structured affine transforms | [27](./27_rotation_methods.md) |
| QuIP: 2-Bit Quantization of Large Language Models With Guarantees | Chee et al., 2023 | [arXiv:2307.13304](https://arxiv.org/abs/2307.13304) | Incoherence processing with random orthogonal transforms | [27](./27_rotation_methods.md), [BP](./big_picture.md) |
| SliceGPT: Compress Large Language Models by Deleting Rows and Columns | Ashkboos et al., 2024 | [arXiv:2401.15024](https://arxiv.org/abs/2401.15024) | Computational invariance; RMSNorm commuting with rotations | [27](./27_rotation_methods.md) |
| SpinQuant: LLM Quantization with Learned Rotations | Liu et al., 2024 | [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) | Variance across random rotations; learned R1/R2 with Cayley SGD | [27](./27_rotation_methods.md) |
| Atom: Low-bit Quantization for Efficient and Accurate LLM Serving | Zhao et al., 2023 | [arXiv:2310.19102](https://arxiv.org/abs/2310.19102) | Mixed-precision channel reordering for W4A4 | [28](./28_w4a8_and_fullstack.md) |
| QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving | Lin et al., 2024 | [arXiv:2405.04532](https://arxiv.org/abs/2405.04532) | Progressive group quantization, protective range, SmoothAttention, throughput | [28](./28_w4a8_and_fullstack.md), [31](./31_kv_cache_quantization.md), [41](./41_quantized_kernels.md) |
| ZeroQuant-FP: A Leap Forward in LLMs Post-Training W4A8 Quantization Using Floating-Point Formats | Wu et al., 2023 | [arXiv:2307.09782](https://arxiv.org/abs/2307.09782) | FP4 weights, FP8 activations, power-of-two scale constraints | [28](./28_w4a8_and_fullstack.md) |
| ZeroQuant-V2: Exploring Post-training Quantization in LLMs from Comprehensive Study to Low Rank Compensation | Yao et al., 2023 | [arXiv:2303.08302](https://arxiv.org/abs/2303.08302) | LoRC | [28](./28_w4a8_and_fullstack.md) |
| gpt-oss model card | OpenAI, 2025 | [openai.com](https://openai.com/index/gpt-oss-model-card/) | MXFP4 MoE weights in a released model | [29](./29_fp8_and_fp4.md) |
| Transformer Engine | NVIDIA | [github.com/NVIDIA/TransformerEngine](https://github.com/NVIDIA/TransformerEngine) | Delayed scaling, HYBRID format, block-scaling recipes | [29](./29_fp8_and_fp4.md) |
| BitNet b1.58 2B4T Technical Report | Microsoft, 2025 | [arXiv:2504.12285](https://arxiv.org/abs/2504.12285) | A 2B ternary model trained on 4T tokens | [30](./30_extreme_low_bit.md) |
| BitNet: Scaling 1-bit Transformers for Large Language Models | Wang et al., 2023 | [arXiv:2310.11453](https://arxiv.org/abs/2310.11453) | BitLinear, 1-bit training from scratch | [30](./30_extreme_low_bit.md) |
| llama.cpp | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | TQ1_0, TQ2_0 and IQ types | [30](./30_extreme_low_bit.md), [35](./35_gguf_part1.md), [40](./40_llm_serving_stacks.md), [46](./46_handson_gguf.md) |
| OneBit: Towards Extremely Low-bit Large Language Models | Xu et al., 2024 | [arXiv:2402.11295](https://arxiv.org/abs/2402.11295) | Sign matrix with value vectors, SVID, distillation | [30](./30_extreme_low_bit.md) |
| PB-LLM: Partially Binarized Large Language Models | Shang et al., 2023 | [arXiv:2310.00034](https://arxiv.org/abs/2310.00034) | Salient weights kept, the rest binarized | [30](./30_extreme_low_bit.md) |
| The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | Ma et al., 2024 | [arXiv:2402.17764](https://arxiv.org/abs/2402.17764) | Ternary weights, absmean quantization, scaling claims | [30](./30_extreme_low_bit.md), [BP](./big_picture.md) |
| KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | Liu et al., 2024 | [arXiv:2402.02750](https://arxiv.org/abs/2402.02750) | Per-channel K, per-token V, residual window, throughput | [31](./31_kv_cache_quantization.md) |
| KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization | Hooper et al., 2024 | [arXiv:2401.18079](https://arxiv.org/abs/2401.18079) | Pre-RoPE keys, non-uniform types, dense-and-sparse, sinks | [31](./31_kv_cache_quantization.md) |
| vLLM quantized KV cache | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html) | FP8 KV cache usage and scales | [31](./31_kv_cache_quantization.md) |
| BitDelta: Your Fine-Tune May Only Be Worth One Bit | Liu et al., 2024 | [arXiv:2402.10193](https://arxiv.org/abs/2402.10193) | 1-bit fine-tuning deltas for multi-tenant serving | [32](./32_quantized_finetuning.md) |
| EfficientQAT: Efficient Quantization-Aware Training for Large Language Models | Chen et al., 2024 | [arXiv:2407.11062](https://arxiv.org/abs/2407.11062) | Block-AP and E2E-QP | [32](./32_quantized_finetuning.md), [44](./44_handson_qat.md) |
| LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models | Li et al., 2023 | [arXiv:2310.08659](https://arxiv.org/abs/2310.08659) | Alternating quantization and SVD initialization | [32](./32_quantized_finetuning.md) |
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al., 2021 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | The adapter | [32](./32_quantized_finetuning.md) |
| PEFT | Hugging Face | [github.com/huggingface/peft](https://github.com/huggingface/peft) | `LoraConfig`, `prepare_model_for_kbit_training`, LoftQ init | [32](./32_quantized_finetuning.md) |
| QA-LoRA: Quantization-Aware Low-Rank Adaptation of Large Language Models | Xu et al., 2023 | [arXiv:2309.14717](https://arxiv.org/abs/2309.14717) | Group-pooled adapters, exact merge into zero-points | [32](./32_quantized_finetuning.md) |
| Mamba: Linear-Time Sequence Modeling with Selective State Spaces | Gu & Dao, 2023 | [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) | The selective scan | [33](./33_moe_ssm_multimodal.md) |
| Mixtral of Experts | Jiang et al., 2024 | [arXiv:2401.04088](https://arxiv.org/abs/2401.04088) | Top-2-of-8 MoE | [33](./33_moe_ssm_multimodal.md) |
| MTEB: Massive Text Embedding Benchmark | Muennighoff et al., 2022 | [arXiv:2210.07316](https://arxiv.org/abs/2210.07316) | Retrieval metrics for embedding models | [33](./33_moe_ssm_multimodal.md) |
| QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models | Frantar & Alistarh, 2023 | [arXiv:2310.16795](https://arxiv.org/abs/2310.16795) | Sub-1-bit MoE compression | [33](./33_moe_ssm_multimodal.md) |
| Quamba: A Post-Training Quantization Recipe for Selective State Space Models | Chung et al., 2024 | [arXiv:2410.13229](https://arxiv.org/abs/2410.13229) | W8A8 for Mamba: input clipping, output Hadamard | [33](./33_moe_ssm_multimodal.md) |
| Visual Instruction Tuning (LLaVA) | Liu et al., 2023 | [arXiv:2304.08485](https://arxiv.org/abs/2304.08485) | The vision tower + projector + LLM structure | [33](./33_moe_ssm_multimodal.md) |

## Part V — Formats and Serialization

| Source | Authors / Org, Year | Link | Why it matters | Cited in |
|---|---|---|---|---|
| `ggml-quants.c` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) | Reference quantize and dequantize routines | [35](./35_gguf_part1.md) |
| `ggml.h` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) | The ggml type enum | [35](./35_gguf_part1.md) |
| GGUF specification | ggml-org | [github.com/ggml-org/ggml/blob/master/docs/gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | Header, value types, alignment, naming conventions | [35](./35_gguf_part1.md), [46](./46_handson_gguf.md), [BP](./big_picture.md) |
| gguf-py | ggml-org | [pypi.org/project/gguf](https://pypi.org/project/gguf/) | `GGUFReader`, NumPy quantize/dequantize used for cross-checking | [35](./35_gguf_part1.md), [36](./36_gguf_part2.md) |
| `ggml-common.h`, `ggml-quants.c` | ggml-org | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src) | Structs, quantization search, imatrix weighting | [36](./36_gguf_part2.md) |
| `llama-imatrix` | ggml-org | [github.com/ggml-org/llama.cpp/tree/master/tools/imatrix](https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix) | Importance-matrix collection | [36](./36_gguf_part2.md), [46](./46_handson_gguf.md) |
| Meta-Llama-3.1-8B-Instruct-GGUF | bartowski | [huggingface.co](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) | Published file sizes used to verify the mix rules | [36](./36_gguf_part2.md) |
| coremltools optimization | Apple | [apple.github.io/coremltools](https://apple.github.io/coremltools/docs-guides/source/opt-overview.html) | Linear quantization, palettization | [37](./37_other_formats.md) |
| LiteRT (TFLite) schema | Google | [github.com/google-ai-edge/LiteRT](https://github.com/google-ai-edge/LiteRT) | QuantizationParameters, quantized_dimension | [37](./37_other_formats.md) |
| MLX | Apple | [ml-explore.github.io/mlx](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html) | Affine group quantization | [37](./37_other_formats.md) |
| ONNX Runtime contrib ops: MatMulNBits | Microsoft | [github.com/microsoft/onnxruntime](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md) | 4-bit weight-only operator | [37](./37_other_formats.md) |
| safetensors | Hugging Face | [github.com/huggingface/safetensors](https://github.com/huggingface/safetensors) | File layout | [37](./37_other_formats.md) |

## Part VI — Frameworks and Kernels

| Source | Authors / Org, Year | Link | Why it matters | Cited in |
|---|---|---|---|---|
| ExecuTorch | PyTorch | [github.com/pytorch/executorch](https://github.com/pytorch/executorch) | Edge lowering of PT2E graphs | [38](./38_pytorch_quantization.md) |
| How to write a Quantizer for PyTorch 2 Export Quantization | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/tutorials/prototype/pt2e_quantizer.html) | Quantizer annotations, shared qparams | [38](./38_pytorch_quantization.md) |
| PyTorch 2 Export Post Training Quantization | PyTorch | [docs.pytorch.org](https://docs.pytorch.org/tutorials/prototype/pt2e_quant_ptq.html) | PT2E flow | [38](./38_pytorch_quantization.md) |
| torch.ao.quantization observers | PyTorch | [github.com/pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/observer.py) | `_calculate_qparams`, observer types | [38](./38_pytorch_quantization.md) |
| AI Edge Torch | Google | [github.com/google-ai-edge/ai-edge-torch](https://github.com/google-ai-edge/ai-edge-torch) | PyTorch to LiteRT with PT2E quantization | [39](./39_deployment_toolchains.md) |
| Brevitas | AMD | [github.com/Xilinx/brevitas](https://github.com/Xilinx/brevitas) | Composable quantizers, QONNX/QCDQ export | [39](./39_deployment_toolchains.md) |
| CMSIS-NN | Arm | [github.com/ARM-software/CMSIS-NN](https://github.com/ARM-software/CMSIS-NN) | int8/int16 Cortex-M kernels | [39](./39_deployment_toolchains.md) |
| Core ML Tools optimization guide | Apple | [apple.github.io/coremltools](https://apple.github.io/coremltools/docs-guides/source/opt-quantization-overview.html) | Weight compression, W8A8, int8-int8 path on A17 Pro / M4 | [39](./39_deployment_toolchains.md) |
| DRP-AI TVM | Renesas | [renesas-rz.github.io/rzv_drp-ai_tvm](https://renesas-rz.github.io/rzv_drp-ai_tvm) | FP16 vs INT8 by device, partitioning | [39](./39_deployment_toolchains.md) |
| DRP-AI3 white paper | Renesas | [renesas.com](https://www.renesas.com/en/document/whp/next-generation-highly-power-efficient-ai-accelerator-drp-ai3-10x-faster-embedded-processing) | The move from FP16 to INT8 | [39](./39_deployment_toolchains.md) |
| FINN | AMD | [github.com/Xilinx/finn](https://github.com/Xilinx/finn) | Dataflow FPGA compilation, streamlining | [39](./39_deployment_toolchains.md) |
| Hailo quantization scheme | Hailo | [hailo.ai](https://hailo.ai/developer-zone/training-and-support/hailo-quantization-scheme-2/) | Precision modes, model scripts | [39](./39_deployment_toolchains.md) |
| Intel Neural Compressor | Intel | [github.com/intel/neural-compressor](https://github.com/intel/neural-compressor) | APIs, accuracy-driven tuning, weight-only algorithms | [39](./39_deployment_toolchains.md) |
| LiteRT 8-bit quantization specification | Google | [ai.google.dev / developers.google.com](https://developers.google.com/edge/litert/performance/quantization_spec) | int8 scheme, per-op constraints, fixed output scales | [39](./39_deployment_toolchains.md), [43](./43_handson_export_and_deploy.md) |
| NNCF | Intel / OpenVINO | [github.com/openvinotoolkit/nncf](https://github.com/openvinotoolkit/nncf) | Presets, `quantize`, accuracy control, weight compression | [39](./39_deployment_toolchains.md), [47](./47_debugging_playbook.md) |
| Qualcomm AI Runtime: quantization | Qualcomm | [docs.qualcomm.com](https://docs.qualcomm.com/bundle/publicresource/80-63442-10/topics/quantization.md) | HTP fixed-point scheme, bit-widths, overrides | [39](./39_deployment_toolchains.md) |
| Saturation (overflow) issue workaround | Intel / OpenVINO | [docs.openvino.ai](https://docs.openvino.ai/2023.3/pot_saturation_issue.html) | 7-bit weights on pre-VNNI CPUs | [39](./39_deployment_toolchains.md) |
| Vela compiler | Arm | [gitlab.arm.com — ethos-u-vela](https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-vela) | Ethos-U compilation, supported ops, CPU fallback | [39](./39_deployment_toolchains.md) |
| DeepGEMM | DeepSeek | [github.com/deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | Fine-grained-scaled FP8 GEMMs | [40](./40_llm_serving_stacks.md), [41](./41_quantized_kernels.md) |
| Marlin: Mixed-Precision Auto-Regressive Parallel Inference on LLMs | Frantar et al., 2024 | [arXiv:2408.11743](https://arxiv.org/abs/2408.11743) | The W4A16 kernel behind most GPU engines | [40](./40_llm_serving_stacks.md), [41](./41_quantized_kernels.md) |
| MLC-LLM | MLC team | [github.com/mlc-ai/mlc-llm](https://github.com/mlc-ai/mlc-llm) | Quantization modes, TVM compilation targets | [40](./40_llm_serving_stacks.md) |
| SGLang | Zheng et al., 2024 | [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | Serving runtime; quantization options in its docs | [40](./40_llm_serving_stacks.md) |
| TensorRT-LLM | NVIDIA | [github.com/NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | Supported quantization modes and KV caches | [40](./40_llm_serving_stacks.md) |
| Text Generation Inference | Hugging Face | [github.com/huggingface/text-generation-inference](https://github.com/huggingface/text-generation-inference) | Maintenance-mode notice, supported formats | [40](./40_llm_serving_stacks.md) |
| vLLM quantization documentation | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/en/latest/features/quantization/) | Supported formats, hardware matrix, FP8 KV cache | [40](./40_llm_serving_stacks.md) |
| CUTLASS | NVIDIA | [github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | Mixed-input GEMMs, block-scaled GEMMs, epilogues | [41](./41_quantized_kernels.md) |
| FLUTE: Flexible Lookup Table Engine for LUT-quantized LLMs | Guo et al., 2024 | [arXiv:2407.10960](https://arxiv.org/abs/2407.10960) | LUT-based mixed-input GEMMs on GPUs | [41](./41_quantized_kernels.md) |
| Introducing Machete, a mixed-input GEMM kernel optimized for NVIDIA Hopper GPUs | Neural Magic, 2024 | [neuralmagic.com](https://neuralmagic.com/blog/introducing-machete-a-mixed-input-gemm-kernel-optimized-for-nvidia-hopper-gpus/) | Hopper mixed-input GEMM on CUTLASS 3 | [41](./41_quantized_kernels.md), [BP](./big_picture.md) |
| PTX ISA (mma, wgmma, tcgen05) | NVIDIA | [docs.nvidia.com](https://docs.nvidia.com/cuda/parallel-thread-execution/) | Supported input types per tensor-core generation, block-scaled MMA | [41](./41_quantized_kernels.md) |
| T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge | Wei et al., 2024 | [arXiv:2407.00088](https://arxiv.org/abs/2407.00088) | LUT-based low-bit kernels on CPUs | [41](./41_quantized_kernels.md) |
| Who Says Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production | Kim et al., 2022 | [arXiv:2211.10017](https://arxiv.org/abs/2211.10017) | Fast integer-to-FP16 conversion with magic numbers, interleaved layouts | [41](./41_quantized_kernels.md) |

## Part VII — Practice

| Source | Authors / Org, Year | Link | Why it matters | Cited in |
|---|---|---|---|---|
| torchvision models | PyTorch | [docs.pytorch.org/vision](https://docs.pytorch.org/vision/stable/models.html) | ResNet-18 and MobileNetV2 weights for Track A | [42](./42_handson_cnn_ptq.md) |
| ExecuTorch XNNPACK backend | PyTorch | [docs.pytorch.org/executorch](https://docs.pytorch.org/executorch/stable/backends-xnnpack.html) | PT2E quantization and delegation | [43](./43_handson_export_and_deploy.md) |
| Netron | Lutz Roeder | [netron.app](https://netron.app) | Inspecting exported graphs | [43](./43_handson_export_and_deploy.md) |
| torch.ao.quantization fake-quant modules | PyTorch | [github.com/pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/fake_quantize.py) | `FakeQuantize`, `_LearnableFakeQuantize` | [44](./44_handson_qat.md) |
| Accuracy is Not All You Need | Dutta et al., 2024 | [arXiv:2407.09141](https://arxiv.org/abs/2407.09141) | Flips and KL as quantization metrics beyond accuracy | [45](./45_handson_llm.md), [48](./48_evaluating_quantized_models.md) |
| vLLM | vLLM project | [github.com/vllm-project/vllm](https://github.com/vllm-project/vllm) | Serving and `vllm bench` | [45](./45_handson_llm.md) |
| gguf-py | ggml-org | [github.com/ggml-org/llama.cpp/tree/master/gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) | `GGUFReader`, `quants.dequantize` | [46](./46_handson_gguf.md) |
| llama-perplexity README | ggml-org | [github.com/ggml-org/llama.cpp/tree/master/tools/perplexity](https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity) | KL-divergence mode and its statistics | [46](./46_handson_gguf.md), [48](./48_evaluating_quantized_models.md) |
| Polygraphy | NVIDIA | [github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy) | Comparing runtimes layer by layer | [47](./47_debugging_playbook.md) |
| An Introduction to the Bootstrap | Efron & Tibshirani, 1993 | [doi:10.1201/9780429246593](https://doi.org/10.1201/9780429246593) | Bootstrap confidence intervals | [48](./48_evaluating_quantized_models.md) |
| lm-evaluation-harness | EleutherAI | [github.com/EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Downstream tasks with per-item samples | [48](./48_evaluating_quantized_models.md) |
| Note on the sampling error of the difference between correlated proportions | McNemar, 1947 | [doi:10.1007/BF02295996](https://doi.org/10.1007/BF02295996) | The paired test for two classifiers | [48](./48_evaluating_quantized_models.md) |
| vLLM benchmarks | vLLM project | [docs.vllm.ai](https://docs.vllm.ai/en/latest/contributing/benchmarks.html) | TTFT, TPOT and ITL measurement | [48](./48_evaluating_quantized_models.md) |

<!-- END GENERATED -->
