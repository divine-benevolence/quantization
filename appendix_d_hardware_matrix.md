---
title: "Appendix D — Hardware Capability Matrix"
description: "What each accelerator executes natively — integer and floating-point matrix precisions, block-scaling support, granularity limits, accumulator width, memory and bandwidth, and the toolchain that reaches it — for NVIDIA, AMD, Intel, Google, Apple, Qualcomm, Arm, Hailo and Renesas targets, with the vendor source linked and anything measured rather than specified marked as such."
wide: true
related:
  - { id: chips, why: "Accelerators, memory and number formats from the hardware side." }
  - { id: nvidia, why: "The NVIDIA generations in detail." }
  - { id: langmod-gpu, why: "GPU architecture behind the numbers." }
---

[← Back to Table of Contents](./README.md)

# Appendix D — Hardware Capability Matrix

> *"What each target can execute natively — sourced from vendor documentation, with the document linked."*

## How to use this matrix

A format is fast only where the hardware multiplies it natively ([Chapter 41](./41_quantized_kernels.md)); anywhere else it is dequantized first and saves memory but not arithmetic. Read the matrix in three passes: **which precisions have matrix-unit support** (the first table), **what granularity and accumulation the units impose** (the second), and **which toolchain reaches them** (the third, which is [Chapter 39](./39_deployment_toolchains.md)'s capability matrix seen from the hardware side). Peak numbers are dense (no structured sparsity) unless stated, and are the same values the book's labs use.

<div class="lab" data-lab="roofline"><noscript>Interactive: arithmetic intensity, memory- vs compute-bound GEMMs, BF16/FP8/INT8/FP4 ceilings on real GPUs.</noscript></div>

## Native matrix precisions at a glance

✅ native matrix-unit support · ⚠️ supported with caveats (see notes) · — not native (runs dequantized or not at all)

| Target | INT4 | INT8 | FP8 | FP6 | FP4 | Block-scaled MX / NVFP4 in hardware | BF16 / FP16 | Notes |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|---|
| NVIDIA A100 (Ampere) | ✅ | ✅ | — | — | — | — | ✅ | No FP8: FP8 checkpoints run weight-only |
| NVIDIA H100 / H200 (Hopper) | — | ✅ | ✅ | — | — | — | ✅ | INT4 MMA dropped; FP8 accumulation keeps ~14 bits (measured) |
| NVIDIA L4, L40S, RTX 40 (Ada) | ✅ | ✅ | ✅ | — | — | — | ✅ | GeForce: FP32 accumulation at half the FP16-accumulate rate |
| NVIDIA B200 / B300, RTX 50 (Blackwell) | — | ✅ | ✅ | ✅ | ✅ | ✅ (MXFP8/6/4, NVFP4) | ✅ | Block scales applied inside the tensor core |
| NVIDIA Jetson AGX Orin | ⚠️ | ✅ | — | — | — | — | ✅ | Ampere GPU plus DLA (INT8, FP16) |
| AMD Instinct MI300X / MI325X (CDNA 3) | — | ✅ | ✅ | — | — | — | ✅ | FP8 in the FNUZ variants (E4M3FNUZ, max 240) |
| AMD Instinct MI350 / MI355X (CDNA 4) | — | ✅ | ✅ | ✅ | ✅ | ✅ (MXFP6/4) | ✅ | OCP FP8 |
| Intel Gaudi 3 | — | — | ✅ | — | — | — | ✅ | FP8 E4M3 and E5M2 |
| Intel Xeon with AMX | — | ✅ | — | — | — | — | ✅ (BF16; FP16 on Granite Rapids) | VNNI INT8 dot products on older cores |
| Google TPU v5e, v6e | — | ✅ | — | — | — | — | ✅ (BF16) | |
| Google TPU v7 (Ironwood) | — | — | ✅ | — | — | — | ✅ (BF16) | INT8 support not stated in the launch material |
| Apple Neural Engine (A17 Pro, M4) | — | ✅ (W8A8 path) | — | — | — | — | ✅ (FP16) | Weight compression decompresses to FP16; INT8×INT8 path on newer chips |
| Qualcomm Hexagon NPU (HTP) | ✅ (weights) | ✅ | — | — | — | — | ✅ (FP16, recent generations) | INT16 activations (A16W8); INT4 weights |
| Intel NPU (Core Ultra) | — | ✅ | — | — | — | — | ✅ (FP16) | Through OpenVINO |
| Arm Ethos-U55 / U65 / U85 | — | ✅ | — | — | — | — | — | INT8 weights, INT8 or INT16 activations |
| Hailo-8 | ⚠️ (weights) | ✅ | — | — | — | — | — | 8-bit default; 4-bit weights and 16-bit precision per layer |
| Renesas DRP-AI (RZ/V2L, V2M) / DRP-AI3 (RZ/V2H, V2N) | — | ✅ (DRP-AI3) | — | — | — | — | ✅ (DRP-AI, FP16) | First generation computes in FP16 |

## Peak throughput and memory

| Target | Memory | Bandwidth | BF16 / FP16 | FP8 | INT8 | FP4 | BF16 ridge (FLOP/B) | Source |
|---|---|---|---|---|---|---|---|---|
| A100 SXM 80GB | 80 GB HBM2e | 2.04 TB/s | 312 TFLOPS | — | 624 TOPS | — (INT4 1,248 TOPS) | 153 | [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/) |
| H100 SXM | 80 GB HBM3 | 3.35 TB/s | 989 | 1,979 | 1,979 | — | 295 | [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) |
| H200 SXM | 141 GB HBM3e | 4.8 TB/s | 989 | 1,979 | 1,979 | — | 206 | [NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/) |
| B200 | 180 GB HBM3e | 8.0 TB/s | 2,250 | 4,500 | 4,500 | 9,000 | 281 | [NVIDIA HGX](https://www.nvidia.com/en-us/data-center/hgx/) |
| L4 | 24 GB GDDR6 | 0.3 TB/s | 121 | 242.5 | 242.5 | — | 403 | [NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/) |
| RTX 4090 | 24 GB GDDR6X | 1.01 TB/s | 165.2 (FP32 acc.) | 330.3 | 660.6 | — (INT4 1,321) | 164 | [Ada architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf) |
| RTX 5090 | 32 GB GDDR7 | 1.79 TB/s | — | — | — | native | — | [NVIDIA RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) |
| Jetson AGX Orin 64GB | 64 GB LPDDR5 | 0.2 TB/s | 85 | — | 170 (GPU) | — | 415 | [NVIDIA Jetson Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/) |
| MI300X | 192 GB HBM3 | 5.3 TB/s | 1,307 | 2,615 | 2,615 | — | 247 | [AMD MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) |
| MI325X | 256 GB HBM3e | 6.0 TB/s | 1,307 | 2,615 | 2,615 | — | 218 | [AMD MI325X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html) |
| MI355X | 288 GB HBM3e | 8.0 TB/s | see source | see source | see source | MXFP4 | — | [AMD MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) |
| Gaudi 3 | 128 GB HBM2e | 3.7 TB/s | 1,835 | 1,835 | — | — | 496 | [Intel Gaudi 3](https://www.intel.com/content/www/us/en/products/details/processors/ai-accelerators/gaudi.html) |
| TPU v5e | 16 GB HBM2e | 0.82 TB/s | 197 | — | 394 | — | 240 | [Cloud TPU v5e](https://cloud.google.com/tpu/docs/v5e) |
| TPU v6e | 32 GB HBM | 1.64 TB/s | 918 | — | 1,836 | — | 560 | [Cloud TPU v6e](https://cloud.google.com/tpu/docs/v6e) |
| TPU v7 (Ironwood) | 192 GB HBM | 7.4 TB/s | — | 4,614 | — | — | — | [Google Ironwood announcement](https://blog.google/products/google-cloud/ironwood-tpu-age-of-inference/) |

Ridge points are BF16 peak ÷ bandwidth: below them in arithmetic intensity a GEMM is memory-bound and weight-only formats help; above them only formats with faster math do ([Chapter 22](./22_why_llms_differ.md)).

## Granularity limits and accumulation

| Target | Scales the hardware applies | What software must do | Accumulator | Source |
|---|---|---|---|---|
| NVIDIA Ampere / Ada / Hopper tensor cores | none inside the MMA | per-tensor/per-channel scales in the epilogue; group scales along K inside the loop | INT32 for integer MMA; FP32 for FP16/BF16 | [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) |
| NVIDIA Hopper FP8 | none inside the MMA | promote partial sums to FP32 every ~128 elements of K for long reductions | FP32 nominal, ~14 bits retained (measured, DeepSeek-V3) | [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) |
| NVIDIA Blackwell | E8M0 per 32 (MX formats), E4M3 per 16 (NVFP4) | per-tensor FP32 second-level scale for NVFP4 | FP32 | [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) |
| AMD CDNA 4 | E8M0 per 32 (MX formats) | as above | FP32 | [AMD MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) |
| TensorRT on NVIDIA GPUs | — | symmetric only (zero-point 0), per-tensor activations, per-channel weights | — | [TensorRT quantized types](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) |
| Qualcomm HTP | per-channel weights, per-tensor activations, blockwise INT4 weights | channel counts in multiples of 8 (INT4) or 4 (INT8) for per-channel encodings | INT32 | [QAIRT quantization](https://docs.qualcomm.com/bundle/publicresource/80-63442-10/topics/quantization.md) |
| Arm Ethos-U, LiteRT int8 spec | per-channel weights, per-tensor activations, fixed-point requantization | fixed output scales for logistic/softmax/tanh; shared scales for concat and pooling | INT32 (INT8 path) | [LiteRT quantization spec](https://developers.google.com/edge/litert/performance/quantization_spec) |
| Apple Neural Engine | per-channel and per-block weight decompression | per-tensor activation scales for W8A8 | FP16 compute | [Core ML Tools](https://apple.github.io/coremltools/docs-guides/source/opt-quantization-overview.html) |
| Fixed-point DPUs (for example AMD's Vitis AI DPU) | power-of-two per-tensor scales | requantization by shift | integer | [Chapter 39](./39_deployment_toolchains.md) |

## Toolchains that reach each target

| Target | Produce | Run | Read |
|---|---|---|---|
| NVIDIA datacenter GPUs | ModelOpt, llm-compressor, GPTQModel | TensorRT, TensorRT-LLM, vLLM, SGLang | [39](./39_deployment_toolchains.md), [40](./40_llm_serving_stacks.md) |
| NVIDIA consumer GPUs | llm-compressor, llama.cpp, EXL converters | vLLM, llama.cpp, ExLlamaV2/V3 | [36](./36_gguf_part2.md), [40](./40_llm_serving_stacks.md) |
| AMD Instinct | AMD Quark, llm-compressor | vLLM, SGLang (ROCm) | [40](./40_llm_serving_stacks.md) |
| Intel CPUs, GPUs, NPUs, Gaudi | NNCF, Intel Neural Compressor | OpenVINO, PyTorch (IPEX), vLLM (Gaudi) | [39](./39_deployment_toolchains.md) |
| Google TPUs | JAX quantization libraries (for example AQT, Qwix) | JAX, vLLM TPU | — |
| Apple silicon | coremltools, MLX | Core ML, MLX, llama.cpp | [37](./37_other_formats.md), [39](./39_deployment_toolchains.md) |
| Qualcomm Snapdragon | AIMET, Qualcomm AI Hub | QNN / SNPE (QAIRT), ONNX Runtime QNN EP | [39](./39_deployment_toolchains.md) |
| Arm microcontrollers and Ethos-U | LiteRT converter, ExecuTorch Arm backend | Vela + TFLite Micro + CMSIS-NN | [39](./39_deployment_toolchains.md) |
| Hailo | Hailo Dataflow Compiler | HailoRT | [39](./39_deployment_toolchains.md) |
| Renesas RZ/V | DRP-AI TVM, DRP-AI Quantizer | DRP-AI runtime | [39](./39_deployment_toolchains.md) |

<div class="callout pitfall"><span class="ct">Reading vendor numbers</span><ul><li><b>Sparse vs dense</b>: many datasheets headline 2:4-sparse throughput, twice the dense figure.</li><li><b>Accumulation precision</b>: consumer GPUs may quote FP16-accumulate rates; FP32 accumulation can be half.</li><li><b>Per GPU vs per system</b>: HGX and NVL figures are often totals.</li><li><b>Numbers change by SKU</b>: SXM and PCIe parts, and power-limited variants, differ. Check the exact SKU's datasheet.</li></ul></div>

## Notes on sourcing

Precision support and memory figures come from the linked vendor pages and documentation; peak throughputs are the dense values those pages give (and the ones the book's labs use). The ~14-bit FP8 accumulation on Hopper is a measurement reported by DeepSeek, not an NVIDIA specification, and is marked as measured. Where a vendor does not state a capability (for example INT8 on TPU v7), the matrix says so rather than guessing.
