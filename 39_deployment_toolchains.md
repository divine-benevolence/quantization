---
title: "Chapter 39 — Vendor & Edge Toolchains"
description: "Eleven deployment toolchains on one template — input, the scheme it enforces, its calibration interface, what it does automatically, and its gotchas: TensorRT and Model Optimizer, ONNX Runtime, OpenVINO and NNCF, LiteRT and AI Edge Torch, Qualcomm QNN/SNPE with AIMET, Brevitas and FINN, Intel Neural Compressor, Arm Ethos-U with Vela and CMSIS-NN, Renesas DRP-AI, Hailo, and Core ML on the Neural Engine. One layer is run through every enforced scheme to measure what each constraint costs, and the chapter closes with the capability matrix that feeds Appendix D."
related:
  - { id: mo-tools, why: "The same toolchains from the optimization-workflow side." }
  - { id: mo-dataflow, why: "Why NPUs and dataflow accelerators constrain the scheme." }
  - { id: mo-graph, why: "Graph compilers, fusion and lowering, which these toolchains run after quantization." }
  - { id: nvidia, why: "The NVIDIA stack TensorRT belongs to." }
---

[← Back to Table of Contents](./README.md)

# Chapter 39 — Vendor & Edge Toolchains

> *"Every SDK enforces a quantization scheme. Learning which one is most of the work."*

<div class="rung" data-r="0" data-t="Every kitchen has its own measuring cups"></div>

## Different measuring cups

Imagine giving the same cake recipe to eleven kitchens. One kitchen only has cups that measure in whole quarters. Another has cups that start at zero and go up, so it can't measure "a little less than nothing" — fine for flour, awkward for anything that can go negative. Another has an extra-fine set of cups but uses them slowly. A fourth can only use cups that are exactly half or double the size of the last one. The recipe is the same everywhere, but each kitchen measures it with the cups it owns — and the cake comes out a little different in each.

A trained network is the recipe; each **toolchain** is a kitchen. TensorRT, ONNX Runtime, OpenVINO, LiteRT, Qualcomm's SDK, Core ML and the rest each decide *which* rounding grid a tensor gets: whether zero sits in the middle or at the bottom, whether every channel gets its own scale, whether scales must be powers of two, whether activations get 8 bits or 16. You usually can't change the cups — the hardware's integer units were built for them. What you can do is know which cups each kitchen owns, and choose the kitchen, the mode and the recipe tweaks that make your cake come out right.

<div class="rung" data-r="1" data-t="The landscape and the template"></div>

## Eleven toolchains, one template

<div class="cards">
<div class="card c1"><span class="k">NVIDIA GPUs</span><h4>TensorRT + Model Optimizer</h4><p>Symmetric INT8, FP8, INT4 and NVFP4 through explicit Q/DQ graphs.</p></div>
<div class="card c2"><span class="k">any CPU / EP</span><h4>ONNX Runtime</h4><p>QDQ ONNX that each execution provider fuses its own way.</p></div>
<div class="card c3"><span class="k">Intel CPU, GPU, NPU</span><h4>OpenVINO + NNCF</h4><p>Presets for symmetric or asymmetric activations; weight compression for LLMs.</p></div>
<div class="card c4"><span class="k">mobile, MCU</span><h4>LiteRT + AI Edge Torch</h4><p>The int8 spec most edge hardware copies, plus a 16x8 mode.</p></div>
<div class="card c5"><span class="k">Snapdragon</span><h4>QNN / SNPE + AIMET</h4><p>Fixed point with 8- or 16-bit activations; encodings files.</p></div>
<div class="card c6"><span class="k">FPGA, research</span><h4>Brevitas + FINN</h4><p>Any bit width you can describe, compiled to dataflow hardware.</p></div>
<div class="card c1"><span class="k">Intel, multi-framework</span><h4>Neural Compressor</h4><p>Accuracy-driven tuning over recipes and fallbacks.</p></div>
<div class="card c2"><span class="k">Cortex-M + microNPU</span><h4>Ethos-U, Vela, CMSIS-NN</h4><p>A fully integer LiteRT model, compiled; the rest on the CPU.</p></div>
<div class="card c3"><span class="k">Renesas RZ/V</span><h4>DRP-AI</h4><p>FP16 on the first generation, INT8 on DRP-AI3.</p></div>
<div class="card c4"><span class="k">Hailo-8, Hailo-10</span><h4>Hailo Dataflow Compiler</h4><p>8-bit by default, with 4- and 16-bit layers by model script.</p></div>
<div class="card c5"><span class="k">Apple silicon</span><h4>Core ML + Neural Engine</h4><p>Weight compression into FP16 compute, or W8A8 on newer chips.</p></div>
</div>

Every toolchain is the same pipeline with different parts handed to you:

<div class="flow">
<div class="fn c1"><span class="k">1 · ingest</span><b>Model in</b>ONNX, a framework model, or a quantized flatbuffer.</div>
<div class="fa">→</div>
<div class="fn c2"><span class="k">2 · scheme</span><b>Grid chosen</b>Bits, symmetry, granularity, scale constraints — mostly fixed by the target.</div>
<div class="fa">→</div>
<div class="fn c3"><span class="k">3 · calibrate</span><b>Ranges set</b>A data reader or loop, and an estimator: min–max, entropy, percentile, MSE.</div>
<div class="fa">→</div>
<div class="fn c4"><span class="k">4 · transform</span><b>Repairs applied</b>BN folding, equalization, bias correction, SmoothQuant, AdaRound — some automatic.</div>
<div class="fa">→</div>
<div class="fn c5"><span class="k">5 · lower</span><b>Kernels chosen</b>Q/DQ patterns fused into integer kernels; unsupported ops fall back.</div>
</div>

So every section below answers the same five questions, in the same order: **what goes in**, **which scheme the target enforces**, **how you calibrate**, **what it does without being asked**, and **what bites**.

<div class="lab" data-lab="toolchain"><noscript>Interactive: the same layer under fifteen toolchain schemes, with the grid each lays over the tensor and the output SQNR it costs.</noscript></div>

<div class="rung" data-r="2" data-t="Toolchain by toolchain"></div>

## NVIDIA TensorRT and TensorRT Model Optimizer

<dl class="spec c1">
<dt>Input</dt><dd>ONNX (with or without Q/DQ nodes), or PyTorch through Torch-TensorRT. <b>Model Optimizer</b> (ModelOpt, <code>nvidia-modelopt</code>) quantizes PyTorch or ONNX models and emits Q/DQ graphs; LLMs go to TensorRT-LLM (<a href="./40_llm_serving_stacks.html">Chapter 40</a>).</dd>
<dt>Scheme enforced</dt><dd><b>Symmetric only</b>: INT8 scales with no zero-point, in signed [−128, 127]. Per-tensor activations, per-channel weights. FP8 E4M3 (Ada, Hopper and later), INT4 weight-only blocks, and NVFP4 (16-element blocks with E4M3 scales, Blackwell). There is no unsigned INT8 compute type, so a post-ReLU tensor uses half the grid.</dd>
<dt>Calibration</dt><dd><b>Explicit quantization</b> (current): ModelOpt's <code>mtq.quantize(model, config, forward_loop)</code> with max (default) or histogram calibrators, SmoothQuant and AWQ as config algorithms; or <code>python -m modelopt.onnx.quantization</code> on an ONNX file. <b>Implicit quantization</b> — the builder's own entropy, min–max and percentile calibrators with a calibration cache — is deprecated.</dd>
<dt>Automatic</dt><dd>Q/DQ propagation (moving quantize and dequantize across ops that commute with them), folding of weight Q/DQ into INT8 weights, and fusion of conv + bias + activation + requantize into one kernel. In explicit mode the Q/DQ placement decides precision; in implicit mode the builder picked whichever kernel timed fastest, so INT8 was a permission, not a promise.</dd>
<dt>Gotchas</dt><dd><ul><li>A residual add fuses into the preceding convolution only if both its inputs carry Q/DQ; hand-placed Q/DQ often leaves FP16 islands.</li><li>Signed-only INT8 costs about 6 dB on non-negative activations (rung 3).</li><li>A calibration table cannot be loaded into a model that already has Q/DQ nodes.</li><li>Verify with <code>trtexec --profilingVerbosity=detailed --exportLayerInfo</code> which layers actually built in INT8.</li></ul></dd>
</dl>

## ONNX Runtime

<dl class="spec c2">
<dt>Input</dt><dd>An FP32 ONNX model. Output is ONNX again: <b>QDQ format</b> (QuantizeLinear/DequantizeLinear pairs around float ops, the default) or QOperator format (<code>QLinearConv</code>, <code>QLinearMatMul</code>).</dd>
<dt>Scheme enforced</dt><dd>Configurable: <code>activation_type</code> and <code>weight_type</code> in <code>QInt8</code>/<code>QUInt8</code> (and 16-bit types in QDQ, for NPUs). Weights symmetric, activations asymmetric by default (<code>WeightSymmetric</code>, <code>ActivationSymmetric</code> in <code>extra_options</code>). The documentation recommends S8S8 in QDQ as the first choice. <b><code>per_channel</code> defaults to False.</b> <code>reduce_range</code> uses 7-bit weights. Separately, <code>quantize_dynamic</code> (static weights, per-tensor dynamic activations) and 4-bit weight-only <code>MatMulNBits</code> (RTN, GPTQ or HQQ, block-wise).</dd>
<dt>Calibration</dt><dd>Subclass <code>CalibrationDataReader</code> (one <code>get_next()</code> returning input feeds) and pick <code>CalibrationMethod.MinMax</code>, <code>Entropy</code>, <code>Percentile</code> or <code>Distribution</code>.</dd>
<dt>Automatic</dt><dd>Pre-processing (<code>quant_pre_process</code>: shape inference, BN folding and graph optimization) when you run it; per-op choice of what to quantize (<code>op_types_to_quantize</code>, <code>nodes_to_exclude</code>). Each <b>execution provider</b> — CPU, CUDA, TensorRT, QNN, OpenVINO, DirectML — then decides which Q/DQ patterns it fuses.</dd>
<dt>Gotchas</dt><dd><ul><li><code>per_channel=False</code> on BN-folded weights cost 11.6 dB in rung 3.</li><li>U8S8 on x86 CPUs without VNNI can saturate the 16-bit intermediate of <code>vpmaddubsw</code>: that is what <code>reduce_range</code> is for.</li><li>A QDQ pattern the EP has no fused kernel for is dequantized and run in float — silently.</li><li>The TensorRT EP needs symmetric (zero-point 0) Q/DQ.</li></ul></dd>
</dl>

## OpenVINO and NNCF

<dl class="spec c3">
<dt>Input</dt><dd>OpenVINO IR, ONNX, PyTorch or TensorFlow — NNCF quantizes each in its own framework, and <code>ov.convert_model</code> produces IR with <code>FakeQuantize</code> (or Q/DQ-style convert) ops that the CPU, GPU and NPU plugins lower.</dd>
<dt>Scheme enforced</dt><dd>8-bit with a <b>preset</b>: <code>PERFORMANCE</code> — symmetric weights and activations; <code>MIXED</code> — symmetric weights, asymmetric activations. The default is <code>MIXED</code> for <code>model_type=ModelType.TRANSFORMER</code> and <code>PERFORMANCE</code> otherwise. Weights per channel. A symmetric activation quantizer becomes <b>unsigned</b> when calibration sees no negative values, so ReLU outputs keep all 256 codes. For LLMs, <code>nncf.compress_weights</code>: INT8, INT4 symmetric or asymmetric in groups (128 by default), NF4 and 4-bit float modes.</dd>
<dt>Calibration</dt><dd><code>nncf.Dataset(source, transform_fn)</code> then <code>nncf.quantize(model, dataset, preset=…, model_type=…, subset_size=300, fast_bias_correction=True, ignored_scope=…)</code>. <code>nncf.quantize_with_accuracy_control(…, validation_fn, max_drop=0.01)</code> reverts the most sensitive layers to float until the drop is within budget.</dd>
<dt>Automatic</dt><dd>Fast bias correction (or full bias correction), SmoothQuant for transformer models, ignored patterns that keep sensitive ops in float, and — for weight compression with data — AWQ, scale estimation, GPTQ and a sensitivity-ranked INT4/INT8 split (<code>ratio</code>).</dd>
<dt>Gotchas</dt><dd><ul><li>Forget <code>model_type=TRANSFORMER</code> and GELU/SiLU outputs get signed symmetric activations — about 6 dB worse (rung 3).</li><li>The <b>overflow fix</b> for pre-VNNI Intel CPUs limits weights to 7 bits — on the first layer by default.</li><li>Plugins differ: a model fast on the CPU plugin may not map to the NPU.</li></ul></dd>
</dl>

## LiteRT (TFLite) and AI Edge Torch

<dl class="spec c4">
<dt>Input</dt><dd>A TensorFlow SavedModel or Keras model through <code>tf.lite.TFLiteConverter</code>; PyTorch through <b>AI Edge Torch</b> (<code>ai_edge_torch.convert</code>), which takes a PT2E quantizer. Output: a <code>.tflite</code> flatbuffer with scales and zero-points on every tensor.</dd>
<dt>Scheme enforced</dt><dd>The <b>int8 quantization spec</b>: activations int8 asymmetric per-tensor (zero-point anywhere in [−128, 127]); weights int8 symmetric with zero-point 0 in [−127, 127], per-channel along the output channel (the channel axis for depthwise); bias int32 with scale s<sub>x</sub>·s<sub>w</sub>. Operator constraints: concatenation, pooling and reshape share their inputs' scale; <code>LOGISTIC</code> and <code>SOFTMAX</code> outputs are fixed at scale 1/256, zero-point −128; <code>TANH</code> at 1/128, 0. <b>16x8 mode</b>: int16 symmetric activations, int8 weights.</dd>
<dt>Calibration</dt><dd><code>converter.representative_dataset</code>, a generator of input lists (a few hundred samples); ranges are min–max per tensor. Without it you get <b>dynamic-range</b> quantization (int8 weights, float activations). QAT through the TF Model Optimization Toolkit; for AI Edge Torch, PT2E calibration (<a href="./38_pytorch_quantization.html">Chapter 38</a>).</dd>
<dt>Automatic</dt><dd>BatchNorm folding, activation fusion (ReLU and ReLU6 become a clamp of the output range), bias quantization, and fixed-point requantization multipliers (<a href="./03_the_quantization_formula.html">Chapter 3</a>).</dd>
<dt>Gotchas</dt><dd><ul><li>Unless <code>supported_ops = [TFLITE_BUILTINS_INT8]</code>, ops without int8 kernels stay float behind quantize/dequantize — fine on a phone CPU, fatal for an accelerator that needs a fully integer graph.</li><li>Model inputs and outputs stay float32 unless <code>inference_input_type</code>/<code>inference_output_type</code> are set.</li><li>Shared-scale ops merge their inputs' ranges, which can crush the smaller branch (<a href="./20_detection_and_dense_prediction.html">Chapter 20</a>).</li></ul></dd>
</dl>

## Qualcomm QNN and SNPE, with AIMET

<dl class="spec c5">
<dt>Input</dt><dd>ONNX, TFLite or PyTorch through the Qualcomm AI Runtime (QAIRT) converters (<code>qnn-onnx-converter</code>, SNPE's DLC tools), or through Qualcomm AI Hub. Output: a DLC or a QNN context binary for the Hexagon NPU (HTP).</dd>
<dt>Scheme enforced</dt><dd><b>Fixed point</b> on the HTP: activations unsigned 8- or 16-bit with an offset (QNN writes x = s·(q + offset), offset = −zero-point), weights 8-bit (also 4-bit) symmetric per-channel or per-tensor, bias int32; FP16 on recent HTP generations. An encoding the backend cannot run falls back to the nearest higher precision. <b>A16W8</b> is the usual accuracy mode for transformers.</dd>
<dt>Calibration</dt><dd>The converter takes <code>--input_list</code> (raw input files) and bit-widths (<code>--act_bitwidth 16</code>, <code>--weights_bitwidth 8</code>), with min–max or an "enhanced" (SQNR-searching) range estimator — or imports ranges with <code>--quantization_overrides</code> from <b>AIMET</b>.</dd>
<dt>Automatic</dt><dd>In the converter, little beyond calibration. <b>AIMET</b> (PyTorch and ONNX) carries the algorithms: <code>QuantizationSimModel</code> simulates the HTP's quantizers from a config file, and adds cross-layer equalization, bias correction, AdaRound, sequential MSE, AutoQuant, mixed-precision search, QAT and blockwise INT4 for LLM weights; <code>sim.export</code> writes the model plus a JSON <code>.encodings</code> file.</dd>
<dt>Gotchas</dt><dd><ul><li>LayerNorm outputs with outlier channels need A16: 22 → 43 dB in rung 3.</li><li>16-bit activations cost throughput; use them where they matter, not everywhere.</li><li>Encodings attach by tensor name — an override for a tensor the converter renamed is silently unused.</li><li>Per-channel INT4 weights need input channels in multiples of 8; unsupported ops split the graph into CPU partitions.</li></ul></dd>
</dl>

## Brevitas and FINN

<dl class="spec c6">
<dt>Input</dt><dd>A PyTorch model built from Brevitas layers (<code>QuantConv2d</code>, <code>QuantLinear</code>, <code>QuantReLU</code>, <code>QuantIdentity</code>), or an ordinary model quantized by Brevitas's graph-mode PTQ; an LLM PTQ entry point covers GPTQ, rotations and minifloat formats.</dd>
<dt>Scheme enforced</dt><dd><b>None — you describe it.</b> Any bit width, per-tensor/channel/group, integer or minifloat, float or power-of-two scales (<code>Int8WeightPerTensorFloat</code>, <code>Int8WeightPerTensorFixedPoint</code>, <code>Uint8ActPerTensorFloat</code>…), composed from injectable quantizer parts. The target imposes the constraints; Brevitas lets you match them exactly.</dd>
<dt>Calibration</dt><dd><code>calibration_mode(model)</code> and <code>bias_correction_mode(model)</code> context managers; GPTQ, GPFQ, graph equalization and learned rounding; QAT natively, with scales as learnable parameters.</dd>
<dt>Automatic</dt><dd>Export to <b>QONNX</b> (a <code>Quant</code> node with arbitrary bit width) or <b>QCDQ</b> (QuantizeLinear → Clip → DequantizeLinear, which expresses fewer than 8 bits in standard ONNX). <b>FINN</b> compiles QONNX into a streaming FPGA dataflow accelerator, one hardware stage per layer, after "streamlining" folds scales and BatchNorm into multi-threshold activation units.</dd>
<dt>Gotchas</dt><dd><ul><li>QCDQ's 4-bit tensors run at 8 bits in standard runtimes — accuracy of 4 bits, speed of 8.</li><li>Arbitrary precision pays only on hardware that exploits it (FPGAs, custom ASICs).</li><li>FINN's streamlining requires scale patterns it can absorb; check the transformed graph.</li></ul></dd>
</dl>

## Intel Neural Compressor

<dl class="spec c1">
<dt>Input</dt><dd>PyTorch (the 3.x API), and ONNX and TensorFlow through the 2.x API.</dd>
<dt>Scheme enforced</dt><dd>Whatever the backend kernels support: INT8 static and dynamic, SmoothQuant, weight-only RTN, GPTQ, AWQ, TEQ, AutoRound and HQQ, and FP8 on Intel Gaudi.</dd>
<dt>Calibration</dt><dd>3.x: <code>prepare(model, StaticQuantConfig())</code>, run calibration data, <code>convert(model)</code> — or <code>quantize(model, config, run_fn)</code>. 2.x: <code>quantization.fit(model, PostTrainingQuantConfig(), calib_dataloader, eval_func)</code>.</dd>
<dt>Automatic</dt><dd><b>Accuracy-driven tuning</b>: <code>autotune</code> (or a 2.x <code>AccuracyCriterion</code>) tries recipes — calibration algorithms, SmoothQuant α, per-op fallback to BF16/FP32 — until the metric is within the tolerable loss.</dd>
<dt>Gotchas</dt><dd><ul><li>Tuning time is trials × your evaluation time.</li><li>The result is only as good as the evaluation function you pass.</li><li>Two API generations coexist; examples written for one rarely run on the other.</li></ul></dd>
</dl>

## Arm Ethos-U with Vela, and CMSIS-NN

<dl class="spec c2">
<dt>Input</dt><dd>A <b>fully integer LiteRT model</b>; the Vela compiler rewrites it, replacing supported subgraphs with an Ethos-U custom operator. PyTorch models arrive through ExecuTorch's Arm backend (an Ethos-U PT2E quantizer and TOSA lowering).</dd>
<dt>Scheme enforced</dt><dd>The LiteRT int8 spec; operators must be quantized to signed 8- or 16-bit to run on the microNPU (Ethos-U55, U65, U85). There is no float on the NPU.</dd>
<dt>Calibration</dt><dd>None in Vela: it consumes an already quantized model. Calibration happens in the converter upstream.</dd>
<dt>Automatic</dt><dd>Operator mapping, scheduling, SRAM/flash placement and layer cascading for the chosen <code>--accelerator-config</code>. Ops that fail Vela's constraints stay in the graph and run on the Cortex-M through TFLite Micro with <b>CMSIS-NN</b> kernels — int8 (s8) and int16 (s16), bit-exact with the reference kernels, using the M-profile vector extension where available.</dd>
<dt>Gotchas</dt><dd><ul><li>Run <code>vela model.tflite --show-cpu-operations</code>: every listed op is a CPU round-trip, and a float op on an FPU-less Cortex-M is very slow.</li><li>Per-operator limits (kernel sizes, strides, tensor ranks) are listed in Vela's <code>SUPPORTED_OPS.md</code>; a single violating op forces a fallback.</li><li>Inputs and outputs must be integer too.</li></ul></dd>
</dl>

## Renesas DRP-AI and e-AI

<dl class="spec c3">
<dt>Input</dt><dd>ONNX models for the RZ/V microprocessors, compiled with DRP-AI TVM (TVM plus the DRP-AI Translator, with the DRP-AI Quantizer for INT8 devices). For RA and RX microcontrollers, the <b>e-AI Translator</b> generates C source from trained models, with int8 output options that can use CMSIS kernels.</dd>
<dt>Scheme enforced</dt><dd>By device generation: the first-generation DRP-AI on <b>RZ/V2L, V2M and V2MA computes in FP16</b> — no integer quantization at all. <b>DRP-AI3 on RZ/V2H and V2N uses INT8</b> (with optional pruning).</dd>
<dt>Calibration</dt><dd>The DRP-AI Quantizer performs INT8 PTQ on ONNX with calibration data; it is built on ONNX Runtime's quantization module, so the ORT section above applies to it.</dd>
<dt>Automatic</dt><dd>TVM partitions the graph: what the DRP-AI supports runs on the accelerator, the rest on the Cortex-A CPU.</dd>
<dt>Gotchas</dt><dd><ul><li>Know your generation: on V2L, quantization buys nothing at runtime; on V2H it is required.</li><li>CPU-partitioned ops dominate latency quickly.</li><li>The tools are tied to specific host environments and versions; check the release notes.</li></ul></dd>
</dl>

## Hailo

<dl class="spec c4">
<dt>Input</dt><dd>ONNX or TFLite, parsed by the <b>Hailo Dataflow Compiler</b> (<code>ClientRunner.translate_onnx_model</code>) into a Hailo archive (HAR), optimized (quantized), then compiled to a HEF for Hailo-8, Hailo-8L or Hailo-10.</dd>
<dt>Scheme enforced</dt><dd>8-bit weights and activations by default (<code>a8_w8</code>); per-layer 4-bit weights (<code>a8_w4</code>, steered globally by <code>compression_level</code>) and 16-bit precision (<code>a16_w16</code>) on supported layers, set in a <b>model script</b> (<code>.alls</code>) with <code>quantization_param(…)</code>.</dd>
<dt>Calibration</dt><dd><code>runner.optimize(calib_data)</code> with preprocessed inputs; <code>model_optimization_flavor(optimization_level=…, compression_level=…)</code> chooses how much work to do. Higher levels add equalization, bias correction, AdaRound and quantization-aware fine-tuning, and need more data and a GPU.</dd>
<dt>Automatic</dt><dd>Equalization and the other algorithms its optimization level enables, and an <b>emulator</b> (inference contexts for the native, FP-optimized and quantized model) to measure accuracy before compiling.</dd>
<dt>Gotchas</dt><dd><ul><li>Without a GPU or with too few calibration images, the optimization level is lowered — read the log.</li><li>Mixed-precision boundaries between connected layers can conflict.</li><li>Compare the quantized emulator against the FP-optimized one, not against the original framework, to isolate quantization error.</li></ul></dd>
</dl>

## Apple Core ML and the Neural Engine

<dl class="spec c5">
<dt>Input</dt><dd>PyTorch (traced or <code>torch.export</code>) or TensorFlow through <code>coremltools.convert</code> to an ML Program (<code>.mlpackage</code>); compression either on the converted model (<code>coremltools.optimize.coreml</code>) or during training (<code>coremltools.optimize.torch</code>).</dd>
<dt>Scheme enforced</dt><dd>The Neural Engine computes in <b>FP16</b>. Weight compression — linear INT8/INT4 (per-tensor, per-channel, and per-block from iOS 18), <b>palettization</b> (look-up tables of 1–8 bits, per-tensor or per grouped channel), and pruning — is decompressed to FP16 for compute. <b>W8A8</b> (per-tensor activations, iOS 17+) uses the faster int8-int8 path on newer chips (A17 Pro, M4).</dd>
<dt>Calibration</dt><dd>Data-free for weight compression (<code>linear_quantize_weights</code>, <code>palettize_weights</code>); sample data for activations (<code>experimental.linear_quantize_activations</code>) and for sensitivity-aware palettization (<code>SKMPalettizer</code>); training-time <code>LinearQuantizer</code> and <code>DKMPalettizer</code>; GPTQ via <code>layerwise_compression</code>.</dd>
<dt>Automatic</dt><dd>At load time Core ML assigns each segment to the Neural Engine, GPU or CPU. Compressed weights live in <code>constexpr</code> ops that expand at load or at run time.</dd>
<dt>Gotchas</dt><dd><ul><li>Weight-only compression shrinks the model and its bandwidth; compute stays FP16, so the speed-up appears only when memory-bound.</li><li>Ops the Neural Engine can't run move to the GPU or CPU — check Xcode's performance report.</li><li>W8A8 is worth it only if the model runs mostly on the Neural Engine.</li><li>FP16 overflows past 65,504: watch large activations.</li></ul></dd>
</dl>

## The capability matrix

| Toolchain | Weights | Activations | Granularity | Calibration estimators | Algorithms it runs for you | Prove the integer path ran |
|---|---|---|---|---|---|---|
| TensorRT + ModelOpt | INT8, FP8, INT4, NVFP4 | INT8, FP8, NVFP4 | per-tensor A, per-channel/block W; symmetric only | max, histogram (ModelOpt) | SmoothQuant, AWQ (ModelOpt); Q/DQ fusion | `trtexec --exportLayerInfo`, Nsight |
| ONNX Runtime | INT8, UINT8, INT4 (MatMulNBits) | INT8, UINT8, INT16 | per-tensor or per-channel W | min–max, entropy, percentile, distribution | pre-processing; per-EP fusion | profiler (`enable_profiling`), EP logs |
| OpenVINO + NNCF | INT8, INT4, NF4 | INT8 (U8/I8) | per-channel W; presets for A symmetry | min–max, quantile | bias correction, SmoothQuant, AWQ, GPTQ, accuracy control | `benchmark_app -pc` (per-layer precision) |
| LiteRT / AI Edge Torch | INT8 | INT8, INT16 (16x8) | per-channel W, per-tensor A | min–max | BN folding, activation fusion | model inspection (tensor types), delegate logs |
| QNN / SNPE + AIMET | INT8, INT4 | UINT8, UINT16, FP16 | per-channel or per-tensor W | min–max, enhanced (SQNR) | CLE, bias correction, AdaRound, AMP, QAT (AIMET) | QNN profiling, AI Hub reports |
| Brevitas + FINN | any (1–16), minifloat | any | any | your choice | GPTQ, GPFQ, equalization, QAT | FINN build reports |
| Intel Neural Compressor | INT8, INT4, FP8 | INT8, FP8 | per-backend | per-backend | accuracy-driven tuning, SmoothQuant | backend profiler |
| Ethos-U + Vela | INT8 | INT8, INT16 | LiteRT spec | upstream converter | scheduling, CPU fallback | `vela --show-cpu-operations` |
| Renesas DRP-AI | FP16 (V2L) / INT8 (V2H) | FP16 / INT8 | per-device | ORT-based quantizer | TVM partitioning | DRP-AI TVM partition logs |
| Hailo DFC | INT8, INT4, 16-bit | 8-bit, 16-bit | per-layer precision modes | per optimization level | equalization, AdaRound, fine-tuning | emulator, profiler report |
| Core ML / ANE | INT8, INT4, LUT 1–8 | FP16, INT8 | per-channel, per-block, grouped LUT | data-free or sample data | palettization, pruning, GPTQ | Xcode performance report |

Appendix D builds the hardware view of this table.

<div class="rung" data-r="3" data-t="What each enforced scheme costs, measured"></div>

## One layer under every scheme

The code takes one layer — 256 input channels, 128 output channels, BatchNorm-folded weights whose channel ranges span about 100× — and three kinds of input: a post-ReLU tensor, a post-SiLU tensor, and a LayerNorm output with four outlier channels 30× larger than the rest. It quantizes activations per tensor with min–max ranges taken from the batch itself, so that clipping plays no part and **only the scheme differs**, and reports the median over output channels of the layer-output SQNR — the median, because the next layer's normalization rescales every channel to comparable importance.

<details class="code-fold" markdown="1">
<summary>Every enforced scheme on one layer (77 lines)</summary>

```python
import numpy as np, ml_dtypes
rng = np.random.default_rng(0)
N, CIN, COUT = 4096, 256, 128
silu = lambda z: z / (1 + np.exp(-z))

def inputs(kind, n):                                           # a layer's input under three activation regimes
    r = np.random.default_rng({"relu": 1, "silu": 2, "ln": 3}[kind])
    sig, mu = np.exp(0.5 * r.standard_normal(CIN)), 0.3 * r.standard_normal(CIN)
    z = rng.standard_normal((n, CIN)) * sig + mu
    if kind == "relu": return np.maximum(z, 0)
    if kind == "silu": return silu(1.5 * z)
    g = np.ones(CIN); g[r.choice(CIN, 4, replace=False)] = 30   # LayerNorm output with four outlier channels
    return (z - mu) / sig * g + 0.1 * mu
W = rng.standard_normal((COUT, CIN)) * 0.05 * np.exp(0.9 * rng.standard_normal((COUT, 1)))   # BN-folded: channel ranges span ~100x

def act(xc, x, bits, mode):                                    # per-tensor activation quantizer, min-max range taken from xc
    if mode == "fp16": return x.astype(np.float16).astype(np.float64)
    lo, hi = min(xc.min(), 0.0), max(xc.max(), 0.0)
    if mode == "fp8": s = max(-lo, hi) / 448; return (x / s).astype(ml_dtypes.float8_e4m3fn).astype(np.float64) * s
    if mode == "usym" and lo >= 0: mode = "asym"              # unsigned symmetric: zero-point 0 over [0, 255] (lo = 0 here)
    if mode == "asym":                                          # uint8 [0,255] and int8 [-128,127] with a zero-point are the same grid
        s = (hi - lo) / (2 ** bits - 1); z = np.round(-lo / s)
        return (np.clip(np.round(x / s) + z, 0, 2 ** bits - 1) - z) * s
    qmax = 2 ** (bits - 1) - 1; s = max(-lo, hi) / qmax       # symmetric: zero-point fixed at 0
    if mode == "po2": s = 2.0 ** np.ceil(np.log2(s))            # power-of-two scale, rounded up so nothing clips
    return np.clip(np.round(x / s), -qmax - 1, qmax) * s

def wq(W, bits, gran, po2=False, block=32):                    # symmetric weights, restricted range ±(2^(b-1) - 1)
    qmax = 2 ** (bits - 1) - 1
    if gran == "fp8": s = np.abs(W).max() / 448; return (W / s).astype(ml_dtypes.float8_e4m3fn).astype(np.float64) * s
    if gran == "block":
        Wb = W.reshape(COUT, CIN // block, block); s = np.abs(Wb).max(2, keepdims=True) / qmax
        return (np.clip(np.round(Wb / s), -qmax, qmax) * s).reshape(COUT, CIN)
    amax = np.abs(W).max(1, keepdims=True) if gran == "channel" else np.abs(W).max()
    s = amax / qmax
    if po2: s = 2.0 ** np.ceil(np.log2(s))
    return np.clip(np.round(W / s), -qmax, qmax) * s

SCHEMES = [  # (scheme, who enforces or defaults to it, activation (bits, mode), weight (bits, granularity, po2))
    ("FP16 reference", "DRP-AI on RZ/V2L, ANE compute", (16, "fp16"), (16, "fp16", False)),
    ("A8 sym / W8 per-channel", "TensorRT INT8, Core ML W8A8", (8, "sym"), (8, "channel", False)),
    ("A8 sym* / W8 per-channel", "OpenVINO performance preset", (8, "usym"), (8, "channel", False)),
    ("A8 asym / W8 per-channel", "LiteRT, Ethos-U, QNN A8W8", (8, "asym"), (8, "channel", False)),
    ("FP8 E4M3 per-tensor", "TensorRT FP8 (ModelOpt)", (8, "fp8"), (8, "fp8", False)),
    ("A8 asym / W8 per-tensor", "ORT per_channel=False", (8, "asym"), (8, "tensor", False)),
    ("A8 asym / W7 per-channel", "ORT reduce_range, NNCF fix", (8, "asym"), (7, "channel", False)),
    ("A8 / W8 power-of-two", "fixed-point DPUs", (8, "po2"), (8, "tensor", True)),
    ("A16 sym / W8 per-channel", "LiteRT 16x8, CMSIS-NN s16", (16, "sym"), (8, "channel", False)),
    ("A16 asym / W8 per-channel", "QNN A16W8", (16, "asym"), (8, "channel", False)),
    ("W8 per-channel, FP16 act", "Core ML weight-only", (16, "fp16"), (8, "channel", False)),
    ("W4 block-32, FP16 act", "Core ML iOS 18, ORT 4-bit", (16, "fp16"), (4, "block", False)),
]
def chan_sqnr(Y, Yq):                                           # median over output channels: the next layer's norm rescales each one
    return np.median(10 * np.log10((Y ** 2).mean(0) / ((Y - Yq) ** 2).mean(0)))
data = {k: (x, x) for k in ("relu", "silu", "ln") for x in [inputs(k, N)]}   # range from the batch itself: no clipping, only the scheme differs
print(f"{'scheme':27s} {'enforced by':31s} {'ReLU in':>8s} {'SiLU in':>8s} {'LN+outl.':>9s}   (median per-channel output SQNR, dB; * unsigned when the range is non-negative)")
for name, who, (ab, am), (wb, wg, po2) in SCHEMES:
    Wh = W.astype(np.float16).astype(np.float64) if wg == "fp16" else wq(W, wb, wg, po2)
    row = [chan_sqnr(x @ W.T, act(xc, x, ab, am) @ Wh.T) for xc, x in data.values()]
    print(f"{name:27s} {who:31s} " + " ".join(f"{v:8.1f}" for v in row))

# Where the symmetric and asymmetric activation grids differ: the codes each one actually uses
for k in ("relu", "silu"):
    xc, x = data[k]; lo, hi = xc.min(), xc.max(); s_sym = max(-lo, hi) / 127
    used = len(np.unique(np.round(x / s_sym))); sq = lambda m: 10 * np.log10((x ** 2).mean() / ((x - act(xc, x, 8, m)) ** 2).mean())
    print(f"{k}: calibrated range [{lo:.2f}, {hi:.2f}] | symmetric INT8 uses {used} of 256 codes | "
          f"activation SQNR sym {sq('sym'):.1f} dB, asym {sq('asym'):.1f} dB, power-of-two {sq('po2'):.1f} dB")

# Power-of-two scales: the expected cost of rounding the scale up, for scales spread uniformly in log2
r = 2.0 ** rng.random(100000)                                  # ratio between the rounded-up and the exact scale, in [1, 2)
print(f"power-of-two scale penalty: mean 20·log10(ratio) = {np.mean(20 * np.log10(r)):.2f} dB, worst {20 * np.log10(r.max()):.2f} dB")
xc, x = data["relu"]
free, po2 = (chan_sqnr(x @ W.T, act(xc, x, 8, m) @ wq(W, 8, "tensor", p).T) for m, p in (("sym", False), ("po2", True)))
print(f"same signed per-tensor scheme on ReLU input, free vs power-of-two scales: {free:.1f} vs {po2:.1f} dB")
wch = lambda Wh: np.median(10 * np.log10((W ** 2).sum(1) / ((W - Wh) ** 2).sum(1)))
print(f"weights alone, median channel: per-channel {wch(wq(W, 8, 'channel')):.1f} dB, per-tensor {wch(wq(W, 8, 'tensor')):.1f} dB; "
      f"largest channel range / median = {np.abs(W).max(1).max() / np.median(np.abs(W).max(1)):.1f}x")
```

```text
scheme                      enforced by                      ReLU in  SiLU in  LN+outl.   (median per-channel output SQNR, dB; * unsigned when the range is non-negative)
FP16 reference              DRP-AI on RZ/V2L, ANE compute       69.9     70.2     70.9
A8 sym / W8 per-channel     TensorRT INT8, Core ML W8A8         29.5     27.6     22.4
A8 sym* / W8 per-channel    OpenVINO performance preset         35.0     27.6     22.4
A8 asym / W8 per-channel    LiteRT, Ethos-U, QNN A8W8           35.0     33.6     22.4
FP8 E4M3 per-tensor         TensorRT FP8 (ModelOpt)             27.7     28.1     28.9
A8 asym / W8 per-tensor     ORT per_channel=False               23.4     23.2     19.3
A8 asym / W7 per-channel    ORT reduce_range, NNCF fix          33.3     32.3     22.3
A8 / W8 power-of-two        fixed-point DPUs                    20.4     19.4     17.3
A16 sym / W8 per-channel    LiteRT 16x8, CMSIS-NN s16           43.2     43.1     43.1
A16 asym / W8 per-channel   QNN A16W8                           43.2     43.1     43.1
W8 per-channel, FP16 act    Core ML weight-only                 43.2     43.1     43.1
W4 block-32, FP16 act       Core ML iOS 18, ORT 4-bit           20.3     20.2     19.3
relu: calibrated range [0.00, 15.65] | symmetric INT8 uses 99 of 256 codes | activation SQNR sym 30.7 dB, asym 36.7 dB, power-of-two 30.6 dB
silu: calibrated range [-0.28, 20.47] | symmetric INT8 uses 112 of 256 codes | activation SQNR sym 28.4 dB, asym 34.8 dB, power-of-two 26.1 dB
power-of-two scale penalty: mean 20·log10(ratio) = 3.00 dB, worst 6.02 dB
same signed per-tensor scheme on ReLU input, free vs power-of-two scales: 22.7 vs 20.4 dB
weights alone, median channel: per-channel 43.2 dB, per-tensor 24.1 dB; largest channel range / median = 9.1x
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>On post-ReLU input, signed symmetric INT8 (TensorRT, Core ML W8A8) gives 29.5 dB against 35.0 dB for asymmetric (LiteRT, QNN) — 5.5 dB at the output, 6.0 dB on the activations alone (30.7 vs 36.7). OpenVINO's performance preset goes unsigned and matches asymmetric on ReLU, but falls back to the signed grid on SiLU (27.6 vs 33.6). Per-tensor weights (ONNX Runtime's default) cost 11.6 dB at the output and 19.1 dB on the median weight channel alone; 7-bit weights cost 1.7 dB; power-of-two scales cost 2.3 dB against free scales in the same signed per-tensor scheme (22.7 vs 20.4). FP8 per tensor sits near 28 dB on every input — worse than INT8 on well-behaved CNN tensors, better under outliers. With outlier channels every INT8 scheme with per-channel weights lands at 22.3–22.4 dB whatever its symmetry, and 16-bit activations reach 43.1 dB — where the 8-bit weights become the floor.</div>

## The derivations behind the numbers

**One bit for a sign you don't need.** A signed symmetric grid spans [−a, a] with step a/127; a non-negative tensor uses only the upper half. An asymmetric or unsigned grid spans [0, a] with step a/255. Rounding noise power scales with the step squared, so the SQNR difference is

$$\Delta = 20 \log_{10} \frac{a/127}{a/255} = 20 \log_{10} 2.008 = 6.06 \text{ dB}.$$

For SiLU the minimum is −0.28 whatever the scale, so with a maximum of 20.5 the asymmetric step is (20.47 + 0.28)/255 and Δ = 20 log₁₀ 1.98 = 5.9 dB, close to the 6.4 dB measured on the activations. Symmetry costs nothing only when the tensor itself is symmetric, as the LayerNorm output nearly is.

**Power-of-two scales.** Rounding a scale s up to the next power of two multiplies the step by r = 2<sup>⌈log₂ s⌉ − log₂ s</sup> ∈ [1, 2). If log₂ s is spread uniformly, u = log₂ r is uniform on [0, 1), so

$$\mathbb{E}[\Delta] = 20 \log_{10}(2) \cdot \mathbb{E}[u] = 3.01 \text{ dB}, \qquad \Delta_\text{max} = 6.02 \text{ dB}.$$

The layer above paid 2.3 dB for its particular pair of scales. Shift-only requantization ([Chapter 1](./01_hardware_and_the_qdq_contract.md)) buys hardware simplicity with an average half-bit.

**Per-tensor weights.** With one scale for all channels, channel c's step is set by the largest channel: its weight SQNR drops by 20 log₁₀(max<sub>c′</sub> a<sub>c′</sub> / a<sub>c</sub>). For channel scales log-normal with σ = 0.9 over 128 channels, the largest is about e<sup>0.9 × 2.6</sup> ≈ 10× the median — 9.1× in this draw — so the median channel loses 20 log₁₀ 9.1 = 19.2 dB of weight SQNR, the 19.1 dB measured. At the output, where activation noise also counts, the loss is 11.6 dB.

**Eight more bits of activation.** 16-bit activations add 6.02 × 8 = 48 dB of headroom: enough to swallow a 30× outlier channel (29.5 dB of range) and still leave the layer limited by its 8-bit weights.

<div class="rung" data-r="4" data-t="The same model through each toolchain"></div>

## Choosing the toolchain and the mode

The hardware chooses the toolchain; you choose the **mode** and the **repairs**:

| If the target enforces… | Expect | Do this |
|---|---|---|
| Signed symmetric activations (TensorRT INT8, Core ML W8A8) | ~6 dB lost on ReLU/SiLU outputs | Accept it — often fine for CNNs. FP8 is no fix: per tensor it measured worse than INT8 here |
| Per-tensor weights by default (ONNX Runtime) | Large losses on BN-folded or depthwise weights | Set `per_channel=True` |
| 7-bit weights (`reduce_range`, overflow fix) | ~2 dB | Turn it off on VNNI/AMX CPUs |
| Power-of-two scales (fixed-point DPUs) | ~3 dB on average, up to 6 | QAT with power-of-two-aware training ([Chapter 19](./19_cnn_qat_practice.md)) |
| 8-bit activations on transformers (NPUs) | LayerNorm and residual outliers collapse SQNR | A16W8 on the sensitive tensors (QNN, LiteRT 16x8, Hailo 16-bit), or SmoothQuant first |
| Weight-only compression (Core ML) | Size and bandwidth savings, FP16 compute | Expect speed-ups only where memory-bound |

<details class="code-fold" markdown="1">
<summary>TensorRT through Model Optimizer</summary>

```python
# no-run — INT8 PTQ with Model Optimizer, exported as a Q/DQ ONNX graph for TensorRT
import torch, modelopt.torch.quantization as mtq
def forward_loop(m):
    for x, _ in calib_loader: m(x.cuda())
model = mtq.quantize(model.cuda().eval(), mtq.INT8_DEFAULT_CFG, forward_loop)   # or FP8_DEFAULT_CFG on Ada/Hopper
torch.onnx.export(model, torch.randn(1, 3, 224, 224, device="cuda"), "resnet50.qdq.onnx", opset_version=17)
# Or quantize an ONNX file directly:
#   python -m modelopt.onnx.quantization --onnx_path=resnet50.onnx --quantize_mode=int8 \
#          --calibration_data=calib.npy --calibration_method=entropy --output_path=resnet50.quant.onnx
# Build and check which layers really run in INT8:
#   trtexec --onnx=resnet50.qdq.onnx --fp16 --int8 --profilingVerbosity=detailed --exportLayerInfo=layers.json
```

</details>

<details class="code-fold" markdown="1">
<summary>ONNX Runtime static quantization</summary>

```python
# no-run — QDQ ONNX with per-channel weights (not the default) and entropy calibration
from onnxruntime.quantization import (quantize_static, CalibrationDataReader, QuantFormat, QuantType,
                                      CalibrationMethod)
from onnxruntime.quantization.shape_inference import quant_pre_process
quant_pre_process("resnet50.onnx", "resnet50.pre.onnx")             # shape inference + graph optimization
class Reader(CalibrationDataReader):
    def __init__(self, batches): self.it = iter({"input": b} for b in batches)
    def get_next(self): return next(self.it, None)
quantize_static("resnet50.pre.onnx", "resnet50.qdq.onnx", Reader(calib_batches),
                quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                per_channel=True, calibrate_method=CalibrationMethod.Entropy)
```

</details>

<details class="code-fold" markdown="1">
<summary>OpenVINO with NNCF</summary>

```python
# no-run — INT8 PTQ for a CNN and INT4 weight compression for an LLM
import nncf, openvino as ov
ov_model = ov.convert_model("resnet50.onnx")
calib = nncf.Dataset(val_loader, lambda item: item[0].numpy())
q = nncf.quantize(ov_model, calib, preset=nncf.QuantizationPreset.MIXED, subset_size=300)
ov.save_model(q, "resnet50_int8.xml")
llm_int4 = nncf.compress_weights(ov_llm, mode=nncf.CompressWeightsMode.INT4_ASYM, group_size=128, ratio=0.8,
                                 dataset=nncf.Dataset(calib_prompts), awq=True, scale_estimation=True)
```

</details>

<details class="code-fold" markdown="1">
<summary>LiteRT full-integer, then Vela for Ethos-U</summary>

```python
# no-run — full-integer int8 (or 16x8) conversion, then compilation for an Ethos-U55
import tensorflow as tf
conv = tf.lite.TFLiteConverter.from_saved_model("mobilenet_v2")
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([img[None]] for img in calib_images[:300])
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]   # fail rather than fall back to float
# 16x8: conv.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
conv.inference_input_type = conv.inference_output_type = tf.int8
open("mobilenet_v2_int8.tflite", "wb").write(conv.convert())
#   vela mobilenet_v2_int8.tflite --accelerator-config ethos-u55-128 --show-cpu-operations
```

</details>

<details class="code-fold" markdown="1">
<summary>AIMET for the Hexagon NPU</summary>

```python
# no-run — A16W8 simulation with AIMET, exported as model + encodings for the QNN converter
from aimet_common.defs import QuantScheme
from aimet_torch.quantsim import QuantizationSimModel
sim = QuantizationSimModel(model.eval(), dummy_input, quant_scheme=QuantScheme.post_training_tf_enhanced,
                           default_param_bw=8, default_output_bw=16, config_file=htp_config_path)
sim.compute_encodings(lambda m, _: [m(x) for x, _ in calib_loader], None)
sim.export("export", "model_a16w8", dummy_input)          # export/model_a16w8.onnx + .encodings
#   qnn-onnx-converter --input_network export/model_a16w8.onnx \
#       --quantization_overrides export/model_a16w8.encodings --input_list calib_inputs.txt --act_bitwidth 16
```

</details>

<details class="code-fold" markdown="1">
<summary>Core ML weight compression and W8A8</summary>

```python
# no-run — per-block INT4 weights (iOS 18), and W8A8 for the Neural Engine's int8 path
import torch, coremltools as ct, coremltools.optimize as cto
ml = ct.convert(torch.export.export(model.eval(), (x,)), minimum_deployment_target=ct.target.iOS18)
w4 = cto.coreml.OptimizationConfig(global_config=cto.coreml.OpLinearQuantizerConfig(
    mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=32))
ml_w4 = cto.coreml.linear_quantize_weights(ml, config=w4)
a8 = cto.coreml.OptimizationConfig(global_config=cto.coreml.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric"))
ml_a8 = cto.coreml.experimental.linear_quantize_activations(ml, a8, sample_data)
ml_w8a8 = cto.coreml.linear_quantize_weights(ml_a8, config=cto.coreml.OptimizationConfig(
    global_config=cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric")))
```

</details>

<details class="code-fold" markdown="1">
<summary>Hailo Dataflow Compiler</summary>

```python
# no-run — parse, optimize with a model script, compile to a HEF
from hailo_sdk_client import ClientRunner
runner = ClientRunner(hw_arch="hailo8")
runner.translate_onnx_model("yolov8s.onnx", "yolov8s")
runner.load_model_script("model_optimization_flavor(optimization_level=2, compression_level=0)\n")
runner.optimize(calib_images)            # N × H × W × C, preprocessed exactly as at inference
hef = runner.compile()
```

</details>

<div class="callout practice"><span class="ct">Before you trust any toolchain</span><ul><li>Read its quantization spec: symmetry, signedness, granularity, fixed output scales, shared-scale ops.</li><li>Run the quantized model in the toolchain's own simulator or emulator and compare it with the float model on the same inputs.</li><li>Prove the integer path ran — per-layer precision reports, CPU-fallback lists, profilers (last column of the matrix).</li><li>Measure per-layer SQNR against the float model to find the layers the scheme hurts ([Chapter 47](./47_debugging_playbook.md)).</li></ul></div>

<div class="rung" data-r="5" data-t="Where toolchains are going"></div>

## Convergence and its limits

Three trends are reshaping the field. **Q/DQ graphs are the lingua franca**: ONNX QDQ, PT2E's reference graphs and ExecuTorch's delegates mean one quantized graph can target several backends, each fusing what it can. **Quantization is moving into the backend**: PT2E Quantizers, ModelOpt configs and AIMET's HTP config files encode the target's constraints so the model author doesn't have to. And **LLMs are arriving on NPUs**: A16W8 and A16W4 on Hexagon, Ethos-U85's transformer support, INT4 per-block weights in Core ML, and NPU paths in OpenVINO — all forcing edge toolchains to support group-wise weights and 16-bit activations that their CNN-era int8 specs never had.

<div class="callout frontier"><span class="ct">Open question</span>Will a common quantized interchange — a graph with explicit Q/DQ, block scales and microscaling formats — let one quantized checkpoint run unchanged from a datacenter GPU to a microNPU? The formats are converging (MX, NVFP4, INT4 blocks); the enforced schemes, accumulator widths and operator coverage are not.</div>

<div class="rung-end"></div>

## Key Takeaways

- Every toolchain fixes most of the scheme: symmetry, signedness, granularity, scale constraints and bit-widths. Learn its spec before you calibrate.
- Signed symmetric activations cost about 6 dB on non-negative or SiLU outputs; unsigned or asymmetric grids recover it.
- ONNX Runtime's `per_channel=False` default can cost more than 10 dB on BN-folded weights.
- Power-of-two scales cost 3 dB on average (6 dB worst); 7-bit weights about 2 dB at the output.
- Outlier channels defeat every 8-bit per-tensor activation scheme alike; 16-bit activations (QNN A16W8, LiteRT 16x8, Hailo 16-bit) or SmoothQuant fix them.
- "It converted" is not "it runs in integer": check fallback lists, per-layer precision reports and profilers.

## Check yourself

<details class="check"><summary>A post-ReLU tensor ranges over [0, 6]. What is its INT8 step under TensorRT and under LiteRT, and what does the difference cost?</summary><p>TensorRT: symmetric signed, 6/127 ≈ 0.0472. LiteRT: asymmetric, 6/255 ≈ 0.0235. The step ratio is 2.008, so about 6 dB of SQNR.</p></details>

<details class="check"><summary>Why does OpenVINO's performance preset match the mixed preset on ReLU outputs but not on GELU outputs?</summary><p>Its symmetric activation quantizer becomes unsigned when calibration sees no negative values. ReLU outputs are non-negative, so the unsigned grid uses all 256 codes; GELU and SiLU outputs dip below zero, forcing a signed grid that wastes most of its negative half.</p></details>

<details class="check"><summary>Your Hexagon deployment of a small transformer is inaccurate at A8W8. What do you try first?</summary><p>A16W8 on the activations that carry outliers — LayerNorm outputs and the residual stream — keeping 8-bit elsewhere for speed; or SmoothQuant before quantization. Then check per-layer SQNR to confirm which tensors were responsible.</p></details>

<details class="check"><summary>A Core ML model compressed to INT4 weights is 3.5× smaller but no faster. Why?</summary><p>Weight compression is decompressed to FP16 for compute on the Neural Engine. It helps only if the model was memory-bound; a compute-bound CNN needs W8A8 on a chip with the int8-int8 path to run faster.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Working with Quantized Types | NVIDIA, TensorRT 10 | [docs.nvidia.com](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) | Symmetric scheme, explicit vs implicit quantization, Q/DQ rules |
| TensorRT Model Optimizer | NVIDIA | [github.com/NVIDIA/TensorRT-Model-Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) | `mtq.quantize`, configs, ONNX PTQ |
| Quantize ONNX Models | ONNX Runtime | [onnxruntime.ai](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | QDQ vs QOperator, S8S8 recommendation, calibration, `reduce_range` |
| NNCF | Intel / OpenVINO | [github.com/openvinotoolkit/nncf](https://github.com/openvinotoolkit/nncf) | Presets, `quantize`, accuracy control, weight compression |
| Saturation (overflow) issue workaround | Intel / OpenVINO | [docs.openvino.ai](https://docs.openvino.ai/2023.3/pot_saturation_issue.html) | 7-bit weights on pre-VNNI CPUs |
| LiteRT 8-bit quantization specification | Google | [ai.google.dev / developers.google.com](https://developers.google.com/edge/litert/performance/quantization_spec) | int8 scheme, per-op constraints, fixed output scales |
| AI Edge Torch | Google | [github.com/google-ai-edge/ai-edge-torch](https://github.com/google-ai-edge/ai-edge-torch) | PyTorch to LiteRT with PT2E quantization |
| Qualcomm AI Runtime: quantization | Qualcomm | [docs.qualcomm.com](https://docs.qualcomm.com/bundle/publicresource/80-63442-10/topics/quantization.md) | HTP fixed-point scheme, bit-widths, overrides |
| AIMET | Qualcomm | [github.com/quic/aimet](https://github.com/quic/aimet) | QuantSim, CLE, AdaRound, encodings export |
| Brevitas | AMD | [github.com/Xilinx/brevitas](https://github.com/Xilinx/brevitas) | Composable quantizers, QONNX/QCDQ export |
| FINN | AMD | [github.com/Xilinx/finn](https://github.com/Xilinx/finn) | Dataflow FPGA compilation, streamlining |
| Intel Neural Compressor | Intel | [github.com/intel/neural-compressor](https://github.com/intel/neural-compressor) | APIs, accuracy-driven tuning, weight-only algorithms |
| Vela compiler | Arm | [gitlab.arm.com — ethos-u-vela](https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-vela) | Ethos-U compilation, supported ops, CPU fallback |
| CMSIS-NN | Arm | [github.com/ARM-software/CMSIS-NN](https://github.com/ARM-software/CMSIS-NN) | int8/int16 Cortex-M kernels |
| DRP-AI TVM | Renesas | [renesas-rz.github.io/rzv_drp-ai_tvm](https://renesas-rz.github.io/rzv_drp-ai_tvm) | FP16 vs INT8 by device, partitioning |
| DRP-AI3 white paper | Renesas | [renesas.com](https://www.renesas.com/en/document/whp/next-generation-highly-power-efficient-ai-accelerator-drp-ai3-10x-faster-embedded-processing) | The move from FP16 to INT8 |
| Hailo quantization scheme | Hailo | [hailo.ai](https://hailo.ai/developer-zone/training-and-support/hailo-quantization-scheme-2/) | Precision modes, model scripts |
| Core ML Tools optimization guide | Apple | [apple.github.io/coremltools](https://apple.github.io/coremltools/docs-guides/source/opt-quantization-overview.html) | Weight compression, W8A8, int8-int8 path on A17 Pro / M4 |
