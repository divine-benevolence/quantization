---
title: "Appendix C — Method Index"
description: "Every quantization method in the book in one master table, rendered from the same data file that drives the method-space lab and assets/data/methods.json: year, authors, class, which tensors it quantizes, bits, calibration needs, granularity, hardware, tooling, the chapter that explains it and the paper — grouped by family, counted by target, and related to one another as special cases."
wide: true
related:
  - { id: mo-atlas, why: "The 99 optimization techniques of the companion atlas, quantization among them." }
  - { id: mo-landscape, why: "Where these methods sit among all optimization techniques." }
---

[← Back to Table of Contents](./README.md)

# Appendix C — Method Index

> *"Every method in the book, in one table. If a chapter disagrees with this page, the chapter is wrong."*

## How to read this index

Every row comes from one record in `_data/methods.yml`, the book's single source of method metadata. The same records produce [`assets/data/methods.json`](assets/data/methods.json) for tools and agents, and the six-axis method space below. Columns:

| Column | Meaning |
|---|---|
| **Quantizes** | W = weights, WA = weights and activations, KV = key/value cache, WAKV = all three, G = gradients and training tensors |
| **Bits** | The bit-widths the method targets; formats list their element width |
| **Calibration** | What data it needs: none, statistics, a calibration set, reconstruction data, or training |
| **Granularity** | Who shares a scale ([Chapter 4](./04_granularity.md)) |
| **Chapter** | Where the method is explained, derived and measured |

<div class="lab" data-lab="axes"><noscript>Interactive: every method in the book as a line across data, timing, activations, grid, bits and transforms.</noscript></div>

<div class="facts">
<div><b>{{ site.data.methods | size }}</b><span>methods indexed</span></div>
<div><b>{{ site.data.methods | where: "target", "W" | size }}</b><span>weight-only</span></div>
<div><b>{{ site.data.methods | where: "target", "WA" | size }}</b><span>weights and activations</span></div>
<div><b>{{ site.data.methods | where: "target", "KV" | size | plus: 0 }} + {{ site.data.methods | where: "target", "WAKV" | size }}</b><span>KV-only + full-stack (W, A and KV)</span></div>
<div><b>{{ site.data.methods | where: "family", "qat" | size }}</b><span>need training or fine-tuning</span></div>
</div>

{% assign fams = "ptq|Calibration-based PTQ, data-free methods and mixed-precision search;recon|Reconstruction-based PTQ;transform|Equivalent transforms: equalization, smoothing, rotation;qat|Quantization-aware training, distillation and quantized fine-tuning;format|Number formats and format recipes;codebook|Non-uniform grids, codebooks and KV-cache schemes" | split: ";" %}
{% for f in fams %}{% assign parts = f | split: "|" %}{% assign rows = site.data.methods | where: "family", parts[0] | sort: "year" %}
## {{ parts[1] }}

<table class="mtable">
<thead><tr><th>Method</th><th>Year</th><th>Quantizes</th><th>Bits</th><th>Calibration</th><th>Granularity</th><th>Runs on · tooling</th><th>Ch</th></tr></thead>
<tbody>
{% for m in rows %}<tr><td>{% if m.link != "" %}<a href="{{ m.link }}"><b>{{ m.name }}</b></a>{% else %}<b>{{ m.name }}</b>{% endif %} <span class="mt-a">{{ m.authors }} · {{ m.class }}</span><small>{{ m.what }}</small></td><td>{{ m.year }}</td><td>{{ m.target }}</td><td>{{ m.bits }}</td><td>{{ m.calib }}</td><td>{{ m.gran }}</td><td>{{ m.hw }}<span class="mt-a">{{ m.tools }}</span></td><td><a href="{{ m.ch }}.html">{{ m.ch | split: "_" | first | plus: 0 }}</a></td></tr>
{% endfor %}</tbody>
</table>
{% endfor %}

## Methods that are special cases of other methods

Many methods are another method with one choice fixed. Knowing the relations makes the table shorter than it looks.

| Method | Is | With |
|---|---|---|
| Round-to-nearest | GPTQ | the Hessian replaced by the identity: no error feedback ([Chapter 24](./24_gptq.md)) |
| GPTQ | OBQ | an arbitrary fixed column order and lazy batched Cholesky updates instead of greedy order |
| OBQ | Optimal Brain Surgeon | the pruning constraint replaced by "round to the grid" ([Chapter 11](./11_reconstruction_ptq.md)) |
| LSQ+ | LSQ | a learnable offset (zero-point) added ([Chapter 12](./12_qat_foundations.md)) |
| TQT | LSQ | scales restricted to powers of two, learned in log space |
| AWQ | SmoothQuant | applied to weight-only quantization, with α searched per layer on output error ([Chapter 25](./25_awq.md)) |
| DFQ's cross-layer equalization | SmoothQuant | between two weight layers across a ReLU, with no data ([Chapter 10](./10_data_free_quantization.md)) |
| SpinQuant | QuaRot | the random rotations replaced by learned ones (Cayley SGD) ([Chapter 27](./27_rotation_methods.md)) |
| NF4 | a codebook | whose 16 levels are Gaussian quantiles, with block absmax scales ([Chapter 16](./16_nonuniform_and_codebook.md)) |
| MXFP4 and NVFP4 | block FP4 | with E8M0 scales per 32 (MX) or E4M3 scales per 16 plus a tensor scale (NVFP4) ([Chapter 29](./29_fp8_and_fp4.md)) |
| QTIP | QuIP# | the lattice codebook replaced by a trellis code ([Chapter 30](./30_extreme_low_bit.md)) |
| GGUF K-quants | group quantization | with two-level scales (6-bit sub-block scales under an FP16 super-scale) ([Chapter 36](./36_gguf_part2.md)) |
| imatrix-weighted quantization | AWQ's and GPTQ's statistic | used as per-element weights in the scale search (the diagonal of GPTQ's Hessian) |
| KIVI | group quantization | applied per channel to keys and per token to values, with a full-precision recent window ([Chapter 31](./31_kv_cache_quantization.md)) |
| QLoRA | LoRA | on a frozen NF4 base with double-quantized scales ([Chapter 32](./32_quantized_finetuning.md)) |

## Machine-readable

```text
GET {{ site.url }}{{ site.baseurl }}/assets/data/methods.json
```

Each record carries the fields of the table plus its coordinates on the six axes of [Chapter 8](./08_method_taxonomy.md) — data, timing, activations, grid, bits and transforms. To add a method, add one record to `_data/methods.yml`: this page, the JSON file and the lab update together.
