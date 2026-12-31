---
title: "Chapter 20 — Detection and Segmentation"
description: "Why detectors and segmenters quantize worse than classifiers: box regression errors are absolute while IoU is relative, so small objects and strict IoU thresholds fail first; shared scales in concatenated outputs and necks; score tails; NMS and decoding kept in float; YOLO, SSD and DETR specifics; boundary pixels in segmentation; and evaluating with AP75, AP-small and boundary metrics rather than AP50 — with a from-scratch COCO-style AP measurement."
related:
  - { id: vision, why: "Detection and segmentation architectures in depth." }
  - { id: mo-eval, why: "Evaluating compressed models beyond a single headline metric." }
  - { id: mo-ptq, why: "The PTQ methods this chapter applies to dense prediction." }
---

[← Back to Table of Contents](./README.md)

# Chapter 20 — Detection and Segmentation

> *"A classifier has to get one answer right. A detector has to get the answer, the place and the size right — and quantization error is measured in pixels."*

<div class="rung" data-r="0" data-t="A thick crayon around a ladybug"></div>

## The thick crayon

You are asked to draw a box around every animal in a picture: an elephant and a ladybug. Your only crayon is thick — its line is as wide as the ladybug.

Around the elephant, the thick line is fine: the box is a little fat, but it clearly fits the elephant. Around the ladybug, the line is so thick that you can't tell where the box is. Is the ladybug inside? Half inside? The same crayon, the same wobble — but for small things it ruins the answer, and for big things nobody notices.

Quantizing a detector is like giving it a thick crayon. The network writes the box edges as numbers with a fixed step, so every edge can be off by a little. For a big object that "little" is nothing; for a tiny one it is everything. Colouring inside the lines is the same problem: the middle of each region is easy, and the mistakes all pile up along the edges.

<div class="rung" data-r="1" data-t="Where a detector is fragile"></div>

## Anatomy of a detector, by fragility

<div class="stack">
<div class="c2"><b>Backbone</b><span>a classifier CNN or ViT · Chapters 17–21 apply as is</span></div>
<div class="c4"><b>Neck (FPN / PAN)</b><span>upsample + concat across scales · shared-scale risk</span></div>
<div class="c5"><b>Box regression head</b><span>small dynamic range that matters in pixels · most sensitive</span></div>
<div class="c1"><b>Class / objectness head</b><span>scores whose ranking and tail feed mAP</span></div>
<div class="c6"><b>Decode + NMS</b><span>exp, divide, sort, IoU · kept in float</span></div>
</div>

Classification networks have one output that only has to be ranked correctly. A detector has three: a class score, an objectness or confidence score, and four box numbers — and the box numbers are judged by **intersection over union** (IoU) with the true box, a *relative* measure, while quantization error in the box is *absolute*. The lab shows the consequence.

<div class="lab" data-lab="iou"><noscript>Interactive: IoU between a float box and its quantized version against object size, for absolute-pixel and anchor-relative box encodings.</noscript></div>

<div class="mapping">
<div class="m-h"><span>In the story</span><span></span><span>In the detector</span></div>
<div><span class="m-s">the thickness of the crayon</span><span class="m-a">→</span><span class="m-t">the quantization step of the box output</span></div>
<div><span class="m-s">the ladybug</span><span class="m-a">→</span><span class="m-t">a small object (COCO: area below 32 × 32 pixels)</span></div>
<div><span class="m-s">"is it inside the box?"</span><span class="m-a">→</span><span class="m-t">IoU ≥ 0.5, or the stricter 0.75</span></div>
<div><span class="m-s">colouring along the lines</span><span class="m-a">→</span><span class="m-t">boundary pixels in segmentation</span></div>
</div>

<div class="rung" data-r="2" data-t="Why detectors quantize worse, part by part"></div>

## Regression heads: absolute error, relative judge

A box head that outputs pixel coordinates over a 640-pixel image, quantized to INT8 with one scale, has a step of $640/255 \approx 2.5$ pixels, so each coordinate is off by up to 1.25 pixels. For a 300-pixel object that is invisible. For an 8-pixel object it is 15% of the width per edge. Rung 3 derives how IoU depends on the ratio of error to size and measures the effect on AP.

The fix is the one most detectors already use for training reasons: **predict offsets relative to an anchor or grid cell, normalized by its size**, and decode to pixels in float after the quantized head. The quantization step then scales with the object, and small objects get small absolute errors. SSD's encoded offsets (with its "variance" scaling), YOLO's grid-relative centres and log-scale sizes, and YOLOv8's distribution-over-bins (DFL) heads are all relative encodings — as long as the decode runs after dequantization.

## The score head and its tail

COCO-style mAP integrates the precision–recall curve all the way down to very low confidences (evaluation typically keeps detections above 0.001). Two things therefore matter about scores:

- **Ranking.** AP depends only on the order of scores across detections. Quantization that creates ties or reorders close scores changes AP; a monotonic quantizer with enough levels does not.
- **The tail.** Low-confidence true positives still add recall at the bottom of the curve. A scale that rounds every score below one step to zero removes them.

With scores in their own [0, 1] tensor at INT8 (step 1/255), neither effect is measurable in rung 3. They become catastrophic when scores **share a scale** with something large.

## Shared scales: the concatenated output

Many exported detectors concatenate box coordinates and scores into one output tensor — `[x, y, w, h, obj, cls...]` per anchor. If that tensor is quantized with one scale, its range is set by the box coordinates (hundreds of pixels), the step is several pixels, and **every score rounds to zero**. This is the classic failure of naive INT8 YOLO exports. YOLOv5's TensorFlow export normalizes box coordinates to [0, 1] for exactly this reason; the general fixes are to quantize boxes and scores as separate outputs, or to leave the final concatenation and decode in float.

The same shared-scale problem appears inside the **neck**: FPN and PAN concatenate upsampled deep features with shallow ones, and their ranges differ ([Chapter 17](./17_cnn_quantization_anatomy.md)).

## NMS and box decode stay in float

Decoding (exponentials, multiplications by anchor sizes and strides) and non-maximum suppression (sorting, pairwise IoU, data-dependent output counts) are cheap, irregular and numerically delicate. Every mainstream toolchain runs them in float: TFLite's `TFLite_Detection_PostProcess` custom op dequantizes its inputs, TensorRT uses the EfficientNMS plugin, and most NPU flows run post-processing on the CPU. Quantize up to the head outputs and stop.

## Architecture specifics

| Family | What breaks | Fix | INT8 PTQ outlook | Choose this when |
|---|---|---|---|---|
| **YOLO (v5–v11 class)** | concatenated box/score output; SiLU; PAN concats; DFL head's 16-bin softmax | separate or normalized outputs; decode + NMS in float; ReLU variants for NPUs; QAT for INT8 on hard targets | good once outputs are separated | Real-time detection on GPU or NPU |
| **SSD / SSDLite + MobileNet** | depthwise backbone (Ch. 17); many small heads | per-channel weights; TFLite post-process op | the original INT8 mobile detector; good | Microcontroller and phone detection |
| **Two-stage (Faster R-CNN)** | RoI pooling/align; second-stage box refinement | keep RoIAlign and the proposal stage in float | backbone fine; heads moderate | Accuracy over latency |
| **DETR, RT-DETR** | LayerNorm, softmax attention, deformable sampling via `grid_sample` | ViT recipes (Ch. 21); keep sampling ops in float; often QAT | harder; transformer issues plus box regression | NMS-free detection |

## Segmentation and the boundary pixels

A segmentation network assigns a class to every pixel by taking an argmax over per-pixel logits. Argmax is unchanged by any monotonic quantization **unless two logits are within one quantization step of each other** — which happens exactly at class boundaries, where the network is choosing between two classes. Interior pixels are safe; boundary pixels flip. Rung 3 measures it: almost every flipped pixel lies within two pixels of a boundary.

Consequences: mIoU, which averages over all pixels, understates the damage; **boundary metrics** (Boundary IoU, boundary F-score) show it. Thin structures (poles, wires, lane markings) consist mostly of boundary and suffer most. Decoder upsampling and skip concatenations (U-Net, DeepLab's decoder) are the shared-scale points to watch.

## Evaluating with mAP and IoU

| Metric | What it sees | Sensitivity to quantization | Choose this when |
|---|---|---|---|
| **AP50** | detections roughly in the right place | low: hides box error | Never as the only number |
| **AP75** | tight boxes | high: falls first under box error | Always report alongside AP50 |
| **AP (0.50:0.95)** | the COCO average | medium | The headline number |
| **AP-small** | objects below 32 × 32 px | highest | Any detector with small objects |
| **Per-class AP / confusion** | the class decision | like top-1 | Checking the class head |
| **mIoU** | per-pixel class agreement | low: interior pixels dominate | Segmentation headline |
| **Boundary IoU / F-score** | pixels near edges | high | Segmentation with thin structures |

A quantized detector can keep its AP50 and its class decisions intact and lose ten points of AP75 and AP-small. If the evaluation reports only AP50, or only a classification-style metric, that loss is invisible.

<div class="rung" data-r="3" data-t="IoU under quantization, derived and measured"></div>

## How IoU depends on the error-to-size ratio

Shift a $w \times w$ box horizontally by $\delta$. The intersection is $(w - \delta)\,w$ and the union is $2w^2 - (w - \delta)\,w = (w + \delta)\,w$, so

$$\mathrm{IoU} = \frac{w - \delta}{w + \delta} \approx 1 - \frac{2\delta}{w}.$$

Errors in both dimensions roughly add: $\mathrm{IoU} \approx 1 - 2\delta_x/w - 2\delta_y/h$. With an absolute quantization step $\Delta$, each coordinate's error is up to $\Delta/2$, so the IoU loss scales as $\Delta/w$: **it is set by the ratio of step to object size**. Passing IoU ≥ 0.75 requires $\delta/w \lesssim 1/7$ in one dimension, about $1/14$ with error in both. With $\Delta = 2.5$ pixels (INT8 over 640 px), an 8-pixel object sits right at that limit; a 32-pixel object has four times the margin. With anchor-relative encoding the step is a fixed fraction of the anchor, so $\Delta/w$ is roughly constant across sizes.

## Measuring AP

The first snippet builds a synthetic detection set (400 images, 1–8 objects of 8–320 pixels, a "float detector" that finds 90% of objects with size-relative noise, plus low-scoring false positives) and computes COCO-style 101-point AP at IoU 0.50, 0.75 and averaged over 0.50:0.95, overall and by object size. It then quantizes the head's outputs in five ways.

<details class="code-fold" markdown="1">
<summary>COCO-style AP under quantized box and score outputs (70 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
S = 640                                                    # input resolution

# Synthetic detection set: ground truth, and a "float detector" that finds 90% of objects with size-relative noise
imgs = []
for _ in range(400):
    n = rng.integers(1, 9); size = np.exp(rng.uniform(np.log(8), np.log(320), n)); ar = np.exp(0.3 * rng.standard_normal(n))
    w, h = size * ar, size / ar; cx, cy = rng.uniform(w / 2, S - w / 2), rng.uniform(h / 2, S - h / 2)
    gt = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    hit = rng.random(n) < 0.9; m = hit.sum()
    pcx, pcy = cx[hit] + 0.05 * w[hit] * rng.standard_normal(m), cy[hit] + 0.05 * h[hit] * rng.standard_normal(m)
    pw, ph = w[hit] * np.exp(0.07 * rng.standard_normal(m)), h[hit] * np.exp(0.07 * rng.standard_normal(m))
    fp = rng.poisson(4); fs = np.exp(rng.uniform(np.log(8), np.log(200), fp)); fx, fy = rng.uniform(0, S, (2, fp))
    cxs, cys = np.r_[pcx, fx], np.r_[pcy, fy]; ws, hs = np.r_[pw, fs], np.r_[ph, fs]
    score = np.r_[rng.beta(6, 2, m), rng.beta(1.2, 8, fp)]
    imgs.append((gt, np.stack([cxs, cys, ws, hs], 1), score))

def iou(a, b):                                             # pairwise IoU of xyxy boxes
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]); I = ix * iy
    return I / (ar(a)[:, None] + ar(b)[None, :] - I)
def ap(dets, thr, lo=0, hi=1e9):                           # COCO-style 101-point AP for one class, GT size range [lo, hi)
    recs, n_gt = [], 0
    for gt, box, sc in dets:
        keep_gt = (np.sqrt((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])) >= lo) & (np.sqrt((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])) < hi)
        n_gt += keep_gt.sum(); order = np.argsort(-sc, kind="stable"); used = np.zeros(len(gt), bool)
        M = iou(box[order], gt) if len(gt) and len(box) else np.zeros((len(box), len(gt)))
        for k, i in enumerate(order):
            j = np.argmax(np.where(used, -1, M[k])) if len(gt) else -1
            if j >= 0 and M[k, j] >= thr and not used[j]:
                used[j] = True
                if keep_gt[j]: recs.append((sc[i], 1))
            else:
                a = np.sqrt((box[i, 2] - box[i, 0]) * (box[i, 3] - box[i, 1]))
                if lo <= a < hi: recs.append((sc[i], 0))
    if not recs: return 0.0
    r = np.array(sorted(recs, key=lambda t: -t[0])); tp = np.cumsum(r[:, 1]); prec = tp / np.arange(1, len(r) + 1); rec = tp / n_gt
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return np.mean([prec[rec >= t].max() if (rec >= t).any() else 0 for t in np.linspace(0, 1, 101)])
def coco(dets, lo=0, hi=1e9): return np.mean([ap(dets, t, lo, hi) for t in np.arange(0.5, 0.96, 0.05)])

def q(x, lo, hi, b=8): s = (hi - lo) / (2 ** b - 1); return np.clip(np.round((x - lo) / s), 0, 2 ** b - 1) * s + lo
def xyxy(c): return np.stack([c[:, 0] - c[:, 2] / 2, c[:, 1] - c[:, 3] / 2, c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] / 2], 1)
def variant(kind, b=8):
    out = []
    for gt, c, sc in imgs:
        if kind == "float": box, s2 = xyxy(c), sc
        elif kind == "pixels":                             # head writes absolute pixel coordinates, one scale for [0, 640]
            box, s2 = q(xyxy(c), 0, S, b), sc
        elif kind == "anchor":                             # head writes anchor-relative offsets; decode in float
            st = 2.0 ** np.clip(np.round(np.log2(c[:, 2:].mean(1) / 4)), 3, 5)[:, None]          # stride 8/16/32 by size
            ax, anc = np.floor(c[:, :2] / st) * st + st / 2, 4 * st                              # grid cell and anchor size
            d = np.c_[(c[:, :2] - ax) / anc, np.log(c[:, 2:] / anc)]
            dq = q(d, -2.5, 2.5, b); box, s2 = xyxy(np.c_[ax + dq[:, :2] * anc, np.exp(dq[:, 2:]) * anc]), sc
        elif kind == "concat":                             # boxes (pixels) and scores concatenated into ONE quantized output
            box, s2 = q(xyxy(c), 0, S, b), q(sc, 0, S, b)
        elif kind == "split":                              # scores quantized in their own [0, 1] tensor
            box, s2 = q(xyxy(c), 0, S, b), q(sc, 0, 1, b)
        keep = s2 > 0.001                                  # the usual evaluation confidence threshold
        out.append((gt, box[keep], s2[keep]))
    return out

print(f"{'box head output':34s}{'AP50':>7s}{'AP75':>7s}{'AP':>7s}{'AP small':>10s}{'AP large':>10s}")
for name, kind, b in (("float", "float", 8), ("INT8 pixels", "pixels", 8), ("INT8 anchor offsets", "anchor", 8),
                      ("INT6 pixels", "pixels", 6), ("INT6 anchor offsets", "anchor", 6),
                      ("INT8 pixels + scores, own tensor", "split", 8), ("INT8 boxes+scores in one tensor", "concat", 8)):
    d = variant(kind, b)
    print(f"{name:34s}{ap(d, .5):7.3f}{ap(d, .75):7.3f}{coco(d):7.3f}{coco(d, 0, 32):10.3f}{coco(d, 96):10.3f}")
```

```text
box head output                      AP50   AP75     AP  AP small  AP large
float                               0.900  0.705  0.577     0.571     0.592
INT8 pixels                         0.900  0.571  0.526     0.463     0.593
INT8 anchor offsets                 0.900  0.689  0.571     0.563     0.589
INT6 pixels                         0.631  0.207  0.277     0.073     0.580
INT6 anchor offsets                 0.899  0.537  0.512     0.451     0.570
INT8 pixels + scores, own tensor    0.900  0.571  0.527     0.463     0.593
INT8 boxes+scores in one tensor     0.000  0.000  0.000     0.000     0.000
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>INT8 pixel-coordinate boxes leave AP50 untouched (0.900) and AP-large untouched (0.592 → 0.593) but cut AP75 from 0.705 to 0.571 and AP-small from 0.571 to 0.463. Anchor-relative offsets at the same 8 bits stay within about one point of float everywhere. At 6 bits, pixel coordinates destroy small objects (AP-small 0.073) while anchor offsets keep 0.451. Scores in their own INT8 tensor cost nothing measurable; scores concatenated with pixel boxes in one tensor round to zero and AP becomes 0.</div>

## Boundary pixels in segmentation

The second snippet builds a 256 × 256, 6-class logit map from smooth random fields plus pixel noise, with some confident regions that widen the logit range, quantizes the logits per tensor, and compares the argmax with the float one.

<details class="code-fold" markdown="1">
<summary>Where segmentation errors land (23 lines)</summary>

```python
import numpy as np
rng = np.random.default_rng(0)
H = W = 256; C = 6
def smooth(x, k=12):                                       # cheap Gaussian-like blur by repeated box filtering
    for _ in range(3):
        x = np.cumsum(np.pad(x, ((k, k), (0, 0)), mode="wrap"), 0); x = (x[2 * k:] - x[:-2 * k]) / (2 * k)
        x = np.cumsum(np.pad(x, ((0, 0), (k, k)), mode="wrap"), 1); x = (x[:, 2 * k:] - x[:, :-2 * k]) / (2 * k)
    return x
f = np.stack([smooth(rng.standard_normal((H, W))) for _ in range(C)])
logits = 4 * f / f.std() + 0.2 * rng.standard_normal((C, H, W))                # smooth class evidence + pixel noise
logits[0] += 6 * (f[0] > 2 * f[0].std())                   # confident regions of one class widen the logit range
ref = logits.argmax(0)
edge = np.zeros((H, W), bool)                              # pixels within 2 px of a class boundary
for dy in range(-2, 3):
    for dx in range(-2, 3): edge |= np.roll(np.roll(ref, dy, 0), dx, 1) != ref
def miou(a, b): return np.mean([((a == c) & (b == c)).sum() / max(((a == c) | (b == c)).sum(), 1) for c in range(C)])
print(f"{edge.mean():.1%} of pixels lie within 2 px of a boundary")
for bits in (8, 6, 4):
    lo, hi = logits.min(), logits.max(); s = (hi - lo) / (2 ** bits - 1)
    pred = (np.round((logits - lo) / s)).argmax(0)          # argmax over quantized logits (ties -> lowest class)
    flip = pred != ref
    print(f"INT{bits} logits (step {s:.3f}): {flip.mean():6.2%} pixels flip, {flip[edge].sum() / max(flip.sum(), 1):6.1%} of them "
          f"near a boundary | mIoU vs float {miou(pred, ref):.4f} | boundary-pixel accuracy {(~flip[edge]).mean():.2%}")
```

```text
31.9% of pixels lie within 2 px of a boundary
INT8 logits (step 0.133):  0.83% pixels flip,  99.6% of them near a boundary | mIoU vs float 0.9818 | boundary-pixel accuracy 97.41%
INT6 logits (step 0.537):  3.74% pixels flip,  98.8% of them near a boundary | mIoU vs float 0.9206 | boundary-pixel accuracy 88.42%
INT4 logits (step 2.255): 14.92% pixels flip,  80.5% of them near a boundary | mIoU vs float 0.7223 | boundary-pixel accuracy 62.35%
```

</details>

<div class="callout check"><span class="ct">Numerical check</span>At INT8, 0.8% of pixels flip and 99.6% of those lie within 2 px of a boundary: mIoU is 0.982 while boundary-pixel accuracy is 97.4%. At INT6, 3.7% flip (still 98.8% at boundaries). Only at INT4, with a step of 2.3 logits, do interior pixels start to flip. mIoU reports a fraction of the boundary damage.</div>

<div class="rung" data-r="4" data-t="Quantizing a detector in practice"></div>

## The detector recipe

1. **Cut the graph at the head outputs.** Decode and NMS run in float (or in the target's post-processing op).
2. **Separate the outputs.** Boxes, objectness and class scores each get their own quantized tensor, or boxes are normalized to [0, 1] before any concatenation.
3. **Use relative box encodings**, decoded after dequantization.
4. **Calibrate with the deployment preprocessing**, including letterboxing and padding values, on images with the deployment's object-size distribution.
5. **Escalate as in [Chapter 18](./18_cnn_ptq_practice.md)**, with the head's last convolutions as the first candidates for 16-bit activations or float fallback.
6. **Evaluate AP50, AP75, AP and AP-small** against the float model on the same preprocessing; for segmentation, mIoU and a boundary metric.

```python
# no-run — Ultralytics INT8 exports with calibration data
from ultralytics import YOLO
model = YOLO("yolo11n.pt")
model.export(format="engine", int8=True, data="coco.yaml")    # TensorRT, calibrated on the dataset's images
model.export(format="tflite", int8=True, data="coco.yaml")    # TFLite full-integer
model.export(format="openvino", int8=True, data="coco.yaml")  # OpenVINO via NNCF
```

```python
# no-run — evaluate the quantized model the way it will be judged
metrics = YOLO("yolo11n_int8.engine").val(data="coco.yaml")
print(metrics.box.map50, metrics.box.map75, metrics.box.map)   # AP50, AP75, AP50-95
```

<div class="callout pitfall"><span class="ct">Detection and segmentation pitfalls</span><ul><li><b>Reporting AP50 only.</b> It hides box-precision loss; always add AP75 and AP-small.</li><li><b>Quantizing the concatenated output.</b> Boxes in pixels and scores in [0, 1] cannot share an INT8 scale.</li><li><b>Different letterbox padding</b> in calibration and deployment changes the range of the first layers.</li><li><b>Mosaic and other heavy augmentations in calibration data.</b> They produce object scales and contexts deployment never sees.</li><li><b>NMS thresholds tuned on the float model.</b> Quantization shifts score distributions slightly; re-check the confidence threshold at deployment.</li></ul></div>

<div class="rung" data-r="5" data-t="Where dense-prediction quantization is going"></div>

## Open directions

- **Task-aware reconstruction.** Block reconstruction (BRECQ-style) that weights errors in the box head more heavily, or reconstructs against IoU rather than MSE, targets the part of the network that matters for AP.
- **Quantized DETRs.** Detection transformers combine ViT quantization problems with box regression; dedicated methods such as Q-DETR (CVPR 2023) use distillation of the query distribution to keep low-bit DETRs usable.
- **Promptable and open-vocabulary segmenters.** Models like SAM have attention distributions and mask decoders that need ViT-style treatment; post-training methods specific to them (PTQ4SAM, CVPR 2024) have appeared.
- **INT4 at the edge.** W4A8 detectors on NPUs push box heads to the bit limit where relative encodings and 16-bit head activations stop being optional.

<div class="callout frontier"><span class="ct">Open question</span>Most quantization papers still report classification accuracy. Whether a method that is better on ImageNet top-1 is also better on AP75 and AP-small is not something the literature checks systematically — and the measurements here show the two can diverge completely.</div>

<div class="rung-end"></div>

## Key Takeaways

- Box errors from quantization are absolute; IoU is relative. The damage scales with step/object-size, so small objects and strict IoU thresholds fail first.
- Use anchor-relative box encodings and decode in float; keep NMS in float.
- Never quantize boxes in pixels and scores in [0, 1] with one shared scale — split the outputs or normalize the boxes.
- In segmentation, quantization errors land almost entirely on boundary pixels; mIoU understates them.
- Evaluate AP50, AP75, AP and AP-small (and boundary metrics for segmentation) against the float model.

## Check yourself

<details class="check"><summary>Why can AP50 stay unchanged while AP75 falls by more than ten points?</summary><p>Quantized box coordinates are off by a fraction of a step. That rarely drops IoU below 0.5 but often drops it below 0.75, especially for small objects, so detections still count as correct at the loose threshold and fail at the strict one.</p></details>

<details class="check"><summary>A YOLO model exported to INT8 TFLite detects nothing. What is the first thing to check?</summary><p>Whether boxes (in pixels) and scores (in [0, 1]) are concatenated into one quantized output with a single scale. If so, every score rounds to zero; split the outputs or normalize the boxes to [0, 1].</p></details>

<details class="check"><summary>Why do segmentation errors concentrate at class boundaries?</summary><p>Argmax only changes when two class logits are within one quantization step of each other, and that happens where the network is choosing between two classes — at boundaries.</p></details>

## References

| Source | Authors / Org, Year | Link | What this chapter takes from it |
|--------|--------------------|------|--------------------------------|
| Microsoft COCO: Common Objects in Context | Lin et al., 2014 | [arXiv:1405.0312](https://arxiv.org/abs/1405.0312) | AP at IoU 0.50:0.95, size breakdowns |
| SSD: Single Shot MultiBox Detector | Liu et al., 2016 | [arXiv:1512.02325](https://arxiv.org/abs/1512.02325) | Anchor-relative box encoding |
| Feature Pyramid Networks for Object Detection | Lin et al., 2017 | [arXiv:1612.03144](https://arxiv.org/abs/1612.03144) | The multi-scale neck and its concatenations |
| Generalized Focal Loss | Li et al., 2020 | [arXiv:2006.04388](https://arxiv.org/abs/2006.04388) | Distribution focal loss box heads (used by YOLOv8+) |
| End-to-End Object Detection with Transformers (DETR) | Carion et al., 2020 | [arXiv:2005.12872](https://arxiv.org/abs/2005.12872) | NMS-free transformer detection |
| DETRs Beat YOLOs on Real-time Object Detection (RT-DETR) | Zhao et al., 2023 | [arXiv:2304.08069](https://arxiv.org/abs/2304.08069) | Real-time DETR |
| Boundary IoU: Improving Object-Centric Image Segmentation Evaluation | Cheng et al., 2021 | [arXiv:2103.16562](https://arxiv.org/abs/2103.16562) | Boundary-sensitive segmentation metrics |
| Ultralytics export modes | Ultralytics | [docs.ultralytics.com](https://docs.ultralytics.com/modes/export/) | INT8 export with calibration data |
| EfficientNMS plugin | NVIDIA | [github.com/NVIDIA/TensorRT](https://github.com/NVIDIA/TensorRT/tree/main/plugin/efficientNMSPlugin) | NMS as a float plugin in TensorRT |
