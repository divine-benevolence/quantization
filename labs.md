---
title: "The Lab Bench"
description: "Every interactive lab in the book in one place — 57 configurable instruments, from a ruler with too few marks to GPTQ's column-by-column update and a GGUF hex dump."
wide: true
---

[← Back to Table of Contents](./README.md)

# The Lab Bench

<p class="hh-dek">Fifty-seven instruments, each a small, exact model of one idea. Their arithmetic lives in pure functions in <code>assets/js/ql-core.js</code>, tested against the numbers printed in the chapters by <code>tools/test_labs.js</code>. Every lab has presets, guided experiments, a link button that encodes its exact configuration in the URL, and figure and data export. Each one also lives in its chapter, next to the text that explains it.</p>

<div class="bench">
{%- for lab in site.data.labs %}
<a href="#lab-{{ lab.name }}"><span class="wk">{{ lab.kind }} · ch {{ lab.ch | split: "_" | first }}</span><b>{{ lab.title }}</b>{{ lab.desc }}</a>
{%- endfor %}
</div>

{% for lab in site.data.labs %}
<div class="lab" data-lab="{{ lab.name }}" id="lab-{{ lab.name }}"><noscript>{{ lab.desc }}</noscript></div>
<p class="lab-note">From <a href="{{ lab.ch }}.html#lab-{{ lab.name }}">Chapter {{ lab.ch | split: "_" | first | plus: 0 }}</a>.</p>
{% endfor %}
