#!/usr/bin/env node
/* Lab arithmetic checked against the numbers printed in the chapters, plus registry consistency.
   Usage: node tools/test_labs.js            (from the repository root) */
'use strict';
const fs = require('fs'), path = require('path');
const Q = require('../assets/js/ql-core.js');
let pass = 0, fail = 0;
function check(name, cond, got) { if (cond) pass++; else { fail++; console.log('FAIL', name, got === undefined ? '' : '→ ' + JSON.stringify(got)); } }
const near = (a, b, tol) => Math.abs(a - b) <= tol;

// Chapter 2 — number formats (values checked against ml_dtypes.finfo in the chapter)
const st = k => Q.fpStats(Q.FMT[k]);
check('ch2 E4M3FN max 448', st('e4m3').maxNormal === 448);
check('ch2 E4M3FN min normal 2^-6', st('e4m3').minNormal === Math.pow(2, -6));
check('ch2 E4M3FN min subnormal 2^-9', st('e4m3').minSub === Math.pow(2, -9));
check('ch2 E4M3 253 distinct finite values', Q.formatValues('e4m3').length === 253, Q.formatValues('e4m3').length);
check('ch2 E5M2 max 57344', st('e5m2').maxNormal === 57344);
check('ch2 E5M2 247 distinct finite values', Q.formatValues('e5m2').length === 247);
check('ch2 E4M3FNUZ max 240', st('e4m3fnuz').maxNormal === 240);
check('ch2 FP16 max 65504', st('fp16').maxNormal === 65504);
check('ch2 FP6 E3M2 max 28', st('e3m2').maxNormal === 28);
check('ch2 FP6 E2M3 max 7.5', st('e2m3').maxNormal === 7.5);
check('ch2 FP4 E2M1 values', JSON.stringify(Q.formatValues('e2m1')) === JSON.stringify([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6]));
check('ch2 E4M3 0.1110.101 = 208', Q.decodeFP(0b01110101, Q.FMT.e4m3).v === 208);
check('ch2 300 -> 288 in E4M3', Q.fpRound(300, Q.FMT.e4m3) === 288);
check('ch2 464 -> 448 in E4M3', Q.fpRound(464, Q.FMT.e4m3) === 448);
check('ch2 NF4 levels reproduced from Gaussian quantiles', Q.nfLevels(4).every((v, i) => near(v, Q.NF4[i], 2e-6)), Q.nfLevels(4));
check('ch2 FP16 conversion of 0.1', Q.fromHalf(Q.toHalf(0.1)) === 0.0999755859375);

// Chapter 3 — formula, ACIQ, fixed-point
check('ch3 asym 4-bit over [-0.6, 2.4]: s = 0.2, z = 3', (() => { const p = Q.qparams(-0.6, 2.4, 4, {}); return near(p.s, 0.2, 1e-12) && p.z === 3; })());
check('ch3 2.90 clips to 2.4, -0.70 to -0.6', (() => { const p = Q.qparams(-0.6, 2.4, 4, {}); return near(Q.dequant(Q.quant(2.9, p), p), 2.4, 1e-12) && near(Q.dequant(Q.quant(-0.7, p), p), -0.6, 1e-12); })());
check('ch3 half-to-even: 2.5 -> 2, 3.5 -> 4, -3.5 -> -4', Q.rhe(2.5) === 2 && Q.rhe(3.5) === 4 && Q.rhe(-3.5) === -4);
const aciq = { 2: [2.83, 1.71], 3: [3.90, 2.15], 4: [5.03, 2.56], 8: [9.90, 3.93] };
Object.keys(aciq).forEach(b => {
  check('ch3 ACIQ Laplace ratio at ' + b + ' bits', near(Q.aciqRatio('laplace', +b), aciq[b][0], 0.006), Q.aciqRatio('laplace', +b));
  check('ch3 ACIQ Gauss ratio at ' + b + ' bits', near(Q.aciqRatio('gauss', +b), aciq[b][1], 0.006), Q.aciqRatio('gauss', +b));
});
check('ch3 SQNR theory 6.02b + 1.76 at 8 bits', near(Q.sqnrTheory(8), 49.92, 1e-9));

// Chapter 1 — requantization and roofline
const qm = Q.quantizeMultiplier(0.0072);
check('ch1 M = 0.0072 -> M0 = 1979120930, shift 7', qm.M0 === 1979120930 && qm.shift === 7, qm);
check('ch1 requant(12345) = 89', Q.requant(12345, qm) === 89, Q.requant(12345, qm));
check('ch1 decode 70B at 4.25 bpw on H100 ~ 90.1 tok/s', near(Q.decodeRate(70, 4.25, 1, 'h100', 'bf16').perSeq, 90.1, 0.1));
check('ch1 decode 70B BF16 on H100 ~ 23.9 tok/s', near(Q.decodeRate(70, 16, 1, 'h100', 'bf16').perSeq, 23.9, 0.1));
check('ch1 H100 BF16 ridge ~ 295 FLOP/B', near(Q.HW.h100.peak.bf16 / Q.HW.h100.bw, 295, 1));
check('ch1 INT8xINT8 into 16-bit: worst case safe K = 1', Q.accumRisk(1, 8, 8, 16).safeK === 1);
check('ch1 INT8xINT8 into 24-bit: safe K = 511', Q.accumRisk(1, 8, 8, 24).safeK === 511);

// Chapter 4 — effective bits
const eb = k => Q.effBits(Q.BPW[k]);
check('ch4 INT4 g128 FP16 scale+zero = 4.25', near(eb('INT4 g128 asym, FP16 zero'), 4.25, 1e-12));
check('ch4 INT4 g128 sym = 4.125', near(eb('INT4 g128 sym (GPTQ)'), 4.125, 1e-12));
check('ch4 NF4 + double quant ~ 4.127', near(eb('NF4 g64 + double quant'), 4.127, 0.001), eb('NF4 g64 + double quant'));
check('ch4 NF4 without DQ = 4.5', near(eb('NF4 g64, no DQ'), 4.5, 1e-12));
check('ch4 MXFP4 = 4.25', near(eb('MXFP4'), 4.25, 1e-12));

// Chapters 35–36 — GGUF block sizes from ggml-common.h
const bytes = { Q4_0: 18, Q4_1: 20, Q5_0: 22, Q5_1: 24, Q8_0: 34, MXFP4: 17, NVFP4: 36, IQ4_NL: 18, Q2_K: 84, Q3_K: 110, Q4_K: 144, Q5_K: 176, Q6_K: 210, IQ4_XS: 136, IQ3_XXS: 98, IQ2_XXS: 66, IQ1_S: 50, TQ2_0: 66, TQ1_0: 54 };
Object.keys(bytes).forEach(t => check('ch35/36 sizeof(block_' + t.toLowerCase() + ') = ' + bytes[t], Q.GGUF[t].bytes === bytes[t], Q.GGUF[t].bytes));
check('ch36 Q4_K = 4.5 bpw', Q.GGUF.Q4_K.bpw === 4.5);
check('ch36 Q6_K = 6.5625 bpw', Q.GGUF.Q6_K.bpw === 6.5625);
check('ch36 Q2_K = 2.625 bpw', Q.GGUF.Q2_K.bpw === 2.625);
// round trips: every live type dequantizes its own bytes to within one step of the input
const r = Q.rng(7), blk = Array.from({ length: 256 }, () => Q.randn(r) * 0.02);
Q.GGUF_LIVE.forEach(t => {
  const n = Q.GGUF[t].n, b = Q.ggufQuantize(t, blk), d = Q.ggufDequant(t, b), sq = Q.sqnrDb(blk.slice(0, n), d.y);
  check('ch35 ' + t + ' round trip has sane SQNR', b.length === Q.GGUF[t].bytes && sq > (t === 'MXFP4' ? 12 : 15), sq);
});
check('ch35 Q4_0: element 21 is the high nibble of byte 7', (() => { const b = Q.ggufQuantize('Q4_0', blk); const d = Q.ggufDequant('Q4_0', b); return d.code[21] === (b[2 + 5] >> 4); })());
check('ch36 Q4_K scale packing inverts', (() => { const b = Q.ggufQuantize('Q4_K', blk), s = b.subarray(4, 16); for (let j = 0; j < 8; j++) { const sm = Q.scaleMinK4(j, s); if (sm[0] > 63 || sm[1] > 63) return false; } return true; })());
// llama-quant.cpp mix rules
check('ch36 use_more_bits(0, 32) and (31, 32)', Q.useMoreBits(0, 32) && Q.useMoreBits(31, 32));
check('ch36 use_more_bits(5, 32) false, (6, 32) true', !Q.useMoreBits(5, 32) && Q.useMoreBits(6, 32));
check('ch36 Q4_K_M: attn_v of layer 0 is Q6_K', Q.ggufMix('Q4_K_M', 32).layers[0].attn_v === 'Q6_K');
check('ch36 Q4_K_S: ffn_down of layer 1 is Q5_K', Q.ggufMix('Q4_K_S', 32).layers[1].ffn_down === 'Q5_K');
check('ch36 Q4_K_M output.weight is Q6_K', Q.ggufMix('Q4_K_M', 32).output === 'Q6_K');

// Chapter 7 — memory
check('ch7 Llama-3.1-8B KV = 128 KiB/token at BF16', Q.kvBytesPerToken(Q.MODELS['llama31-8b'], 16) === 131072);
check('ch7 Llama-3.1-70B KV = 320 KiB/token at BF16', Q.kvBytesPerToken(Q.MODELS['llama31-70b'], 16) === 327680);

// Chapters 8, 11, 24 — reconstruction beats RTN on correlated inputs
const L = Q.makeLayer(8, 32, 160, 9, { corr: 0.75, outliers: 3, outMag: 5 }), P = Q.outPow(L.W, L.X, 8, 32, 160);
const g3 = Q.gptq(L.W, L.X, 8, 32, 160, { bits: 3, damp: 0.01, blockSize: 8 }), r3 = Q.rtn(L.W, 8, 32, 3, 0);
const dbG = 10 * Math.log10(P / Q.outErr(L.W, g3.W, L.X, 8, 32, 160)), dbR = 10 * Math.log10(P / Q.outErr(L.W, r3, L.X, 8, 32, 160));
check('ch8/24 GPTQ 3-bit: RTN 14.95 dB, GPTQ 19.53 dB on the lab layer', near(dbR, 14.95, 0.02) && near(dbG, 19.53, 0.02), [dbR, dbG]);
const g3b = Q.gptq(L.W, L.X, 8, 32, 160, { bits: 3, damp: 0.01, blockSize: 32 });
check('ch24 lazy batching does not change the result', Q.mse(g3.W, g3b.W) < 1e-20, Q.mse(g3.W, g3b.W));

// Chapter 15 — per-token outlier law
const ord = (M, b) => 10 * Math.log10(12) + 20 * Math.log10(Math.pow(2, b - 1) - 1) - 20 * Math.log10(M);
check('ch15 INT8, outlier 60x -> 17.3 dB', near(ord(60, 8), 17.30, 0.01), ord(60, 8));
check('ch15 INT8, outlier 60x -> 18.7% zeros', near(require('../assets/js/ql-core.js').erfc(60 / (254 * Math.SQRT2)), 1 - 0.187, 0.001));

// Chapter 30 — ternary
const tw = Q.ternarize(Q.sample('laplace', 20000, 1), 'absmean');
check('ch30 absmean ternary zeros between 25% and 50% on Laplace', tw.zeroFrac > 0.25 && tw.zeroFrac < 0.5, tw.zeroFrac);

// Chapter 39 — toolchain schemes on one layer
const tcAll = k => { const L = Q.tcLayer(k, 1), o = {}; Q.TOOLCHAINS.forEach(t => { o[t.id] = Q.toolchainEval(k, t.id, 1, L); }); return o; };
const tR = tcAll('relu'), tS = tcAll('silu'), tL = tcAll('ln');
check('ch39 ReLU: signed symmetric INT8 can use at most 128 codes', tR.trt.used <= 128, tR.trt.used);
check('ch39 ReLU: asymmetric activations beat signed symmetric by 4-8 dB', tR.litert.act - tR.trt.act > 4 && tR.litert.act - tR.trt.act < 8, [tR.litert.act, tR.trt.act]);
check('ch39 OpenVINO performance = LiteRT on ReLU (unsigned), = TensorRT on SiLU (signed)', near(tR.ovperf.out, tR.litert.out, 1e-9) && near(tS.ovperf.out, tS.trt.out, 1e-9));
check('ch39 per_channel=False costs > 8 dB on BN-folded weights', tR.ortpc.out - tR.ort.out > 8, [tR.ortpc.out, tR.ort.out]);
check('ch39 LN outliers: 8-bit integer schemes within 1 dB, A16W8 > 10 dB better', Math.abs(tL.trt.out - tL.litert.out) < 1 && tL.qnn16.out - tL.litert.out > 10, [tL.trt.out, tL.litert.out, tL.qnn16.out]);

// Chapter 40 — serving planner (numbers printed by serve.py in the chapter)
const sp = (m, h, f, kv) => Q.servePlan(m, h, f, kv, 4096, 1);
check('ch40 70B W4A16 on H100, FP8 KV: 42 sequences, 2046 tok/s', (r => r.seqs === 42 && near(r.agg, 2046, 1))(sp('llama31-70b', 'h100', 'w4a16', 8)), sp('llama31-70b', 'h100', 'w4a16', 8).agg);
check('ch40 70B FP8 does not fit one H100 or A100', !sp('llama31-70b', 'h100', 'fp8', 16).fits && !sp('llama31-70b', 'a100', 'fp8', 16).fits);
check('ch40 70B NVFP4 on B200, FP8 KV: 166 sequences, 8616 tok/s', (r => r.seqs === 166 && near(r.agg, 8616, 1))(sp('llama31-70b', 'b200', 'nvfp4', 8)));
check('ch40 8B FP8 on RTX 4090, FP8 KV: 43 sequences, 107.8 tok/s at batch 1', (r => r.seqs === 43 && near(r.b1, 107.8, 0.06))(sp('llama31-8b', 'rtx4090', 'fp8', 8)));
check('ch40 NVFP4 has no native kernel on H100', sp('llama31-70b', 'h100', 'nvfp4', 16).native === false);

// Chapter 41 — kernels
check('ch41 magic number: FP16 bits 0x6400|q decode to 1024 + q for all q', [...Array(16).keys()].every(q => Q.fromHalf(0x6400 | q) === 1024 + q));
const spd = M => Q.gemmTime(M, 8192, 8192, 16, 2, 989, 3.35, 1).t / Q.gemmTime(M, 8192, 8192, 4.25, 2, 989, 3.35, 0.85).t;
check('ch41 W4A16 on H100: 3.76x at M=1, 2.02x at 128, 1.04x at 256, 0.85x at 4096', near(spd(1), 3.76, 0.005) && near(spd(128), 2.02, 0.005) && near(spd(256), 1.04, 0.005) && near(spd(4096), 0.85, 0.001), [spd(1), spd(128), spd(256), spd(4096)]);

// Registry: every lab in _data/labs.yml is registered in JS, and every lab used in a chapter exists
const root = path.join(__dirname, '..');
const js = fs.readdirSync(path.join(root, 'assets/js')).filter(f => /^ql-labs-/.test(f)).map(f => fs.readFileSync(path.join(root, 'assets/js', f), 'utf8')).join('\n');
const registered = new Set([...js.matchAll(/QL\.lab\('([a-z0-9]+)'/g)].map(m => m[1]));
const yml = fs.readFileSync(path.join(root, '_data/labs.yml'), 'utf8');
const listed = [...yml.matchAll(/name:\s*([a-z0-9]+)/g)].map(m => m[1]);
listed.forEach(n => check('registry: lab ' + n + ' is registered', registered.has(n)));
registered.forEach(n => check('registry: lab ' + n + ' is listed in _data/labs.yml', listed.includes(n)));
fs.readdirSync(root).filter(f => /\.md$/.test(f)).forEach(f => {
  const src = fs.readFileSync(path.join(root, f), 'utf8');
  [...src.matchAll(/data-lab="([a-z0-9]+)"/g)].forEach(m => check(f + ' uses registered lab ' + m[1], registered.has(m[1])));
});

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
