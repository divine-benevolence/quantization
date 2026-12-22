#!/usr/bin/env python3
"""Build the narrated Big Picture video from _data/bigpic.yml.

    python3 tools/build_video.py --kokoro DIR            # voice, captions, timeline, frames, final MP4
    python3 tools/build_video.py --kokoro DIR --audio    # voice, captions and timeline only (no frames)
    python3 tools/build_video.py --kokoro DIR --asr      # also transcribe the voice-over and report word errors

What it does
  1. Splits every `say` line of every scene into sentences and speaks each one with Kokoro-82M (voice
     am_michael, a US-English male voice) through kokoro-onnx. Acronyms are respelled for the voice only
     (SAY below); captions keep the written form. Clips are cached in tools/video/.cache/.
  2. Lays the clips on a timeline (a short lead-in per scene, pauses between sentences and lines, a tail),
     writes assets/video/big-picture.en.vtt (captions), assets/video/big-picture.chapters.vtt (scenes) and
     _data/bigpic_video.json (scene start times and the transcript, read by big_picture_video.md).
  3. Normalizes the narration to -16 LUFS with ffmpeg.
  4. Runs tools/render_video.js, which draws every frame in headless Chromium from tools/video/stage.html
     and the scenes in assets/js/ql-bigpic.js, and pipes them to ffmpeg.
  5. Muxes H.264 video and AAC audio into assets/video/big-picture.mp4 (+faststart, so it streams from
     GitHub Pages) and writes the poster image.

Needs: python packages kokoro-onnx, soundfile, numpy, PyYAML (and pocketsphinx for --asr); ffmpeg;
node with playwright. The model files kokoro-v1.0.onnx and voices-v1.0.bin come from the kokoro-onnx
releases (github.com/thewh1teagle/kokoro-onnx, tag model-files-v1.0); pass their folder with --kokoro.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np
import yaml

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CACHE = os.path.join(ROOT, "tools", "video", ".cache")
OUT = os.path.join(ROOT, "assets", "video")
VOICE, SPEED, SR = "am_michael", 1.06, 24000
LEAD, LEAD_FIRST, GAP_SENT, GAP_LINE, TAIL, TAIL_LAST = 0.6, 1.2, 0.28, 0.45, 0.75, 2.6

# Respellings for the voice only. Longest keys first; whole words only.
SAY = {
    "Q/DQ": "Q D Q", "DQ": "D Q", "GPTQ": "G P T Q", "AWQ": "A W Q", "GGUF": "G G U F", "QLoRA": "Q Lora",
    "NVFP4": "N V F P four", "MXFP4": "M X F P four", "NF4": "N F four", "BF16": "B F sixteen", "FP16": "F P sixteen",
    "FP32": "F P thirty-two", "FP8": "F P eight", "FP4": "F P four", "INT8": "int eight", "INT4": "int four",
    "H100": "H one hundred", "A100": "A one hundred", "B200": "B two hundred", "H100's": "H one hundred's",
    "GPU": "G P U", "CPU": "C P U", "KV": "K V", "KL": "K L", "Q4_0": "Q four zero", "K-quants": "K quants",
    "Llama 3.1 8B": "Llama three point one, eight B", "SmoothQuant": "Smooth Quant", "SmoothQuant's": "Smooth Quant's",
    "QuaRot": "Qua Rot", "ConvNets": "conv nets", "MobileNets": "Mobile Nets", "Min-max": "Min max",
    "1993": "nineteen ninety-three", "2018": "twenty eighteen", "0.73": "zero point seven three",
    "0.714": "zero point seven one four", "0.016": "zero point zero one six", "5.11": "five point one one",
    "3.76": "three point seven six", "4.5": "four and a half", "2.5": "two and a half",
}


def say(text):
    for k in sorted(SAY, key=len, reverse=True):
        text = re.sub(r"(?<![\w/])" + re.escape(k) + r"(?![\w/])", SAY[k], text)
    return text


def sentences(line):
    parts = re.split(r"(?<=[.?!])\s+(?=[A-Z0-9])", line.strip())
    return [p for p in parts if p]


def tts_factory(kdir):
    from kokoro_onnx import Kokoro
    k = Kokoro(os.path.join(kdir, "kokoro-v1.0.onnx"), os.path.join(kdir, "voices-v1.0.bin"))

    def tts(text):
        os.makedirs(CACHE, exist_ok=True)
        h = hashlib.sha1(f"{VOICE}|{SPEED}|{text}".encode()).hexdigest()[:16]
        path = os.path.join(CACHE, h + ".npy")
        if os.path.exists(path):
            return np.load(path)
        a, sr = k.create(text, voice=VOICE, speed=SPEED, lang="en-us")
        assert sr == SR
        a = trim(np.asarray(a, dtype=np.float32))
        np.save(path, a)
        return a
    return tts


def trim(a, thr=0.004):
    idx = np.where(np.abs(a) > thr)[0]
    if not len(idx):
        return a
    lo, hi = max(0, idx[0] - int(0.03 * SR)), min(len(a), idx[-1] + int(0.08 * SR))
    return a[lo:hi]


def chunks(a, b, text, width=84):
    """A long sentence becomes several caption cues of at most two short lines, timed by characters."""
    words, out, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    out.append(cur)
    if len(out) > 1 and len(out[-1]) < 24:          # no orphan fragment at the end
        out[-2:] = [out[-2] + " " + out[-1]] if len(out[-2]) + len(out[-1]) < width + 24 else out[-2:]
    total, t, res = sum(len(c) for c in out), a, []
    for c in out:
        d = (b - a) * len(c) / total
        res.append((t, t + d, c)); t += d
    return res


def ts(t):
    h, m = int(t // 3600), int(t % 3600 // 60)
    return f"{h:02d}:{m:02d}:{t % 60:06.3f}"


def nav_titles():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "_config.yml"), encoding="utf-8"))
    out = {}
    for it in cfg["navigation"]:
        if it.get("url"):
            slug = it["url"].strip("/")
            n = it.get("n", "")
            label = f"Ch {int(n)}" if it.get("ch") else (f"App {n}" if len(str(n)) == 1 and n not in ("L", "P") else "Labs")
            out[slug] = (label, it["title"])
    return out


def build_timeline(tts):
    data = yaml.safe_load(open(os.path.join(ROOT, "_data", "bigpic.yml"), encoding="utf-8"))
    sys.path.insert(0, ROOT)
    meta = json.loads(subprocess.check_output(["node", "-e", (
        "const B=require('./assets/js/ql-bigpic.js');"
        "console.log(JSON.stringify(B.S.map(s=>({id:s.id,act:s.act,title:s.title,scale:s.scale,video:!!s.video}))))")],
        cwd=ROOT))
    js = {m["id"]: m for m in meta}
    nav = nav_titles()
    t, audio, cues, scenes, n = 0.0, [], [], [], 0
    sc_list = data["scenes"]
    for si, sc in enumerate(sc_list):
        m = js[sc["id"]]
        lead = LEAD_FIRST if si == 0 else LEAD
        start = t
        audio.append(np.zeros(int(lead * SR), np.float32)); t += lead
        lines = []
        for li, line in enumerate(sc["say"]):
            if li:
                audio.append(np.zeros(int(GAP_LINE * SR), np.float32)); t += GAP_LINE
            for k, sent in enumerate(sentences(line)):
                if k:
                    audio.append(np.zeros(int(GAP_SENT * SR), np.float32)); t += GAP_SENT
                a = tts(say(sent))
                cues += chunks(t, t + len(a) / SR, sent)
                lines.append({"t": round(t, 2), "text": sent})
                audio.append(a); t += len(a) / SR
        tail = TAIL_LAST if si == len(sc_list) - 1 else TAIL
        audio.append(np.zeros(int(tail * SR), np.float32)); t += tail
        if not m["video"]:
            n += 1
        scenes.append({"id": sc["id"], "start": round(start, 3), "end": round(t, 3), "act": m["act"],
                       "n": n if not m["video"] else 0, "video": m["video"],
                       "k": sc.get("k", ""), "h": sc.get("h", m["title"]), "scale": m["scale"] if not m["video"] else "",
                       "new": sc.get("new", []), "go": [{"n": nav[g][0], "t": nav[g][1]} for g in sc.get("go", [])],
                       "lines": lines})
    return data, scenes, cues, np.concatenate(audio), t


def write_vtt(scenes, cues):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "big-picture.en.vtt"), "w", encoding="utf-8") as f:
        f.write("WEBVTT\nKind: captions\nLanguage: en\n\n")
        for i, (a, b, text) in enumerate(cues):
            nxt = cues[i + 1][0] if i + 1 < len(cues) else b + 1.5
            f.write(f"{i + 1}\n{ts(a)} --> {ts(max(a + 0.5, min(b + 0.35, nxt - 0.02)))}\n{wrap(text)}\n\n")
    with open(os.path.join(OUT, "big-picture.chapters.vtt"), "w", encoding="utf-8") as f:
        f.write("WEBVTT\nKind: chapters\nLanguage: en\n\n")
        for i, s in enumerate(scenes):
            f.write(f"{s['id']}\n{ts(s['start'])} --> {ts(s['end'])}\n{s['h']}\n\n")


def wrap(text, width=46):
    if len(text) <= width:
        return text
    words, best = text.split(), None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        score = max(len(a), len(b))
        if best is None or score < best[0]:
            best = (score, a + "\n" + b)
    return best[1]


def write_timing(data, scenes, total):
    page = [s for s in scenes if not s["video"]]
    out = {"duration": round(total, 2), "voice": VOICE, "nPage": len(page),
           "acts": [{"n": a["n"], "title": a["title"]} for a in data["acts"]],
           "scenes": [{k: s[k] for k in ("id", "start", "end", "act", "n", "video", "h", "lines")} for s in scenes]}
    with open(os.path.join(ROOT, "_data", "bigpic_video.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def asr_check(wav, cues):
    """Transcribe the narration with an independent recognizer and report the word error rate against the
    spoken script. pocketsphinx (CMU Sphinx) ships its US-English model inside the wheel, so this needs no
    download; it is a much weaker recognizer than a listener, so read the rate as an upper bound."""
    import soundfile as sf
    from pocketsphinx import Decoder
    a, sr = sf.read(wav, dtype="int16")
    if sr != 16000:
        import tempfile
        tmp = os.path.join(tempfile.mkdtemp(), "16k.wav")
        ffmpeg("-i", wav, "-ar", "16000", "-ac", "1", tmp)
        a, sr = sf.read(tmp, dtype="int16")
    dec = Decoder(samprate=sr)
    hyp_words = []
    step = sr * 20                                   # decode in 20 s pieces cut at silences
    i = 0
    while i < len(a):
        j = min(len(a), i + step)
        if j < len(a):
            win = np.abs(a[j - sr * 2:j].astype(np.int32))
            k = np.convolve(win, np.ones(800), "valid").argmin()
            j = j - sr * 2 + k + 400
        dec.start_utt(); dec.process_raw(a[i:j].tobytes(), full_utt=True); dec.end_utt()
        if dec.hyp():
            hyp_words += dec.hyp().hypstr.split()
        i = j
    norm = lambda s: re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("-", " ")).split()
    ref, hyp = norm(say(" ".join(c[2] for c in cues))), norm(" ".join(hyp_words))
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    print(f"ASR (pocketsphinx) word error rate vs the spoken script: {d[-1] / len(ref):.1%} ({d[-1]} edits / {len(ref)} words)")
    with open(os.path.join(CACHE, "asr.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(hyp_words) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kokoro", default=os.environ.get("KOKORO_DIR", ""), help="folder with kokoro-v1.0.onnx and voices-v1.0.bin")
    ap.add_argument("--audio", action="store_true", help="voice, captions and timeline only")
    ap.add_argument("--asr", action="store_true", help="transcribe the narration and report the word error rate")
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args()
    if not a.kokoro:
        sys.exit("pass --kokoro DIR (or set KOKORO_DIR): the folder holding kokoro-v1.0.onnx and voices-v1.0.bin")
    data, scenes, cues, audio, total = build_timeline(tts_factory(a.kokoro))
    write_vtt(scenes, cues)
    write_timing(data, scenes, total)
    import soundfile as sf
    raw, wav = os.path.join(CACHE, "narration.raw.wav"), os.path.join(CACHE, "narration.wav")
    sf.write(raw, audio, SR)
    ffmpeg("-i", raw, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", str(SR), "-ac", "1", wav)
    print(f"narration: {total:.1f} s, {len(cues)} captions, {len(scenes)} scenes")
    if a.asr:
        asr_check(wav, cues)
    if a.audio:
        return
    tl = os.path.join(CACHE, "timeline.json")
    json.dump({"fps": a.fps, "duration": total, "nPage": sum(1 for s in scenes if not s["video"]), "scenes": scenes},
              open(tl, "w", encoding="utf-8"))
    silent = os.path.join(CACHE, "video.mp4")
    poster = os.path.join(OUT, "big-picture-poster.jpg")
    subprocess.run(["node", os.path.join(ROOT, "tools", "render_video.js"), tl, silent, poster], check=True)
    mp4 = os.path.join(OUT, "big-picture.mp4")
    ffmpeg("-i", silent, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "80k",
           "-ac", "1", "-shortest", "-movflags", "+faststart",
           "-metadata", "title=Quantization: The Big Picture",
           "-metadata", f"comment=Narration: Kokoro-82M, voice {VOICE} (synthetic)", mp4)
    print(f"wrote {os.path.relpath(mp4, ROOT)}: {os.path.getsize(mp4) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
