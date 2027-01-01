# CLAUDE.md — Quantization, the deep guide

Instructions for any assistant (or person) editing this repository. PROMPT.md is the full authoring spec.

## Standing rules from the owner

1. **The last page is always the references page.** `appendix_e_bibliography.md` ("Bibliography & Sources") is the
   final entry of `_config.yml` → `navigation`, and it lists every source the guide uses. It is generated from the
   References table at the end of every chapter and of the two Big Picture pages by `tools/build_bibliography.py`;
   a source used anywhere (a paper, a dataset, a tool, a similar project) goes into the References table of the page
   that uses it, in the same commit. `tools/check_site.py` fails if the references page is not last.
2. **The appearance/theme selector is a paint-palette icon, icon only.** No text label beside it, and never "Aa".
   It is `#prefsOpen` (class `palette-ic`) in `_layouts/default.html`; `tools/check_site.py` enforces it.
3. **Be creative and visual.** Every chapter has figures and live labs; the Big Picture is a scroll-driven stage and
   a narrated video.
4. **Nothing appears out of nowhere.** The Big Picture comes first and explains every word it uses; Chapter 0 maps
   the field before the parts begin.
5. **Numbers are honest.** Every number a page quotes from a lab or a scene is checked in `tools/test_labs.js`;
   every other number is derived on the page, printed by an experiment, or traced to a source.

## Build and check

```bash
bundle exec jekyll build --baseurl /quantization -d _site    # LANG=C.UTF-8 if Sass complains about encodings
python3 tools/check_site.py _site /quantization              # lint, owner rules, internal links, JSON
node tools/test_labs.js                                      # lab and Big Picture numbers, registries
python3 tools/build_bibliography.py --check                  # Appendix E matches every References table
python3 tools/run_snippets.py --check [0-9]*.md appendix_*.md    # experiments print what the pages say
```

## The Big Picture and its video

- `big_picture.md` renders its cards from `_data/bigpic.yml`; `assets/js/ql-bigpic.js` draws the scenes and
  `assets/js/ql-scrolly.js` runs the stage. Pages load extra scripts through `scripts:` in their front matter.
- `big_picture_video.md` plays `assets/video/big-picture.mp4` and reads `_data/bigpic_video.json`.
- The narration is the `say` list of each scene in `_data/bigpic.yml`. After changing a scene or its narration:

```bash
python3 tools/build_video.py --kokoro DIR     # DIR holds kokoro-v1.0.onnx and voices-v1.0.bin (kokoro-onnx releases)
```

  It speaks every sentence with Kokoro-82M (voice `am_michael`), writes captions, chapters and the timeline, renders
  the frames with `tools/render_video.js` (Playwright) and encodes with ffmpeg. `--audio` stops before the frames;
  `--asr` adds an offline intelligibility check. `tools/test_labs.js` fails while the video's script is stale.

## Footer bar and search tags

- `assets/js/footbar.js` adds Star, Bookmark, Share, Cite and the visitor count after the feedback link. The file is the same
  in every guide: change it everywhere at once.
- `_includes/seo.html` writes the canonical address, preview card and citation tags. The preview picture is
  `assets/social.png` (1200 × 630, a screenshot of the home page): retake it after a redesign.

## Step-by-step walkthroughs

- `<details class="walk" id="walk-ID" data-walk="PACK/ID"><summary>Title</summary></details>` on one line, with a blank line on both sides. It is always
  closed at first. Opened, it lists every step with its formula and variables, then runs the same steps on real tensors: each formula is
  drawn with the tensors in the places of their names, and large tensors as a stack of channels.
- `assets/js/walk.js` is the engine and explains the format at the top; `assets/css/walk.css` its look. Packs here: `walk-calib.js`, `walk-kd.js`, `walk-llmq.js`, `walk-net.js`, `walk-prune.js`, `walk-ptq.js`, `walk-qat.js`.
  Engine, style, packs and `tools/test_walks.js` are the same files in every guide: change them everywhere at once.
- `node tools/test_walks.js` runs every walkthrough with every setting. Numbers are computed in the page, never typed.

## Languages

- The chapters are written in English only. `assets/js/i18n.js` shows them in Chinese, block by block, from the generated dictionaries in
  `i18n/zh/`. It is the same file in every guide: change it everywhere at once. Never edit a dictionary by hand.
- After an edit the changed paragraph shows in English until the dictionaries are made again. How:
  `scripts/guides-i18n/README.md` in `divine-benevolence.github.io`.
- `translate="no"` on an element keeps it, and all inside it, in English.
