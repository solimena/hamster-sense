# UI visual acceptance evidence (PR #3, round 7)

Screenshots of the three screens (Upload, Processing, Results) plus the in-app report,
error and Italian states, at 390 px, a 240 px app box (emulated narrow Colab cell) and
1280 px, in light and dark host themes.

- Produced by `python tests/browser/capture_screenshots.py OUTDIR` (headless system Chrome
  via Playwright against Voilà), code commit 713c159.
- The pose model is a **synthetic stand-in** (`tests/browser/stand_in.py`) drawing a fixed
  pattern. Nothing here is a real animal, a real video, a model result or a measurement.
- These are **not** iOS Safari or real Google Colab screenshots.
- Committed on user request as visual acceptance evidence; this is a documented exception to
  the "no generated results" rule (UI images only, no inference output).
