# UI design and presentation-layer evaluation (HS-001)

HamsterSense v0.1 is used from Google Colab, mostly from a phone. This note records the design system, the structure of the app and why the
presentation layer is built the way it is. It describes the interface only; no scientific behaviour is defined here.

## Presentation layer: options evaluated
| Option | Verdict |
|---|---|
| Native ipywidgets everywhere, restyled with CSS (rounds 4-6) | Rejected as the only approach: it inherits the host's look, widget-manager quirks (accordions, toggle buttons, output areas), and produced a "form of widgets" rather than a product. |
| Custom JavaScript front end talking to the kernel (for example Colab's `output.register_callback`) | Rejected: Colab-only, not testable in a standard browser stack, and executes our own script in the notebook page. |
| Public tunnel / web server (Flask, Gradio, ngrok) | **Not allowed**: would expose a public endpoint and move private videos through a third party. Nothing here opens a port; tests bind to 127.0.0.1 only. |
| **HTML/CSS layer for all content + a few skinned native widgets for controls (chosen)** | Content (cards, tiles, stages, banners, charts, report) is plain HTML and CSS owned by `ui_theme.py` and `dashboard/lite.py`: no Plotly, no script, charts are small inline SVG. Only the controls that must stay native for a reliable upload and execution path are ipywidgets: the file chooser (Colab's native `files.upload()` first, the standard picker as fallback), two dropdowns, one checkbox and buttons. One stylesheet skins them. |

## Design system
Background `#F7F8F5`, cards `#FFFFFF`, primary `#426B50`, secondary `#DFEAE0`, text `#25332B`; subtle borders, 18 px rounded cards, one line-icon family
(24 px grid, 1.8 stroke, inline SVG; on native buttons through CSS masks), system/Inter typography. Warm colours are semantic only: amber for an unsupported
camera view / no GPU, red for errors. No beige or brown. All colours are explicit, so the host theme (light or dark) never shows through.

## Structure
`App` (`src/hamstersense/app.py`) swaps `root_widget.children` between exactly three screens:
1. **Upload**: brand + language switch, compact mandatory controls (camera view, model licence, upload confirmation), a single prominent *Choose a video* button inside the upload area, *Other ways*, *Advanced settings*, a clearly separate demo. Processing starts automatically after the video arrives.
2. **Processing**: the file name, "Step n of 5" and five human stages. No log output, no percentage and no time estimate (the model reports no progress; an indeterminate bar says "working" and nothing more).
3. **Results**: representative annotated frame, four separate measures (raw detection, above the confidence threshold, supported view, validated accuracy: *Not evaluated*), actions (*View report*, *Download results (ZIP)*, *New analysis*), the annotated video, then closed sections (original video, detailed charts, review frames, technical details, scientific status and limits) that are built only when opened. *View report* renders a readable bilingual report inside the app.

Persistence is independent of presentation: the ZIP is written right after inference, before anything is drawn; every part of the page is built in isolation; a failure becomes a notice plus *Redraw results*; the download buttons never depend on drawing.

## Language
English and Italian (`src/hamstersense/i18n.py`): automatic from the browser language in Colab, manual EN / IT override. Every string exists in both languages with matching placeholders (tested). Recorded data (field names, logs, provenance) is not translated.

## Constraints kept
No health, pain, activity or normality claims; the four measures are never merged; unsupported views are exploratory and never valid; thresholds are not lowered; missing data is unknown. Nothing in the redesign changes exports, the independent sample, the evaluator or the licensing gates.

## Not verified
iOS Safari and Colab's real widget frame (tests use headless Chrome through Voila); automatic language detection through `eval_js` in a real Colab session; `files.download` from a button in Colab/iOS; behaviour with large phone videos.

## Round 8: history, confirmation and Drive (same design system)
- **Two more mutually exclusive screens** join Upload / Processing / Results: **Confirm** (a duplicate video, or no GPU: one clear decision, buttons full width, 44 px+) and **History** (one card per saved analysis: name, date, size, where it is kept, the device that ran it, the declared view, whether the view is supported; buttons *Open / ZIP / Delete*; delete needs a second tap).
- **A compact card at the top of Upload** (not a list) keeps the main action near the top on a phone: storage status chip, the latest analysis and **Open**, **Saved analyses (n)**, and the Drive button with its explanation one tap away.
- Warm colours stay semantic: amber only for *kept only until Colab disconnects*, *No GPU*, *device not confirmed*, *unsupported view*.
- New line icons (`trash`, `clock`, `cloud`, `cpu`) in the existing icon set.
- A regression found while building this: ipywidgets `Layout` objects are widgets; giving a toggled-`display` widget a Layout shared with other widgets hid the whole app. A test now forbids sharing a Layout whose `display` is `none`.
- **Storage controls reuse the same patterns:** a *What is kept?* disclosure under the history card (compact vs full, one toggle button), a chip showing the active archive mode, one plain line with the storage used, a decision screen for the full archive (two full-width buttons showing exact sizes, no cancel: the finished analysis simply waits), and a *Clean up storage* disclosure on the history screen with the same two-step *Yes, delete / Keep it* confirmation as a single delete.

## Round 10: consumer home dashboard (same design system)
Order on the home screen: profile card with the zoomed clean photograph; overall light (symbol + words + coverage "based on N of 10 areas"); at most three
key observations (RED first, then YELLOW, otherwise what to do next); primary action "Daily check-in"; "Add weight"; ten area rows (name, light, source tag);
Diary; collapsed sections (weight and baseline, veterinary guidance, how to record a video, expert section, how the lights work). Lights are never colour-only:
each has a symbol (check / alert / info), words, and a border style (grey is dashed). Touch targets and contrast are asserted in `tests/browser/test_consumer_browser.py`
at 320, 390 and 430 px. The "ten seconds" goal is approximated by a unit test that caps the visible words of the first block; it has **not** been timed with users.
The photograph shows no landmark names or technical caption; the landmark overlay is an expert disclosure.
