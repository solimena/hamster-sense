# Using HamsterSense in Google Colab (v0.1)

Research prototype, **not a diagnostic tool**: no health, pain, activity or behaviour interpretation; missing or occluded points are unknown, not
inactivity; **no scientific validation is claimed**.

**Status:** the notebook and app are tested with synthetic data (CI, CPU) and by a *dry execution* (git/pip faked, no Colab, no GPU, no model). **It has not been run in Colab, on a GPU or with the real model.**
Things that can only be learned in Colab (install time and any package conflicts, widget rendering, upload behaviour for large files, the ffmpeg version) are unverified; see `docs/TESTING.md`.

## The journey (`notebooks/01_pose_poc.ipynb`)
1. Open the notebook in Colab (it connects when you run a cell).
2. Press **▶** on the single cell. Its code is hidden. It downloads the reviewed code version, installs everything, detects the GPU and shows the app.
2b. **Your analyses** (top of the Upload screen, immediately after launching): where results are kept, the latest saved analysis with **Open**, **Saved analyses (n)**, and the optional **Save history to my Google Drive** button. Finished analyses are saved automatically; opening one never re-runs the model. See `docs/HISTORY.md`.
3. **Upload screen:** pick how the video was filmed, the model licence, tick the upload confirmation, then **Choose a video**. Processing starts by itself.
4. **Processing screen** (replaces the upload screen): the file name and five real stages. No percentage and no time estimate are shown, because the model does not report its progress.
5. **Results screen** (replaces the processing screen): the annotated representative frame, the four measures, the annotated video, then **View report**, **Download results (ZIP)** and **New analysis**. Charts, review frames, technical details and the scientific status are in closed sections that are only built when opened.

The three screens are mutually exclusive: each replaces the previous one; they are never stacked. The report is a second view inside the Results screen (with a *Back to results* button) and is rendered in the app, with nothing to download or open. The full interactive HTML report (Plotly) is still available under *More downloads*.

The **demo** is a separate card at the bottom of the Upload screen: it runs on a made-up clip with a stand-in model, needs no upload, weights or permissions, and its results carry a "DEMO" banner. It tests the software, not an animal.

## Language
The interface is available in **English and Italian**. In Colab the browser's language is read once (`navigator.language`); Italian browsers get Italian, everything else English. A server-side notebook outside Colab cannot know the reader's browser language, so it starts in English. The **EN / IT** buttons (always visible) switch at any time and keep your answers and any analysis on screen. Only the interface is translated; model names, file names, exported fields and the contents of *Technical details* (library logs, provenance) stay in English because they are recorded data. Detailed error messages from the analysis engine are translated for the common cases and otherwise shown in English. The automatic detection through `eval_js` is **not verified in a real Colab session** (tests use an injected detector and the language buttons).

## On a phone (layout, colours, uploading)
- **Design system:** background `#F7F8F5`, cards `#FFFFFF`, primary `#426B50`, secondary `#DFEAE0`, text `#25332B`, rounded cards, subtle borders, one family of line icons. Amber and red appear only for meaningful statuses (unsupported view, no GPU, errors). See `docs/UI_DESIGN.md`.
- **Layout:** one column, no horizontal scrolling and no scrolling boxes inside the page. Controls are full width, labels wrap (dropdown labels are short enough to fit without cutting), targets are >= 44 px, text fields >= 16 px (so iOS does not zoom). Checked in a real browser with the **app box 240, 280, 320, 390 px wide** (Colab's own cell margins make the usable width much smaller than the phone), and on a 1280 px desktop viewport.
- **Colours:** every colour is set explicitly (selected, disabled and focused states included), so a light or dark Colab/Jupyter host gives the same light card island with dark text.
- **Choosing the video, in order of preference:** (1) inside Colab the main button uses **Colab's own uploader** (`google.colab.files.upload`, which sends the file in chunks and shows its own progress); (2) under *Other ways to add a video*: the standard ipywidgets picker, which sends the whole file as **one message without progress** and has documented limits for large files, and the path of a file already in the runtime (for example from Google Drive). If Colab's chooser fails, the error is shown and *Other ways* opens by itself. The standard picker accepts `video/*`, so iOS offers the Photos library.
- **Feedback:** the browser acknowledges a chosen file immediately (name, size, "keep this screen open"); then the Processing screen takes over. Every callback is wrapped: an exception anywhere in the upload/processing lifecycle becomes a visible message (with collapsed technical details) on the Upload screen. (ipywidgets' `Output` swallows exceptions raised inside `with`; the app never relies on that.)
- **Not verified:** iOS Safari itself and Colab's real widget frame (see `docs/TESTING.md`): tests use headless Chrome with phone emulation, which is not Safari. Whether `files.upload()` can be called from a widget callback in Colab is **untested**; the fallbacks exist for that reason. Large phone videos: send a 10-30 s clip.

## What you are asked, and why
- **Camera view** (never assumed): landmarks are only marked valid for a fixed camera looking straight down. For other views the positions are shown but marked not valid.
- **Upload confirmation:** your video is processed in **Google's hosted Colab runtime** (a virtual machine hosted by Google, under your Google account and Colab's terms). Nothing goes to any other service; the real model downloads its weights from Hugging Face inside that runtime.
- **Model licence:** the SuperAnimal-TopViewMouse weights are licensed separately ("Modified MIT": academic, non-commercial, no deliberate harm to animals; see `docs/DEPENDENCIES.md`). The model card does not say whether private or hobby use qualifies, so it is **not assumed**. You pick *academic, non-commercial* or *written permission from the licensors*; there is no other option. The choice is recorded in the provenance and is **not verified**. Without it the upload stays locked.

## What happens automatically
- **Dependencies and commit:** the cell checks out the commit pinned in `REVIEWED_COMMIT` (fails if the checkout differs) and installs the package with its extras.
- **GPU:** detected and shown (*GPU ready · name* or a warning chip). **Without a GPU nothing starts until you confirm slow CPU analysis** on a separate screen (*Continue on CPU* / *Cancel*); there is no silent CPU fallback. The Results screen states the device the inference actually ran on, measured, not assumed (`docs/HISTORY.md`).
- **History:** every finished analysis is copied into a private history (your Google Drive if you connected it, else the session) right after inference. The same video analysed again is recognised by its SHA-256 and you are offered the saved result first, with the differences in model, settings or software versions named if any.
- **Phone videos:** MP4/MOV (and AVI, MKV, WebM, M4V, 3GP, MTS, MPG) are accepted. An upright MP4/MOV the decoder can read is analysed **as is**. Anything else (rotation metadata, other containers) is converted by ffmpeg to an upright H.264 copy at the **original resolution** (no scaling, no cropping beyond making sizes even, every frame kept, audio dropped).
- **Coordinate provenance:** all coordinates are pixels of the *analysed* frame. `input_conversion.json` (in the run folder, the report and the ZIP) records the original file name and SHA-256, its stored size and rotation, the analysed copy's SHA-256 and size, the transform, and a 2x3 matrix mapping analysed-frame pixels back to the stored frame of your original file. The mapping was checked against ffmpeg's actual rotation for 90/180/270 degrees in tests.
- **Safeguards of the pipeline are unchanged:** a model-independent sample of frames is declared *before* inference and its raw frames are exported (kept in the ZIP for the expert workflow); those frames are excluded from the review frames and the predicted keypoints are hidden on them in the annotated video; stale outputs are deleted before each run; a failed run leaves nothing behind; missing data is unknown, never inactivity.
- **Errors** are shown as short plain-language messages with a collapsed "Technical details".

## Saving, drawing and what survives a failure
An extra, durable layer sits above the three phases below: the **history** (`docs/HISTORY.md`). After phase 1 the analysis is copied into the history; after a disconnection it can be reopened from Google Drive without inference.

Work happens in three independent phases: (1) **analysis** (video preparation, inference, exports), (2) **saving**: right after inference a ZIP of all analysis files is written to `results/` (outside the per-video work folder, never overwritten by a later analysis) and the **Download results (ZIP)** button is available; no dashboard, plotting or report code is involved, and if the normal bundle cannot be built a minimal ZIP of the files on disk is written instead, (3) **drawing** the results page, part by part (summary, representative frame, measures, annotated video; the detail sections are drawn when opened). A failure in phase 3 or in the optional report replaces only that part with a notice and a **Redraw results** button (also available when a detail section or the report failed); it never deletes or hides the analysis files, the ZIP or the download button, and redrawing does not re-run the model. Only a failure of phase 1 (nothing finished) removes the unfinished run folder. Large page parts (over 12 MB) are not sent to the browser; review frames are shown as a few small previews (full size in the ZIP), videos are embedded only up to 8 MB each and are always available through download buttons.

## The results
**Four separate measures are shown and never merged into one number:** (1) *raw detection coverage*: how often the model returned a coordinate; (2) *confidence-threshold coverage*: how many returned points have a raw confidence at/above the pipeline threshold (never lowered; exploratory when the view is unsupported); (3) *supported-view eligibility*: whether the declared view allows keypoints to be marked valid (yes/no, set by you, not a model score); (4) *independently validated anatomical accuracy*: `NOT_EVALUATED` until your own reference annotations are evaluated. "Accepted/valid" = (2) and (3).

**Unsupported camera views** (anything but a fixed camera looking straight down): every keypoint is marked `valid=false` by design, and the CSV status is `unsupported_view` for every returned point. This is **not** a low-confidence result and not a failure of detection, so the summary reports the raw coverage next to "Supported view: No". The raw predictions are shown for exploration only (blue = raw confidence at/above the threshold, hollow red = below, green only ever appears for valid points), clearly labelled exploratory, and are not valid measurements. The **best frame** (most landmarks at/above the threshold, then most raw landmarks, then highest mean confidence; frames of the independent sample are never chosen) is shown with landmark names; it is picked by model confidence, so it shows the model at its most confident, not typical or correct behaviour. No skeleton lines are drawn.

**Technical details (collapsed):** measured wall-clock timings (quality pass, inference including model loading and any first-use weight download, rendering, total), throughput (frames/s and megapixels/s), hardware (GPU, driver, torch/CUDA, CPU cores, RAM) and everything DeepLabCut printed, logged or warned during inference (captured from Python streams, `logging` and `warnings`; output written straight to OS file descriptors cannot be captured). The full text is saved as `inference_log.txt` in the run folder and the ZIP. The model library's own per-stage times (detector, pose) are not parsed; they appear in the log only if the library prints them.

A summary card (frames, how often landmarks were found, a plain-language outcome including zero detections), then tabs: overview and playback, model confidence over time (with a display-only chart threshold), detection coverage and observation status, frame quality (unknown checks stated), review frames, scientific status and limitations.
Three things are never mixed up: *model confidence* (the model's raw score), *detection coverage* (how often a point passed the acceptance threshold) and *independently measured accuracy* (only from your own annotations; `NOT_EVALUATED` until then). The chart threshold changes only what is drawn.

## Optional: report and ZIP
Buttons create them on demand. The **report** is one self-contained HTML file (charts, numbers, limitations, provenance; no video). The **ZIP** holds the analysis files, report, independent frames and annotation tool, and a `MANIFEST.json` with SHA-256 of every file; your original video is included only if you tick that under Advanced. Do not commit these files to a repository.

## Advanced (collapsed)
Session name, acceptance threshold (written to the exports), chart threshold, number of independent check frames, random seed, number of review frames, a file path already in the runtime (e.g. Google Drive), and whether the ZIP includes your original video. The model configuration is fixed. Evaluation settings are not here: see the expert workflow.

## Expert workflow (`notebooks/02_expert_annotation_validation.ipynb`)
Everything scientific lives in a separate notebook with all settings exposed: declare the independent sample, export raw frames, the offline annotation tool (never shows predictions), the evaluator (needs a human-confirmed landmark mapping; the software **never confirms a mapping**; one clip stays `NOT_EVALUATED`; >= 3 clips and >= 60 independent frames are required). The simple app's ZIP already contains the independent frames and tool for the clip you analysed.

## Pinning a release after merge
During development the notebook pins a commit of the pull-request branch (`REVIEWED_COMMIT`, fetched via `refs/pull/3/head` as a fallback). After merging:
1. Tag a release (`git tag v0.1.0 && git push origin v0.1.0`) and note `git rev-parse v0.1.0^{commit}`.
2. In `notebooks/01_pose_poc.ipynb` set `REVIEWED_COMMIT` to that full SHA and `PR_REF` to `refs/tags/v0.1.0`, commit, and re-tag if you want the tag to include the notebook.
3. Point the README's Colab link at the tag: `https://colab.research.google.com/github/solimena/hamster-sense/blob/v0.1.0/notebooks/01_pose_poc.ipynb`.
A test checks that `REVIEWED_COMMIT` is a full SHA, an ancestor of the notebook's commit, and contains the app.

## Troubleshooting
- *Setup didn't finish:* check the connection and press ▶ again; if it persists, **Runtime ▸ Restart session**, then ▶. (A package conflict after installing DeepLabCut is possible and is exactly what only a real Colab run can reveal.)
- *No GPU found:* **Runtime ▸ Change runtime type ▸ GPU**, then ▶ again.
- *The video could not be used:* upload one MP4/MOV; re-export from your phone if conversion fails.
- *Nothing happens after choosing a video:* wait for the "Selected ..." message; the Processing screen replaces the Upload screen when the video has arrived (large files can take minutes on mobile data). If it does not, open *Other ways to add a video*, or trim the clip.
- *Playback unavailable:* ffmpeg/libx264 missing; the analysis and downloads still work.
