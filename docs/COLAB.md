# Using HamsterSense in Google Colab (v0.1)

Research prototype, **not a diagnostic tool**: no health, pain, activity or behaviour interpretation; missing or occluded points are unknown, not
inactivity; **no scientific validation is claimed**.

**Status:** the notebook and app are tested with synthetic data (CI, CPU) and by a *dry execution* (git/pip faked, no Colab, no GPU, no model). **It has not been run in Colab, on a GPU or with the real model.**
Things that can only be learned in Colab (install time and any package conflicts, widget rendering, upload behaviour for large files, the ffmpeg version) are unverified; see `docs/TESTING.md`.

## The journey (`notebooks/01_pose_poc.ipynb`)
1. Open the notebook in Colab (it connects when you run a cell).
2. Press **▶** on the single cell. Its code is hidden. It downloads the reviewed code version, installs everything, detects the GPU and shows the app.
3. Answer **how the video was filmed**, tick the **upload confirmation**, choose **how you may use the model**, then **Choose a video**.
4. Processing starts by itself; a progress bar says what is happening.
5. The **results appear in the same place**; nothing else to run. Report and ZIP downloads are optional buttons below the results.

"Try a demo" runs the whole thing on a synthetic clip with a stand-in model (no upload, no weights, no permissions needed). It tests the software, not an animal.

## What you are asked, and why
- **Camera view** (never assumed): landmarks are only marked valid for a fixed camera looking straight down. For other views the positions are shown but marked not valid.
- **Upload confirmation:** your video is processed in **Google's hosted Colab runtime** (a virtual machine hosted by Google, under your Google account and Colab's terms). Nothing goes to any other service; the real model downloads its weights from Hugging Face inside that runtime.
- **Model licence:** the SuperAnimal-TopViewMouse weights are licensed separately ("Modified MIT": academic, non-commercial, no deliberate harm to animals; see `docs/DEPENDENCIES.md`). The model card does not say whether private or hobby use qualifies, so it is **not assumed**. You pick *academic, non-commercial* or *written permission from the licensors*; there is no other option. The choice is recorded in the provenance and is **not verified**. Without it the upload stays locked.

## What happens automatically
- **Dependencies and commit:** the cell checks out the commit pinned in `REVIEWED_COMMIT` (fails if the checkout differs) and installs the package with its extras.
- **GPU:** detected and shown; without one the app still works but warns that it will be slow.
- **Phone videos:** MP4/MOV (and AVI, MKV, WebM, M4V, 3GP, MTS, MPG) are accepted. An upright MP4/MOV the decoder can read is analysed **as is**. Anything else (rotation metadata, other containers) is converted by ffmpeg to an upright H.264 copy at the **original resolution** (no scaling, no cropping beyond making sizes even, every frame kept, audio dropped).
- **Coordinate provenance:** all coordinates are pixels of the *analysed* frame. `input_conversion.json` (in the run folder, the report and the ZIP) records the original file name and SHA-256, its stored size and rotation, the analysed copy's SHA-256 and size, the transform, and a 2x3 matrix mapping analysed-frame pixels back to the stored frame of your original file. The mapping was checked against ffmpeg's actual rotation for 90/180/270 degrees in tests.
- **Safeguards of the pipeline are unchanged:** a model-independent sample of frames is declared *before* inference and its raw frames are exported (kept in the ZIP for the expert workflow); those frames are excluded from the review frames and the predicted keypoints are hidden on them in the annotated video; stale outputs are deleted before each run; a failed run leaves nothing behind; missing data is unknown, never inactivity.
- **Errors** are shown as short plain-language messages with a collapsed "Technical details".

## The results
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
- *Playback unavailable:* ffmpeg/libx264 missing; the analysis and downloads still work.
