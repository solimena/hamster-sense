# Private analysis history, Google Drive and recovery (HS-001, round 8)

**Why:** a Colab disconnection deletes everything on the runtime. A person lost finished results and had to repeat inference. Finished analyses are now saved, one folder each, automatically, in a private history that can live in the person's own Google Drive.

**What this is not:** it is not a database, not a sync service and not telemetry. Nothing is sent anywhere. There is no shared, public or HamsterSense-operated storage. It adds no longitudinal or health metric: an entry is one analysis of one video, with exactly the files that analysis wrote.

## Where the history lives

| Store | Location | Survives a disconnection? |
|---|---|---|
| Session | `<runtime>/history/entries/…` (`/content/history` in Colab) | No: Colab recycles the runtime |
| Google Drive | `MyDrive/HamsterSense/history/entries/…` in the person's own Drive | Yes |

* Every finished analysis is saved to the **primary store** right after inference (before the page is drawn, before the ZIP is offered): Drive when connected, else the session store. If Drive cannot be written, the entry is kept in the session store and the page says so (`saved temporarily`); results are never dropped.
* The start screen always says which it is: *"Your history is saved in your own Google Drive"* or *"Your history is kept only until Colab disconnects. After that it is lost."*

## Google Drive: opt-in, explicit authorization

* Nothing touches Drive until the person presses **Save history to my Google Drive**. That calls Colab's own `drive.mount`, so Google's own permission window decides. A refusal or failure is shown in plain language and the app keeps working with the session store.
* **Honest scope statement** (also shown in the app, one tap away): Colab's Drive connection cannot be limited to one folder. While connected, the notebook process can technically see the whole Drive. HamsterSense only writes inside `MyDrive/HamsterSense/` and opens nothing else; this is checked by a test that lists everything the connection creates.
* Connecting Drive later offers **Copy N analyses to Drive** for entries that only exist in the session (explicit, verified by SHA-256, idempotent).
* Deleting an entry on Drive uses the filesystem; Drive may keep deleted files in its Trash until the person empties it. The app says so.
* The real Drive mount and Google's permission window are **not verified** here (no Colab). Everything else is tested against a plain folder behind an injected mounter.

## Two archive modes: compact (default) and full (opt-in)

**Compact archive (default).** Versioned `entry.json` (schema, model identity and revision, settings, software fingerprint, the source video's SHA-256, device record, manifest) plus:

* `run/pose.csv.xz`, `run/quality_frames.csv.xz`: the coordinates, timestamps, raw confidence and quality tables, **losslessly** compressed (xz). Every file records both the SHA-256 of the stored bytes and of the original bytes; opening verifies both, so a decompression that did not return exactly what was analysed is refused.
* `run/metadata.json.xz`, `quality_summary.json.xz`, `provenance_notebook.json.xz`, `best_frame.json.xz` (and `input_conversion.json.xz` when the video was converted): model, configuration, provenance.
* `representative.jpg`: **one** JPEG of the representative frame (quality 85, lowered step by step only if it would exceed a 200 KB budget; the quality used is recorded). It is the only lossy file and the entry says so.

Not kept in compact mode, and listed as such in `entry.json` (`archive.not_kept`) and on the Results screen as *not available*, which is different from *retained*: the original video, the annotated video, review frames, the independent sample frames and annotation files, complete logs, generated HTML reports, ZIP archives and model weights.

**What is regenerated on demand, without inference or a GPU:** the Results screen (frame, four measures, tiles), charts, the in-app report, the ZIP (built in a temporary folder, never stored) and the landmark overlay of the representative frame (redrawn from the stored JPEG and pose table with the same drawing and caption code as the original; because it sits on a JPEG copy it is not pixel-identical to the original PNG). The annotated video cannot be regenerated: the original video is not kept. The page says so.

**Full archive (explicit opt-in).** Choose *Keep full archives instead* under *What is kept?* on the start screen. After inference finishes, a confirmation screen shows the **exact** size of a full archive next to the compact one, measured by building both in a temporary folder, and offers *Save full archive* or *Save compact archive*. Nothing is saved until you choose; if the page is closed in between, the finished run is recovered as a *compact* archive (the minimal default). Full adds: one annotated video (the browser-playable copy; never both renderings), the review frames, the independent sample declaration and its raw frames, and the remaining run files. `annotation_tool.html` is **not** stored: it embeds the same frames, so it is rebuilt from the stored frames when the entry is opened. The original video is never stored in either mode.

### Measured sizes

`python scripts/benchmark_history_storage.py` (synthetic data only; no model, no GPU, no network). Measured in the development workspace on a 720x1280, 389-frame (13 s) synthetic clip of noisy texture, run through the real pipeline with the 5-landmark stand-in (the clip's own file is 10.8 MB and is never stored):

| | measured |
|---|---|
| Raw run files (annotated video 11.4 MB, two best-frame PNGs 2.0 MB each, `pose.csv` 161.8 KB, ...) | ~15.7 MB |
| **Compact archive**, whole store on disk (7 files incl. `entry.json`) | **213 KB** (JPEG 189 KB, pose 13 KB, quality 2.5 KB, metadata and provenance ~4 KB) |
| Compact, with a 27-landmark pose table of noisy random-walk coordinates (a deliberately hard case for lossless coding) | **292 KB** (pose 92 KB) |
| **Full archive** | **123 MB** (lossless PNG review and sample frames dominate) |

So the compact target (< 500 KB for a typical 13 s analysis) is met on this benchmark, with the noisy synthetic frame as a pessimistic JPEG case and noisy coordinates as a pessimistic table case. **Not measured:** a real model's output, a real phone video's JPEG size, and Google Drive's own accounting (Drive counts bytes the same way as the file system here, but this was not checked). The full archive is large precisely because it keeps lossless frames: that is why its exact size is shown before it is saved.

Entries are **atomic**: written into a hidden `.incoming-*` folder and renamed into place as the last step, so a disconnection during a save leaves no visible half entry (leftover temporary folders older than an hour are cleaned up). There is **no central index file**: the list is read from the entries themselves, so one damaged entry (reported as "could not be read") never affects the others. Opening verifies every file against its recorded SHA-256. Entries written by the first version of this feature (schema 1, which stored everything uncompressed) are still readable and count as *full*.

## Storage used, deletion and cleanup

* The start screen and the history list show **the storage HamsterSense occupies**, measured by summing every file under the history folder, separately for Google Drive and for the session.
* **One analysis:** *Delete* on its row (second tap to confirm). **Bulk cleanup:** *Clean up storage* on the history screen offers *Keep the newest 5, delete the rest* (only offered with more than five analyses) and *Delete all saved analyses*, each with an explicit *Yes, delete* / *Keep it* and the space freed reported afterwards. On Google Drive, deleted files can stay in the Drive Trash until you empty it.
* **Temporary versus permanent:** everything made while working (the uploaded video, normalised copies, review frames, the run folder, the ZIP, the folders created when an entry is opened or exported) lives in the Colab runtime (`work/`, `results/`) and is lost on disconnection. Only `entries/` is ever written to Google Drive (plus a short README in the `HamsterSense` folder); a test lists every file the Drive receives. A ZIP is built from an entry on demand and is never stored.

## Opening, duplicates and recovery

* **Immediately on launch** the start screen shows the latest saved analysis and **Saved analyses (n)**. **Open** copies the entry into a local scratch folder, verifies it, and draws the usual Results screen: frame, the four separate measures, report and ZIP (and the annotated video for a full archive). **No model is built and no inference runs.** The page says *"Nothing was analysed again"* and that the original video is not in the history.
* **Duplicate detection.** After a video arrives (and before anything heavy starts) its SHA-256 is compared with the history (Drive included once connected). A match opens a confirmation screen:
  * same video **and** same fingerprint: *"You already analysed this video"* with **Open the saved result** / **Analyse again anyway**;
  * same video, different fingerprint: *"analysed before … but with a different model / settings / software versions"* naming which group differs, with the same two choices. Re-analysing creates a **separate** entry; nothing is overwritten.
* **Fingerprint** = (a) model id, adapter and revision as the pipeline records them, (b) the settings that change the output (camera view, confidence threshold, sample size and seed, review-frame count, demo flag), (c) the code commit and the versions of `hamstersense`, DeepLabCut, torch, torchvision, numpy, OpenCV and pandas. Display-only choices (visualisation threshold, ZIP options, session name) are **not** part of it. Demo runs are never treated as duplicates.
* **Recovery after a disconnection:** start the notebook again, press **Save history to my Google Drive**, approve Google's window; the list appears and every analysis opens without inference. The same video is also recognised as already analysed.
* **Recovery of an unsaved run:** if the app is started again on a runtime where `work/<id>/run` holds a *finished* run that is not in the history (for example the tab was closed right after inference), it is imported once, marked *Recovered*, and announced on the start screen. Incomplete runs are never imported.

## Export and delete

* **ZIP** on a history row builds the usual ZIP from that entry (no inference, no opening) and hands it to the browser. The ZIP never contains the original video (it is not in the history).
* **Delete** needs a second explicit tap (*Yes, delete* / *Keep it*), removes that entry from every store that holds it, and leaves all other entries untouched. Entry ids are validated; a path cannot escape the entries folder.

## Device indicators and the CPU rule

* The start screen shows **GPU ready · \<name\>** or a warning chip **No GPU: CPU only, slow (asks first)**.
* The Results screen shows the **observed** device, from what happened, not from what was requested: *"Inference ran on the GPU · name"* only if CUDA memory use was measured during inference; *"ran on the CPU (you confirmed)"* only if CPU was requested and no CUDA memory was used; otherwise *"Inference device not confirmed"* with the reason. For the synthetic demo/test stand-in it says no pose model ran. This is stored in the entry. (CUDA memory is measured in the notebook process with `torch.cuda.max_memory_allocated`; DeepLabCut runs in-process. That this measurement works with a real DeepLabCut run is **not verified**.)
* **No silent CPU fallback.** Without a GPU, nothing starts: a confirmation screen explains that the CPU can take many times longer (no time estimate is invented), how to switch runtime (which restarts the session, so the video must be added again, and which would erase a session-only history), and offers **Continue on CPU (slow)** or **Cancel**. The confirmation is per analysis. Below the UI, `colab.analyze` itself refuses to build the real model on a CPU unless told `allow_cpu=True` (`CpuNotConfirmed`), so no code path falls back silently. The expert notebook has an explicit `ALLOW_SLOW_CPU` box.

## Limits and not verified

* Real Google Drive (mount, permission window, quota, latency, behaviour on disconnection mid-write, Trash), real Colab runtime recycling, iOS Safari: **not verified**. Drive failures are only simulated (a failing store, a refusing mounter).
* Large histories on Drive: the list reads every `entry.json` once per refresh; with many entries on a slow mount the list can take a while. There is no pagination of reads, only of display (8 per page).
* Entries are not encrypted by HamsterSense; they are as private as the folder they live in.
* The history keeps what an analysis wrote. It does not compare analyses over time and makes no statement about an animal.
