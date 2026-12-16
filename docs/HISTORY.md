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

## What an entry contains

`entries/<UTC timestamp>-<video SHA-256 prefix>-<random>/` with `entry.json` and `work/`:

* `work/run/**` (poses, quality, metadata, provenance, annotated video, review frames, best frame), `independent_sample.json`, `independent_frames/**`, `annotation_tool.html`, `playback/annotated_h264.mp4`.
* `entry.json`: schema, the video's SHA-256, name, size and frame count, declared camera view, the model identity, the settings that matter, a **fingerprint** (see below), the inference **device record**, a manifest (SHA-256 and size of every file), `original_video_stored: false`, `scientific_validation_claimed: false`. Everything is read back from the run's own files, so the history cannot disagree with the exports.

Important privacy facts: an entry **does** contain image content from the video (about 20 raw sample frames, review frames and an annotated copy of the video). It **never** contains the original video, model weights or anything about other people. A typical entry is a few to a few tens of MB (the size is shown on its row), so delete what you do not need.

Entries are **atomic**: written into a hidden `.incoming-*` folder and renamed into place as the last step, so a disconnection during a save leaves no visible half entry (leftover temporary folders older than an hour are cleaned up). There is **no central index file**: the list is read from the entries themselves, so one damaged entry (reported as "could not be read") never affects the others. Opening verifies every file against its recorded SHA-256.

## Opening, duplicates and recovery

* **Immediately on launch** the start screen shows the latest saved analysis and **Saved analyses (n)**. **Open** copies the entry into a local scratch folder, verifies it, and draws the usual Results screen: frame, the four separate measures, annotated video, report, ZIP. **No model is built and no inference runs.** The page says *"Nothing was analysed again"* and that the original video is not in the history.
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
