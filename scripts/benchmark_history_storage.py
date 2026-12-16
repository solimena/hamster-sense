"""Measure what one analysis occupies in the history, per archive mode. Prints measured numbers; claims nothing it did not measure.

Usage:  python scripts/benchmark_history_storage.py [--frames 389] [--width 720] [--height 1280] [--landmarks 27]

What it does (synthetic data only, no model, no GPU, no network, no user recording):

1. END-TO-END: builds a synthetic clip of the given size, runs the real pipeline with the stand-in adapter (5 landmarks), saves the finished run as a
   compact and as a full archive in a temporary folder and reports the bytes of each, file by file.
2. POSE TABLE SCALING: the stand-in has 5 landmarks, a real SuperAnimal model more. This builds a pose table in the real CSV schema with the given
   number of landmarks and **random-walk coordinates plus noise at full 3-decimal precision** (deliberately hard to compress, i.e. pessimistic for
   lossless coding) and reports the xz size. Real model output was NOT measured here: no real analysis could be run in this workspace.

The synthetic video is noisy texture (pessimistic for JPEG) and not an animal. Numbers from a real 13 s phone video will differ.
"""

from __future__ import annotations

import argparse
import lzma
import random
import tempfile
from pathlib import Path

import cv2
import numpy as np

from hamstersense import colab
from hamstersense import history as H
from hamstersense.pose.synthetic import SyntheticAdapter, SyntheticSpec, write_synthetic_video
from hamstersense.report.exports import POSE_COLUMNS


def kb(n: int) -> str:
    return f"{n / 1024:8.1f} KB"


def pose_table_bytes(frames: int, landmarks: int, fps: float = 30.0, seed: int = 1) -> tuple[int, int]:
    rng = random.Random(seed)
    names = [f"landmark_{i:02d}" for i in range(landmarks)]
    pos = {n: [rng.uniform(100, 600), rng.uniform(100, 1100)] for n in names}
    lines = [",".join(POSE_COLUMNS)]
    for f in range(frames):
        for n in names:
            pos[n][0] += rng.gauss(0, 3.0)
            pos[n][1] += rng.gauss(0, 3.0)
            conf = min(1.0, max(0.0, rng.gauss(0.8, 0.15)))
            lines.append(f"1.0,bench,{f},{f / fps:.6f},{n},{pos[n][0]:.3f},{pos[n][1]:.3f},{conf:.4f},ok,true,benchmark-model")
    raw = ("\n".join(lines) + "\n").encode()
    return len(raw), len(lzma.compress(raw, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32, preset=H.XZ_PRESET))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=389)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=1280)
    ap.add_argument("--landmarks", type=int, default=27)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="hs-bench-") as d:
        d = Path(d)
        spec = SyntheticSpec(seed=0, width=a.width, height=a.height, n_frames=a.frames, occluded_frames=(30, 40), no_detection_frames=(50, 55), low_conf_frames=(60, 70))
        clip = write_synthetic_video(d / "clip.mp4", spec)
        s = colab.Settings(camera_view="top_down_fixed", session_id="bench", weights_authorization="academic-noncommercial", hosted_processing_ack=True)  # the stand-in is used; no weights
        work = d / "work"
        work.mkdir()
        prov = colab.collect_provenance(s, "bench", "0" * 40, "")
        colab.analyze(clip, work, s, prov, adapter=SyntheticAdapter(spec))
        print(f"clip: {a.width}x{a.height}, {a.frames} frames, original file {kb(clip.stat().st_size)} (never stored)")
        print("raw files of the finished run (what a ZIP would hold, before compression):")
        for p in sorted((work / "run").iterdir()):
            if p.is_file():
                print(f"   run/{p.name:28s}{kb(p.stat().st_size)}")
        sizes = {}
        for mode in H.MODES:
            st = H.HistoryStore(d / f"store-{mode}", "local")
            en = st.add(work, mode=mode)
            sizes[mode] = st.usage()["bytes"]
            print(f"\n{mode.upper()} archive: {kb(sizes[mode])} on disk for the whole store (entry.json included), {len(en.data['files'])} files")
            for rel, rec in sorted(en.data["files"].items(), key=lambda kv: -kv[1]["bytes"])[:8]:
                print(f"   {rel:52s}{kb(rec['bytes'])}" + (f"  (raw {kb(rec['raw_bytes']).strip()})" if rec.get("codec") else ""))
        est = H.estimate_archive(work)
        print(f"\nestimate_archive(): compact {kb(est['compact'])}, full {kb(est['full'])} (measured on the same payload)")
        verdict = "UNDER" if sizes["compact"] < 500 * 1024 else "OVER"
        print(f"compact end-to-end with {5} stand-in landmarks: {kb(sizes['compact'])} -> {verdict} the 500 KB target (synthetic clip)")
        raw, xz = pose_table_bytes(a.frames, a.landmarks)
        print(f"\npose table, {a.landmarks} landmarks x {a.frames} frames, noisy random-walk coordinates: raw {kb(raw)} -> xz {kb(xz)}")
        base = sizes["compact"] - next(r["bytes"] for k, r in H.HistoryStore(d / "store-compact", "local").list()[0][0].data["files"].items() if k == "run/pose.csv.xz")
        total = base + xz
        print(f"compact estimate with {a.landmarks} noisy landmarks (other files as measured above): {kb(total)} -> {'UNDER' if total < 500 * 1024 else 'OVER'} 500 KB")
        print("\nNot measured: a real model's output, a real phone video's JPEG size, Google Drive's own accounting.")


if __name__ == "__main__":
    main()
