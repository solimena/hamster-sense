"""'Find the animal' (experimental, expert section): choose a video, identify the hamster (automatic proposal or one tap), follow it, see where it could not be followed.

Nothing is uploaded. Only the identified, followed animal may feed later movement/posture analysis (tracking.gate); everything else is unknown, not inactivity.
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from hamstersense.i18n import e, tr
from hamstersense.techlog import quiet
from hamstersense.tracking import TrackState, evaluate_gate, mask_from_rle
from hamstersense.tracking import registry as R
from hamstersense.tracking.backends.base import BackendUnavailable
from hamstersense.tracking.pipeline import STATE_COLORS, grid_cells, propose, prompt_from_candidate, prompt_from_cell, track_video, write_result
from hamstersense.tracking.types import Prompt, TrackingConfig

SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"  # facebookresearch/sam2 (official), commit whose API was read
MOMENTS = (0.0, 0.25, 0.5, 0.75)
STATE_KEYS = {"tracked": "f_res_tracked", "uncertain": "f_res_uncertain", "occluded": "f_res_occluded", "out_of_frame": "f_res_out", "lost": "f_res_lost",
              "absent": "f_res_absent", "not_selected": "f_res_notsel"}


def _png(img: np.ndarray, max_side: int = 720) -> bytes:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def draw_grid(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for k, (x0, y0, x1, y1) in enumerate(grid_cells(w, h)):
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1) - 1, int(y1) - 1), (255, 255, 255), max(1, w // 400))
        cv2.putText(out, str(k + 1), (int(x0 + 8), int(y0 + 8 + w // 25)), cv2.FONT_HERSHEY_SIMPLEX, max(0.7, w / 600), (0, 255, 255), max(2, w // 300))
    return out


def draw_candidates(img: np.ndarray, cands) -> np.ndarray:
    out = img.copy()
    for k, d in enumerate(cands):
        x0, y0, x1, y1 = (int(v) for v in d.box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), max(2, out.shape[1] // 300))
        cv2.putText(out, str(k + 1), (x0 + 4, y0 + 6 + out.shape[1] // 25), cv2.FONT_HERSHEY_SIMPLEX, max(0.7, out.shape[1] / 600), (0, 255, 255), max(2, out.shape[1] // 300))
    return out


def draw_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tint = out.copy()
    tint[mask] = (0, 200, 255)
    out = cv2.addWeighted(tint, 0.35, out, 0.65, 0)
    cv2.drawContours(out, cnts, -1, (0, 255, 255), max(2, out.shape[1] // 300))
    return out


def pick_engine() -> dict:
    """Best installed identification/tracking engine. Never downloads. The basic motion follower is the last resort and says so."""
    for cid in ("owlv2+sam2.1", "tap+sam2.1"):
        if R.available(R.BY_ID[cid])[0]:
            return {"id": cid, "label": R.BY_ID[cid].label, "models": True}
    return {"id": "motion_mog2", "label": R.BY_ID["motion_mog2"].label, "models": False}


class FindAnimal:
    def __init__(self, app):
        self.app = app
        self.video = None
        self.frames: dict[int, np.ndarray] = {}
        self.moment = 0
        self.cands = []
        self.pending = None
        self.result = None
        self.engine = None  # probed only when the owner opens this screen: building the app must not look for model libraries
        self._build()

    # ------------------------------------------------------------------ widgets
    def _build(self) -> None:
        w, a = self.app.w, self.app
        full = w.Layout(width="100%")
        self.head, self.msg, self.q, self.res_html = (w.HTML(layout=full) for _ in range(4))
        self.upload = w.FileUpload(accept="video/*", multiple=False, description="", layout=w.Layout(width="100%"))
        self.upload.add_class("hs-fileup")
        self.upload.observe(self._on_upload, names="value")
        self.img = w.Image(format="png", layout=w.Layout(width="100%", max_width="720px"))
        self.tl = w.Image(format="png", layout=w.Layout(width="100%", max_width="720px"))
        self.pick_btns = [a._btn("hs-secondary", None) for _ in range(9)]
        for k, bt in enumerate(self.pick_btns):
            bt.layout = w.Layout(width="100%", min_height="48px", display="none")
            bt.on_click(lambda _b, k=k: self._picked(k))
        self.grid_box = w.GridBox(self.pick_btns, layout=w.Layout(width="100%", grid_template_columns="repeat(3, 1fr)", grid_gap="8px"))
        self.b_none = a._btn("hs-ghost", None)
        self.b_none.layout = w.Layout(width="100%", min_height="48px", display="none")
        self.b_none.on_click(lambda _b: self._show_selection(note_grid=True))
        self.b_moment = a._btn("hs-ghost", None)
        self.b_moment.on_click(lambda _b: self._next_moment())
        self.b_yes, self.b_no = a._btn("hs-primary", "check"), a._btn("hs-ghost", None)
        for bt in (self.b_yes, self.b_no):
            bt.layout = w.Layout(width="100%", min_height="48px", display="none")
        self.b_yes.on_click(lambda _b: self._confirmed())
        self.b_no.on_click(lambda _b: self._rechoose())
        self.b_install = a._btn("hs-secondary", None)
        self.b_install.layout = w.Layout(width="100%", min_height="48px", display="none")
        self.b_install.on_click(lambda _b: self._install())
        self.b_back = a._btn("hs-ghost", None)
        self.b_back.on_click(lambda _b: a.consumer.go_home())
        self.body = w.VBox([self.head, self.msg, self.b_install, self.upload, self.img, self.q, self.grid_box, self.b_none, self.b_yes, self.b_no, self.b_moment, self.tl, self.res_html, self.b_back], layout=full)
        self.body.add_class("hs-stack")
        a.screens["find"] = self.body
        a.screens["find"].add_class("hs-stack")

    def retext(self) -> None:
        L = self.app.lang
        t = lambda k, **kw: tr(L, k, **kw)  # noqa: E731
        self.head.value = f'<div class="hs-h1">{e(t("f_title"))}</div><div class="hs-small">{e(t("f_intro"))}</div>'
        self.upload.tooltip = t("f_choose")
        self.b_none.description, self.b_moment.description = t("f_none_of"), t("f_other_moment")
        self.b_yes.description, self.b_no.description, self.b_back.description = t("f_yes"), t("f_no"), t("f_back")
        self.b_install.description = t("f_install")
        self._engine_note()

    def _engine_note(self) -> None:
        L = self.app.lang
        if self.engine is None:
            self.msg.value = ""
            self.b_install.layout.display = "none"
            return
        parts = [f'<div class="hs-small">{e(tr(L, "f_engine", m=self.engine["label"]))}</div>']
        if not self.engine["models"]:
            parts.append(f'<div class="hs-small">{e(tr(L, "f_need_engine"))}</div>')
        self.msg.value = "".join(parts)
        self.b_install.layout.display = "" if not self.engine["models"] and not os.environ.get("HAMSTERSENSE_DISABLE_ENGINE_INSTALL") else "none"

    def open(self) -> None:
        self.reset()
        self.app._go("find")

    def reset(self) -> None:
        self.video, self.frames, self.moment, self.cands, self.pending, self.result = None, {}, 0, [], None, None
        self.engine = pick_engine()
        self.img.value, self.tl.value, self.q.value, self.res_html.value = b"", b"", "", ""
        self._hide_choices()
        self.retext()

    def _hide_choices(self) -> None:
        for bt in self.pick_btns + [self.b_none, self.b_yes, self.b_no, self.b_moment]:
            bt.layout.display = "none"

    # ------------------------------------------------------------------ steps
    def _on_upload(self, change) -> None:
        from hamstersense.app import _extract_upload
        got = _extract_upload(change["new"])
        if got is None:
            return
        L = self.app.lang
        try:
            name, data = got
            d = self.app.root / "find"
            d.mkdir(parents=True, exist_ok=True)
            path = d / (Path(name).name or "video")
            path.write_bytes(data)
            self.load(path)
        except Exception as ex:  # noqa: BLE001 - a bad file is explained, never a crash
            self.app.last_error = ex
            self.res_html.value = f'<div class="hs-card">{e(tr(L, "f_err", m=str(ex)[:200]))}</div>'

    def load(self, path: Path | str, video=None) -> None:
        """Open a video (``video`` may be an already-open reader) and show the first moment."""
        from hamstersense.io.video import VideoReader
        self.reset()
        self.video = video or VideoReader(path)
        n = self.video.info.frame_count_decoded
        want = {min(n - 1, int(f * n)) for f in MOMENTS}
        for fr in self.video.frames():
            if fr.index in want:
                self.frames[fr.index] = fr.image.copy()
            if fr.index >= max(want):
                break
        self.order = sorted(self.frames)
        self.moment = 0
        self._show_selection()

    def _frame(self) -> tuple[int, np.ndarray]:
        i = self.order[self.moment % len(self.order)]
        return i, self.frames[i]

    def _next_moment(self) -> None:
        self.moment = (self.moment + 1) % len(self.order)
        self._show_selection(note_grid=True)

    def _show_selection(self, note_grid: bool = False) -> None:
        """Automatic proposal when a detector is installed and the animal is unambiguous at the first moment; otherwise numbered candidates or a 3x3 grid."""
        L = self.app.lang
        self._hide_choices()
        self.res_html.value, self.tl.value, self.pending = "", b"", None
        i, im = self._frame()
        h, w = im.shape[:2]
        self.cands = []
        if not note_grid and self.engine["id"] == "owlv2+sam2.1":
            try:
                self.msg.value = f'<div class="hs-small">{e(tr(L, "f_looking"))}</div>'
                det, _ = R.make_backends(self.engine["id"])
                cands, auto, _notes = propose(self.video, det, TrackingConfig())
                self.cands = cands[:9]
            except BackendUnavailable as ex:
                self.app.last_error = ex
            self._engine_note()
        if self.cands:
            self.img.value = _png(draw_candidates(im, self.cands))
            self.q.value = f'<div style="font-weight:650">{e(tr(L, "f_tap_cands"))}</div>'
            for k, bt in enumerate(self.pick_btns):
                bt.layout.display = "" if k < len(self.cands) else "none"
                bt.description = tr(L, "f_cand", n=k + 1)
            self.b_none.layout.display = ""
        else:
            self.img.value = _png(draw_grid(im))
            self.q.value = f'<div style="font-weight:650">{e(tr(L, "f_tap_grid"))}</div>'
            for k, bt in enumerate(self.pick_btns):
                bt.layout.display = ""
                bt.description = tr(L, "f_square", n=k + 1)
        self.b_moment.layout.display = ""
        self.cand_frame = i

    def _picked(self, k: int) -> None:
        i, im = self._frame()
        h, w = im.shape[:2]
        self.pending = prompt_from_candidate(k, self.cands, i) if self.cands else prompt_from_cell(k, w, h, i)
        self._track()

    def _tracker(self):
        _, trk = R.make_backends(self.engine["id"]) if self.engine["id"] != "motion_mog2" else R.make_backends("motion_mog2")
        return trk

    def _track(self) -> None:
        L = self.app.lang
        self._hide_choices()
        self.q.value = f'<div class="hs-small">{e(tr(L, "f_tracking"))}</div>'
        try:
            with quiet(self.app.root / "technical.log", "find the animal"):
                self.result = track_video(self.video, self._tracker(), prompts=[self.pending])
        except Exception as ex:  # noqa: BLE001
            self.app.last_error = ex
            self.q.value = ""
            self.res_html.value = f'<div class="hs-card">{e(tr(L, "f_err", m=str(ex)[:200]))}</div>'
            return
        fr = {f.frame_index: f for f in self.result.frames}.get(self.pending.frame_index)
        _, im = self._frame()
        if fr is not None and fr.mask_rle is not None and fr.state in (TrackState.TRACKED, TrackState.UNCERTAIN):
            self.img.value = _png(draw_mask(im, mask_from_rle(fr.mask_rle)))
        self.q.value = f'<div style="font-weight:650">{e(tr(L, "f_confirm_q"))}</div>'
        self.b_yes.layout.display = ""
        self.b_no.layout.display = ""

    def _rechoose(self) -> None:
        self.result = None
        self._show_selection(note_grid=True)

    def _confirmed(self) -> None:
        L = self.app.lang
        self._hide_choices()
        res = self.result
        res.notes.append("owner_confirmed_selection")
        g = evaluate_gate(res)
        counts = res.counts()
        total = len(res.frames)
        lines = "".join(f"<li>{e(tr(L, 'f_res_line', n=n, t=total, s=tr(L, STATE_KEYS[s])))}</li>" for s, n in counts.items() if n)
        out = self.app.root / "find" / "result"
        try:
            write_result(res, out, None)  # the person's own session folder; key original frames are not copied here
            saved = f'<div class="hs-small">{e(tr(L, "f_saved"))}</div>'
        except Exception as ex:  # noqa: BLE001
            self.app.last_error = ex
            saved = ""
        n = max(1, len(res.frames))
        strip = np.zeros((1, n, 3), np.uint8)
        for i, f in enumerate(res.frames):
            strip[0, i] = STATE_COLORS[f.state.value]
        self.tl.value = _png(cv2.resize(strip, (min(720, max(240, n * 2)), 36), interpolation=cv2.INTER_NEAREST))
        self.q.value = f'<div class="hs-small">{e(tr(L, "f_confirmed"))}</div>'
        self.res_html.value = (f'<div class="hs-card"><div class="hs-h2">{e(tr(L, "f_res_title"))}</div><ul>{lines}</ul>'
                               f'<div class="hs-small">{e(tr(L, "f_timeline"))}</div>'
                               f'<div style="margin-top:8px">{e(tr(L, "f_gate_ok" if g.reliable else "f_gate_no"))}</div>'
                               f'<div class="hs-small" style="margin-top:6px">{e(tr(L, "f_unknown"))}<br>{e(tr(L, "f_not_health"))}</div>{saved}</div>')

    def _install(self) -> None:
        """Explicit, owner-initiated download of the tracking models (never automatic). Output goes to the technical log."""
        L = self.app.lang
        self.msg.value = f'<div class="hs-small">{e(tr(L, "f_installing"))}</div>'
        try:
            with quiet(self.app.root / "technical.log", "tracking models install"):
                r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "pillow",
                                    f"git+https://github.com/facebookresearch/sam2@{SAM2_COMMIT}"], capture_output=True, text=True)
                print(r.stdout[-2000:], r.stderr[-2000:])
            importlib.invalidate_caches()
            ok = r.returncode == 0
        except Exception as ex:  # noqa: BLE001
            self.app.last_error = ex
            ok = False
        self.engine = pick_engine()
        self._engine_note()
        self.msg.value += f'<div class="hs-small">{e(tr(L, "f_install_done" if ok and self.engine["models"] else "f_install_failed"))}</div>'
