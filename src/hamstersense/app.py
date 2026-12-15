"""Consumer app: three mutually exclusive screens (Upload → Processing → Results) in Italian or English.

Presentation = HTML/CSS owned by ``ui_theme`` + ``dashboard.lite``; only the controls that must be native (file chooser, dropdowns, checkbox,
buttons) are ipywidgets, skinned by the same stylesheet. Each state *replaces* the previous one (``root_widget.children`` is swapped); screens
are never appended below each other.

Scientific safeguards are unchanged: the independent sample is declared and its raw frames exported *before* inference, review frames exclude
it, the evaluator is untouched, the four measures are never merged, nothing is called valid in an unsupported view, and no accuracy is claimed.
Inference, persistence (a ZIP is written right after analysis) and drawing are separate phases: a failure while drawing never removes results.
Annotation and evaluation remain the separate expert workflow (notebooks/02_expert_annotation_validation.ipynb).
"""

from __future__ import annotations

import base64
import json
import shutil
import traceback
from pathlib import Path
from typing import Callable

from hamstersense import colab
from hamstersense.dashboard import data as D
from hamstersense.dashboard import lite
from hamstersense.i18n import AUTH_KEYS, LANGS, VIEW_KEYS, detect_language, e, tr
from hamstersense.media import _sha256, normalize_video
from hamstersense.ui_theme import CSS, banner, brand, icon

MODEL_CARD = "https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse"
EXPERT_NOTEBOOK = "https://colab.research.google.com/github/solimena/hamster-sense/blob/feat/hs-001-pose-poc/notebooks/02_expert_annotation_validation.ipynb"
MAX_SECTION_BYTES = 12_000_000  # per HTML section; larger content stays in the ZIP/download buttons
BROWSER_DOWNLOAD_MAX = 25_000_000  # outside Colab a file is handed to the browser as a data URL only up to this size
VIDEO_EMBED_MAX = 8_000_000
STAGES = ("st_prepare", "st_quality", "st_landmarks", "st_save", "st_zip")


def stage_index(stage: str) -> int | None:
    """Map the pipeline's technical stage text to one of five human stages (None = unknown text: keep the current stage)."""
    s = stage.lower()
    if s.startswith(("preparing", "checking your video", "declaring", "exporting", "reading and validating")):
        return 0
    if s.startswith("checking frame quality"):
        return 1
    if s.startswith("running pose inference"):
        return 2
    if s.startswith(("writing exports", "rendering", "playback", "done")):
        return 3
    return None


def human_size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(n, 1) / 1e3:.0f} KB"


def _extract_upload(value) -> tuple[str, bytes] | None:
    """ipywidgets 8 gives a tuple of dicts, ipywidgets 7 a dict name -> {content: bytes}."""
    if not value:
        return None
    if isinstance(value, dict):
        name, d = next(iter(value.items()))
        return name, bytes(d["content"])
    d = value[0]
    return d["name"], bytes(d["content"])


def _colab_upload() -> tuple[str, bytes] | None:
    """Colab's own uploader (google.colab.files.upload): chunked, with its own progress display. Returns None when nothing was chosen."""
    from google.colab import files

    got = files.upload()
    if not got:
        return None
    name, data = next(iter(got.items()))
    return name, bytes(data)


def default_downloader(path: Path) -> str:
    """Hand a file to the user's browser. Returns 'colab' | 'browser' | 'none'. Colab: files.download. Elsewhere: a Blob download for files up to 25 MB."""
    path = Path(path)
    if colab.in_colab():
        from google.colab import files

        files.download(str(path))
        return "colab"
    if path.stat().st_size > BROWSER_DOWNLOAD_MAX:
        return "none"
    from IPython.display import Javascript, display

    b64 = base64.b64encode(path.read_bytes()).decode()
    js = ("(function(){var b=atob(%s),n=b.length,u=new Uint8Array(n);for(var i=0;i<n;i++)u[i]=b.charCodeAt(i);var url=URL.createObjectURL(new Blob([u]));"
          "var a=document.createElement('a');a.href=url;a.download=%s;document.body.appendChild(a);a.click();setTimeout(function(){a.remove();URL.revokeObjectURL(url)},2000)})();"
          % (json.dumps(b64), json.dumps(path.name)))
    display(Javascript(js))
    return "browser"


# Runs in the browser (not the kernel) so a selected file is acknowledged at once, even while a large phone video is still travelling to the runtime.
# It only writes text into ".hs-clientstatus" boxes; messages come from the box's data-* attributes (so they follow the interface language).
CLIENT_JS = r"""
(function(){
  if (window.__hsUploadHook) return; window.__hsUploadHook = true;
  function size(n){return n>=1e6?(n/1e6).toFixed(1)+' MB':Math.max(1,Math.round(n/1e3))+' KB';}
  var timers=[];
  function fill(t,f){return (t||'').replace('{name}',f.name).replace('{size}',size(f.size));}
  function boxes(){return document.querySelectorAll('.hs-clientstatus');}
  function show(k,f){boxes().forEach(function(b){b.textContent=fill(b.getAttribute(k),f);b.style.display='block';});}
  function onFile(el){
    var f=el.files&&el.files[0]; timers.forEach(clearTimeout); timers=[];
    if(!f){return;}
    show('data-sel',f);
    timers.push(setTimeout(function(){show('data-slow',f);},45000));
  }
  // ipywidgets' FileUpload creates a detached <input type=file> (its change event never reaches the document), so listen on it when it is opened.
  var origClick=HTMLInputElement.prototype.click;
  HTMLInputElement.prototype.click=function(){
    try{ if(this.type==='file' && document.querySelector('.hs-app') && !this.__hs){ this.__hs=true; this.addEventListener('change',function(){onFile(this);}); } }catch(e){}
    return origClick.apply(this,arguments);
  };
  document.addEventListener('change',function(ev){var el=ev.target; if(el&&el.type==='file'&&el.closest&&el.closest('.hs-app')&&!el.__hs) onFile(el);},true);
})();
"""


class Disclosure:
    """A full-width row button that opens/closes a body. The body is built on the first opening, so heavy content costs nothing until asked for."""

    def __init__(self, w, title: str, ic: str, build: Callable[[], list] | None = None):
        self.w, self.build, self.opened, self.loaded = w, build, False, False
        self.button = w.Button(description=title, layout=w.Layout(width="100%"))
        for c in ("hs-disc", f"hs-ic-{ic}"):
            self.button.add_class(c)
        self.body = w.VBox([], layout=w.Layout(width="100%", display="none"))
        self.body.add_class("hs-stack")
        self.body.add_class("hs-card")
        self.box = w.VBox([self.button, self.body], layout=w.Layout(width="100%"))
        self.box.add_class("hs-stack")

    def set_children(self, children: list) -> None:
        self.body.children = children
        self.loaded = True

    def toggle(self, _b=None, force: bool | None = None) -> None:
        want = (not self.opened) if force is None else force
        if want and not self.loaded and self.build is not None:
            self.set_children(self.build())
        self.opened = want
        self.body.layout.display = "flex" if want else "none"
        (self.button.add_class if want else self.button.remove_class)("hs-open")

    def reset(self) -> None:
        self.opened = self.loaded = False
        self.body.children = []
        self.body.layout.display = "none"
        self.button.remove_class("hs-open")


def _safe(method):
    """Wrap a widget callback so nothing ever fails silently: any exception becomes a visible, plain-language message and the UI stays usable."""

    def wrapper(self, *a, **k):
        try:
            return method(self, *a, **k)
        except Exception as ex:  # noqa: BLE001
            try:
                self.busy = False
                self._show_error(ex)
                self._go("results" if self.result is not None and self.screen == "results" else "upload")
                self._refresh()
            except Exception:  # noqa: BLE001 - last resort: still say something
                self.error.value = banner("bad", e(tr(self.lang, "err_generic")))
            return None

    wrapper.__name__ = method.__name__
    return wrapper


class App:
    """The whole UI. ``adapter_factory(settings, gpu)`` is replaceable in tests; production builds the real DeepLabCut adapter."""

    def __init__(self, root: Path | str | None = None, build_info: dict | None = None, adapter_factory: Callable | None = None, gpu: dict | None = None,
                 native_uploader: Callable | None = None, use_native_upload: bool | None = None, language: str | None = None,
                 language_detector: Callable | None = None, downloader: Callable | None = None):
        import ipywidgets as w

        self.w = w
        self.root = Path(root) if root else Path.cwd()
        self.build = build_info or {"repo_ref": "", "commit": "unknown", "expected_commit": ""}
        self.adapter_factory = adapter_factory
        self.gpu = gpu if gpu is not None else colab.gpu_status()
        self.native_uploader = native_uploader or _colab_upload
        self.use_native = colab.in_colab() if use_native_upload is None else use_native_upload
        self.downloader = downloader or default_downloader
        if language in LANGS:
            self.lang, self.lang_source = language, "explicit"
        else:
            self.lang, self.lang_source = detect_language(language_detector)
        self.screen = "upload"
        self.busy = False
        self.result: dict | None = None
        self.settings: colab.Settings | None = None
        self.last_error: BaseException | None = None
        self.results_shown = False
        self.file_label = ""
        self.persisted: dict | None = None
        self.persist_error: BaseException | None = None
        self.render_errors: list = []
        self.conv: dict | None = None
        self.stage_i = 0
        self.demo_run = False
        self._err: tuple | None = None
        self._run: D.RunData | None = None
        self._build_widgets()
        self._texts()
        self._go("upload")
        self._refresh()

    # ------------------------------------------------------------------ construction
    def _btn(self, cls: str, ic: str | None = None):
        b = self.w.Button(description="", layout=self.w.Layout(width="100%"))
        for c in ([cls] + ([f"hs-ic-{ic}"] if ic else [])):
            b.add_class(c)
        return b

    def _build_widgets(self) -> None:
        w = self.w
        full = w.Layout(width="100%")
        # --- top bar (always visible): brand + language switch
        self.header = w.HTML(layout=w.Layout(flex="1 1 150px", min_width="0"))
        self.lang_en, self.lang_it = self._btn("hs-lang"), self._btn("hs-lang")
        self.lang_en.description, self.lang_it.description = "EN", "IT"
        for b in (self.lang_en, self.lang_it):
            b.layout = w.Layout(width="auto")
        self.lang_en.on_click(lambda _b: self.set_language("en"))
        self.lang_it.on_click(lambda _b: self.set_language("it"))
        self.langs = w.HBox([self.lang_en, self.lang_it], layout=w.Layout(width="auto", flex="0 0 auto"))
        self.langs.add_class("hs-langs")
        self.top = w.HBox([self.header, self.langs], layout=full)
        self.top.add_class("hs-bar-top")
        # --- upload screen
        self.up_head = w.HTML(layout=full)
        self.lbl_head = w.HTML(layout=full)
        self.error = w.HTML(layout=full)
        self.status = w.HTML(layout=full)
        self.lbl_view, self.lbl_auth = w.HTML(layout=full), w.HTML(layout=full)
        self.view = w.Dropdown(options=[("", "")], value="", layout=full)
        self.auth = w.Dropdown(options=[("", "")], value="", layout=full)
        self.hosted = w.Checkbox(value=False, indent=False, description="", layout=full)
        self.view_hint, self.auth_hint = w.HTML(layout=full), w.HTML(layout=full)
        self.hint = w.HTML(layout=full)
        self.before = w.VBox([self.lbl_head, self.lbl_view, self.view, self.view_hint, self.lbl_auth, self.auth, self.auth_hint, self.hosted, self.hint], layout=full)
        self.before.add_class("hs-card")
        self.before.add_class("hs-stack")
        self.drop_html = w.HTML(layout=full)
        self.upload = w.FileUpload(accept="video/*", multiple=False, description="", layout=full)
        self.upload.add_class("hs-primary")
        self.upload.add_class("hs-ic-upload")
        self.upload.add_class("hs-fileup")
        self.pick_btn = self._btn("hs-primary", "upload")
        self.client_status = w.HTML(layout=full)
        self.native_out = w.Output(layout=full)
        main_picker = self.pick_btn if self.use_native else self.upload
        self.drop = w.VBox([self.drop_html, main_picker, self.client_status, self.native_out], layout=full)
        self.drop.add_class("hs-drop")
        self.drop.add_class("hs-stack")
        self.adv_path = w.Text(value="", placeholder="/content/drive/MyDrive/clip.mp4", layout=full)
        self.adv_path_btn = self._btn("hs-ghost")
        self.other_hint = w.HTML(layout=full)
        self.other_note = w.HTML(layout=full)
        self.other = Disclosure(w, "", "folder", lambda: [])
        self.other.set_children([self.other_hint] + ([self.upload] if self.use_native else []) + [self.adv_path, self.adv_path_btn])
        sty = {"description_width": "initial"}
        self.adv_session = w.Text(value="", placeholder="auto", layout=full)
        self.adv_conf = w.FloatSlider(value=0.5, min=0, max=1, step=0.05, readout_format=".2f", style=sty, layout=full)
        self.adv_view = w.FloatSlider(value=0.5, min=0, max=1, step=0.05, readout_format=".2f", style=sty, layout=full)
        self.adv_n = w.IntSlider(value=20, min=5, max=100, step=5, style=sty, layout=full)
        self.adv_seed = w.IntText(value=12345, style=sty, layout=full)
        self.adv_review = w.IntSlider(value=20, min=0, max=60, step=5, style=sty, layout=full)
        self.adv_zip_video = w.Checkbox(value=False, indent=False, layout=full)
        self.adv_intro = w.HTML(layout=full)
        self.advanced = Disclosure(w, "", "sliders")
        self.advanced.set_children([self.adv_intro, self.adv_session, self.adv_conf, self.adv_view, self.adv_n, self.adv_seed, self.adv_review, self.adv_zip_video])
        self.demo_title = w.HTML(layout=full)
        self.demo_btn = self._btn("hs-ghost", "play")
        self.demo_card = w.VBox([self.demo_title, self.demo_btn], layout=full)
        self.demo_card.add_class("hs-card")
        self.demo_card.add_class("hs-stack")
        self.screens = {}
        self.screens["upload"] = w.VBox([self.up_head, self.error, self.before, self.drop, self.status, self.other.box, self.advanced.box, self.demo_card], layout=full)
        # --- processing screen
        self.progress = w.HTML(layout=full)
        self.screens["processing"] = w.VBox([self.progress], layout=full)
        # --- results screen
        self.res_error = w.HTML(layout=full)
        self.res_head, self.res_frame, self.res_tiles, self.res_video = (w.HTML(layout=full) for _ in range(4))
        self.results = w.VBox([], layout=full)  # kept for compatibility: the container of everything below the actions
        self.downloads_info = w.HTML(layout=full)
        self.dl_msg = w.HTML(layout=full)
        self.report_btn = self._btn("hs-primary", "report")
        self.zip_btn = self._btn("hs-secondary", "download")
        self.restart_btn = self._btn("hs-ghost", "plus")
        self.retry_btn = self._btn("hs-ghost", "refresh")
        self.retry_btn.layout = w.Layout(width="100%", display="none")
        self.report_file_btn = self._btn("hs-ghost", "report")
        self.ann_btn = self._btn("hs-ghost", "film")
        self.orig_btn = self._btn("hs-ghost", "film")
        self.actions_out = w.Output(layout=w.Layout(width="100%", height="0px", overflow="hidden"))  # only runs the browser download script
        self.more = Disclosure(w, "", "download")
        self.more.set_children([self.report_file_btn, self.ann_btn, self.orig_btn])
        self.actions_row = w.HBox([self.report_btn, self.zip_btn, self.restart_btn], layout=full)
        self.actions_row.add_class("hs-row")
        self.actions = w.VBox([self.downloads_info, self.actions_row, self.dl_msg, self.retry_btn, self.more.box, self.actions_out], layout=full)
        self.actions.add_class("hs-card")
        self.actions.add_class("hs-stack")
        self.downloads_box = self.actions  # kept for compatibility
        self.card_head = w.VBox([self.res_head], layout=full)
        self.card_head.add_class("hs-card")
        self.card_frame = w.VBox([self.res_frame], layout=full)
        self.card_frame.add_class("hs-card")
        self.card_tiles = w.VBox([self.res_tiles], layout=full)
        self.card_tiles.add_class("hs-card")
        self.card_video = w.VBox([self.res_video], layout=full)
        self.card_video.add_class("hs-card")
        self.disc_orig = Disclosure(w, "", "film", lambda: [w.HTML(self._guard("Original video", lambda: self._video_card(self._orig_path(), "vid_orig")))])
        self.disc_charts = Disclosure(w, "", "chart", lambda: [w.HTML(self._guard("Charts", lambda: lite.charts_html(self._need_run(), self.lang)))])
        self.disc_review = Disclosure(w, "", "image", lambda: [w.HTML(self._guard("Review frames", lambda: lite.review_html(self._need_run(), self.lang)))])
        self.disc_tech = Disclosure(w, "", "terminal", lambda: [w.HTML(self._guard("Technical details", lambda: lite.technical_html(self._need_run(), self.lang, self.result["run_dir"])))])
        self.disc_science = Disclosure(w, "", "flask", lambda: [w.HTML(self._guard("Scientific status", lambda: lite.science_html(self._need_run(), self.lang)))])
        self.discs = (self.disc_orig, self.disc_charts, self.disc_review, self.disc_tech, self.disc_science)
        self.footer = w.HTML(layout=full)
        self.results_main = w.VBox([self.res_error, self.card_head, self.card_frame, self.card_tiles, self.actions, self.card_video, self.disc_orig.box,
                                    self.disc_charts.box, self.disc_review.box, self.disc_tech.box, self.disc_science.box, self.footer], layout=full)
        self.results_main.add_class("hs-stack")
        # in-app report (a second view inside the Results screen, with its own back button; the ZIP stays one tap away)
        self.report_view = w.HTML(layout=full)
        self.report_card = w.VBox([self.report_view], layout=full)
        self.report_card.add_class("hs-card")
        self.back_btn, self.back_btn2 = self._btn("hs-ghost", "back"), self._btn("hs-ghost", "back")
        self.zip_btn2 = self._btn("hs-secondary", "download")
        self.report_file_btn2 = self._btn("hs-ghost", "report")
        self.report_row = w.HBox([self.back_btn, self.zip_btn2], layout=full)
        self.report_row.add_class("hs-row")
        self.report_main = w.VBox([self.back_btn2, self.report_card, self.report_row, self.report_file_btn2], layout=full)
        self.report_main.add_class("hs-stack")
        self.screens["results"] = w.VBox([self.results_main], layout=full)
        self.screens["results"].add_class("hs-stack")
        self.screens["upload"].add_class("hs-stack")
        self.screens["processing"].add_class("hs-stack")
        self.root_widget = w.VBox([self.top, self.screens["upload"]], layout=w.Layout(width="100%", max_width="780px"))
        self.root_widget.add_class("hs-app")
        self.root_widget.add_class("hs-stack")
        # --- wiring
        for x in (self.view, self.hosted, self.auth):
            x.observe(self._on_answer, names="value")
        self.upload.observe(self._on_upload, names="value")
        self.pick_btn.on_click(self._on_pick)
        self.demo_btn.on_click(self._on_demo)
        self.adv_path_btn.on_click(self._on_path)
        self.restart_btn.on_click(self._on_reset)
        self.zip_btn.on_click(lambda _b: self._on_save("zip"))
        self.zip_btn2.on_click(lambda _b: self._on_save("zip"))
        self.report_file_btn.on_click(lambda _b: self._on_save("report"))
        self.report_file_btn2.on_click(lambda _b: self._on_save("report"))
        self.ann_btn.on_click(lambda _b: self._on_save("annotated"))
        self.orig_btn.on_click(lambda _b: self._on_save("original"))
        self.report_btn.on_click(self._on_view_report)
        self.back_btn.on_click(self._on_back)
        self.back_btn2.on_click(self._on_back)
        self.retry_btn.on_click(self._on_retry)
        for d in (self.other, self.advanced, self.more) + self.discs:
            d.button.on_click(self._disc_cb(d))

    def _disc_cb(self, d: Disclosure):
        def cb(_b=None):
            try:
                d.toggle()
            except Exception as ex:  # noqa: BLE001
                self._show_error(ex)

        return cb

    # ------------------------------------------------------------------ language
    def set_language(self, lang: str) -> None:
        if lang not in LANGS or lang == self.lang:
            return
        self.lang = lang
        self._texts()
        self._refresh()
        if self.screen == "processing":
            self._progress_render()
        if self._err is not None:
            self._render_error()
        if self.result is not None and self.screen == "results":
            self._rebuild_results()

    def _texts(self) -> None:
        """(Re)write every piece of interface text in the current language. Values the person chose (view, licence, tick box) are kept."""
        L, w = self.lang, self.w
        self.header.value = CSS + brand(tr(L, "app_name"))
        for b, c in ((self.lang_en, "en"), (self.lang_it, "it")):
            (b.add_class if self.lang == c else b.remove_class)("hs-on")
            b.tooltip = tr(L, "lang_label")
        gpu = (f'<span class="hs-chip">{icon("check", 14)}{e(tr(L, "gpu_ready"))} · {e(self.gpu["gpu"])}</span>' if self.gpu["cuda_available"] else
               f'<span class="hs-chip warn">{icon("alert", 14)}{e(tr(L, "gpu_missing"))} ({e(tr(L, "gpu_missing_hint"))})</span>')
        self.up_head.value = (f'<div class="hs-h1">{e(tr(L, "up_title"))}</div><div class="hs-sub">{e(tr(L, "tagline"))}</div>'
                              f'<div style="margin-top:8px">{gpu}<span class="hs-chip mute">{icon("shield", 14)}{e(tr(L, "badge_research"))}</span></div>')
        self.lbl_head.value = f'<div class="hs-h2">{e(tr(L, "up_before"))}</div>'
        self.lbl_view.value = f'<div class="hs-flabel">{e(tr(L, "view_label"))}</div>'
        self.lbl_auth.value = f'<div class="hs-flabel">{e(tr(L, "auth_label"))}</div>'
        self.view_hint.value = f'<div class="hs-small">{e(tr(L, "view_hint"))}</div>'
        self.auth_hint.value = (f'<div class="hs-small">' + e(tr(L, "auth_hint", card="@@")).replace("@@", f'<a href="{MODEL_CARD}" target="_blank" rel="noopener">{e(tr(L, "model_card"))}</a>') + "</div>")
        cur_view, cur_auth = self.view.value, self.auth.value
        self.view.options = [(tr(L, "view_placeholder"), "")] + [(tr(L, k), v) for v, k in VIEW_KEYS.items()]
        self.auth.options = [(tr(L, "auth_placeholder"), "")] + [(tr(L, k), v) for v, k in AUTH_KEYS.items()]
        self.view.value, self.auth.value = cur_view, cur_auth
        self.hosted.description = tr(L, "privacy_check")
        self.drop_html.value = (f'<div class="hs-dropicon">{icon("upload", 26)}</div><div class="hs-h2">{e(tr(L, "drop_title"))}</div>'
                                f'<div class="hs-small">{e(tr(L, "drop_sub"))}</div>')
        self.pick_btn.description = tr(L, "choose_video")
        self.upload.description = ""
        self.upload.tooltip = tr(L, "choose_video")  # shown by CSS (ipywidgets appends " (0)" to a FileUpload label)
        self.client_status.value = (f'<div class="hs-clientstatus" role="status" data-sel="{e(tr(L, "client_selected", name="{name}", size="{size}"))}" '
                                    f'data-slow="{e(tr(L, "client_slow", name="{name}", size="{size}"))}"></div>')
        self.other.button.description = tr(L, "other_ways")
        self.other_hint.value = f'<div class="hs-small">{e(tr(L, "other_ways_hint"))}</div>'
        self.adv_path.placeholder = "/content/drive/MyDrive/clip.mp4"
        self.adv_path.description = ""
        self.adv_path_btn.description = tr(L, "path_use")
        self.advanced.button.description = tr(L, "advanced")
        self.adv_intro.value = f'<div class="hs-small">{e(tr(L, "adv_intro"))} <a href="{EXPERT_NOTEBOOK}" target="_blank" rel="noopener">{e(tr(L, "adv_expert"))}</a></div>'
        for wd, k in ((self.adv_session, "adv_session"), (self.adv_conf, "adv_conf"), (self.adv_view, "adv_view"), (self.adv_n, "adv_n"), (self.adv_seed, "adv_seed"),
                      (self.adv_review, "adv_review")):
            wd.description = tr(L, k)
        self.adv_zip_video.description = tr(L, "adv_zip_video")
        self.demo_title.value = f'<div class="hs-h2">{e(tr(L, "demo_title"))}</div><div class="hs-sub">{e(tr(L, "demo_body"))}</div>'
        self.demo_btn.description = tr(L, "demo_btn")
        # results screen
        self.report_btn.description = tr(L, "act_report")
        self.zip_btn.description = tr(L, "act_zip" if self.persisted or self.result is None else "act_zip_again")
        self.zip_btn2.description = self.zip_btn.description
        self.restart_btn.description = tr(L, "act_new")
        self.retry_btn.description = tr(L, "act_retry")
        self.back_btn.description = self.back_btn2.description = tr(L, "act_back")
        self.report_file_btn.description = self.report_file_btn2.description = tr(L, "act_report_file")
        self.ann_btn.description = tr(L, "act_annotated")
        self.orig_btn.description = tr(L, "act_original")
        self.more.button.description = tr(L, "more_downloads")
        self.disc_orig.button.description = tr(L, "vid_orig")
        self.disc_charts.button.description = tr(L, "sec_charts")
        self.disc_review.button.description = tr(L, "sec_review")
        self.disc_tech.button.description = tr(L, "sec_tech")
        self.disc_science.button.description = tr(L, "sec_science")
        self.footer.value = f'<div class="hs-small" style="text-align:center">{e(tr(L, "footer"))}</div>'

    # ------------------------------------------------------------------ navigation: exactly one screen at a time
    def _go(self, screen: str) -> None:
        self.screen = screen
        self.root_widget.children = (self.top, self.screens[screen])

    def _results_view(self, which: str) -> None:
        self.screens["results"].children = (self.report_main,) if which == "report" else (self.results_main,)
        self.report_open = which == "report"

    report_open = False

    # ------------------------------------------------------------------ state
    def missing(self) -> list[str]:
        out = []
        if not self.view.value:
            out.append(tr(self.lang, "todo_view"))
        if not self.auth.value:
            out.append(tr(self.lang, "todo_auth"))
        if not self.hosted.value:
            out.append(tr(self.lang, "todo_privacy"))
        return out

    @_safe
    def _on_answer(self, _change) -> None:
        self._refresh()

    def _refresh(self) -> None:
        todo = self.missing()
        locked = self.busy
        self.upload.disabled = bool(todo) or locked
        self.pick_btn.disabled = bool(todo) or locked
        self.adv_path_btn.disabled = bool(todo) or locked
        self.demo_btn.disabled = locked
        for x in (self.view, self.hosted, self.auth):
            x.disabled = locked
        L = self.lang
        self.hint.value = (f'<div class="hs-small">{e(tr(L, "todo_prefix"))} {e(", ".join(todo))}.</div>' if todo else
                           f'<div class="hs-banner">{icon("check", 20)}<div>{e(tr(L, "ready"))}</div></div>')

    def reset(self) -> None:
        """New analysis: forget the on-screen results and the per-video answers (the camera view is never carried over silently). Files stay on disk."""
        self.busy = False
        self.result = None
        self._run = None
        self._err = None
        self.error.value = self.res_error.value = self.status.value = self.progress.value = ""
        self.file_label = ""
        self.native_out.clear_output()
        self.results_shown = False
        self.render_errors = []
        self.persisted = None
        for d in self.discs:
            d.reset()
        self.more.reset()
        self.retry_btn.layout.display = "none"
        self.dl_msg.value = ""
        try:
            self.upload.value = ()
        except Exception:  # noqa: BLE001 - some widget versions do not allow resetting
            pass
        for x, v in ((self.view, ""), (self.auth, ""), (self.hosted, False)):
            x.value = v
        self._results_view("main")
        self._go("upload")
        self._refresh()

    @_safe
    def _on_reset(self, _b=None) -> None:
        self.reset()

    # ------------------------------------------------------------------ actions
    def _settings(self, demo: bool, session_id: str) -> colab.Settings:
        return colab.Settings(camera_view="top_down_fixed" if demo else self.view.value, session_id=self.adv_session.value.strip() or session_id,
                              sample_n=int(self.adv_n.value), sample_seed=int(self.adv_seed.value), confidence_threshold=float(self.adv_conf.value),
                              view_threshold=float(self.adv_view.value), weights_authorization=self.auth.value or colab.NO_AUTHORIZATION,
                              hosted_processing_ack=bool(self.hosted.value), demo_mode=demo, review_frames=int(self.adv_review.value),
                              zip_include_original_video=bool(self.adv_zip_video.value))  # fmt: skip

    def _say(self, text: str) -> None:
        self.status.value = f'<div class="hs-banner info" role="status">{icon("info", 20)}<div>{e(text)}</div></div>'

    def _ingest(self, name: str, data: bytes) -> None:
        """A file has arrived in the runtime: store it and start processing. Raises nothing the callers do not show."""
        self.file_label = f"{Path(name).name} · {human_size(len(data))}"
        if not data:
            raise colab.SettingsError(tr(self.lang, "empty_file", name=Path(name).name))
        up = self.root / "uploads"
        shutil.rmtree(up, ignore_errors=True)
        up.mkdir(parents=True)
        path = up / (Path(name).name or "video")
        path.write_bytes(data)
        self.process(path)

    @_safe
    def _on_upload(self, change) -> None:
        got = _extract_upload(change["new"])
        if got is None:
            return
        if self.busy:
            self._say(tr(self.lang, "busy_wait"))
            return
        self._ingest(*got)

    @_safe
    def _on_pick(self, _b=None) -> None:
        """Colab's native uploader. Its own chooser and progress appear below the button. Failure reveals the other ways to add a video."""
        if self.busy:
            return
        self._err = None
        self.error.value = ""
        self._say(tr(self.lang, "native_waiting"))
        got, failure = None, None
        with self.native_out:  # NB: ipywidgets' Output swallows exceptions raised inside ``with``, so they are caught inside and handled below
            try:
                got = self.native_uploader()
            except Exception as ex:  # noqa: BLE001
                failure = ex
        self.native_out.clear_output()
        if failure is not None:
            self.status.value = ""
            self.other.toggle(force=True)
            self._show_error(failure, friendly=tr(self.lang, "native_failed"))
            return
        if got is None:
            self._say(tr(self.lang, "native_none"))
            return
        self.status.value = ""
        self._ingest(*got)

    @_safe
    def _on_path(self, _b=None) -> None:
        p = Path(self.adv_path.value.strip()).expanduser()
        if not self.adv_path.value.strip() or not p.is_file():
            self._show_error(FileNotFoundError(f"No file at {p}"), friendly=tr(self.lang, "no_file_at", path=p))
            return
        self.file_label = f"{p.name} · {human_size(p.stat().st_size)}"
        self.process(p)

    @_safe
    def _on_demo(self, _b=None) -> None:
        self.run_demo()

    def run_demo(self) -> None:
        self.file_label = ""
        self.process(None, demo=True)

    # ------------------------------------------------------------------ processing screen
    def _progress_render(self) -> None:
        L = self.lang
        items = []
        for i, k in enumerate(STAGES):
            state = "done" if i < self.stage_i else ("now" if i == self.stage_i else "")
            dot = icon("check", 14) if state == "done" else ""
            note = f'<span class="hs-sn">{e(tr(L, "st_landmarks_note"))}</span>' if (k == "st_landmarks" and state == "now") else ""
            sr = tr(L, "st_done_word" if state == "done" else ("st_now_word" if state == "now" else "st_next_word"))
            items.append(f'<li class="{state}"><span class="hs-dot">{dot}</span><span class="hs-st">{e(tr(L, k))}{note}<span class="hs-sr"> ({e(sr)})</span></span></li>')
        name = tr(L, "pr_demo_file") if self.demo_run else (self.file_label or "—")
        self.progress.value = (f'<div class="hs-card hs-processing" role="status" aria-live="polite"><div class="hs-h1">{e(tr(L, "pr_title"))}</div>'
                               f'<div class="hs-file" style="margin-top:10px">{icon("film", 22)}<div class="hs-fn"><span class="hs-small" style="display:block">{e(tr(L, "pr_file"))}</span>{e(name)}</div></div>'
                               f'<div style="margin-top:12px;font-weight:650">{e(tr(L, "pr_stage_count", i=self.stage_i + 1, n=len(STAGES)))}</div>'
                               f'<div class="hs-ind" role="progressbar" aria-label="{e(tr(L, "pr_title"))}"></div>'
                               f'<ul class="hs-stages">{"".join(items)}</ul><div class="hs-small" style="margin-top:6px">{e(tr(L, "pr_note"))}</div></div>')

    def _set_progress(self, stage: str, _frac: float) -> None:
        i = stage_index(stage)
        if i is not None and i != self.stage_i:
            self.stage_i = max(self.stage_i, i)
            self._progress_render()

    def process(self, source: Path | None, demo: bool = False) -> dict | None:
        """Prepare the video, analyse it, PERSIST the results, then draw them. Never raises.

        Three independent phases. Only a failure of the first (nothing finished) may remove files, and only the unfinished run folder. Once
        inference has completed, nothing that happens while saving, drawing or reporting can delete or hide the scientific output.
        """
        if self.busy:
            self._say(tr(self.lang, "busy_wait"))
            return None
        self.busy = True
        self._err = None
        self.error.value = self.res_error.value = self.status.value = ""
        self.results_shown = False
        self.render_errors = []
        self.persisted = None
        self.demo_run = demo
        self.stage_i = 0
        self._refresh()
        self._go("processing")
        self._progress_render()
        try:
            conv, _s = self._phase_analyze(source, demo)
            if conv is False:  # analysis failed and was reported on the Upload screen
                self._go("upload")
                return None
            self.stage_i = 4
            self._progress_render()
            self._phase_persist()
            self._phase_render()
            self._results_view("main")
            self._go("results")
            return self.result
        except Exception as ex:  # noqa: BLE001 - defensive: even a bug in the phases themselves is shown, and never deletes results
            self._show_error(ex)
            self._go("results" if self.result is not None else "upload")
            return self.result
        finally:
            self.busy = False
            self._refresh()

    def _phase_analyze(self, source: Path | None, demo: bool):
        """Phase 1: video preparation + inference + exports. On failure the unfinished run folder is removed (it must never look complete)."""
        work = None
        try:
            if not demo and self.missing():
                raise colab.SettingsError(tr(self.lang, "err_need", todo=", ".join(self.missing())))
            conv = None
            session = "demo"
            if not demo:
                session = "clip-" + _sha256(Path(source))[:10]
            s = self._settings(demo, session)
            warnings = colab.validate_settings(s)
            work = colab.prepare_workspace(self.root, s.session_id)
            if not demo:
                conv = normalize_video(source, work / "input")
            video = conv["analysis_video"] if conv else None
            prov = colab.collect_provenance(s, self.build["repo_ref"], self.build["commit"], self.build["expected_commit"], {"app": "consumer-notebook"})
            adapter = self.adapter_factory(s, self.gpu) if self.adapter_factory else None
            result = colab.analyze(video, work, s, prov, self._set_progress, adapter=adapter, input_conversion=conv)
            result["warnings"] = warnings + result["warnings"]
            self.result, self.settings, self.conv = result, s, conv
            return conv, s
        except Exception as ex:  # noqa: BLE001
            if work is not None:
                shutil.rmtree(work / "run", ignore_errors=True)  # unfinished output is never shown or exported
            self.result = None
            self._show_error(ex)
            return False, None

    def _phase_persist(self) -> None:
        """Phase 2: right after inference, write a durable ZIP that needs no dashboard or report code, and offer it for download."""
        try:
            self.persisted = colab.persist_results(self.result["run_dir"], self.result["work"], self.settings, self.root / "results", self.result["video"])
            self.persist_error = None
        except Exception as ex:  # noqa: BLE001
            self.persisted, self.persist_error = None, ex
        self._update_downloads()

    def _phase_render(self) -> None:
        """Phase 3: draw the results from the files on disk. Each part is built separately; a failing part becomes a notice and can be retried."""
        self._render_results()
        self._update_downloads()

    # ------------------------------------------------------------------ downloads (always reachable once inference finished)
    def _update_downloads(self) -> None:
        L = self.lang
        r = self.result
        if r is None:
            return
        if self.persisted:
            z = Path(self.persisted["zip"])
            mb = f"{self.persisted['bytes'] / 1e6:.1f}"
            msg = tr(L, "saved_ok" if self.persisted["kind"] == "full" else "saved_minimal", name=z.name, mb=mb)
            note = banner("ok", e(msg), "check")
        else:
            note = banner("warn", e(tr(L, "saved_failed")))
        if self.render_errors:
            note += banner("warn", e(tr(L, "render_partial")))
        self.downloads_info.value = note
        self.zip_btn.description = self.zip_btn2.description = tr(L, "act_zip" if self.persisted else "act_zip_again")
        self.retry_btn.layout.display = "flex" if self.render_errors else "none"

    def _rebuild_results(self) -> None:
        for d in self.discs:
            d.reset()
        self.render_errors = []
        self._render_results()
        self._update_downloads()
        if self.report_open:
            self._fill_report()

    @_safe
    def _on_retry(self, _b=None) -> None:
        if self.result is None:
            raise colab.SettingsError(tr(self.lang, "err_no_analysis"))
        self._rebuild_results()

    # ------------------------------------------------------------------ errors
    def _friendly(self, ex: BaseException) -> str:
        L = self.lang
        if L == "en":
            return colab.explain_error(ex)
        VideoError, InputVideoError, AdapterUnavailable = colab.VideoError, colab.InputVideoError, colab.AdapterUnavailable

        if isinstance(ex, colab.SettingsError) and not str(ex).startswith("Setting problem"):
            return str(ex)
        it = {InputVideoError: "Il video non è utilizzabile (formato, rotazione o contenuto). Prova un file MP4 o MOV registrato dal telefono, o riesportalo.",
              VideoError: "Il video non è utilizzabile. Carica un singolo file .mp4 o .mov; riesportalo dal telefono o da un editor se serve.",
              AdapterUnavailable: "Impossibile avviare il modello di pose. Controlla che la cella di configurazione sia terminata senza errori, che sia selezionato un runtime GPU (o accetta la lentezza della CPU) e che sia scelta la licenza dei pesi. Non è stato analizzato nulla.",
              MemoryError: "Il runtime ha esaurito la memoria. Usa un clip più breve o a risoluzione inferiore, o un runtime con più memoria.",
              FileNotFoundError: "Manca un file previsto. Esegui di nuovo le celle dall’inizio, in ordine."}
        for cls, text in it.items():
            if isinstance(ex, cls):
                return text
        return "Errore imprevisto. Nessun risultato di questo tentativo è stato conservato."

    def _show_error(self, ex: BaseException, friendly: str | None = None) -> None:
        self.last_error = ex
        self._err = (ex, friendly)
        self._render_error()

    def _render_error(self) -> None:
        ex, friendly = self._err
        L = self.lang
        tb = "".join(traceback.format_exception(type(ex), ex, ex.__traceback__))[-2500:]
        kept = tr(L, "err_kept") if self.result is not None else tr(L, "err_nothing")
        self.tb_text = tb
        details = f'<details style="margin-top:8px"><summary>{e(tr(L, "err_technical"))}</summary><pre>{e(tb)}</pre></details>'
        html_ = banner("bad", f'<b>{e(tr(L, "err_title"))}</b><br>{e(friendly or self._friendly(ex))}<br><span class="hs-small" style="color:inherit">{e(kept)}</span>{details}')
        self.error.value = html_
        self.res_error.value = html_ if self.result is not None else ""

    # ------------------------------------------------------------------ results screen
    def _need_run(self) -> D.RunData:
        if self._run is None:
            self._run = D.load_run(self.result["run_dir"])
        return self._run

    def _guard(self, name: str, build: Callable[[], str]) -> str:
        """Build one part of the page as HTML. A failure is recorded and replaced by a visible notice; it never propagates."""
        try:
            out = build()
            if len(out) > MAX_SECTION_BYTES:  # a single multi-megabyte message is the most likely way a phone browser or Colab frontend drops a page
                raise MemoryError(tr(self.lang, "sec_big", mb=f"{len(out) / 1e6:.0f}", lim=f"{MAX_SECTION_BYTES / 1e6:.0f}"))
            return out
        except Exception as ex:  # noqa: BLE001
            self.render_errors.append((name, ex))
            try:
                self._update_downloads()
            except Exception:  # noqa: BLE001
                pass
            return banner("warn", e(tr(self.lang, "sec_failed", name=name)))

    def _orig_path(self):
        r = self.result
        return r["original_playback"] or r["video"]

    def _ann_path(self):
        r = self.result
        return r["annotated_playback"] or Path(r["run_dir"]) / "annotated.mp4"

    def _video_card(self, path, label_key: str) -> str:
        L = self.lang
        label = tr(L, label_key)
        if path is None or not Path(path).is_file():
            return f'<div class="hs-small">{e(tr(L, "vid_missing", label=label))}</div>'
        size = Path(path).stat().st_size
        if size > VIDEO_EMBED_MAX:
            return f'<div class="hs-small">{e(tr(L, "vid_big", label=label, mb=f"{size / 1e6:.0f}"))}</div>'
        b = base64.b64encode(Path(path).read_bytes()).decode()
        return (f'<div class="hs-media"><video controls playsinline preload="metadata" aria-label="{e(label)}" src="data:video/mp4;base64,{b}"></video></div>')

    def _timing_note(self, run: D.RunData) -> str | None:
        tech = D.technical(run)
        tm, tp, hw = tech["timings"], tech["throughput"], tech["hardware"] or {}
        if not (tm and tp):
            return None
        gpu = hw.get("cuda_device") or (hw.get("nvidia_smi") or {}).get("name") or tr(self.lang, "rs_no_gpu")
        return tr(self.lang, "rs_timing", s=f"{tm['total_s']:.0f}", hw=gpu, fps=tp["inference_frames_per_s"])

    def _render_results(self) -> None:
        """Draw head, representative frame, measures and the annotated video from the files on disk. Reads only; deletes nothing; callable repeatedly.

        Heavy detail (charts, review frames, technical details, the original video) is built only when its section is opened.
        """
        L, s, conv, res = self.lang, self.settings, self.conv, self.result
        self._run = None
        run = None
        try:
            run = self._need_run()
        except Exception as ex:  # noqa: BLE001
            self.render_errors.append(("Reading the analysis files", ex))
        if run is not None:
            self.res_head.value = self._guard("Summary", lambda: lite.summary_html(run, L, s.demo_mode, bool(conv and conv["converted"]), None))
            self.res_frame.value = self._guard("Representative frame", lambda: lite.frame_card_html(run, L))
            self.res_tiles.value = self._guard("Measures", lambda: lite.tiles_html(run, L) + lite.not_accuracy_html(L, self._timing_note(run)))
            self.res_video.value = self._guard("Video", lambda: f'<div class="hs-h2" style="margin-bottom:8px">{e(tr(L, "vid_title"))}</div>' + self._video_card(self._ann_path(), "vid_title")
                                               + f'<div class="hs-cap">{e(tr(L, "vid_legend"))}</div>')
        else:
            self.res_head.value = f'<div class="hs-h1">{e(tr(L, "rs_ready"))}</div>' + banner("warn", e(tr(L, "render_partial")))
            self.res_frame.value = self.res_tiles.value = self.res_video.value = ""
        self.results_shown = run is not None
        self.results.children = ()
        self._update_downloads()

    # ------------------------------------------------------------------ report (rendered inside the app)
    def _fill_report(self) -> None:
        L = self.lang
        try:
            run = self._need_run()
            body = self._guard("Report", lambda: lite.report_html(run, L, self.settings.demo_mode, lite.frame_card_html(run, L)))
        except Exception as ex:  # noqa: BLE001
            self.render_errors.append(("Report", ex))
            body = banner("warn", e(tr(L, "rp_failed")))
        self.report_view.value = body

    @_safe
    def _on_view_report(self, _b=None) -> None:
        if self.result is None:
            raise colab.SettingsError(tr(self.lang, "err_no_analysis"))
        self._fill_report()
        self._results_view("report")

    @_safe
    def _on_back(self, _b=None) -> None:
        self._results_view("main")

    # ------------------------------------------------------------------ saving
    @_safe
    def _on_save(self, what: str) -> None:
        self.save(what)

    def _dl_say(self, html_: str) -> None:
        self.dl_msg.value = html_

    def save(self, what: str) -> Path | None:
        """``zip``: (re)offer the persisted ZIP, creating it again if it is missing. ``report``: build the full HTML report file. Independent of each other."""
        L = self.lang
        if self.result is None or self.settings is None:
            return None
        self.actions_out.clear_output()
        with self.actions_out:  # the Output swallows exceptions raised inside ``with``: everything is caught inside
            try:
                work, run = self.result["work"], self.result["run_dir"]
                if what == "report":
                    path = colab.make_report(run, work, self.settings)
                elif what in ("original", "annotated"):
                    path = Path(self._orig_path() if what == "original" else self._ann_path())
                    if not path.is_file():
                        raise FileNotFoundError(f"{path.name} is not available")
                else:
                    if not self.persisted or not Path(self.persisted["zip"]).is_file():
                        self.persisted = colab.persist_results(run, work, self.settings, self.root / "results", self.result["video"])
                        self._update_downloads()
                    path = Path(self.persisted["zip"])
                how = self.downloader(path)
                key = "dl_started" if how in ("colab", "browser") else "dl_saved_only"
                self._dl_say(banner("ok", e(tr(L, key, name=path.name, mb=f"{path.stat().st_size / 1e6:.1f}"))))
                return path
            except Exception as ex:  # noqa: BLE001
                self._dl_say(banner("bad", e(tr(L, "dl_failed", why=self._friendly(ex)))))
                self.last_error = ex
                return None


def launch(root: Path | str | None = None, repo_ref: str = "", commit: str = "unknown", expected_commit: str = "", adapter_factory=None, show: bool = True,
           native_uploader=None, use_native_upload: bool | None = None, language: str | None = None, language_detector=None, downloader=None) -> App:
    """Build the app and display it. Called by the single launch cell."""
    try:  # ipywidgets 8 needs this in Colab; harmless elsewhere
        from google.colab import output

        output.enable_custom_widget_manager()
    except Exception:  # noqa: BLE001
        pass
    if root is None:
        root = "/content" if Path("/content").exists() else Path.cwd()
    app = App(root, {"repo_ref": repo_ref, "commit": commit, "expected_commit": expected_commit}, adapter_factory, native_uploader=native_uploader,
              use_native_upload=use_native_upload, language=language, language_detector=language_detector, downloader=downloader)
    if show:
        from IPython.display import Javascript, display

        display(app.root_widget)
        try:
            display(Javascript(CLIENT_JS))  # immediate in-browser acknowledgement of a selected file; optional
        except Exception:  # noqa: BLE001
            pass
    return app
