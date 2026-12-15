"""Consumer-style Colab app: pick the camera view, give consent, choose a video, wait, read the results.

Everything technical (thresholds, seeds, session ids, model configuration) is a sensible default; the few overrides live in a collapsed
"Advanced" section. All scientific safeguards of the pipeline are unchanged: the independent sample is declared and its raw frames are
exported *before* inference, review frames exclude it, the evaluator is untouched, and no accuracy is claimed. Annotation and
evaluation are a separate expert workflow (notebooks/02_expert_annotation_validation.ipynb).
"""

from __future__ import annotations

import html
import shutil
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Callable

from hamstersense import colab
from hamstersense.dashboard import data as D
from hamstersense.media import SUPPORTED_INPUT_SUFFIXES, _sha256, normalize_video

MODEL_CARD = "https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse"
EXPERT_NOTEBOOK = "https://colab.research.google.com/github/solimena/hamster-sense/blob/feat/hs-001-pose-poc/notebooks/02_expert_annotation_validation.ipynb"
VIEW_OPTIONS = [("Fixed camera, looking straight down", "top_down_fixed"), ("Fixed camera, from the side", "side_fixed"),
                ("Hand-held or moving camera", "handheld"), ("I'm not sure", "unknown")]  # fmt: skip
AUTH_OPTIONS = [("Choose how you may use the model…", ""), ("Academic, non-commercial research", "academic-noncommercial"),
                ("I have written permission from the model's licensors", "licensor-written-permission")]  # fmt: skip

CSS = """
<style>
/* Every colour is explicit (never inherited from the Colab/Jupyter theme), so light and dark Colab look the same: an ivory "card" island. */
.hs-app,.hs-app .hs{font-family:'Inter','Segoe UI',system-ui,-apple-system,sans-serif;line-height:1.45;font-size:15px;color:#2E3B2D}
.hs-app{background:#FBF7EC;border-radius:20px;padding:14px;width:100%;max-width:880px;box-sizing:border-box}
.hs-app *{box-sizing:border-box}
.hs-app .widget-label,.hs-app label,.hs-app .widget-html-content,.hs-app .widget-readout,.hs-app .p-Accordion-itemTitle,.hs-app .lm-Accordion-itemTitle{color:#2E3B2D !important;opacity:1 !important}
.hs-app .widget-vbox,.hs-app .widget-hbox,.hs-app .widget-html,.hs-app .widget-html-content{min-width:0;max-width:100%}
.hs-app .widget-hbox{flex-wrap:wrap;gap:8px}
.hs-card{background:#FFFDF7;border:1px solid #D9CFB3;border-radius:16px;padding:14px;margin:10px 0;width:100%}
.hs-title{font-size:24px;font-weight:700;letter-spacing:-.3px;margin:0 0 2px 0;line-height:1.2}
.hs-sub{color:#46523F;font-size:15px;margin:4px 0 8px 0}
.hs-step{font-weight:650;font-size:16px;margin:0 0 6px 0;color:#2E3B2D}
.hs-muted{color:#4F5B49;font-size:14px}
.hs-chip{display:inline-block;border-radius:14px;padding:3px 11px;font-size:13px;margin:2px 6px 2px 0;background:#E1EBDA;color:#2F4A2D;line-height:1.35}
.hs-chip.amber{background:#F5E8C0;color:#5E4608}
.hs-bar{height:14px;background:#E3DCC6;border-radius:999px;overflow:hidden}
.hs-bar>div{height:100%;background:#4F7A4C;border-radius:999px;transition:width .3s}
.hs-error{background:#F9E4DC;border:1px solid #D9A898;border-radius:16px;padding:14px;color:#5A1F10;margin:10px 0}
.hs-error .hs-step,.hs-error .hs-muted{color:#5A1F10}
.hs-ok{background:#EAF1E3;border:1px solid #B9CDB0;border-radius:16px;padding:14px;margin:10px 0}
.hs-demo{background:#F5E8C0;border:1px solid #D6BE74;border-radius:16px;padding:10px 14px;color:#4A3A06;font-weight:600;margin:10px 0}
.hs-cards{display:flex;gap:10px;flex-wrap:wrap}.hs-cards>div{flex:1 1 140px;background:#FFFDF7;border:1px solid #D9CFB3;border-radius:14px;padding:10px 14px;color:#2E3B2D}
.hs-cards b{display:block;font-size:20px;color:#2F4A2D}
.hs-app details{margin-top:6px;font-size:13px}.hs-app summary{cursor:pointer;color:#2E3B2D}
.hs-app pre{white-space:pre-wrap;word-break:break-word;background:#F1EBD8;color:#2E3B2D;border-radius:10px;padding:8px;max-height:220px;overflow:auto;font-size:12px}
.hs-app a{color:#2F5A8A;text-decoration:underline}
.hs-clientstatus{display:none;background:#E1EBDA;color:#2F4A2D;border:1px solid #B9CDB0;border-radius:12px;padding:10px 12px;font-size:14px;margin-top:8px;overflow-wrap:anywhere}
/* controls: full width, readable, wrapping labels, >=44px touch targets */
.hs-app button.jupyter-button,.hs-app .jupyter-button{width:100% !important;min-width:0 !important;height:auto !important;min-height:46px;padding:10px 14px !important;margin:0 !important;
  white-space:normal !important;overflow:visible !important;text-overflow:clip !important;text-align:center;line-height:1.3 !important;font-size:15px !important;font-weight:600;
  color:#2E3B2D !important;background:#F1ECDC !important;border:1px solid #B8AA85 !important;border-radius:14px !important;box-shadow:none !important;opacity:1 !important;
  -webkit-appearance:none;appearance:none}
.hs-app .jupyter-button:hover:not(:disabled){background:#E4EDDC !important}
.hs-app .jupyter-button:active:not(:disabled){background:#D5E3CB !important}
.hs-app .jupyter-button:focus,.hs-app .jupyter-button:focus-visible,.hs-app select:focus,.hs-app input:focus{outline:3px solid #1F5FBF !important;outline-offset:2px !important}
.hs-app .jupyter-button.mod-active,.hs-app .jupyter-button.mod-active:hover,.hs-app .jupyter-button.mod-active:focus{background:#3E5A3C !important;color:#FFFFFF !important;border-color:#2F4A2D !important}
.hs-app .jupyter-button.mod-active::before{content:"\2713\00a0"}
.hs-app .jupyter-button:disabled,.hs-app .jupyter-button.mod-disabled{background:#E2DDCD !important;color:#5A5E52 !important;border-color:#CFC7AE !important;cursor:not-allowed;opacity:1 !important}
.hs-app .jupyter-button.mod-active:disabled{background:#6E8A6B !important;color:#FFFFFF !important}
.hs-app .hs-primary .jupyter-button,.hs-app .hs-primary.jupyter-button{background:#3E5A3C !important;color:#FFFFFF !important;border-color:#2F4A2D !important}
.hs-app .hs-primary .jupyter-button:hover:not(:disabled){background:#2F4A2D !important}
.hs-app .hs-primary .jupyter-button:disabled{background:#BFC8B8 !important;color:#3A4136 !important;border-color:#A9B3A1 !important}
.hs-app .widget-toggle-buttons{display:flex !important;flex-direction:column !important;gap:8px;width:100% !important}
.hs-app .widget-toggle-buttons .jupyter-button{justify-content:center}
.hs-app select,.hs-app input[type=text],.hs-app input[type=number],.hs-app .widget-text input,.hs-app .widget-dropdown select{width:100% !important;min-height:46px;font-size:16px !important;color:#2E3B2D !important;
  background:#FFFFFF !important;border:1px solid #8C7F5C !important;border-radius:12px !important;padding:8px 10px !important;opacity:1 !important}
.hs-app select:disabled,.hs-app input:disabled{background:#E2DDCD !important;color:#5A5E52 !important}
.hs-app .widget-dropdown,.hs-app .widget-text,.hs-app .widget-inttext,.hs-app .widget-hslider,.hs-app .widget-checkbox{width:100% !important;max-width:100%}
.hs-app .widget-hslider{flex-wrap:wrap !important}.hs-app .widget-hslider .widget-label{flex:1 0 100% !important;width:100% !important;text-align:left !important}
.hs-app .widget-text .widget-label,.hs-app .widget-inttext .widget-label{flex:1 0 100% !important;width:100% !important;text-align:left !important}
.hs-app .widget-checkbox input[type=checkbox],.hs-app input[type=checkbox]{width:24px !important;height:24px !important;min-height:24px !important;accent-color:#3E5A3C;flex:0 0 auto;margin:2px 10px 0 0}
.hs-app .hs-check{align-items:flex-start;flex-wrap:nowrap !important;width:100%}
.hs-app .p-Accordion-child,.hs-app .lm-Accordion-child,.hs-app .widget-accordion{border-radius:14px;color:#2E3B2D;background:#FFFDF7}
.hs-app .p-Accordion-itemTitle,.hs-app .lm-Accordion-itemTitle,.hs-app .jupyter-widgets.widget-accordion>*{background:#EFE9D6 !important;color:#2E3B2D !important;min-height:46px;font-size:15px}
.hs-app .p-Collapse-header,.hs-app .lm-Collapse-header,.hs-app .jupyter-widget-Collapse-header{background:#EFE9D6 !important;color:#2E3B2D !important;min-height:46px;font-size:15px;padding:12px !important;border:1px solid #D9CFB3 !important}
.hs-app .p-Collapse-contents,.hs-app .lm-Collapse-contents,.hs-app .jupyter-widget-Collapse-contents{background:#FFFDF7 !important;color:#2E3B2D !important}
.hs-app .p-TabBar,.hs-app .lm-TabBar{overflow-x:auto;max-width:100%}
.hs-app .p-TabBar-tab,.hs-app .lm-TabBar-tab{color:#2E3B2D !important;background:#EFE9D6 !important;min-width:0}
.hs-app .p-TabBar-tab.p-mod-current,.hs-app .lm-TabBar-tab.lm-mod-current{background:#FFFDF7 !important;color:#2E3B2D !important}
</style>
"""

MAX_SECTION_BYTES = 12_000_000  # per HTML section of the results page; larger content stays in the ZIP/download buttons


def _e(x) -> str:
    return html.escape(str(x))


def friendly_stage(stage: str) -> str:
    s = stage.lower()
    for key, text in (("preparing", "Getting ready"), ("checking your video", "Checking your video"), ("declaring", "Getting ready"),
                      ("exporting_independent", "Getting ready"), ("reading and validating", "Reading your video"),
                      ("checking frame quality", "Looking at every frame"), ("running pose inference", "Finding landmarks (the slow part, please keep this tab open)"),
                      ("writing exports", "Saving results"), ("rendering annotated", "Drawing the annotated video"),
                      ("playback", "Preparing playback"), ("done", "Almost done")):
        if s.startswith(key):
            return text
    return "Working"


def _progress_html(frac: float, label: str, detail: str = "") -> str:
    pct = max(0, min(100, int(round(frac * 100))))
    det = f'<div class="hs-muted" style="overflow-wrap:anywhere">{_e(detail)}</div>' if detail else ""
    return (f'<div class="hs-card hs-prog" role="status" aria-live="polite"><div class="hs-step">{_e(label)}</div>{det}'
            f'<div class="hs-bar" style="margin-top:6px"><div style="width:{pct}%"></div></div><div class="hs-muted" style="margin-top:4px">{pct}%</div></div>')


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


# Runs in the browser (not the kernel) so that a selected file is acknowledged immediately, even while a large phone video is still being
# sent to the runtime. It only writes text into the ".hs-clientstatus" boxes; if scripts are blocked the app still works.
CLIENT_JS = r"""
(function(){
  if (window.__hsUploadHook) return; window.__hsUploadHook = true;
  function size(n){return n>=1e6?(n/1e6).toFixed(1)+' MB':Math.max(1,Math.round(n/1e3))+' KB';}
  var timers=[];
  function boxes(){return document.querySelectorAll('.hs-clientstatus');}
  function show(t){boxes().forEach(function(b){b.textContent=t;b.style.display='block';});}
  function hide(){boxes().forEach(function(b){b.style.display='none';});}
  function onFile(el){
    var f=el.files&&el.files[0]; timers.forEach(clearTimeout); timers=[];
    if(!f){return;}
    show('Selected: '+f.name+' ('+size(f.size)+'). Sending it to the Colab runtime. On a phone this can take a minute or more; keep this screen open. Processing starts by itself when it has arrived.');
    timers.push(setTimeout(function(){show('Still sending '+f.name+' ('+size(f.size)+')… large videos can take several minutes on a phone connection. If nothing changes after about 5 minutes, try a shorter clip or the other ways to add a video below.');},45000));
  }
  // ipywidgets' FileUpload creates a detached <input type=file> (its change event never reaches the document), so listen on it when it is opened.
  var origClick=HTMLInputElement.prototype.click;
  HTMLInputElement.prototype.click=function(){
    try{ if(this.type==='file' && document.querySelector('.hs-app') && !this.__hs){ this.__hs=true; this.addEventListener('change',function(){onFile(this);}); } }catch(e){}
    return origClick.apply(this,arguments);
  };
  document.addEventListener('change',function(ev){var el=ev.target; if(el&&el.type==='file'&&el.closest&&el.closest('.hs-app')&&!el.__hs) onFile(el);},true);
  setInterval(function(){ if(document.querySelector('.hs-app .hs-prog, .hs-app .hs-error, .hs-app .hs-ok')) hide(); },700);
})();
"""


def _safe(method):
    """Wrap a widget callback so that nothing ever fails silently: any exception becomes a visible, plain-language message."""

    def wrapper(self, *a, **k):
        try:
            return method(self, *a, **k)
        except Exception as e:  # noqa: BLE001
            try:
                self.busy = False
                self.progress.value = ""
                self._show_error(e)
                self.restart_btn.layout.display = "inline-flex"
                self._refresh()
            except Exception:  # noqa: BLE001 - last resort: still say something
                self.error.value = '<div class="hs-error">Something went wrong. Please run the launch cell again.</div>'
            return None

    wrapper.__name__ = method.__name__
    return wrapper


def _colab_upload() -> tuple[str, bytes] | None:
    """Colab's own uploader (google.colab.files.upload): chunked, with its own progress display. Returns None when nothing was chosen."""
    from google.colab import files

    got = files.upload()
    if not got:
        return None
    name, data = next(iter(got.items()))
    return name, bytes(data)


class App:
    """The whole UI. ``adapter_factory(settings, gpu)`` is replaceable in tests; production builds the real DeepLabCut adapter."""

    def __init__(self, root: Path | str | None = None, build_info: dict | None = None, adapter_factory: Callable | None = None, gpu: dict | None = None,
                 native_uploader: Callable | None = None, use_native_upload: bool | None = None):
        import ipywidgets as w

        self.w = w
        self.root = Path(root) if root else Path.cwd()
        self.build = build_info or {"repo_ref": "", "commit": "unknown", "expected_commit": ""}
        self.adapter_factory = adapter_factory
        self.gpu = gpu if gpu is not None else colab.gpu_status()
        # Colab's native uploader is the primary picker inside Colab; the standard ipywidgets picker is the primary one elsewhere and the fallback in Colab.
        self.native_uploader = native_uploader or _colab_upload
        self.use_native = colab.in_colab() if use_native_upload is None else use_native_upload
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
        self._build_widgets()
        self._refresh()

    # ------------------------------------------------------------------ construction
    def _build_widgets(self) -> None:
        w = self.w
        full = w.Layout(width="100%")
        gpu_chip = (f'<span class="hs-chip">GPU ready · {_e(self.gpu["gpu"])}</span>' if self.gpu["cuda_available"] else
                    '<span class="hs-chip amber">No GPU found · processing will be slow (Runtime ▸ Change runtime type ▸ GPU)</span>')
        self.header = w.HTML(
            CSS + '<div class="hs"><p class="hs-title">🐹 HamsterSense</p>'
            '<p class="hs-sub">Choose a short video of your hamster and see how well a pose-estimation model can follow its body, frame by frame.</p>'
            f'{gpu_chip}<span class="hs-chip amber">Research prototype · not a health check · no diagnosis or advice</span></div>', layout=full)
        self.view = w.ToggleButtons(options=VIEW_OPTIONS, index=None, tooltips=["", "", "", ""], layout=full)
        self.view.add_class("hs-seg")
        self.q1 = w.VBox([w.HTML('<div class="hs"><p class="hs-step">1 · How was the video filmed?</p>'
                                 '<p class="hs-muted">Landmarks are only marked valid for a fixed camera looking straight down. We never guess this.</p></div>', layout=full), self.view],
                         layout=full)  # fmt: skip
        self.q1.add_class("hs-card")
        self.hosted = w.Checkbox(value=False, indent=False, description="", layout=w.Layout(width="34px", flex="0 0 34px"))
        self.hosted_row = w.HBox([self.hosted, w.HTML('<div class="hs">I may upload this video, and I understand it is processed '
                                                      "on <b>Google's Colab servers</b>.</div>", layout=w.Layout(flex="1 1 0", min_width="0"))],
                                 layout=w.Layout(width="100%", flex_flow="row nowrap"))  # fmt: skip
        self.hosted_row.add_class("hs-check")
        self.auth = w.Dropdown(options=AUTH_OPTIONS, value="", layout=full)
        self.q2 = w.VBox([w.HTML('<div class="hs"><p class="hs-step">2 · Permissions</p></div>', layout=full), self.hosted_row,
                          w.HTML('<div class="hs" style="margin:8px 0"><span class="hs-muted">The pose model\'s weights have their own licence '
                                 f'(<a href="{MODEL_CARD}" target="_blank" rel="noopener">model card</a>): academic, non-commercial use. '
                                 'Private or hobby use is <b>not</b> automatically covered. Your answer is recorded and not verified.</span></div>', layout=full),
                          self.auth], layout=full)  # fmt: skip
        self.q2.add_class("hs-card")
        # --- the video pickers
        self.upload = w.FileUpload(accept="video/*", multiple=False, description="Choose a video", icon="upload", layout=full)
        self.upload.add_class("hs-primary")
        self.pick_btn = w.Button(description="Choose a video", icon="upload", layout=full)
        self.pick_btn.add_class("hs-primary")
        self.native_out = w.Output(layout=full)
        self.hint = w.HTML(layout=full)
        self.client_status = w.HTML('<div class="hs-clientstatus" role="status"></div>', layout=full)
        self.status = w.HTML(layout=full)
        self.adv_path = w.Text(value="", placeholder="/content/drive/MyDrive/clip.mp4", description="Path of a file already in this runtime", style={"description_width": "initial"}, layout=full)
        self.adv_path_btn = w.Button(description="Use this file", layout=full)
        self.other = w.Accordion(children=[w.VBox([
            w.HTML('<div class="hs hs-muted">If the main button does nothing, try another way. (Videos from the Photos app work best as MP4 or MOV.)</div>', layout=full),
            self.upload if self.use_native else w.HTML('<div class="hs hs-muted">Use the “Choose a video” button above.</div>', layout=full),
            self.adv_path, self.adv_path_btn], layout=full)], layout=full)
        self.other.set_title(0, "Other ways to add a video")
        self.other.selected_index = None
        main_picker = self.pick_btn if self.use_native else self.upload
        self.q3 = w.VBox([w.HTML('<div class="hs"><p class="hs-step">3 · Choose your video</p>'
                                 '<p class="hs-muted">Phone videos (MP4, MOV and more) are turned upright automatically. Processing starts as soon as the video has arrived. '
                                 'A clip of 10–30 seconds is plenty.</p></div>', layout=full),
                          main_picker, self.client_status, self.native_out, self.hint, self.other], layout=full)  # fmt: skip
        self.q3.add_class("hs-card")
        # --- demo (clearly separate from real analysis)
        self.demo_btn = w.Button(description="Run the demo", layout=full)
        self.demo_btn.add_class("hs-link")
        self.demo_card = w.VBox([w.HTML('<div class="hs"><p class="hs-step">Just want to see how the app works?</p>'
                                        '<p class="hs-muted">The demo uses a made-up clip and a stand-in model. It is <b>not your video</b> and <b>not a real analysis</b>; '
                                        'no upload, model download or permissions are needed.</p></div>', layout=full), self.demo_btn], layout=full)  # fmt: skip
        self.demo_card.add_class("hs-card")
        # --- Advanced (collapsed): technical knobs only
        sty = {"description_width": "initial"}
        self.adv_session = w.Text(value="", placeholder="automatic", description="Session name", style=sty, layout=full)
        self.adv_conf = w.FloatSlider(value=0.5, min=0, max=1, step=0.05, description="Accept threshold", readout_format=".2f", style=sty, layout=full)
        self.adv_view = w.FloatSlider(value=0.5, min=0, max=1, step=0.05, description="Chart threshold", readout_format=".2f", style=sty, layout=full)
        self.adv_n = w.IntSlider(value=20, min=5, max=100, step=5, description="Check frames", style=sty, layout=full)
        self.adv_seed = w.IntText(value=12345, description="Random seed", style=sty, layout=full)
        self.adv_review = w.IntSlider(value=20, min=0, max=60, step=5, description="Review frames", style=sty, layout=full)
        self.adv_zip_video = w.Checkbox(value=False, description="Include my original video in the ZIP", indent=False, layout=full)
        self.advanced = w.Accordion(children=[w.VBox([
            w.HTML('<div class="hs hs-muted">Sensible defaults are used. Model: DeepLabCut SuperAnimal-TopViewMouse (hrnet_w32 + Faster R-CNN detector), fixed. '
                   '"Accept threshold" decides which points count as found and is written into the exports; "Chart threshold" only changes the charts. '
                   'Annotation and accuracy evaluation are in the '
                   f'<a href="{EXPERT_NOTEBOOK}" target="_blank" rel="noopener">expert notebook</a>.</div>', layout=full),
            self.adv_session, self.adv_conf, self.adv_view, self.adv_n, self.adv_seed, self.adv_review, self.adv_zip_video], layout=full)], layout=full)  # fmt: skip
        self.advanced.set_title(0, "Advanced (optional)")
        self.advanced.selected_index = None
        self.progress = w.HTML(layout=full)
        self.error = w.HTML(layout=full)
        self.results = w.Output(layout=full)
        self.actions_out = w.Output(layout=full)
        # Always-reachable controls, outside the results Output so no drawing problem can hide them.
        self.downloads_info = w.HTML(layout=full)
        self.zip_btn = w.Button(description="Download everything (ZIP)", layout=full)
        self.zip_btn.add_class("hs-primary")
        self.report_btn = w.Button(description="Create report (HTML)", layout=full)
        self.report_btn.add_class("hs-link")
        self.retry_btn = w.Button(description="Redraw results", layout=w.Layout(width="100%", display="none"))
        self.retry_btn.add_class("hs-link")
        self.zip_btn.on_click(lambda _b: self._on_save("zip"))
        self.report_btn.on_click(lambda _b: self._on_save("report"))
        self.retry_btn.on_click(self._on_retry)
        self.orig_btn = w.Button(description="Download the video as analysed (MP4)", layout=full)
        self.ann_btn = w.Button(description="Download the annotated video (MP4)", layout=full)
        for b in (self.orig_btn, self.ann_btn):
            b.add_class("hs-link")
        self.orig_btn.on_click(lambda _b: self._on_save("original"))
        self.ann_btn.on_click(lambda _b: self._on_save("annotated"))
        self.downloads_box = w.VBox([self.downloads_info, self.zip_btn, self.retry_btn, self.orig_btn, self.ann_btn, self.report_btn, self.actions_out], layout=w.Layout(width="100%", display="none"))
        self.restart_btn = w.Button(description="Choose another video", layout=w.Layout(width="100%", display="none"))
        self.restart_btn.add_class("hs-link")
        self.root_widget = w.VBox([self.header, self.q1, self.q2, self.q3, self.status, self.progress, self.error, self.downloads_box, self.results, self.restart_btn,
                                   self.demo_card, self.advanced], layout=w.Layout(width="100%", max_width="900px"))  # fmt: skip
        self.root_widget.add_class("hs-app")
        for x in (self.view, self.hosted, self.auth):
            x.observe(self._on_answer, names="value")
        self.upload.observe(self._on_upload, names="value")
        self.pick_btn.on_click(self._on_pick)
        self.demo_btn.on_click(self._on_demo)
        self.adv_path_btn.on_click(self._on_path)
        self.restart_btn.on_click(self._on_reset)

    # ------------------------------------------------------------------ state
    def missing(self) -> list[str]:
        out = []
        if not self.view.value:
            out.append("say how the video was filmed (step 1)")
        if not self.hosted.value:
            out.append("tick the upload confirmation (step 2)")
        if not self.auth.value:
            out.append("choose how you may use the model (step 2)")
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
        self.hint.value = ('<div class="hs hs-muted" style="margin-top:6px">' + ("To continue: " + ", then ".join(todo) + "." if todo else "Ready — choose your video.") + "</div>")

    def reset(self) -> None:
        self.busy = False
        self.result = None
        self.progress.value = self.error.value = self.status.value = ""
        self.file_label = ""
        self.results.clear_output()
        self.native_out.clear_output()
        self.results_shown = False
        self.render_errors = []
        self.downloads_box.layout.display = "none"  # the UI forgets the previous analysis; its files and ZIP stay on disk
        self.restart_btn.layout.display = "none"
        try:
            self.upload.value = ()
        except Exception:  # noqa: BLE001 - some widget versions do not allow resetting
            pass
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
        self.status.value = f'<div class="hs-card hs-prog" role="status"><div class="hs-step">{_e(text)}</div></div>'

    def _ingest(self, name: str, data: bytes) -> None:
        """A file has arrived in the runtime: say so at once, store it, start processing. Raises nothing the callers do not show."""
        self.file_label = f"{Path(name).name} · {human_size(len(data))}"
        if not data:
            raise colab.SettingsError(f"The file “{Path(name).name}” arrived empty (0 bytes). Please choose it again, or try a different way to add it.")
        self._say(f"Received {self.file_label}")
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
            self._say("Still working on the previous video — please wait until it is finished, then choose this one again.")
            return
        self._ingest(*got)

    @_safe
    def _on_pick(self, _b=None) -> None:
        """Colab's native uploader. Its own chooser and progress appear below the button. Failure reveals the other ways to add a video."""
        if self.busy:
            return
        self.error.value = ""
        self._say("Waiting for your file… use the Colab file chooser that appears below.")
        got, failure = None, None
        with self.native_out:  # NB: ipywidgets' Output swallows exceptions raised inside ``with``, so they are caught inside and handled below
            try:
                got = self.native_uploader()
            except Exception as e:  # noqa: BLE001
                failure = e
        self.native_out.clear_output()
        if failure is not None:
            self.status.value = ""
            self.other.selected_index = 0
            self._show_error(failure, friendly="Colab’s file chooser could not be used. Open “Other ways to add a video” below and try the standard picker or a file path.")
            return
        if got is None:
            self.status.value = ""
            self._say("No video was selected. Choose a video to continue.")
            return
        self._ingest(*got)

    @_safe
    def _on_path(self, _b=None) -> None:
        p = Path(self.adv_path.value.strip()).expanduser()
        if not self.adv_path.value.strip() or not p.is_file():
            self._show_error(FileNotFoundError(f"No file at {p}"), friendly=f"No file was found at “{p}”. Check the path, or choose a video with the main button.")
            return
        self.file_label = f"{p.name} · {human_size(p.stat().st_size)}"
        self._say(f"Using {self.file_label}")
        self.process(p)

    @_safe
    def _on_demo(self, _b=None) -> None:
        self.run_demo()

    def run_demo(self) -> None:
        self.file_label = ""
        self.process(None, demo=True)

    def _set_progress(self, frac: float, stage: str) -> None:
        self.progress.value = _progress_html(frac, friendly_stage(stage), self.file_label)

    def process(self, source: Path | None, demo: bool = False) -> dict | None:
        """Prepare the video, analyse it, PERSIST the results, then draw them. Never raises.

        Three independent phases. Only a failure of the first (nothing finished) may remove files, and only the unfinished run folder. Once
        inference has completed, nothing that happens while saving, drawing or reporting can delete or hide the scientific output.
        """
        if self.busy:
            self._say("Still working on the previous video — please wait.")
            return None
        self.busy = True
        self.error.value = ""
        self.results.clear_output()
        self.results_shown = False
        self.render_errors = []
        self.persisted = None
        self.downloads_box.layout.display = "none"
        self.restart_btn.layout.display = "none"
        self._refresh()
        try:
            conv, s = self._phase_analyze(source, demo)
            if conv is False:  # analysis failed and was reported
                return None
            self._phase_persist()
            self._phase_render()
            return self.result
        except Exception as e:  # noqa: BLE001 - defensive: even a bug in the phases themselves is shown, and never deletes results
            self.progress.value = ""
            self.status.value = ""
            self._show_error(e)
            return self.result
        finally:
            self.busy = False
            self.restart_btn.layout.display = "inline-flex"
            self._refresh()

    def _phase_analyze(self, source: Path | None, demo: bool):
        """Phase 1: video preparation + inference + exports. On failure the unfinished run folder is removed (it must never look complete)."""
        work = None
        try:
            if not demo and self.missing():
                raise colab.SettingsError("Please " + ", then ".join(self.missing()) + ".")
            self.status.value = ""
            self._set_progress(0.0, "Getting ready")
            conv = None
            session = "demo"
            if not demo:
                session = "clip-" + _sha256(Path(source))[:10]
            s = self._settings(demo, session)
            warnings = colab.validate_settings(s)
            work = colab.prepare_workspace(self.root, s.session_id)
            if not demo:
                self._set_progress(0.02, "Checking your video")
                conv = normalize_video(source, work / "input")
            video = conv["analysis_video"] if conv else None
            prov = colab.collect_provenance(s, self.build["repo_ref"], self.build["commit"], self.build["expected_commit"],
                                            {"app": "consumer-notebook"})  # fmt: skip
            adapter = self.adapter_factory(s, self.gpu) if self.adapter_factory else None
            result = colab.analyze(video, work, s, prov, lambda st, f: self._set_progress(0.05 + 0.90 * f, st), adapter=adapter, input_conversion=conv)
            result["warnings"] = warnings + result["warnings"]
            self.result, self.settings, self.conv = result, s, conv
            return conv, s
        except Exception as e:  # noqa: BLE001
            if work is not None:
                shutil.rmtree(work / "run", ignore_errors=True)  # unfinished output is never shown or exported
            self.result = None
            self.progress.value = ""
            self.status.value = ""
            self._show_error(e)
            return False, None

    def _phase_persist(self) -> None:
        """Phase 2: right after inference, write a durable ZIP that needs no dashboard or report code, and offer it for download."""
        self.progress.value = _progress_html(0.97, "Saving your results", "A ZIP with all analysis files is written first, so nothing can be lost.")
        try:
            self.persisted = colab.persist_results(self.result["run_dir"], self.result["work"], self.settings, self.root / "results", self.result["video"])
            self.persist_error = None
        except Exception as e:  # noqa: BLE001
            self.persisted, self.persist_error = None, e
        self._update_downloads()

    def _phase_render(self) -> None:
        """Phase 3: draw the results. Each part is built separately; a failing part is replaced by a notice and can be retried without re-running inference."""
        self.progress.value = _progress_html(0.99, "Drawing your results")
        try:
            self._render_results()
        finally:
            self.progress.value = ""
        self._update_downloads()

    # ------------------------------------------------------------------ downloads (always reachable once inference finished)
    def _update_downloads(self) -> None:
        r = self.result
        if r is None:
            self.downloads_box.layout.display = "none"
            return
        lines = []
        if self.persisted:
            z = Path(self.persisted["zip"])
            kind = "" if self.persisted["kind"] == "full" else " (minimal ZIP: the full one could not be built, the analysis files are all inside)"
            lines.append(f'Your analysis is saved: <code>{_e(z.name)}</code> ({self.persisted["bytes"] / 1e6:.1f} MB){kind}. In Colab it is also in the Files panel under '
                         f"<code>{_e(str(z.parent))}</code>.")  # fmt: skip
        else:
            lines.append("The ZIP could not be created, but the analysis files are still on this runtime: " + _e(str(r["run_dir"])) + ". Press “Create ZIP again”.")
        if self.render_errors:
            lines.append("<b>Some parts of the results page could not be drawn.</b> Your data is not affected: it was saved before drawing started. "
                         "Use “Redraw results” to try again without re-running the analysis.")
        self.downloads_info.value = f'<div class="hs hs-ok"><div class="hs-step">Your results are saved</div><div class="hs-muted">{"<br>".join(lines)}</div></div>'
        self.zip_btn.description = "Download everything (ZIP)" if self.persisted else "Create ZIP again"
        self.retry_btn.layout.display = "flex" if self.render_errors else "none"
        self.downloads_box.layout.display = "flex"

    @_safe
    def _on_retry(self, _b=None) -> None:
        if self.result is None:
            raise colab.SettingsError("There is no finished analysis to redraw. Choose a video first.")
        self.results.clear_output()
        self.results_shown = False
        self.render_errors = []
        self._render_results()
        self._update_downloads()

    # ------------------------------------------------------------------ output
    def _show_error(self, e: BaseException, friendly: str | None = None) -> None:
        self.last_error = e
        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-2500:]
        self.error.value = (CSS + f'<div class="hs hs-error"><div class="hs-step">That didn’t work</div><div>{_e(friendly or colab.explain_error(e))}</div>'
                            '<div class="hs-muted" style="margin-top:6px">' + ("Your finished analysis is safe (see the download button above). " if self.result is not None else "Nothing from this attempt was kept. ") +
                            f'You can choose another video.</div><details><summary>Technical details</summary><pre>{_e(tb)}</pre></details></div>')

    def summary_html(self, run: D.RunData, s: colab.Settings, conv: dict | None) -> str:
        m = D.measures(run)
        ds, v = D.overview(run)["detection_summary"], run.metadata["video"]
        n = ds["frames_total"]
        raw_f, hi_f, ok_f = m["raw"]["frames_with_any"], m["threshold_coverage"]["frames_with_any"], m["accepted"]["frames_with_any"]
        thr = f"{m['threshold']:.2f}"
        headline = {"accepted_keypoints_present": f"The model returned landmarks in <b>{raw_f} of {n}</b> frames, and <b>{ok_f}</b> of them count as valid (supported view, confidence at least {thr}).",
                    "detections_present_view_unsupported": f"The model returned landmark predictions in <b>{raw_f} of {n}</b> frames. They are shown for exploration only and are "
                                                           "<b>not marked valid</b>, because the camera view you chose is not a supported one. This is about the setup, not about low confidence.",
                    "detections_present_none_accepted": f"The model returned predictions in <b>{raw_f} of {n}</b> frames, but none reached the confidence threshold ({thr}).",
                    "zero_detections": "The model did not find the animal in any frame. That is a valid result, not a failure of your upload."}[ds["outcome"]]
        notes = []
        if s.demo_mode:
            notes.append("This is a <b>demo</b> on a synthetic clip with a stand-in model. It shows the app, not a real animal.")
        banner = '<div class="hs-demo">DEMO — made-up clip and stand-in model. This is not an analysis of your video.</div>' if s.demo_mode else ""
        if not m["view"]["supported"]:
            notes.append("Exploratory only: positions are the model's raw output. They are <b>not valid measurements</b>, and nothing here is scientifically validated.")
        if conv and conv["converted"]:
            notes.append("Your video was turned upright and converted for analysis; coordinates are in the converted frame and can be mapped back to the original (see the report/ZIP).")
        for w_ in self.result["warnings"]:
            if "not a supported view" not in w_:
                notes.append(_e(w_))
        tech = D.technical(run)
        tm, tp, hw = tech["timings"], tech["throughput"], tech["hardware"] or {}
        if tm and tp:
            gpu = hw.get("cuda_device") or (hw.get("nvidia_smi") or {}).get("name") or "no GPU"
            notes.append(f"Analysed in {tm['total_s']:.0f} s on {_e(str(gpu))} ({tp['inference_frames_per_s']} frames/s during inference).")
        pct = lambda a: f"{(100 * a / n) if n else 0:.0f}%"  # noqa: E731
        cards = (f'<div class="hs-cards"><div>Video<b>{v["duration_s"]:.1f} s</b>{v["width_px"]} × {v["height_px"]} px · {n} frames</div>'
                 f'<div>1 · Raw detection<b>{pct(raw_f)}</b>of frames have a raw landmark</div>'
                 f'<div>2 · At/above {thr}<b>{pct(hi_f)}</b>of frames{" (exploratory)" if not m["view"]["supported"] else ""}</div>'
                 f'<div>3 · Supported view<b>{"Yes" if m["view"]["supported"] else "No"}</b>{_e(str(m["view"]["declared"]))}</div>'
                 f'<div>4 · Validated accuracy<b>Not evaluated</b>needs your own reference annotations</div></div>')
        return (CSS + banner + f'<div class="hs hs-ok"><div class="hs-step">Done — here are your results</div><div>{headline}</div>'
                '<div class="hs-muted" style="margin-top:4px">These numbers describe what the model returned, <b>not</b> whether the points are in the right place. '
                'Accuracy has not been measured, and nothing here is a health assessment.</div>' +
                "".join(f'<div class="hs-muted" style="margin-top:4px">• {n_}</div>' for n_ in notes) + f"</div>{cards}")

    def _section(self, name: str, build: Callable):
        """Build one part of the results page. A failure is recorded and replaced by a visible notice; it never propagates."""
        from IPython.display import HTML

        try:
            out = build()
            size = len(getattr(out, "value", "") or "")
            if size > MAX_SECTION_BYTES:  # a single multi-megabyte widget message is the most likely way a phone browser or Colab frontend drops a page
                raise MemoryError(f"this part of the page would be {size / 1e6:.0f} MB; limit {MAX_SECTION_BYTES / 1e6:.0f} MB")
            return out
        except Exception as e:  # noqa: BLE001
            self.render_errors.append((name, e))
            tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-2000:]
            return HTML(CSS + f'<div class="hs hs-error"><div class="hs-step">“{_e(name)}” could not be drawn</div><div>Your analysis is safe and saved; only this part of the '
                        f'page failed. Press “Redraw results” to try again.</div><details><summary>Technical details</summary><pre>{_e(tb)}</pre></details></div>')

    def _render_results(self) -> None:
        """Draw summary, best frame, videos, dashboard and technical details from the files on disk. Reads only; deletes nothing; callable repeatedly."""
        from IPython.display import HTML, display

        from hamstersense.dashboard import html as H
        from hamstersense.dashboard.widgets import build_dashboard, playback_html

        s, conv, res = self.settings, self.conv, self.result
        holder: dict = {}

        def load():
            holder["run"] = D.load_run(res["run_dir"])
            return None

        self._section("Reading the analysis files", load)
        run = holder.get("run")
        parts = []
        if run is not None:
            parts.append(self._section("Summary", lambda: HTML(self.summary_html(run, s, conv))))
            parts.append(self._section("Best frame", lambda: HTML(CSS + '<div class="hs hs-card">' + H.view_banner_html(run) + H.best_frame_html(run) + "</div>")))
            parts.append(self._section("Videos", lambda: HTML(CSS + '<div class="hs hs-card"><div class="hs-step">Your videos</div>' + playback_html(res["original_playback"], res["annotated_playback"]) + "</div>")))
            parts.append(self._section("Dashboard", lambda: build_dashboard(run, res["original_playback"], res["annotated_playback"], s.view_threshold, include_playback=False)))
            parts.append(self._section("Technical details", lambda: HTML(CSS + '<div class="hs hs-card">' + H.technical_html(run) + "</div>")))
        else:
            parts.append(HTML(CSS + '<div class="hs hs-ok"><div class="hs-step">The analysis finished</div><div class="hs-muted">The detailed results page could not be drawn, '
                              "but your analysis files are saved (use the download button above).</div></div>"))
        foot = HTML(CSS + f'<div class="hs hs-muted">Want to measure accuracy with your own annotations? Use the <a href="{EXPERT_NOTEBOOK}" target="_blank" rel="noopener">expert notebook</a>. '
                    "Code: Apache-2.0 · model weights: separate licence · research prototype.</div>")  # fmt: skip
        # ipywidgets' Output swallows exceptions raised inside ``with``: every display is wrapped so that a failure is recorded, not lost.
        with self.results:
            for i, part in enumerate(parts + [foot]):
                try:
                    display(part)
                except Exception as e:  # noqa: BLE001
                    self.render_errors.append((f"display part {i}", e))
                    display(HTML(f'<div class="hs hs-error">Part {i} of the results could not be shown: {_e(colab.explain_error(e))}</div>'))
        self.results_shown = run is not None

    @_safe
    def _on_save(self, what: str) -> None:
        self.save(what)

    def save(self, what: str) -> Path | None:
        """``zip``: (re)offer the persisted ZIP, creating it again if it is missing. ``report``: build the optional HTML report. Independent of each other."""
        from IPython.display import HTML, display

        if self.result is None or self.settings is None:
            return None
        self.actions_out.clear_output()
        with self.actions_out:
            try:
                work, run = self.result["work"], self.result["run_dir"]
                if what == "report":
                    path = colab.make_report(run, work, self.settings)
                elif what in ("original", "annotated"):
                    play = self.result["original_playback"] or self.result["video"] if what == "original" else self.result["annotated_playback"] or Path(run) / "annotated.mp4"
                    path = Path(play)
                    if not path.is_file():
                        raise FileNotFoundError(f"{path.name} is not available")
                else:
                    if not self.persisted or not Path(self.persisted["zip"]).is_file():
                        self.persisted = colab.persist_results(run, work, self.settings, self.root / "results", self.result["video"])
                        self._update_downloads()
                    path = Path(self.persisted["zip"])
                if colab.in_colab():
                    from google.colab import files

                    files.download(str(path))
                display(HTML(f'<div class="hs hs-muted">Saved: <code>{_e(path.name)}</code> ({path.stat().st_size / 1e6:.1f} MB) in <code>{_e(str(path.parent))}</code>. '
                             "If no download starts, find it in the Files panel.</div>"))
                return path
            except Exception as e:  # noqa: BLE001
                display(HTML(f'<div class="hs hs-error">{_e(colab.explain_error(e))} Your analysis files and any earlier ZIP are not affected.</div>'))
                self.last_error = e
                return None


def launch(root: Path | str | None = None, repo_ref: str = "", commit: str = "unknown", expected_commit: str = "", adapter_factory=None, show: bool = True,
           native_uploader=None, use_native_upload: bool | None = None) -> App:
    """Build the app and display it. Called by the single launch cell."""
    try:  # ipywidgets 8 needs this in Colab; harmless elsewhere
        from google.colab import output

        output.enable_custom_widget_manager()
    except Exception:  # noqa: BLE001
        pass
    if root is None:
        root = "/content" if Path("/content").exists() else Path.cwd()
    app = App(root, {"repo_ref": repo_ref, "commit": commit, "expected_commit": expected_commit}, adapter_factory,
              native_uploader=native_uploader, use_native_upload=use_native_upload)
    if show:
        from IPython.display import Javascript, display

        display(app.root_widget)
        try:
            display(Javascript(CLIENT_JS))  # immediate in-browser acknowledgement of a selected file; optional
        except Exception:  # noqa: BLE001
            pass
    return app
