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
.hs{font-family:'Inter','Segoe UI',system-ui,sans-serif;color:#2E3B2D}
.hs-wrap{background:#FBF7EC;border-radius:24px;padding:18px 20px;max-width:880px}
.hs-card{background:#FFFDF7;border:1px solid #E7E0CC;border-radius:18px;padding:14px 18px;margin:10px 0;box-shadow:0 1px 3px rgba(60,70,50,.06)}
.hs-title{font-size:26px;font-weight:700;letter-spacing:-.3px;margin:0}
.hs-sub{color:#5E6A59;font-size:14px;margin:4px 0 8px 0}
.hs-step{font-weight:650;font-size:15px;margin:0 0 6px 0}
.hs-muted{color:#6B7566;font-size:12.5px}
.hs-chip{display:inline-block;border-radius:999px;padding:2px 11px;font-size:12px;margin:2px 6px 2px 0;background:#E6EEE0;color:#3E5A3C}
.hs-chip.amber{background:#F8EFD3;color:#7A5E12}
.hs-bar{height:12px;background:#E9E4D2;border-radius:999px;overflow:hidden}
.hs-bar>div{height:100%;background:linear-gradient(90deg,#8FAE8B,#5F8A5C);border-radius:999px;transition:width .3s}
.hs-error{background:#F7E3DC;border:1px solid #E5BDB0;border-radius:18px;padding:14px 18px}
.hs-ok{background:#EEF3E8;border:1px solid #CFDCC8;border-radius:18px;padding:14px 18px}
.hs-cards{display:flex;gap:10px;flex-wrap:wrap}.hs-cards>div{flex:1 1 170px;background:#FFFDF7;border:1px solid #E7E0CC;border-radius:16px;padding:10px 14px}
.hs-cards b{display:block;font-size:20px;color:#3E5A3C}
.hs details{margin-top:6px;font-size:12px}.hs pre{white-space:pre-wrap;background:#F4EFDF;border-radius:10px;padding:8px;max-height:220px;overflow:auto}
.hs a{color:#4E6B4C}
.hs-seg .widget-toggle-button{border-radius:999px !important;background:#F1ECDC;border:1px solid #E2DAC3;margin:3px;box-shadow:none}
.hs-seg .widget-toggle-button.mod-active{background:#7C9A7A !important;color:#fff !important}
.hs-primary button,.hs-primary .widget-upload{background:#5F8A5C !important;color:#fff !important;border-radius:999px !important;font-weight:600;border:none !important;min-height:40px}
.hs-primary button:disabled,.hs-primary .widget-upload:disabled{background:#CBD3C4 !important;color:#fff !important}
.hs-link button{background:transparent !important;color:#4E6B4C !important;border:1px solid #CFDCC8 !important;border-radius:999px !important;box-shadow:none}
.hs .widget-accordion .p-Accordion-child,.hs .jupyter-widgets.widget-accordion{border-radius:14px}
</style>
"""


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


def _progress_html(frac: float, label: str) -> str:
    pct = max(0, min(100, int(round(frac * 100))))
    return (f'<div class="hs hs-card"><div class="hs-step">{_e(label)}</div><div class="hs-bar"><div style="width:{pct}%"></div></div>'
            f'<div class="hs-muted" style="margin-top:4px">{pct}%</div></div>')


def _extract_upload(value) -> tuple[str, bytes] | None:
    """ipywidgets 8 gives a tuple of dicts, ipywidgets 7 a dict name -> {content: bytes}."""
    if not value:
        return None
    if isinstance(value, dict):
        name, d = next(iter(value.items()))
        return name, bytes(d["content"])
    d = value[0]
    return d["name"], bytes(d["content"])


class App:
    """The whole UI. ``adapter_factory(settings, gpu)`` is replaceable in tests; production builds the real DeepLabCut adapter."""

    def __init__(self, root: Path | str | None = None, build_info: dict | None = None, adapter_factory: Callable | None = None, gpu: dict | None = None):
        import ipywidgets as w

        self.w = w
        self.root = Path(root) if root else Path.cwd()
        self.build = build_info or {"repo_ref": "", "commit": "unknown", "expected_commit": ""}
        self.adapter_factory = adapter_factory
        self.gpu = gpu if gpu is not None else colab.gpu_status()
        self.busy = False
        self.result: dict | None = None
        self.settings: colab.Settings | None = None
        self.last_error: BaseException | None = None
        self.results_shown = False
        self._build_widgets()
        self._refresh()

    # ------------------------------------------------------------------ construction
    def _build_widgets(self) -> None:
        w = self.w
        gpu_chip = (f'<span class="hs-chip">GPU ready · {_e(self.gpu["gpu"])}</span>' if self.gpu["cuda_available"] else
                    '<span class="hs-chip amber">No GPU found · processing will be slow (Runtime ▸ Change runtime type ▸ GPU)</span>')
        self.header = w.HTML(
            CSS + '<div class="hs hs-wrap"><p class="hs-title">🐹 HamsterSense</p>'
            '<p class="hs-sub">Choose a short video of your hamster and see how well a pose-estimation model can follow its body, frame by frame.</p>'
            f'{gpu_chip}<span class="hs-chip amber">Research prototype · not a health check · no diagnosis or advice</span></div>')
        self.view = w.ToggleButtons(options=VIEW_OPTIONS, index=None, tooltips=["", "", "", ""])
        self.view.add_class("hs-seg")
        self.q1 = w.VBox([w.HTML('<div class="hs"><p class="hs-step">1 · How was the video filmed?</p>'
                                 '<p class="hs-muted">Landmarks are only marked valid for a fixed camera looking straight down. We never guess this.</p></div>'), self.view])
        self.q1.add_class("hs-card")
        self.hosted = w.Checkbox(value=False, indent=False, description="", layout=w.Layout(width="28px"))
        self.hosted_row = w.HBox([self.hosted, w.HTML('<div class="hs" style="font-size:13.5px">I may upload this video, and I understand it is processed '
                                                      "on <b>Google's Colab servers</b>.</div>")])
        self.auth = w.Dropdown(options=AUTH_OPTIONS, value="", layout=w.Layout(width="420px"))
        self.q2 = w.VBox([w.HTML('<div class="hs"><p class="hs-step">2 · Permissions</p></div>'), self.hosted_row,
                          w.HTML('<div class="hs" style="font-size:13.5px;margin-top:6px">The pose model\'s weights have their own licence '
                                 f'(<a href="{MODEL_CARD}" target="_blank" rel="noopener">model card</a>): academic, non-commercial use. '
                                 'Private or hobby use is <b>not</b> automatically covered. Your answer is recorded and not verified.</div>'), self.auth])
        self.q2.add_class("hs-card")
        self.upload = w.FileUpload(accept=",".join(SUPPORTED_INPUT_SUFFIXES), multiple=False, description="Choose a video", icon="upload",
                                   layout=w.Layout(width="230px"))
        self.upload.add_class("hs-primary")
        self.hint = w.HTML()
        self.demo_btn = w.Button(description="Try a demo (no upload, no model)", layout=w.Layout(width="260px"))
        self.demo_btn.add_class("hs-link")
        self.q3 = w.VBox([w.HTML('<div class="hs"><p class="hs-step">3 · Choose your video</p>'
                                 '<p class="hs-muted">Phone videos (MP4, MOV and more) are turned upright automatically. Processing starts as soon as the video is selected.</p></div>'),
                          w.HBox([self.upload, self.demo_btn]), self.hint])
        self.q3.add_class("hs-card")
        # Advanced (collapsed)
        self.adv_session = w.Text(value="", placeholder="automatic", description="Session name", style={"description_width": "130px"})
        self.adv_conf = w.FloatSlider(value=0.5, min=0, max=1, step=0.05, description="Accept threshold", readout_format=".2f", style={"description_width": "130px"})
        self.adv_view = w.FloatSlider(value=0.5, min=0, max=1, step=0.05, description="Chart threshold", readout_format=".2f", style={"description_width": "130px"})
        self.adv_n = w.IntSlider(value=20, min=5, max=100, step=5, description="Check frames", style={"description_width": "130px"})
        self.adv_seed = w.IntText(value=12345, description="Random seed", style={"description_width": "130px"})
        self.adv_review = w.IntSlider(value=20, min=0, max=60, step=5, description="Review frames", style={"description_width": "130px"})
        self.adv_zip_video = w.Checkbox(value=False, description="Include my original video in the ZIP", indent=False)
        self.adv_path = w.Text(value="", placeholder="/content/drive/MyDrive/clip.mp4", description="File in runtime", style={"description_width": "130px"})
        self.adv_path_btn = w.Button(description="Use this file")
        self.advanced = w.Accordion(children=[w.VBox([
            w.HTML('<div class="hs hs-muted">Sensible defaults are used. Model: DeepLabCut SuperAnimal-TopViewMouse (hrnet_w32 + Faster R-CNN detector), fixed. '
                   '"Accept threshold" decides which points count as found and is written into the exports; "Chart threshold" only changes the charts. '
                   'Annotation and accuracy evaluation are in the '
                   f'<a href="{EXPERT_NOTEBOOK}" target="_blank" rel="noopener">expert notebook</a>.</div>'),
            self.adv_session, self.adv_conf, self.adv_view, self.adv_n, self.adv_seed, self.adv_review,
            w.HBox([self.adv_path, self.adv_path_btn]), self.adv_zip_video])])
        self.advanced.set_title(0, "Advanced (optional)")
        self.advanced.selected_index = None
        self.progress = w.HTML()
        self.error = w.HTML()
        self.results = w.Output()
        self.actions_out = w.Output()
        self.restart_btn = w.Button(description="Choose another video", layout=w.Layout(display="none"))
        self.restart_btn.add_class("hs-link")
        self.root_widget = w.VBox([self.header, self.q1, self.q2, self.q3, self.advanced, self.progress, self.error, self.results, self.restart_btn],
                                  layout=w.Layout(max_width="900px"))
        for x in (self.view, self.hosted, self.auth):
            x.observe(lambda _c: self._refresh(), names="value")
        self.upload.observe(self._on_upload, names="value")
        self.demo_btn.on_click(lambda _b: self.run_demo())
        self.adv_path_btn.on_click(lambda _b: self._on_path())
        self.restart_btn.on_click(lambda _b: self.reset())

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

    def _refresh(self) -> None:
        todo = self.missing()
        locked = self.busy
        self.upload.disabled = bool(todo) or locked
        self.adv_path_btn.disabled = bool(todo) or locked
        self.demo_btn.disabled = locked
        for x in (self.view, self.hosted, self.auth):
            x.disabled = locked
        self.hint.value = ('<div class="hs hs-muted">' + ("To continue: " + ", then ".join(todo) + "." if todo else "Ready — choose your video.") + "</div>")

    def reset(self) -> None:
        self.busy = False
        self.result = None
        self.progress.value = self.error.value = ""
        self.results.clear_output()
        self.results_shown = False
        self.restart_btn.layout.display = "none"
        try:
            self.upload.value = ()
        except Exception:  # noqa: BLE001 - some widget versions do not allow resetting
            pass
        self._refresh()

    # ------------------------------------------------------------------ actions
    def _settings(self, demo: bool, session_id: str) -> colab.Settings:
        return colab.Settings(camera_view="top_down_fixed" if demo else self.view.value, session_id=self.adv_session.value.strip() or session_id,
                              sample_n=int(self.adv_n.value), sample_seed=int(self.adv_seed.value), confidence_threshold=float(self.adv_conf.value),
                              view_threshold=float(self.adv_view.value), weights_authorization=self.auth.value or colab.NO_AUTHORIZATION,
                              hosted_processing_ack=bool(self.hosted.value), demo_mode=demo, review_frames=int(self.adv_review.value),
                              zip_include_original_video=bool(self.adv_zip_video.value))  # fmt: skip

    def _on_upload(self, change) -> None:
        got = _extract_upload(change["new"])
        if got is None or self.busy:
            return
        name, data = got
        up = self.root / "uploads"
        shutil.rmtree(up, ignore_errors=True)
        up.mkdir(parents=True)
        path = up / Path(name).name
        path.write_bytes(data)
        self.process(path)

    def _on_path(self) -> None:
        p = Path(self.adv_path.value.strip()).expanduser()
        if not p.is_file():
            self._show_error(FileNotFoundError(f"No file at {p}"), friendly=f"No file was found at “{p}”. Check the path, or choose a video with the button above.")
            return
        self.process(p)

    def run_demo(self) -> None:
        self.process(None, demo=True)

    def _set_progress(self, frac: float, stage: str) -> None:
        self.progress.value = _progress_html(frac, friendly_stage(stage))

    def process(self, source: Path | None, demo: bool = False) -> dict | None:
        """Prepare the video, analyse it and show the results. Never raises: problems are shown in plain language."""
        if self.busy:
            return None
        self.busy = True
        self.error.value = ""
        self.results.clear_output()
        self.results_shown = False
        self.restart_btn.layout.display = "none"
        self._refresh()
        work = None
        try:
            if not demo and self.missing():
                raise colab.SettingsError("Please " + ", then ".join(self.missing()) + ".")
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
            self.result = colab.analyze(video, work, s, prov, lambda st, f: self._set_progress(0.05 + 0.93 * f, st), adapter=adapter, input_conversion=conv)
            self.result["warnings"] = warnings + self.result["warnings"]
            self.settings = s
            self.progress.value = ""
            self._show_results(s, conv)
            return self.result
        except Exception as e:  # noqa: BLE001 - shown to the user, not raised
            if work is not None:
                shutil.rmtree(work / "run", ignore_errors=True)  # nothing half-finished is ever shown or exported
            self.result = None
            self.progress.value = ""
            self._show_error(e)
            return None
        finally:
            self.busy = False
            self.restart_btn.layout.display = "inline-flex"
            self._refresh()

    # ------------------------------------------------------------------ output
    def _show_error(self, e: BaseException, friendly: str | None = None) -> None:
        self.last_error = e
        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-2500:]
        self.error.value = (CSS + f'<div class="hs hs-error"><div class="hs-step">That didn’t work</div><div>{_e(friendly or colab.explain_error(e))}</div>'
                            '<div class="hs-muted" style="margin-top:6px">Nothing from this attempt was kept. You can choose another video.</div>'
                            f'<details><summary>Technical details</summary><pre>{_e(tb)}</pre></details></div>')

    def summary_html(self, run: D.RunData, s: colab.Settings, conv: dict | None) -> str:
        o = D.overview(run)
        ds, v = o["detection_summary"], o["video"]
        n = ds["frames_total"]
        found = ds["frames_with_accepted_keypoint"]
        headline = {"accepted_keypoints_present": f"Landmarks were found in <b>{found} of {n}</b> frames.",
                    "detections_present_none_accepted": "The model saw something, but never confidently enough to count.",
                    "zero_detections": "The model did not find the animal in any frame. That is a valid result, not a failure of your upload."}[ds["outcome"]]
        notes = []
        if s.demo_mode:
            notes.append("This is a <b>demo</b> on a synthetic clip with a stand-in model. It shows the app, not a real animal.")
        if s.camera_view != "top_down_fixed":
            notes.append("Because this was not a fixed camera looking straight down, landmark positions are shown but <b>not marked valid</b>.")
        if conv and conv["converted"]:
            notes.append("Your video was turned upright and converted for analysis; coordinates are in the converted frame and can be mapped back to the original (see the report/ZIP).")
        for w_ in self.result["warnings"]:
            if "not a supported view" not in w_:
                notes.append(_e(w_))
        cards = (f'<div class="hs-cards"><div>Video<b>{v["duration_s"]:.1f} s</b>{v["width_px"]} × {v["height_px"]} px</div>'
                 f'<div>Frames<b>{n}</b>analysed</div><div>Landmarks found<b>{(100 * found / n) if n else 0:.0f}%</b>of frames</div></div>')
        return (CSS + f'<div class="hs hs-ok"><div class="hs-step">Done — here are your results</div><div>{headline}</div>'
                '<div class="hs-muted" style="margin-top:4px">This shows how often the model found landmarks, <b>not</b> whether they are in the right place. '
                'Accuracy has not been measured, and nothing here is a health assessment.</div>' +
                "".join(f'<div class="hs-muted" style="margin-top:4px">• {n_}</div>' for n_ in notes) + f"</div>{cards}")

    def _show_results(self, s: colab.Settings, conv: dict | None) -> None:
        from IPython.display import HTML, display

        from hamstersense.dashboard.widgets import build_dashboard

        w = self.w
        run = D.load_run(self.result["run_dir"])
        self.report_btn = w.Button(description="Save report (HTML)")
        self.zip_btn = w.Button(description="Save everything (ZIP)")
        for b in (self.report_btn, self.zip_btn):
            b.add_class("hs-link")
        self.report_btn.on_click(lambda _b: self.save("report"))
        self.zip_btn.on_click(lambda _b: self.save("zip"))
        self.results_shown = True
        with self.results:
            display(HTML(self.summary_html(run, s, conv)))
            display(build_dashboard(run, self.result["original_playback"], self.result["annotated_playback"], s.view_threshold))
            display(HTML(CSS + '<div class="hs hs-card"><div class="hs-step">Keep your results (optional)</div><div class="hs-muted">The report is one file with '
                         "charts and numbers, without your video. The ZIP also holds all data files, and your video only if you chose that under Advanced.</div></div>"))
            display(w.HBox([self.report_btn, self.zip_btn]))
            display(self.actions_out)
            display(HTML(CSS + f'<div class="hs hs-muted">Want to measure accuracy with your own annotations? Use the <a href="{EXPERT_NOTEBOOK}" target="_blank" rel="noopener">expert notebook</a>. '
                         "Code: Apache-2.0 · model weights: separate licence · research prototype.</div>"))

    def save(self, what: str) -> Path | None:
        """Create the optional report/ZIP on demand and offer it for download (Colab) or print its location."""
        from IPython.display import HTML, display

        if self.result is None or self.settings is None:
            return None
        self.actions_out.clear_output()
        with self.actions_out:
            try:
                work, run = self.result["work"], self.result["run_dir"]
                report = colab.make_report(run, work, self.settings)
                path = report if what == "report" else colab.make_bundle(run, work, self.settings, None, self.result["video"], report)
                if colab.in_colab():
                    from google.colab import files

                    files.download(str(path))
                display(HTML(f'<div class="hs hs-muted">Saved: <code>{_e(path.name)}</code> ({path.stat().st_size / 1e6:.1f} MB). If no download starts, find it in the Files panel.</div>'))
                return path
            except Exception as e:  # noqa: BLE001
                display(HTML(f'<div class="hs hs-error">{_e(colab.explain_error(e))}</div>'))
                return None


def launch(root: Path | str | None = None, repo_ref: str = "", commit: str = "unknown", expected_commit: str = "", adapter_factory=None, show: bool = True) -> App:
    """Build the app and display it. Called by the single launch cell."""
    try:  # ipywidgets 8 needs this in Colab; harmless elsewhere
        from google.colab import output

        output.enable_custom_widget_manager()
    except Exception:  # noqa: BLE001
        pass
    if root is None:
        root = "/content" if Path("/content").exists() else Path.cwd()
    app = App(root, {"repo_ref": repo_ref, "commit": commit, "expected_commit": expected_commit}, adapter_factory)
    if show:
        from IPython.display import display

        display(app.root_widget)
    return app
