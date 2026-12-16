"""Notebook dashboard (ipywidgets + Plotly + IPython.display). Needs the `notebook` extra; display only."""

from __future__ import annotations

import base64
from pathlib import Path

from hamstersense.dashboard import data as D
from hamstersense.dashboard import figures as F
from hamstersense.dashboard import html as H


def video_html(path: Path, label: str, max_bytes: int = 8_000_000) -> str:
    """Inline <video> (base64) for browser-compatible H.264 files; falls back to a note for oversized files."""
    if path is None or not Path(path).is_file():
        return f"<div>{label}: not available</div>"
    size = Path(path).stat().st_size
    if size > max_bytes:
        return f"<div>{label}: {size / 1e6:.0f} MB is too large to show here; use the download button for it.</div>"
    b = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<div><b>{label}</b><br><video controls playsinline preload="metadata" style="max-width:100%;height:auto" src="data:video/mp4;base64,{b}"></video></div>'


def playback_html(original: Path | None, annotated: Path | None) -> str:
    return ('<div class="note" style="font-size:13px">Original (re-encoded for the browser, at most 960 px wide) and annotated video. '
            "The annotated video draws the model's raw output: filled green = accepted (valid), filled blue = raw confidence at/above the threshold but not valid (unsupported camera view, exploratory), hollow red = below the threshold. Frames of the independent evaluation sample are shown without predictions. The original file is not modified.</div>"
            f'<div style="display:flex;gap:10px;flex-wrap:wrap">{video_html(original, "Original")}{video_html(annotated, "Annotated (model output)")}</div>')


def build_dashboard(run: D.RunData, original_playback: Path | None = None, annotated_playback: Path | None = None, initial_view_threshold: float = 0.5,
                    include_playback: bool = True):
    """Return an ipywidgets Tab. The threshold slider re-renders figures only; the run object is never mutated."""
    import ipywidgets as w
    from IPython.display import HTML, clear_output, display

    def page(html_str: str):
        return w.HTML(f"<style>{H.CSS}</style>{html_str}")

    # tab 1: overview / playback
    over = [page(H.view_banner_html(run) + H.concepts_html() + H.overview_html(run))]
    if include_playback:
        over.append(page(playback_html(original_playback, annotated_playback)))
    t_over = w.VBox(over)

    # tab 2: confidence with adjustable visualization threshold (display only)
    slider = w.FloatSlider(value=initial_view_threshold, min=0.0, max=1.0, step=0.01, description="view threshold", readout_format=".2f",
                           style={"description_width": "100px"}, layout=w.Layout(width="520px"), continuous_update=False)  # fmt: skip
    sel = w.SelectMultiple(options=run.landmarks, value=tuple(D.default_landmarks(run)), description="landmarks", rows=min(6, len(run.landmarks)))
    out = w.Output()
    note = page(f'<div class="note">{H.esc(D.MODEL_CONFIDENCE_NOTE)}</div><div class="warn">{H.esc(D.VIEW_THRESHOLD_NOTE)} '
                f"Pipeline acceptance threshold used for the exports: <b>{run.pipeline_threshold}</b>.</div>")  # fmt: skip
    stats = w.HTML()

    def redraw(*_):
        lms = list(sel.value)
        with out:
            clear_output(wait=True)
            if not lms:
                display(HTML("<i>Select at least one landmark.</i>"))
                return
            display(F.confidence_figure(run, lms, slider.value))
        rows = "".join(f"<tr><td>{lm}</td><td>{(v := D.threshold_view(run, lm, slider.value))['at_or_above']} of {v['frames_with_value']}</td>"
                       f"<td>{H._pct(v['fraction_of_all_frames'])}</td></tr>" for lm in lms)  # fmt: skip
        stats.value = ('<div class="hs-scroll"><table><tr><th>landmark</th><th>frames with a value at/above the view threshold</th><th>of all frames</th></tr>' + rows +
                       "</table></div><i>Display statistic only; it is not detection coverage and not accuracy.</i>")  # fmt: skip

    slider.observe(redraw, names="value")
    sel.observe(redraw, names="value")
    redraw()
    t_conf = w.VBox([note, w.HBox([slider, sel]), out, stats])

    # tab 3: coverage / observations
    out_cov = w.Output()
    with out_cov:
        display(F.coverage_figure(run))
        display(F.status_timeline_figure(run))
    t_cov = w.VBox([page(H.coverage_html(run) + H.observations_html(run)), out_cov])

    # tab 4: quality
    out_q = w.Output()
    with out_q:
        display(F.quality_figure(run))
    t_q = w.VBox([page(H.quality_html(run)), out_q])

    # tab 5: review frames (model-informed only)
    t_rev = w.VBox([page(H.review_html(run, embed_images=True, max_images=6, max_px=480))])

    # tab 6: scientific status
    t_sci = page(H.evaluation_html(run))

    tab = w.Tab(children=[t_over, t_conf, t_cov, t_q, t_rev, t_sci])
    for i, name in enumerate(["Overview & video", "Model confidence", "Detection coverage", "Frame quality", "Review frames", "Scientific status"]):
        tab.set_title(i, name)
    return tab
