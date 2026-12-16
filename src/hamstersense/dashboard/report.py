"""Self-contained HTML report (one file, no external resources, original video never embedded)."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape as esc
from pathlib import Path

from hamstersense.dashboard import data as D
from hamstersense.dashboard import figures as F
from hamstersense.dashboard import html as H

PRIVACY = ("This report contains measurements and frame-quality statistics derived from a video. It does not embed the original video. "
           "Review frames (images from the video) are included only if the report was created with that option.")


def _fig_html(fig, n: int) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=f"hs-fig-{n}", config={"displaylogo": False, "responsive": True})


def build_report(run: D.RunData, out_path: str | Path, view_threshold: float = 0.5, include_review_frames: bool = False) -> Path:
    """Write the report. `view_threshold` only positions the starting point of the display slider."""
    from plotly.offline import get_plotlyjs

    if not 0.0 <= view_threshold <= 1.0:
        raise ValueError("view_threshold must be in [0, 1]")
    lms = D.default_landmarks(run)
    figs = [_fig_html(f, i) for i, f in enumerate([F.confidence_figure(run, lms, view_threshold, with_slider=True),
                                                   F.status_timeline_figure(run), F.coverage_figure(run), F.quality_figure(run)])]  # fmt: skip
    m = run.metadata
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sec = lambda title, body: f"<h2>{esc(title)}</h2>{body}"  # noqa: E731
    parts = [
        f"<h1>HamsterSense report: session {esc(run.session_id)}</h1>",
        '<div class="bad"><b>Research prototype, not a diagnostic tool.</b> No health, pain, activity or behaviour interpretation is made. '
        "Missing, occluded or low-confidence observations are unknown, not inactivity. Scientific validation is not claimed.</div>",
        f'<div class="note">{esc(PRIVACY)} Report generated {gen}. Source SHA-256 <code>{esc(m["source"]["sha256"])}</code>.</div>',
        H.view_banner_html(run),
        H.concepts_html(),
        sec("1. Video and processing summary", H.overview_html(run)),
        sec("2. Model confidence over time", f'<div class="note">{esc(D.MODEL_CONFIDENCE_NOTE)}</div><div class="note">{esc(D.VIEW_THRESHOLD_NOTE)} '
            f'Pipeline acceptance threshold used for all exports: <b>{run.pipeline_threshold}</b>.</div>' + figs[0]),
        sec("3. Detection coverage and observation status", H.coverage_html(run) + figs[2] + figs[1] + "<h3>All observations</h3>" + H.observations_html(run)),
        sec("4. Frame quality", H.quality_html(run) + figs[3]),
        sec("5. Review frames", (H.best_frame_html(run) if include_review_frames else '<div class="note">The best frame (an image from the video) is included only if the report was created with review frames.</div>') + H.review_html(run, embed_images=include_review_frames)),
        sec("6. Scientific evaluation status and limitations", H.evaluation_html(run)),
        sec("7. Provenance", f"<pre>{esc(_prov_text(run))}</pre>"),
        sec("8. Technical details", H.technical_html(run, max_log_chars=60000)),
    ]
    doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>HamsterSense report {esc(run.session_id)}</title>'
           f"<style>{H.CSS}</style><script>{get_plotlyjs()}</script></head><body>{''.join(parts)}</body></html>")
    out = Path(out_path)
    out.write_text(doc, encoding="utf-8")
    return out


def _prov_text(run: D.RunData) -> str:
    import json

    keep = {k: run.metadata[k] for k in ("tool", "software", "model", "config", "processing", "source", "independent_sample") if k in run.metadata}
    if run.provenance:
        keep["notebook_provenance"] = run.provenance
    return json.dumps(keep, indent=2, sort_keys=True, default=str)
