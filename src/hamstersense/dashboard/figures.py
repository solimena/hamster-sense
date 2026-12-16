"""Plotly figures. Display only: nothing here filters, rounds or rewrites raw predictions."""

from __future__ import annotations

from hamstersense.dashboard import data as D

# Okabe-Ito colour-blind-safe palette
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
STATUS_COLOR = {"ok": "#009E73", "low_confidence": "#E69F00", "unsupported_view": "#CC79A7", "invalid_prediction": "#D55E00",
                "missing": "#999999", "no_detection": "#555555", "not_processed": "#DDDDDD",
                "identity_not_established": "#7A5195", "outside_animal": "#8C564B"}  # fmt: skip


def _go():
    import plotly.graph_objects as go  # lazy: plotly is an optional notebook extra

    return go


def confidence_figure(run: D.RunData, landmarks: list[str], view_threshold: float, with_slider: bool = False):
    """Raw model confidence over time with a movable *visualization* threshold line.

    Gaps are real gaps (no value from the model); they are unknown, not zero. Marker colour encodes the pipeline status.
    """
    go = _go()
    fig = go.Figure()
    for i, lm in enumerate(landmarks):
        s = D.confidence_series(run, lm)
        fig.add_trace(go.Scattergl(x=s["t"], y=s["confidence"], mode="lines+markers", name=lm, connectgaps=False,
                                   line=dict(color=PALETTE[i % len(PALETTE)], width=1), marker=dict(size=4),
                                   customdata=list(zip(s["frame"], s["status"])),
                                   hovertemplate="%{fullData.name}<br>t=%{x:.2f}s frame %{customdata[0]}<br>confidence=%{y:.3f}<br>status: %{customdata[1]}<extra></extra>"))  # fmt: skip
    fig.add_shape(type="line", xref="paper", x0=0, x1=1, y0=view_threshold, y1=view_threshold, line=dict(color="#333", dash="dash", width=1.5))
    fig.add_annotation(xref="paper", x=1, y=view_threshold, yanchor="bottom", xanchor="right", showarrow=False,
                       text=f"visualization threshold {view_threshold:.2f} (display only)", font=dict(size=11))  # fmt: skip
    fig.update_layout(title="Raw model confidence over time (gaps = no value from the model, unknown)", xaxis_title="time (s)",
                      yaxis=dict(title="raw model confidence", range=[-0.02, 1.02]), height=380, margin=dict(l=50, r=20, t=50, b=40),
                      legend=dict(orientation="h", y=-0.25), template="simple_white")  # fmt: skip
    if with_slider:  # self-contained interactivity for the static HTML report: moves the line, no Python needed
        steps = []
        for k in range(0, 101, 5):
            th = k / 100
            counts = []
            for lm in landmarks:
                v = D.threshold_view(run, lm, th)
                counts.append(f"{lm}: {v['at_or_above']}/{v['frames_with_value']}")
            steps.append(dict(method="relayout", label=f"{th:.2f}",
                              args=[{"shapes[0].y0": th, "shapes[0].y1": th, "annotations[0].y": th,
                                     "annotations[0].text": f"visualization threshold {th:.2f} (display only) | frames at/above: " + "; ".join(counts)}]))  # fmt: skip
        fig.update_layout(sliders=[dict(active=round(view_threshold * 20), steps=steps, currentvalue=dict(prefix="visualization threshold: "), pad=dict(t=45))], height=470)
    return fig


def status_timeline_figure(run: D.RunData, landmarks: list[str] | None = None):
    """One row per landmark, one cell per frame, coloured by status (missing/invalid/low-confidence stay visible)."""
    go = _go()
    lms = landmarks or run.landmarks
    order = list(D.STATUS_ORDER)
    z = [[order.index(r["status"]) for r in D._cells(run, lm)] for lm in lms]
    text = [[r["status"] for r in D._cells(run, lm)] for lm in lms]
    t = run.timestamps
    n = len(order)
    scale = []
    for i, s in enumerate(order):
        scale += [[i / n, STATUS_COLOR[s]], [(i + 1) / n, STATUS_COLOR[s]]]
    fig = go.Figure(go.Heatmap(z=z, x=t, y=lms, text=text, colorscale=scale, zmin=-0.5, zmax=n - 0.5, showscale=False,
                               hovertemplate="%{y} t=%{x:.2f}s<br>%{text}<extra></extra>"))  # fmt: skip
    for s in order:  # legend proxies
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=10, color=STATUS_COLOR[s], symbol="square"), name=s))
    fig.update_layout(title="Observation status per frame (missing, invalid, low-confidence and unsupported are unknown, not inactivity)",
                      xaxis_title="time (s)", height=120 + 40 * len(lms), margin=dict(l=110, r=20, t=50, b=40),
                      legend=dict(orientation="h", y=-0.3), template="simple_white")  # fmt: skip
    return fig


def coverage_figure(run: D.RunData):
    """Per-landmark share of frames in each status. This is detection coverage, not accuracy."""
    go = _go()
    tab = D.coverage_table(run)
    fig = go.Figure()
    for s in D.STATUS_ORDER:
        fig.add_trace(go.Bar(name=s, x=[r["landmark"] for r in tab], y=[100 * r[f"n_{s}"] / r["frames"] if r["frames"] else 0 for r in tab],
                             marker_color=STATUS_COLOR[s], hovertemplate="%{x}: %{y:.1f}% " + s + "<extra></extra>"))  # fmt: skip
    fig.update_layout(barmode="stack", title="Per-landmark detection coverage (share of frames by status; not accuracy)",
                      yaxis=dict(title="% of frames", range=[0, 100]), height=360, margin=dict(l=50, r=20, t=50, b=60),
                      legend=dict(orientation="h", y=-0.3), template="simple_white")  # fmt: skip
    return fig


def quality_figure(run: D.RunData):
    """Measured per-frame blur and luminance. Checks that are not implemented are NOT plotted as if they passed."""
    go = _go()
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("blur: variance of Laplacian (higher = sharper)", "mean luminance (0-255)"))  # fmt: skip
    t = run.timestamps
    fig.add_trace(go.Scatter(x=t, y=[r["blur_laplacian_var"] for r in run.quality], mode="lines", line=dict(color=PALETTE[0]), name="blur"), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=[r["mean_luminance"] for r in run.quality], mode="lines", line=dict(color=PALETTE[4]), name="luminance"), 2, 1)
    th = run.summary["quality_thresholds"]
    for k, row in (("blur_min_laplacian_var", 1), ("luminance_min", 2), ("luminance_max", 2)):
        if k in th:
            fig.add_hline(y=th[k], line=dict(color="#333", dash="dot", width=1), row=row, col=1)
    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    fig.update_layout(height=420, showlegend=False, margin=dict(l=50, r=20, t=50, b=40), template="simple_white",
                      title="Frame-quality measurements (experimental thresholds, dotted)")  # fmt: skip
    return fig
