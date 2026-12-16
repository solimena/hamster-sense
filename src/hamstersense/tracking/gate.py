"""Reliability gate: downstream anatomical, postural, movement or health-related analysis needs an established identity.

The gate refuses a whole run (``IdentificationUnreliable``) when too little of it is TRACKED, and in any run only TRACKED frames may feed downstream
analysis; every other frame is *unknown* (not inactivity, not normal). The thresholds are unvalidated product parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .types import TrackResult, TrackState

MIN_TRACKED_FRACTION = 0.5  # fraction of frames that must be TRACKED
MIN_TRACKED_FRAMES = 15
MAX_UNCERTAIN_FRACTION = 0.3  # more uncertain frames than this means identification is doubtful


class IdentificationUnreliable(RuntimeError):
    def __init__(self, report: "GateReport"):
        super().__init__("; ".join(report.reasons) or "identification unreliable")
        self.report = report


@dataclass
class GateReport:
    reliable: bool
    n_frames: int
    n_tracked: int
    tracked_fraction: float
    uncertain_fraction: float
    longest_untracked_run: int
    counts: dict
    reasons: list[str] = field(default_factory=list)
    usable_frames: frozenset = frozenset()
    note: str = ("Frames that are not TRACKED are unknown for every downstream analysis. Thresholds are unvalidated product parameters; "
                 "a backend score is never used as a health or accuracy value.")

    def to_dict(self) -> dict:
        return {"reliable": self.reliable, "n_frames": self.n_frames, "n_tracked": self.n_tracked, "tracked_fraction": round(self.tracked_fraction, 4),
                "uncertain_fraction": round(self.uncertain_fraction, 4), "longest_untracked_run": self.longest_untracked_run, "counts": self.counts,
                "reasons": self.reasons, "note": self.note, "thresholds": {"min_tracked_fraction": MIN_TRACKED_FRACTION,
                                                                            "min_tracked_frames": MIN_TRACKED_FRAMES,
                                                                            "max_uncertain_fraction": MAX_UNCERTAIN_FRACTION}}


def evaluate_gate(track: TrackResult | None) -> GateReport:
    if track is None or not track.frames:
        return GateReport(False, 0, 0, 0.0, 0.0, 0, {}, ["no_tracking_result"])
    n = len(track.frames)
    tracked = [f for f in track.frames if f.state == TrackState.TRACKED]
    unc = sum(1 for f in track.frames if f.state == TrackState.UNCERTAIN)
    longest = run = 0
    for f in track.frames:
        run = 0 if f.state == TrackState.TRACKED else run + 1
        longest = max(longest, run)
    reasons: list[str] = []
    if track.needs_selection or any(f.state == TrackState.NOT_SELECTED for f in track.frames):
        reasons.append("animal_not_identified")
    if len(tracked) < MIN_TRACKED_FRAMES:
        reasons.append(f"fewer_than_{MIN_TRACKED_FRAMES}_tracked_frames")
    if len(tracked) / n < MIN_TRACKED_FRACTION:
        reasons.append(f"less_than_{int(MIN_TRACKED_FRACTION * 100)}_percent_tracked")
    if unc / n > MAX_UNCERTAIN_FRACTION:
        reasons.append("too_many_uncertain_frames")
    rep = GateReport(not reasons, n, len(tracked), len(tracked) / n, unc / n, longest, track.counts(), reasons, frozenset(f.frame_index for f in tracked))
    return rep


def require_reliable(track: TrackResult | None) -> GateReport:
    rep = evaluate_gate(track)
    if not rep.reliable:
        raise IdentificationUnreliable(rep)
    return rep
