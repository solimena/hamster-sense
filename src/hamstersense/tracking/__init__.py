"""Detection-first animal identification and tracking.

Order of work: find the animal (detector or one-tap selection) -> segment and track it (mask per frame, with an explicit state per frame) ->
reliability gate -> only then anything anatomical or behavioural. Frames that are not TRACKED are *unknown* for every downstream analysis.
Nothing here is a health assessment, and no state is a validated measurement: states come from documented rules over backend outputs.
"""
from .gate import GateReport, IdentificationUnreliable, evaluate_gate, require_reliable
from .types import (
    Detection,
    FrameTrack,
    Observation,
    Prompt,
    TrackingConfig,
    TrackResult,
    TrackState,
    mask_from_rle,
    mask_to_rle,
)

__all__ = ["Detection", "FrameTrack", "GateReport", "IdentificationUnreliable", "Observation", "Prompt", "TrackResult", "TrackState",
           "TrackingConfig", "evaluate_gate", "require_reliable", "mask_from_rle", "mask_to_rle"]
