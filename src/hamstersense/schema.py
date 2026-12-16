"""Versioned record definitions shared by exports and the evaluator."""

from __future__ import annotations

SCHEMA_VERSION = "1.0"
# Annotation CSV and declared-sample JSON schemas (unreleased; changed since the first push of PR #3).
ANNOTATION_SCHEMA_VERSION = "1.0"
SAMPLE_SCHEMA_VERSION = "1.0"

POSE_COLUMNS = [
    "schema_version",
    "session_id",
    "frame_index",
    "timestamp_s",
    "landmark",
    "x_px",
    "y_px",
    "confidence",
    "status",
    "valid",
    "model_id",
]

QUALITY_COLUMNS = [
    "schema_version",
    "session_id",
    "frame_index",
    "timestamp_s",
    "blur_laplacian_var",
    "blur",
    "mean_luminance",
    "light",
    "camera_movement",
    "occlusion",
    "out_of_frame",
    "view",
]

# Per-point status values (pose CSV).
STATUS_OK = "ok"  # coordinates present, confidence >= threshold, supported view
STATUS_LOW_CONFIDENCE = "low_confidence"  # coordinates retained raw, valid=false
STATUS_MISSING = "missing"  # model returned no coordinate for this landmark
STATUS_NO_DETECTION = "no_detection"  # model returned nothing for the frame
STATUS_UNSUPPORTED_VIEW = "unsupported_view"  # raw retained, valid=false
STATUS_NOT_PROCESSED = "not_processed"  # frame absent from model output
# Non-finite values, confidence outside [0, 1] or coordinates outside the frame: nulled, not retained.
STATUS_INVALID = "invalid_prediction"
STATUS_IDENTITY_UNRELIABLE = "identity_not_established"  # the animal was not reliably identified/tracked in this frame (raw kept, valid=false)
STATUS_OUTSIDE_ANIMAL = "outside_animal"  # keypoint lies outside the tracked animal mask (e.g. on an enclosure structure; raw kept, valid=false)
ALL_STATUSES = (
    STATUS_OK, STATUS_LOW_CONFIDENCE, STATUS_MISSING, STATUS_NO_DETECTION,
    STATUS_UNSUPPORTED_VIEW, STATUS_NOT_PROCESSED, STATUS_INVALID, STATUS_IDENTITY_UNRELIABLE, STATUS_OUTSIDE_ANIMAL,
)  # fmt: skip

# Quality flag values.
Q_OK = "ok"
Q_FLAGGED = "flagged"
Q_UNKNOWN = "unknown"  # check not implemented or not determinable: NEVER a pass
Q_UNSUPPORTED = "unsupported"

SUPPORTED_VIEWS = ("top_down_fixed",)
DECLARABLE_VIEWS = ("top_down_fixed", "side_fixed", "handheld", "multi_level", "unknown")

LIMITATIONS = [
    "Research prototype; not a diagnostic or veterinary tool.",
    "No health, pain, activity or normality inference is produced; missing or occluded data are unknown, not inactivity.",
    "Confidence values are raw model scores, not calibrated probabilities.",
    "Coordinates are pixels, origin top-left of the orientation-corrected frame; no physical units without calibration.",
    "Quality checks other than blur and luminance are not implemented in v0.1 and are reported as unknown.",
    "Transfer of mouse-trained models to dwarf hamsters is unvalidated until docs/VALIDATION.md evaluation is completed.",
]
