"""Landmark definitions shown in the annotation tool. PROPOSED, NOT CONFIRMED: keep in sync with docs/LANDMARKS.md."""

from hamstersense.validation.annotations import ALL_LANDMARKS, CORE_LANDMARKS

DEFINITIONS = {
    "snout": "most rostral point of the nose (tip of the snout)",
    "left_ear_base": "centre of the left ear's attachment to the head, where the ear meets the skull outline (NOT the ear tip)",
    "right_ear_base": "same, right ear",
    "torso_center": "midpoint of the dorsal trunk, halfway between the shoulder line and the rump along the body axis",
    "tail_base": "posterior-most point of the body at the rump, where the tail attaches (or would attach if the tail is not visible)",
}
ROLES = {lm: ("core" if lm in CORE_LANDMARKS else "normalization anchor only") for lm in ALL_LANDMARKS}
assert set(DEFINITIONS) == set(ALL_LANDMARKS)

INSTRUCTIONS = [
    "Left and right mean the ANIMAL's left and right, not the image's.",
    "Click the landmark on the raw frame. Coordinates are pixels of the original frame, origin top-left.",
    "If a landmark cannot be located without guessing, mark it Occluded; if it does not apply, mark Not applicable. Never guess.",
    "Use one set of definitions for the whole pilot. Changing a definition after seeing results invalidates the held-out data.",
    "This tool shows only raw frames. It has no access to model predictions, and you should not look at model output before finishing.",
    "Enter your annotator id (a pseudonym) and choose the split for this clip (tuning or heldout) before exporting.",
]
STATUS = ("visible", "occluded", "not_applicable")
